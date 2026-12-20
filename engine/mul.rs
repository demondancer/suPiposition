//! Contract:
//! - Inputs: `BigNum` or limb-slice operands, `MulMethod` chosen by `Plan` (`Basecase`,
//!   `Karatsuba`, `Fft`, `Ntt`, `SplitHalving`, or `SplitOuter` modulo `2^m + 1`), runtime context
//!   (`Kernels`, transform caches, `Scheduler`, optional `Store`, `Ladder`, `Telemetry`), and
//!   operation `point_id`.
//! - Outputs: Verified whole products, squares, cached forward transforms, fused two-product
//!   merges (`Q2*T1 +- P1*T2`), and wrapped products (`mod 2^L - 1`), climbing the 4-rung
//!   correctness ladder on any check-word or rounding failure.
//! - Data format: `BigNum` carries trimmed 64-bit limbs, sign, zero-bit `shift`, and `DualCheck`;
//!   transform coefficients and outer-split parts never use multiples of 61 bits.
//! - Work & bytes moved: Dispatches the exact method and grid shape specified by `MulMethod`, plus
//!   `ParkedBigNum` staging to stream inactive numbers to and from `Store` extents on `Loader`
//!   beside worker compute with 3-word piece checks and Rung-1 repair; happy-path product check
//!   cost is a single `O(1)` `w0` comparison against kernel-emitted check words.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::check::{
    CorrectionOutcome, DualCheck, Ladder, Rung, Telemetry, compute_limbs_all3, compute_limbs_w0,
    compute_limbs_w0_par, try_correct_single_limb, whole_value_w0,
};
use crate::fft::{
    FFT_MAX_ERR_BOUND, FftCachedFwd, FftTableCache, fft_forward_cached, fft_fused_merge_triple,
    fft_mul, fft_mul_pair_shared_b, fft_mul_slice_with_cached_into, fft_pmuladd_cached,
};
use crate::limb::{
    BigNum, LimbVec, add_bignum_par, add_into_at, add_limbs, cmp_limbs, empty_limb_vec,
    mul_limbs_basecase, mul_limbs_karatsuba, shl_limbs, shr_limbs, slice_to_limb_vec,
    sqr_limbs_basecase, sqr_limbs_karatsuba, sub_limbs, take_limb_buf_zeroed, trim_limbs,
};
use crate::ntt::{
    NttCachedFwd, NttOperand, NttSpec, NttTableCache, largest_primes_for_two_adic,
    ntt_combine_and_inverse, ntt_forward, ntt_forward_reusable, ntt_fused_merge_eligible,
    ntt_fused_merge_triple, ntt_mul_pair_shared_b, ntt_mul_slices, ntt_mul_with_cached_hi_op,
    ntt_mul_with_cached_op,
};
use crate::par::Scheduler;
use crate::refk::{
    Kernels, PRIME_LOC1, PRIME_LOC2, fma_add_mod, fma_mul_mod, fma_sub_mod, mod61_add, mod61_mul,
    mod61_pow2, mod61_sub,
};
use crate::store::{AlignedSlotBuf, ExtentRange, SlotBatchPlan, Store, StoreError};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MulMethod {
    Basecase,
    Karatsuba {
        basecase_cutoff: usize,
    },
    Fft {
        n_complex: usize,
        coeff_bits: u32,
    },
    Ntt(NttSpec),
    SplitHalving {
        levels: u32,
        inner: Box<MulMethod>,
    },
    SplitOuter {
        k_parts: usize,
        part_bits_w: u64,
        inner_ntt: NttSpec,
    },
}

impl MulMethod {
    #[inline]
    pub fn is_transform_checked(&self) -> bool {
        !matches!(self, MulMethod::Basecase | MulMethod::Karatsuba { .. })
    }
}

pub enum CachedTransform {
    Fft(FftCachedFwd),
    Ntt(NttCachedFwd),
}

impl CachedTransform {
    pub fn release_store(&mut self, store: Option<&Store>) {
        if let CachedTransform::Ntt(n) = self {
            n.release_store(store);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MulError {
    NeedRollback(u64),
    FatalStop(String),
}

/// Optional fault-injection hook used by Gate 2 tests to exercise every rung of Section 11.
pub trait MulFaultHook: Send + Sync {
    fn on_product_limbs(
        &self,
        point_id: u64,
        attempt: u32,
        limbs: &mut LimbVec,
        emitted_w0: &mut u64,
        fft_err: &mut f64,
    );
}

#[inline]
fn slice_page_addr<T>(s: &[T]) -> usize {
    if s.is_empty() {
        0
    } else {
        (s.as_ptr() as usize) & !4095usize
    }
}

pub struct MulCtx<'a> {
    pub kernels: &'a Kernels,
    pub fft_cache: &'a FftTableCache,
    pub ntt_cache: &'a NttTableCache,
    pub sched: &'a Scheduler,
    pub store: Option<&'a Store>,
    pub ladder: &'a Ladder,
    pub telemetry: &'a Telemetry,
    pub planner: Option<(&'a crate::tier::Shares, &'a crate::plan::Calibration, &'a crate::plan::Plan)>,
    pub fft_err_bound: f64,
    pub fault_hook: Option<&'a dyn MulFaultHook>,
}

impl<'a> MulCtx<'a> {
    pub fn new(
        kernels: &'a Kernels,
        fft_cache: &'a FftTableCache,
        ntt_cache: &'a NttTableCache,
        sched: &'a Scheduler,
        store: Option<&'a Store>,
        ladder: &'a Ladder,
        telemetry: &'a Telemetry,
    ) -> Self {
        Self {
            kernels,
            fft_cache,
            ntt_cache,
            sched,
            store,
            ladder,
            telemetry,
            planner: None,
            fft_err_bound: FFT_MAX_ERR_BOUND,
            fault_hook: None,
        }
    }

    /// The kernels that make the item at `point_id`: those in use, until it is recomputed for the
    /// second time (Section 11).
    fn kernels_at(&self, point_id: u64) -> &'a Kernels {
        if self.ladder.recomputes(point_id) < 2 {
            self.kernels
        } else {
            Kernels::shared_reference()
        }
    }

    /// This context with `kernels_at(point_id)`, for an item that is more than one product.
    pub fn at_point(&self, point_id: u64) -> Self {
        Self { kernels: self.kernels_at(point_id), ..*self }
    }

    /// Construct a guaranteed-exact fallback `NttSpec` for Rung-2 recovery when an FFT product
    /// exceeds its rounding bound or fails its check word, consulting the planner when available
    /// so all active workers, 2D tiling, and out-of-core store placement are preserved.
    pub fn fallback_ntt_spec(&self, out_bits: u64, extra_sum_bit: bool) -> NttSpec {
        if let Some((shares, cal, plan)) = self.planner
            && let Some(spec) =
                crate::plan::choose_exact_ntt_fallback(out_bits, extra_sum_bit, shares, cal, plan)
        {
            return spec;
        }
        let pw = self.sched.num_workers().max(1);
        let needed_bits = out_bits.saturating_add(128);
        let mut n = 16usize;
        loop {
            let log_n = n.ilog2();
            let avail = largest_primes_for_two_adic(log_n, 18);
            if avail.len() >= 3 {
                let mut b = (needed_bits.div_ceil(n as u64) as u32).max(8);
                if b % 61 == 0 {
                    b += 1;
                }
                if b <= 384 {
                    // Pick smallest k_primes in 3..=avail.len() whose product carries sum safely.
                    let req_prime_bits =
                        (2 * b) as f64 + (n as f64).log2() + if extra_sum_bit { 4.0 } else { 3.0 };
                    let mut acc_bits = 0.0f64;
                    for (idx, &p) in avail.iter().rev().enumerate() {
                        acc_bits += (p as f64).log2();
                        let k = idx + 1;
                        if k >= 3 && acc_bits >= req_prime_bits {
                            let (rows, cols, tile_cols) = if n >= 65_536 {
                                let r = (1usize << (log_n / 2)).min(2048);
                                let c = n / r;
                                (r, c, 32.min(c))
                            } else {
                                (1, n, n)
                            };
                            return NttSpec {
                                n,
                                rows,
                                cols,
                                tile_cols,
                                extra_sweeps: 0,
                                k_primes: k,
                                coeff_bits: b,
                                packed: false,
                                use_nt: false,
                                negacyclic: false,
                                wrap_cyclic: false,
                                out_of_core: false,
                                par_workers: pw,
                            };
                        }
                    }
                }
            }
            n <<= 1;
            debug_assert!(n <= (1usize << 42));
        }
    }

    /// Multiply two `BigNum` values as a whole product, stripping zero-bit shifts automatically
    /// and enforcing Section 11's check-word and recovery ladder.
    pub fn mul_whole(
        &self,
        point_id: u64,
        method: &MulMethod,
        a: &mut BigNum,
        b: &mut BigNum,
    ) -> Result<BigNum, MulError> {
        if a.is_zero() || b.is_zero() {
            return Ok(BigNum::zero());
        }
        let out_neg = a.neg ^ b.neg;
        let out_shift = a.shift + b.shift;

        // Limb methods pass on a derived check word to be verified at the first transform consumer
        // (Section 11: "The limb methods pass on a derived check word...").
        if !method.is_transform_checked() {
            let same = std::ptr::eq(a.limbs.as_ptr(), b.limbs.as_ptr()) && a.limbs.len() == b.limbs.len();
            let limbs = match method {
                MulMethod::Basecase => {
                    if same {
                        sqr_limbs_basecase(self.kernels, &a.limbs)
                    } else {
                        mul_limbs_basecase(self.kernels, &a.limbs, &b.limbs)
                    }
                }
                MulMethod::Karatsuba { basecase_cutoff } => {
                    if same {
                        sqr_limbs_karatsuba(self.kernels, &a.limbs, *basecase_cutoff)
                    } else {
                        mul_limbs_karatsuba(self.kernels, &a.limbs, &b.limbs, *basecase_cutoff)
                    }
                }
                _ => unreachable!(),
            };
            if limbs.is_empty() {
                return Ok(BigNum::zero());
            }
            let exp_whole_w0 = mod61_mul(a.w0(), b.w0());
            return Ok(BigNum {
                limbs,
                neg: out_neg,
                shift: out_shift,
                chk: DualCheck::new(exp_whole_w0),
            });
        }

        let out_bits = a.body_bits() + b.body_bits() + 64;
        let mut cur_method = method.clone();
        let mut attempt = 0u32;

        loop {
            let k_ref = self.kernels_at(point_id);
            let raw_res = self.run_raw_whole(k_ref, &cur_method, &a.limbs, &b.limbs);

            let (mut prod_limbs, mut emitted_w0, mut fft_err, store_failed) = match raw_res {
                Ok(t) => (t.0, t.1, t.2, false),
                Err(_) => (crate::limb::empty_limb_vec(), 0, 0.0, true),
            };

            if let Some(hook) = self.fault_hook {
                if !store_failed {
                    hook.on_product_limbs(
                        point_id,
                        attempt,
                        &mut prod_limbs,
                        &mut emitted_w0,
                        &mut fft_err,
                    );
                }
            }
            attempt += 1;

            if store_failed {
                let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                return match rung {
                    Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                    _ => Err(MulError::FatalStop(
                        "Store failure exceeded rollback ladder".to_string(),
                    )),
                };
            }

            // Rounding bound check for FFT products (Section 11: over bound -> Rung 2 as NTT).
            if matches!(cur_method, MulMethod::Fft { .. }) && !(fft_err <= self.fft_err_bound) {
                self.telemetry.record_retry(
                    crate::par::current_core_id(),
                    slice_page_addr(&prod_limbs),
                    None,
                );
                let rung = self.ladder.claim_rung(point_id, Rung::MakeAgain);
                match rung {
                    Rung::Correct | Rung::MakeAgain => {
                        cur_method = MulMethod::Ntt(self.fallback_ntt_spec(out_bits, false));
                        continue;
                    }
                    Rung::GoBack => return Err(MulError::NeedRollback(point_id)),
                    Rung::Stop => {
                        return Err(MulError::FatalStop(
                            "Repeated FFT/NTT retry exhaustion".to_string(),
                        ));
                    }
                }
            }

            let cand_whole_w0 = whole_value_w0(emitted_w0, out_neg, out_shift);
            let exp_whole_w0 = mod61_mul(a.w0(), b.w0());

            if cand_whole_w0 == exp_whole_w0 {
                trim_limbs(&mut prod_limbs);
                if prod_limbs.is_empty() {
                    return Ok(BigNum::zero());
                }
                return Ok(BigNum {
                    limbs: prod_limbs,
                    neg: out_neg,
                    shift: out_shift,
                    chk: DualCheck::new(exp_whole_w0),
                });
            }

            // Before climbing any rung, re-verify sources and recompute product w0 from limbs
            // (Section 11: "Before a rung is climbed, the check words of the thing and of what
            // made it are computed again from their limbs").
            let a_ok = a.verify_at_rest(k_ref, self.telemetry);
            let b_ok = b.verify_at_rest(k_ref, self.telemetry);
            if !a_ok || !b_ok {
                let bad_page = if !a_ok {
                    slice_page_addr(&a.limbs)
                } else {
                    slice_page_addr(&b.limbs)
                };
                self.telemetry
                    .record_failure(crate::par::current_core_id(), bad_page, None);
                let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                return match rung {
                    Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                    _ => Err(MulError::FatalStop(
                        "Source number corrupted at rest beyond rollback limit".to_string(),
                    )),
                };
            }

            let recomputed_lw0 = compute_limbs_w0(k_ref, &prod_limbs);
            let recomputed_whole_w0 = whole_value_w0(recomputed_lw0, out_neg, out_shift);
            let fresh_exp_whole_w0 = mod61_mul(a.w0(), b.w0());
            if recomputed_whole_w0 == fresh_exp_whole_w0 {
                // Only the emitted check word had a transient discrepancy; the limbs stand!
                self.telemetry.record_correction(
                    crate::par::current_core_id(),
                    slice_page_addr(&prod_limbs),
                    None,
                );
                trim_limbs(&mut prod_limbs);
                return Ok(BigNum {
                    limbs: prod_limbs,
                    neg: out_neg,
                    shift: out_shift,
                    chk: DualCheck::new(fresh_exp_whole_w0),
                });
            }

            // Rung 1: Compute locating check words (w1, w2) of A, B, and C, and attempt single-limb
            // in-place repair!
            let rung1 = self.ladder.claim_rung(point_id, Rung::Correct);
            if rung1 == Rung::Correct {
                let a3 = compute_limbs_all3(k_ref, &a.limbs);
                let b3 = compute_limbs_all3(k_ref, &b.limbs);
                let p1 = PRIME_LOC1 as f64;
                let p2 = PRIME_LOC2 as f64;
                let exp3 = [
                    mod61_mul(a3[0], b3[0]),
                    fma_mul_mod(a3[1] as f64, b3[1] as f64, p1, 1.0 / p1) as u64,
                    fma_mul_mod(a3[2] as f64, b3[2] as f64, p2, 1.0 / p2) as u64,
                ];
                let act3 = compute_limbs_all3(k_ref, &prod_limbs);
                if let CorrectionOutcome::Corrected { limb_index } =
                    try_correct_single_limb(&mut prod_limbs, act3, exp3)
                {
                    let page_addr = (&prod_limbs[limb_index] as *const u64 as usize) & !4095usize;
                    self.telemetry.record_correction(
                        crate::par::current_core_id(),
                        page_addr,
                        None,
                    );
                    trim_limbs(&mut prod_limbs);
                    return Ok(BigNum {
                        limbs: prod_limbs,
                        neg: out_neg,
                        shift: out_shift,
                        chk: DualCheck::new(fresh_exp_whole_w0),
                    });
                }
            }

            // Rung 2: Make again (as it was, or as NTT if it was FFT, then with reference kernels).
            let next_rung = if rung1 == Rung::Correct {
                self.ladder.claim_rung(point_id, Rung::MakeAgain)
            } else {
                rung1
            };
            let prod_page = slice_page_addr(&prod_limbs);
            match next_rung {
                Rung::Correct | Rung::MakeAgain => {
                    self.telemetry
                        .record_retry(crate::par::current_core_id(), prod_page, None);
                    if matches!(cur_method, MulMethod::Fft { .. }) {
                        cur_method = MulMethod::Ntt(self.fallback_ntt_spec(out_bits, false));
                    }
                    continue;
                }
                Rung::GoBack => {
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), prod_page, None);
                    return Err(MulError::NeedRollback(point_id));
                }
                Rung::Stop => {
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), prod_page, None);
                    return Err(MulError::FatalStop(
                        "Product check failed across all ladder rungs".to_string(),
                    ));
                }
            }
        }
    }

    pub fn mul_whole_immut(
        &self,
        point_id: u64,
        method: &MulMethod,
        a: &BigNum,
        b: &BigNum,
    ) -> Result<BigNum, MulError> {
        if a.is_zero() || b.is_zero() {
            return Ok(BigNum::zero());
        }
        let out_neg = a.neg ^ b.neg;
        let out_shift = a.shift + b.shift;

        if !method.is_transform_checked() {
            let same = std::ptr::eq(a.limbs.as_ptr(), b.limbs.as_ptr())
                && a.limbs.len() == b.limbs.len();
            let limbs = match method {
                MulMethod::Basecase => {
                    if same {
                        sqr_limbs_basecase(self.kernels, &a.limbs)
                    } else {
                        mul_limbs_basecase(self.kernels, &a.limbs, &b.limbs)
                    }
                }
                MulMethod::Karatsuba { basecase_cutoff } => {
                    if same {
                        sqr_limbs_karatsuba(self.kernels, &a.limbs, *basecase_cutoff)
                    } else {
                        mul_limbs_karatsuba(self.kernels, &a.limbs, &b.limbs, *basecase_cutoff)
                    }
                }
                _ => unreachable!(),
            };
            if limbs.is_empty() {
                return Ok(BigNum::zero());
            }
            let exp_whole_w0 = mod61_mul(a.w0(), b.w0());
            return Ok(BigNum {
                limbs,
                neg: out_neg,
                shift: out_shift,
                chk: DualCheck::new(exp_whole_w0),
            });
        }

        let out_bits = a.body_bits() + b.body_bits() + 64;
        let mut cur_method = method.clone();
        let mut attempt = 0u32;

        loop {
            let k_ref = self.kernels_at(point_id);
            let raw_res = self.run_raw_whole(k_ref, &cur_method, &a.limbs, &b.limbs);

            let (mut prod_limbs, mut emitted_w0, mut fft_err, store_failed) = match raw_res {
                Ok(t) => (t.0, t.1, t.2, false),
                Err(_) => (crate::limb::empty_limb_vec(), 0, 0.0, true),
            };

            if let Some(hook) = self.fault_hook {
                if !store_failed {
                    hook.on_product_limbs(
                        point_id,
                        attempt,
                        &mut prod_limbs,
                        &mut emitted_w0,
                        &mut fft_err,
                    );
                }
            }
            attempt += 1;

            if store_failed {
                let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                return match rung {
                    Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                    _ => Err(MulError::FatalStop(
                        "Store failure exceeded rollback ladder".to_string(),
                    )),
                };
            }

            if matches!(cur_method, MulMethod::Fft { .. }) && !(fft_err <= self.fft_err_bound) {
                self.telemetry.record_retry(
                    crate::par::current_core_id(),
                    slice_page_addr(&prod_limbs),
                    None,
                );
                let rung = self.ladder.claim_rung(point_id, Rung::MakeAgain);
                match rung {
                    Rung::Correct | Rung::MakeAgain => {
                        cur_method = MulMethod::Ntt(self.fallback_ntt_spec(out_bits, false));
                        continue;
                    }
                    Rung::GoBack => return Err(MulError::NeedRollback(point_id)),
                    Rung::Stop => {
                        return Err(MulError::FatalStop(
                            "Repeated FFT/NTT retry exhaustion".to_string(),
                        ));
                    }
                }
            }

            let cand_whole_w0 = whole_value_w0(emitted_w0, out_neg, out_shift);
            let exp_whole_w0 = mod61_mul(a.w0(), b.w0());

            if cand_whole_w0 == exp_whole_w0 {
                trim_limbs(&mut prod_limbs);
                if prod_limbs.is_empty() {
                    return Ok(BigNum::zero());
                }
                return Ok(BigNum {
                    limbs: prod_limbs,
                    neg: out_neg,
                    shift: out_shift,
                    chk: DualCheck::new(exp_whole_w0),
                });
            }

            let actual_aw0 = whole_value_w0(compute_limbs_w0(k_ref, &a.limbs), a.neg, a.shift);
            let actual_bw0 = whole_value_w0(compute_limbs_w0(k_ref, &b.limbs), b.neg, b.shift);
            if actual_aw0 != a.w0() || actual_bw0 != b.w0() {
                let bad_page = if actual_aw0 != a.w0() {
                    slice_page_addr(&a.limbs)
                } else {
                    slice_page_addr(&b.limbs)
                };
                self.telemetry
                    .record_failure(crate::par::current_core_id(), bad_page, None);
                let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                return match rung {
                    Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                    _ => Err(MulError::FatalStop(
                        "Source number corrupted at rest beyond rollback limit".to_string(),
                    )),
                };
            }

            let recomputed_lw0 = compute_limbs_w0(k_ref, &prod_limbs);
            let recomputed_whole_w0 = whole_value_w0(recomputed_lw0, out_neg, out_shift);
            let fresh_exp_whole_w0 = mod61_mul(actual_aw0, actual_bw0);
            if recomputed_whole_w0 == fresh_exp_whole_w0 {
                self.telemetry.record_correction(
                    crate::par::current_core_id(),
                    slice_page_addr(&prod_limbs),
                    None,
                );
                trim_limbs(&mut prod_limbs);
                return Ok(BigNum {
                    limbs: prod_limbs,
                    neg: out_neg,
                    shift: out_shift,
                    chk: DualCheck::new(fresh_exp_whole_w0),
                });
            }

            let rung1 = self.ladder.claim_rung(point_id, Rung::Correct);
            if rung1 == Rung::Correct {
                let a3 = compute_limbs_all3(k_ref, &a.limbs);
                let b3 = compute_limbs_all3(k_ref, &b.limbs);
                let p1 = PRIME_LOC1 as f64;
                let p2 = PRIME_LOC2 as f64;
                let exp3 = [
                    mod61_mul(a3[0], b3[0]),
                    fma_mul_mod(a3[1] as f64, b3[1] as f64, p1, 1.0 / p1) as u64,
                    fma_mul_mod(a3[2] as f64, b3[2] as f64, p2, 1.0 / p2) as u64,
                ];
                let act3 = compute_limbs_all3(k_ref, &prod_limbs);
                if let CorrectionOutcome::Corrected { limb_index } =
                    try_correct_single_limb(&mut prod_limbs, act3, exp3)
                {
                    let page_addr = (&prod_limbs[limb_index] as *const u64 as usize) & !4095usize;
                    self.telemetry.record_correction(
                        crate::par::current_core_id(),
                        page_addr,
                        None,
                    );
                    trim_limbs(&mut prod_limbs);
                    return Ok(BigNum {
                        limbs: prod_limbs,
                        neg: out_neg,
                        shift: out_shift,
                        chk: DualCheck::new(fresh_exp_whole_w0),
                    });
                }
            }

            let next_rung = if rung1 == Rung::Correct {
                self.ladder.claim_rung(point_id, Rung::MakeAgain)
            } else {
                rung1
            };
            let prod_page = slice_page_addr(&prod_limbs);
            match next_rung {
                Rung::Correct | Rung::MakeAgain => {
                    self.telemetry
                        .record_retry(crate::par::current_core_id(), prod_page, None);
                    if matches!(cur_method, MulMethod::Fft { .. }) {
                        cur_method = MulMethod::Ntt(self.fallback_ntt_spec(out_bits, false));
                    }
                    continue;
                }
                Rung::GoBack => {
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), prod_page, None);
                    return Err(MulError::NeedRollback(point_id));
                }
                Rung::Stop => {
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), prod_page, None);
                    return Err(MulError::FatalStop(
                        "Product check failed across all ladder rungs".to_string(),
                    ));
                }
            }
        }
    }

    pub fn sqr_whole(
        &self,
        point_id: u64,
        method: &MulMethod,
        a: &mut BigNum,
    ) -> Result<BigNum, MulError> {
        if a.is_zero() {
            return Ok(BigNum::zero());
        }
        let out_shift = 2 * a.shift;

        if !method.is_transform_checked() {
            let limbs = match method {
                MulMethod::Basecase => sqr_limbs_basecase(self.kernels, &a.limbs),
                MulMethod::Karatsuba { basecase_cutoff } => {
                    sqr_limbs_karatsuba(self.kernels, &a.limbs, *basecase_cutoff)
                }
                _ => unreachable!(),
            };
            if limbs.is_empty() {
                return Ok(BigNum::zero());
            }
            let aw0 = a.w0();
            let exp_whole_w0 = mod61_mul(aw0, aw0);
            return Ok(BigNum {
                limbs,
                neg: false,
                shift: out_shift,
                chk: DualCheck::new(exp_whole_w0),
            });
        }

        let out_bits = 2 * a.body_bits() + 64;
        let mut cur_method = method.clone();
        let mut attempt = 0u32;

        loop {
            let k_ref = self.kernels_at(point_id);
            // Passing `(&a.limbs, &a.limbs)` gives `same == true` inside `run_raw_whole`,
            // running a single forward transform instead of two!
            let raw_res = self.run_raw_whole(k_ref, &cur_method, &a.limbs, &a.limbs);

            let (mut prod_limbs, mut emitted_w0, mut fft_err, store_failed) = match raw_res {
                Ok(t) => (t.0, t.1, t.2, false),
                Err(_) => (crate::limb::empty_limb_vec(), 0, 0.0, true),
            };

            if let Some(hook) = self.fault_hook {
                if !store_failed {
                    hook.on_product_limbs(
                        point_id,
                        attempt,
                        &mut prod_limbs,
                        &mut emitted_w0,
                        &mut fft_err,
                    );
                }
            }
            attempt += 1;

            if store_failed {
                let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                return match rung {
                    Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                    _ => Err(MulError::FatalStop(
                        "Store failure exceeded rollback ladder".to_string(),
                    )),
                };
            }

            if matches!(cur_method, MulMethod::Fft { .. }) && !(fft_err <= self.fft_err_bound) {
                self.telemetry.record_retry(
                    crate::par::current_core_id(),
                    slice_page_addr(&prod_limbs),
                    None,
                );
                let rung = self.ladder.claim_rung(point_id, Rung::MakeAgain);
                match rung {
                    Rung::Correct | Rung::MakeAgain => {
                        cur_method = MulMethod::Ntt(self.fallback_ntt_spec(out_bits, false));
                        continue;
                    }
                    Rung::GoBack => return Err(MulError::NeedRollback(point_id)),
                    Rung::Stop => {
                        return Err(MulError::FatalStop(
                            "Repeated FFT/NTT retry exhaustion".to_string(),
                        ));
                    }
                }
            }

            let cand_whole_w0 = whole_value_w0(emitted_w0, false, out_shift);
            let aw0 = a.w0();
            let exp_whole_w0 = mod61_mul(aw0, aw0);

            if cand_whole_w0 == exp_whole_w0 {
                trim_limbs(&mut prod_limbs);
                if prod_limbs.is_empty() {
                    return Ok(BigNum::zero());
                }
                return Ok(BigNum {
                    limbs: prod_limbs,
                    neg: false,
                    shift: out_shift,
                    chk: DualCheck::new(exp_whole_w0),
                });
            }

            if !a.verify_at_rest(k_ref, self.telemetry) {
                self.telemetry.record_failure(
                    crate::par::current_core_id(),
                    slice_page_addr(&a.limbs),
                    None,
                );
                let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                return match rung {
                    Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                    _ => Err(MulError::FatalStop(
                        "Source number corrupted at rest beyond rollback limit".to_string(),
                    )),
                };
            }

            let recomputed_lw0 = compute_limbs_w0(k_ref, &prod_limbs);
            let recomputed_whole_w0 = whole_value_w0(recomputed_lw0, false, out_shift);
            let fresh_aw0 = a.w0();
            let fresh_exp_whole_w0 = mod61_mul(fresh_aw0, fresh_aw0);
            if recomputed_whole_w0 == fresh_exp_whole_w0 {
                self.telemetry.record_correction(
                    crate::par::current_core_id(),
                    slice_page_addr(&prod_limbs),
                    None,
                );
                trim_limbs(&mut prod_limbs);
                return Ok(BigNum {
                    limbs: prod_limbs,
                    neg: false,
                    shift: out_shift,
                    chk: DualCheck::new(fresh_exp_whole_w0),
                });
            }

            let rung1 = self.ladder.claim_rung(point_id, Rung::Correct);
            if rung1 == Rung::Correct {
                let a3 = compute_limbs_all3(k_ref, &a.limbs);
                let p1 = PRIME_LOC1 as f64;
                let p2 = PRIME_LOC2 as f64;
                let exp3 = [
                    mod61_mul(a3[0], a3[0]),
                    fma_mul_mod(a3[1] as f64, a3[1] as f64, p1, 1.0 / p1) as u64,
                    fma_mul_mod(a3[2] as f64, a3[2] as f64, p2, 1.0 / p2) as u64,
                ];
                let act3 = compute_limbs_all3(k_ref, &prod_limbs);
                if let CorrectionOutcome::Corrected { limb_index } =
                    try_correct_single_limb(&mut prod_limbs, act3, exp3)
                {
                    let page_addr = (&prod_limbs[limb_index] as *const u64 as usize) & !4095usize;
                    self.telemetry.record_correction(
                        crate::par::current_core_id(),
                        page_addr,
                        None,
                    );
                    trim_limbs(&mut prod_limbs);
                    return Ok(BigNum {
                        limbs: prod_limbs,
                        neg: false,
                        shift: out_shift,
                        chk: DualCheck::new(fresh_exp_whole_w0),
                    });
                }
            }

            let next_rung = if rung1 == Rung::Correct {
                self.ladder.claim_rung(point_id, Rung::MakeAgain)
            } else {
                rung1
            };
            let prod_page = slice_page_addr(&prod_limbs);
            match next_rung {
                Rung::Correct | Rung::MakeAgain => {
                    self.telemetry
                        .record_retry(crate::par::current_core_id(), prod_page, None);
                    if matches!(cur_method, MulMethod::Fft { .. }) {
                        cur_method = MulMethod::Ntt(self.fallback_ntt_spec(out_bits, false));
                    }
                    continue;
                }
                Rung::GoBack => {
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), prod_page, None);
                    return Err(MulError::NeedRollback(point_id));
                }
                Rung::Stop => {
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), prod_page, None);
                    return Err(MulError::FatalStop(
                        "Square check failed across all ladder rungs".to_string(),
                    ));
                }
            }
        }
    }

    /// Build a forward transform for `a.limbs` (single-consumer fast path).
    pub fn forward_cached(
        &self,
        method: &MulMethod,
        limbs: &[u64],
    ) -> Result<CachedTransform, MulError> {
        self.forward_cached_with_kernels(self.kernels, method, limbs, false)
    }

    /// Build a reusable forward transform for `a.limbs` shared across multiple products (completing
    /// the row pass upfront when `rows > 1` so consumers skip redundant row transforms).
    pub fn forward_cached_reusable(
        &self,
        method: &MulMethod,
        limbs: &[u64],
    ) -> Result<CachedTransform, MulError> {
        self.forward_cached_with_kernels(self.kernels, method, limbs, true)
    }

    fn forward_cached_with_kernels(
        &self,
        kernels: &Kernels,
        method: &MulMethod,
        limbs: &[u64],
        reusable: bool,
    ) -> Result<CachedTransform, MulError> {
        match method {
            MulMethod::Fft {
                n_complex,
                coeff_bits,
            } => Ok(CachedTransform::Fft(fft_forward_cached(
                kernels,
                self.fft_cache,
                limbs,
                *n_complex,
                *coeff_bits,
            ))),
            MulMethod::Ntt(spec) => {
                let res = if reusable {
                    ntt_forward_reusable(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        limbs,
                        *spec,
                    )
                } else {
                    ntt_forward(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        limbs,
                        *spec,
                    )
                };
                res.map(CachedTransform::Ntt)
                    .map_err(|_| MulError::NeedRollback(0xF000_0000_0000_0001))
            }
            _ => unreachable!("forward_cached only applies to FFT or NTT"),
        }
    }

    /// High-half variant of `mul_limbs_with_cached` for exact NTTs: skips Sweep 3 CRT on rows
    /// strictly below `(skip_lo_limbs - 16) / row_limbs`, returning `(limbs_from_base, base_limb)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_limbs_with_cached_hi(
        &self,
        point_id: u64,
        method: &MulMethod,
        a_limbs: &[u64],
        b_limbs_for_retry: &[u64],
        b_cached: &CachedTransform,
        out_limbs: usize,
        skip_lo_limbs: usize,
    ) -> Result<(LimbVec, usize), MulError> {
        if self.fault_hook.is_none()
            && skip_lo_limbs > 16
            && let (MulMethod::Ntt(spec), CachedTransform::Ntt(fb)) = (method, b_cached)
            && spec.rows > 1
            && !spec.negacyclic
            && !spec.wrap_cyclic
            && !spec.out_of_core
        {
            match ntt_mul_with_cached_hi_op(
                self.kernels,
                self.ntt_cache,
                self.sched,
                self.store,
                self.telemetry,
                a_limbs,
                NttOperand::Shared(fb),
                *spec,
                out_limbs,
                skip_lo_limbs,
            ) {
                Ok((out, _, base_limb)) => return Ok((out, base_limb)),
                Err(_) => {
                    let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                    return match rung {
                        Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                        _ => Err(MulError::FatalStop(
                            "Store failure exceeded rollback ladder".to_string(),
                        )),
                    };
                }
            }
        }
        let (out, _) = self.mul_limbs_with_cached(
            point_id,
            method,
            a_limbs,
            b_limbs_for_retry,
            b_cached,
            out_limbs,
            None,
        )?;
        Ok((out, 0))
    }

    /// Multiply `a_limbs` with pre-transformed `b_cached`, checking whole result when `!wrap_cyclic`.
    pub fn mul_limbs_with_cached(
        &self,
        point_id: u64,
        method: &MulMethod,
        a_limbs: &[u64],
        b_limbs_for_retry: &[u64],
        b_cached: &CachedTransform,
        out_limbs: usize,
        expected_limbs_w0: Option<u64>,
    ) -> Result<(LimbVec, u64), MulError> {
        // Fast path using existing `b_cached`.
        let mut r1_cand: Option<LimbVec> = None;
        match (method, b_cached) {
            (
                MulMethod::Fft {
                    n_complex,
                    coeff_bits,
                },
                CachedTransform::Fft(fb),
            ) => {
                debug_assert_eq!(*n_complex, fb.n_complex);
                debug_assert_eq!(*coeff_bits, fb.coeff_bits);
                let mut out = crate::limb::take_limb_buf_uninit(out_limbs);
                unsafe {
                    out.set_len(out_limbs);
                }
                if let Some((trimmed_len, mut w0, mut err)) = fft_mul_slice_with_cached_into(
                    self.kernels,
                    self.fft_cache,
                    &mut out,
                    a_limbs,
                    fb,
                    out_limbs,
                ) {
                    out.truncate(trimmed_len);
                    if let Some(hook) = self.fault_hook {
                        hook.on_product_limbs(point_id, 0, &mut out, &mut w0, &mut err);
                    }
                    if err <= self.fft_err_bound {
                        if expected_limbs_w0.is_none_or(|exp| exp == w0) {
                            return Ok((out, w0));
                        }
                        r1_cand = Some(out);
                    } else {
                        crate::limb::put_limb_buf(out);
                    }
                } else {
                    crate::limb::put_limb_buf(out);
                }
            }
            (MulMethod::Ntt(spec), CachedTransform::Ntt(fb)) => {
                match ntt_mul_with_cached_op(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    self.store,
                    self.telemetry,
                    a_limbs,
                    NttOperand::Shared(fb),
                    *spec,
                    out_limbs,
                ) {
                    Ok((mut out, mut w0)) => {
                        let mut dummy_err = 0.0;
                        if let Some(hook) = self.fault_hook {
                            hook.on_product_limbs(point_id, 0, &mut out, &mut w0, &mut dummy_err);
                        }
                        if expected_limbs_w0.is_none_or(|exp| exp == w0) {
                            return Ok((out, w0));
                        }
                        if !spec.wrap_cyclic {
                            r1_cand = Some(out);
                        }
                    }
                    Err(_) => {
                        let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
                        return match rung {
                            Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                            _ => Err(MulError::FatalStop(
                                "Store failure exceeded rollback ladder".to_string(),
                            )),
                        };
                    }
                }
            }
            _ => {}
        }

        // Rung 1 single-limb repair when `mul_limbs_with_cached` is making a whole product!
        if let (Some(mut cand_limbs), Some(exp_w0)) = (r1_cand, expected_limbs_w0) {
            let r1 = self.ladder.claim_rung(point_id, Rung::Correct);
            if r1 == Rung::Correct {
                let a3 = compute_limbs_all3(self.kernels, a_limbs);
                let b3 = compute_limbs_all3(self.kernels, b_limbs_for_retry);
                if mod61_mul(a3[0], b3[0]) != exp_w0 {
                    self.telemetry.record_failure(
                        crate::par::current_core_id(),
                        slice_page_addr(a_limbs),
                        None,
                    );
                    return Err(MulError::NeedRollback(point_id));
                }
                let p1 = PRIME_LOC1 as f64;
                let p2 = PRIME_LOC2 as f64;
                let exp3 = [
                    mod61_mul(a3[0], b3[0]),
                    fma_mul_mod(a3[1] as f64, b3[1] as f64, p1, 1.0 / p1) as u64,
                    fma_mul_mod(a3[2] as f64, b3[2] as f64, p2, 1.0 / p2) as u64,
                ];
                let act3 = compute_limbs_all3(self.kernels, &cand_limbs);
                if let CorrectionOutcome::Corrected { limb_index } =
                    try_correct_single_limb(&mut cand_limbs, act3, exp3)
                {
                    let page_addr = (&cand_limbs[limb_index] as *const u64 as usize) & !4095usize;
                    self.telemetry
                        .record_correction(crate::par::current_core_id(), page_addr, None);
                    trim_limbs(&mut cand_limbs);
                    return Ok((cand_limbs, exp_w0));
                }
            }
        }

        // Rung 2: Rebuild cached transform from `b_limbs_for_retry` and recompute (Section 11:
        // "with any cached transform it uses made again too").
        self.telemetry.record_retry(
            crate::par::current_core_id(),
            slice_page_addr(a_limbs),
            None,
        );
        let rung = self.ladder.claim_rung(point_id, Rung::MakeAgain);
        if rung >= Rung::GoBack {
            return if rung == Rung::GoBack {
                Err(MulError::NeedRollback(point_id))
            } else {
                Err(MulError::FatalStop(
                    "Cached product failed beyond ladder".to_string(),
                ))
            };
        }

        let mut ba = BigNum::from_limbs(a_limbs.to_vec(), false, 0, self.kernels);
        let mut bb = BigNum::from_limbs(b_limbs_for_retry.to_vec(), false, 0, self.kernels);
        let fallback_method = match method {
            MulMethod::Fft { .. } => {
                let bits = ((a_limbs.len() + b_limbs_for_retry.len()) as u64) * 64 + 64;
                MulMethod::Ntt(self.fallback_ntt_spec(bits, false))
            }
            other => other.clone(),
        };
        let whole = self.mul_whole(point_id, &fallback_method, &mut ba, &mut bb)?;
        let mut limbs = whole.into_limbs();
        if limbs.len() > out_limbs {
            limbs.truncate(out_limbs);
        }
        let w0 = compute_limbs_w0(self.kernels, &limbs);
        trim_limbs(&mut limbs);
        Ok((limbs, w0))
    }

    /// Fused binary-splitting merge for `T = q2 * t1 + p1 * t2` (7 transforms instead of 9,
    /// Section 4), also returning cached forward transforms of `(q2, p1)` (plus `q2_full.limbs`)
    /// so `Q = q1 * q2` shares `fwd(q2)` without re-shifting `q2`!
    #[allow(clippy::too_many_arguments)]
    pub fn fused_linear_pair(
        &self,
        point_id: u64,
        method: &MulMethod,
        par_workers: usize,
        q2: &mut BigNum,
        t1: &mut BigNum,
        p1: &mut BigNum,
        t2: &mut BigNum,
        reuse_q2: bool,
        reuse_p1: bool,
    ) -> Result<
        (
            BigNum,
            Option<(CachedTransform, LimbVec)>,
            Option<CachedTransform>,
        ),
        MulError,
    > {
        let pw = par_workers.max(1);
        // Materialize shifts only when non-zero; borrow `t1`, `p1`, `t2` directly when `shift == 0`!
        let q2_full = q2.materialize_shift_par(self.kernels, self.sched, pw);
        let t1_shifted = if !t1.is_zero() && t1.shift != 0 {
            Some(t1.materialize_shift_par(self.kernels, self.sched, pw))
        } else {
            None
        };
        let p1_shifted = if !p1.is_zero() && p1.shift != 0 {
            Some(p1.materialize_shift_par(self.kernels, self.sched, pw))
        } else {
            None
        };
        let t2_shifted = if !t2.is_zero() && t2.shift != 0 {
            Some(t2.materialize_shift_par(self.kernels, self.sched, pw))
        } else {
            None
        };
        let t1_ref: &BigNum = t1_shifted.as_ref().unwrap_or(&*t1);
        let p1_ref: &BigNum = p1_shifted.as_ref().unwrap_or(&*p1);
        let t2_ref: &BigNum = t2_shifted.as_ref().unwrap_or(&*t2);

        if q2_full.is_zero() && p1_ref.is_zero() {
            return Ok((BigNum::zero(), None, None));
        }
        if q2_full.is_zero() || t1_ref.is_zero() {
            let mut a = p1_shifted.unwrap_or_else(|| p1.clone());
            let mut b = t2_shifted.unwrap_or_else(|| t2.clone());
            let res = self.mul_whole(point_id, method, &mut a, &mut b)?;
            return Ok((res, None, None));
        }
        if p1_ref.is_zero() || t2_ref.is_zero() {
            let mut a = q2_full;
            let mut b = t1_shifted.unwrap_or_else(|| t1.clone());
            let res = self.mul_whole(point_id, method, &mut a, &mut b)?;
            return Ok((res, None, None));
        }

        let sign1 = q2_full.neg ^ t1_ref.neg;
        let sign2 = p1_ref.neg ^ t2_ref.neg;
        let sub_second = sign1 != sign2;

        // When subtracting, ensure `|q2*t1| >= |p1*t2|` by swapping order if needed so the unsigned
        // magnitude emitted by `fft_carry` / `ntt_crt` is non-negative!
        let est1 = q2_full.body_bits() + t1_ref.body_bits();
        let est2 = p1_ref.body_bits() + t2_ref.body_bits();
        let swap_terms = sub_second && est2 + 2 >= est1;
        if swap_terms || !matches!(method, MulMethod::Fft { .. } | MulMethod::Ntt(_)) {
            // Safe exact two-product path when magnitudes are close on subtraction or non-cacheable.
            let mut a1 = q2_full;
            let mut b1 = t1_shifted.unwrap_or_else(|| t1.clone());
            let mut a2 = p1_shifted.unwrap_or_else(|| p1.clone());
            let mut b2 = t2_shifted.unwrap_or_else(|| t2.clone());
            let prod1 = self.mul_whole(point_id, method, &mut a1, &mut b1)?;
            let prod2 = self.mul_whole(point_id.wrapping_add(1), method, &mut a2, &mut b2)?;
            return Ok((
                add_bignum_par(self.kernels, &prod1, &prod2, self.sched, pw),
                None,
                None,
            ));
        }

        let out_limbs = (q2_full.limbs.len() + t1_ref.limbs.len())
            .max(p1_ref.limbs.len() + t2_ref.limbs.len())
            + 2;
        let exp_whole_w0 = mod61_add(
            mod61_mul(q2_full.w0(), t1_ref.w0()),
            mod61_mul(p1_ref.w0(), t2_ref.w0()),
        );

        let lazy_ntt_reuse = matches!(
            method,
            MulMethod::Ntt(s)
                if s.rows > 1 && s.cols >= 64 && s.extra_sweeps == 0 && !s.out_of_core
        );
        let mut fq2 = if reuse_q2 && !lazy_ntt_reuse {
            self.forward_cached_reusable(method, &q2_full.limbs)?
        } else {
            self.forward_cached(method, &q2_full.limbs)?
        };
        let mut ft1 = match self.forward_cached(method, &t1_ref.limbs) {
            Ok(v) => v,
            Err(e) => {
                fq2.release_store(self.store);
                return Err(e);
            }
        };
        let mut fp1 = match if reuse_p1 && !lazy_ntt_reuse {
            self.forward_cached_reusable(method, &p1_ref.limbs)
        } else {
            self.forward_cached(method, &p1_ref.limbs)
        } {
            Ok(v) => v,
            Err(e) => {
                fq2.release_store(self.store);
                ft1.release_store(self.store);
                return Err(e);
            }
        };
        let mut ft2 = match self.forward_cached(method, &t2_ref.limbs) {
            Ok(v) => v,
            Err(e) => {
                fq2.release_store(self.store);
                ft1.release_store(self.store);
                fp1.release_store(self.store);
                return Err(e);
            }
        };

        let mut fused_store_failed = false;
        let fused_attempt = match (&mut fq2, &mut ft1, &mut fp1, &mut ft2) {
            (
                CachedTransform::Fft(a1),
                CachedTransform::Fft(b1),
                CachedTransform::Fft(a2),
                CachedTransform::Fft(b2),
            ) => fft_pmuladd_cached(
                self.kernels,
                self.fft_cache,
                a1,
                b1,
                a2,
                b2,
                sub_second,
                out_limbs,
            )
            .and_then(|(l, w0, err)| {
                if err <= self.fft_err_bound {
                    Some((l, w0))
                } else {
                    None
                }
            }),
            (
                CachedTransform::Ntt(a1),
                CachedTransform::Ntt(b1),
                CachedTransform::Ntt(a2),
                CachedTransform::Ntt(b2),
            ) => {
                let op_a1 = if reuse_q2 {
                    NttOperand::ReuseInPlace(a1)
                } else {
                    NttOperand::Owned(a1)
                };
                let op_a2 = if reuse_p1 {
                    NttOperand::ReuseInPlace(a2)
                } else {
                    NttOperand::Owned(a2)
                };
                match ntt_combine_and_inverse(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    self.store,
                    self.telemetry,
                    b1,
                    Some(op_a1),
                    Some((op_a2, NttOperand::Owned(b2), sub_second)),
                    out_limbs,
                ) {
                    Ok(v) => Some(v),
                    Err(_) => {
                        fused_store_failed = true;
                        None
                    }
                }
            }
            _ => None,
        };

        // Release temporary transforms `ft1`, `ft2` from store if out-of-core.
        ft1.release_store(self.store);
        ft2.release_store(self.store);
        if fused_store_failed {
            fq2.release_store(self.store);
            fp1.release_store(self.store);
            let rung = self.ladder.claim_rung(point_id, Rung::GoBack);
            return match rung {
                Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                _ => Err(MulError::FatalStop(
                    "Store failure exceeded rollback ladder".to_string(),
                )),
            };
        }

        if let Some((mut limbs, mut lw0)) = fused_attempt {
            let mut dummy_err = 0.0;
            if let Some(hook) = self.fault_hook {
                hook.on_product_limbs(point_id, 0, &mut limbs, &mut lw0, &mut dummy_err);
            }
            let cand_w0 = whole_value_w0(lw0, sign1, 0);
            if cand_w0 == exp_whole_w0 {
                let res = BigNum {
                    limbs,
                    neg: sign1,
                    shift: 0,
                    chk: DualCheck::new(exp_whole_w0),
                };
                let ret_fq2 = if reuse_q2 {
                    Some((fq2, q2_full.into_limbs()))
                } else {
                    fq2.release_store(self.store);
                    crate::limb::put_limb_buf(q2_full.into_limbs());
                    None
                };
                let ret_fp1 = if reuse_p1 {
                    Some(fp1)
                } else {
                    fp1.release_store(self.store);
                    None
                };
                return Ok((res, ret_fq2, ret_fp1));
            }

            // Rung 1 single-limb repair on fused whole result!
            let r1 = self.ladder.claim_rung(point_id, Rung::Correct);
            if r1 == Rung::Correct {
                let q2_3 = compute_limbs_all3(self.kernels, &q2_full.limbs);
                let t1_3 = compute_limbs_all3(self.kernels, &t1_ref.limbs);
                let p1_3 = compute_limbs_all3(self.kernels, &p1_ref.limbs);
                let t2_3 = compute_limbs_all3(self.kernels, &t2_ref.limbs);
                let p1_f = PRIME_LOC1 as f64;
                let p2_f = PRIME_LOC2 as f64;
                let term1_w0 = mod61_mul(q2_3[0], t1_3[0]);
                let term2_w0 = mod61_mul(p1_3[0], t2_3[0]);
                let exp_l0 = if sub_second {
                    mod61_sub(term1_w0, term2_w0)
                } else {
                    mod61_add(term1_w0, term2_w0)
                };
                let term1_1 = fma_mul_mod(q2_3[1] as f64, t1_3[1] as f64, p1_f, 1.0 / p1_f);
                let term2_1 = fma_mul_mod(p1_3[1] as f64, t2_3[1] as f64, p1_f, 1.0 / p1_f);
                let exp_l1 = if sub_second {
                    fma_sub_mod(term1_1, term2_1, p1_f) as u64
                } else {
                    fma_add_mod(term1_1, term2_1, p1_f) as u64
                };
                let term1_2 = fma_mul_mod(q2_3[2] as f64, t1_3[2] as f64, p2_f, 1.0 / p2_f);
                let term2_2 = fma_mul_mod(p1_3[2] as f64, t2_3[2] as f64, p2_f, 1.0 / p2_f);
                let exp_l2 = if sub_second {
                    fma_sub_mod(term1_2, term2_2, p2_f) as u64
                } else {
                    fma_add_mod(term1_2, term2_2, p2_f) as u64
                };
                let act3 = compute_limbs_all3(self.kernels, &limbs);
                if let CorrectionOutcome::Corrected { limb_index } =
                    try_correct_single_limb(&mut limbs, act3, [exp_l0, exp_l1, exp_l2])
                {
                    let page_addr = (&limbs[limb_index] as *const u64 as usize) & !4095usize;
                    self.telemetry
                        .record_correction(crate::par::current_core_id(), page_addr, None);
                    trim_limbs(&mut limbs);
                    let res = BigNum {
                        limbs,
                        neg: sign1,
                        shift: 0,
                        chk: DualCheck::new(exp_whole_w0),
                    };
                    let ret_fq2 = if reuse_q2 {
                        Some((fq2, q2_full.into_limbs()))
                    } else {
                        fq2.release_store(self.store);
                        crate::limb::put_limb_buf(q2_full.into_limbs());
                        None
                    };
                    let ret_fp1 = if reuse_p1 {
                        Some(fp1)
                    } else {
                        fp1.release_store(self.store);
                        None
                    };
                    return Ok((res, ret_fq2, ret_fp1));
                }
            }
        }

        // Release `fq2` and `fp1` and fall back via Rung 2 (`mul_whole` handles NTT/ref fallback).
        fq2.release_store(self.store);
        fp1.release_store(self.store);
        self.telemetry.record_retry(
            crate::par::current_core_id(),
            slice_page_addr(&q2_full.limbs),
            None,
        );
        let fallback_method = match method {
            MulMethod::Fft { .. } => {
                MulMethod::Ntt(self.fallback_ntt_spec((out_limbs as u64) * 64, true))
            }
            other => other.clone(),
        };
        let mut a1 = q2_full;
        let mut b1 = t1_shifted.unwrap_or_else(|| t1.clone());
        let mut a2 = p1_shifted.unwrap_or_else(|| p1.clone());
        let mut b2 = t2_shifted.unwrap_or_else(|| t2.clone());
        let prod1 = self.mul_whole(point_id, &fallback_method, &mut a1, &mut b1)?;
        let prod2 = self.mul_whole(point_id.wrapping_add(1), &fallback_method, &mut a2, &mut b2)?;
        Ok((
            add_bignum_par(self.kernels, &prod1, &prod2, self.sched, pw),
            None,
            None,
        ))
    }

    fn run_raw_whole(
        &self,
        kernels: &Kernels,
        method: &MulMethod,
        a: &[u64],
        b: &[u64],
    ) -> Result<(LimbVec, u64, f64), crate::store::StoreError> {
        let same = std::ptr::eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len();
        match method {
            MulMethod::Basecase => {
                let limbs = if same {
                    sqr_limbs_basecase(kernels, a)
                } else {
                    mul_limbs_basecase(kernels, a, b)
                };
                let w0 = compute_limbs_w0(kernels, &limbs);
                Ok((limbs, w0, 0.0))
            }
            MulMethod::Karatsuba { basecase_cutoff } => {
                let limbs = if same {
                    sqr_limbs_karatsuba(kernels, a, *basecase_cutoff)
                } else {
                    mul_limbs_karatsuba(kernels, a, b, *basecase_cutoff)
                };
                let w0 = compute_limbs_w0(kernels, &limbs);
                Ok((limbs, w0, 0.0))
            }
            MulMethod::Fft {
                n_complex,
                coeff_bits,
            } => {
                debug_assert_ne!(coeff_bits % 61, 0);
                match fft_mul(kernels, self.fft_cache, a, b, *n_complex, *coeff_bits) {
                    Some((limbs, w0, err)) => Ok((limbs, w0, err)),
                    None => Ok((empty_limb_vec(), 0, 1.0)), // err = 1.0 triggers Rung-2 NTT fallback
                }
            }
            MulMethod::Ntt(spec) => {
                debug_assert_ne!(spec.coeff_bits % 61, 0);
                let out_limbs = a.len() + b.len() + 2;
                let (limbs, w0) = ntt_mul_slices(
                    kernels,
                    self.ntt_cache,
                    self.sched,
                    self.store,
                    self.telemetry,
                    a,
                    b,
                    *spec,
                    out_limbs,
                )?;
                Ok((limbs, w0, 0.0))
            }
            MulMethod::SplitHalving { levels, inner } => {
                let limbs = self.run_split_halving(kernels, *levels, inner, a, b)?;
                let w0 = compute_limbs_w0(kernels, &limbs);
                Ok((limbs, w0, 0.0))
            }
            MulMethod::SplitOuter {
                k_parts,
                part_bits_w,
                inner_ntt,
            } => {
                let limbs =
                    self.run_split_outer(kernels, *k_parts, *part_bits_w, *inner_ntt, a, b)?;
                let w0 = compute_limbs_w0(kernels, &limbs);
                Ok((limbs, w0, 0.0))
            }
        }
    }

    /// Split Form 1: Halving (Karatsuba-style splitting over `inner`, `levels` deep, Section 5).
    fn run_split_halving(
        &self,
        kernels: &Kernels,
        levels: u32,
        inner: &MulMethod,
        a: &[u64],
        b: &[u64],
    ) -> Result<LimbVec, crate::store::StoreError> {
        let mut la = a.len();
        while la > 0 && a[la - 1] == 0 {
            la -= 1;
        }
        let mut lb = b.len();
        while lb > 0 && b[lb - 1] == 0 {
            lb -= 1;
        }
        if la == 0 || lb == 0 {
            return Ok(empty_limb_vec());
        }
        let a = &a[..la];
        let b = &b[..lb];
        if levels == 0 || la.max(lb) <= 4 {
            let (limbs, _, _) = self.run_raw_whole(kernels, inner, a, b)?;
            return Ok(limbs);
        }

        let max_len = la.max(lb);
        let half = max_len.div_ceil(2);
        let (a0, a1) = a.split_at(half.min(la));
        let (b0, b1) = b.split_at(half.min(lb));

        let z0 = self.run_split_halving(kernels, levels - 1, inner, a0, b0)?;
        let z2 = self.run_split_halving(kernels, levels - 1, inner, a1, b1)?;
        let sa = add_limbs(kernels, a0, a1);
        let sb = add_limbs(kernels, b0, b1);
        let mut z1 = self.run_split_halving(kernels, levels - 1, inner, &sa, &sb)?;
        z1 = sub_limbs(kernels, &z1, &z0);
        z1 = sub_limbs(kernels, &z1, &z2);

        let mut out = take_limb_buf_zeroed(la + lb + 2);
        out[..z0.len()].copy_from_slice(&z0);
        add_into_at(kernels, &mut out, half, &z1);
        add_into_at(kernels, &mut out, 2 * half, &z2);
        trim_limbs(&mut out);
        Ok(out)
    }

    /// Split Form 2: Outer transform over `Z / (2^m + 1) Z` with `k` parts and odd-root (`negacyclic`)
    /// inner NTT products of `m`-bit numbers (Section 5).
    ///
    /// Executes outer butterfly stages, part extraction, and inner negacyclic NTT products in
    /// parallel across `self.sched`, and streams outer polynomial parts through `Store` via
    /// `ParkedBigNum` + `CompactLimbSource::InStore` when out of core or when `2 * k` parts would
    /// exceed half of `ram_numbers_allocation`.
    fn run_split_outer(
        &self,
        kernels: &Kernels,
        k_parts: usize,
        part_bits_w: u64,
        mut inner_ntt: NttSpec,
        a: &[u64],
        b: &[u64],
    ) -> Result<LimbVec, crate::store::StoreError> {
        debug_assert!(k_parts >= 4 && k_parts.is_power_of_two());
        debug_assert_ne!(part_bits_w % 61, 0);
        inner_ntt.negacyclic = true;
        let m_bits = (inner_ntt.n as u64) * (inner_ntt.coeff_bits as u64);
        debug_assert_ne!(m_bits % 61, 0);
        debug_assert_eq!((2 * m_bits) % (k_parts as u64), 0);

        let same = std::ptr::eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len();
        let total_w = inner_ntt
            .par_workers
            .max(1)
            .min(self.sched.num_workers().max(1));
        let m_bytes = m_bits.div_ceil(8);
        let parts_exceed_ram = self
            .planner
            .map(|(_, _, p)| {
                (k_parts as u64)
                    .saturating_mul(m_bytes)
                    .saturating_mul(2)
                    > (p.ram_numbers_allocation / 2).max(1)
            })
            .unwrap_or(false);
        let use_ooc = self.store.is_some() && (inner_ntt.out_of_core || parts_exceed_ram);

        if use_ooc {
            return self.run_split_outer_ooc(
                kernels,
                k_parts,
                part_bits_w,
                inner_ntt,
                a,
                b,
                same,
                total_w,
            );
        }

        let mut poly_a = cut_into_parts_par(self.sched, a, k_parts, part_bits_w, total_w);
        fermat_outer_fwd_par(kernels, self.sched, &mut poly_a, m_bits, total_w);

        let mut poly_b = if same {
            None
        } else {
            let mut pb = cut_into_parts_par(self.sched, b, k_parts, part_bits_w, total_w);
            fermat_outer_fwd_par(kernels, self.sched, &mut pb, m_bits, total_w);
            Some(pb)
        };

        let modulus = make_fermat_modulus(m_bits);
        let two_m = make_pow2_limbs(m_bits);
        let out_inner_limbs = (m_bits.div_ceil(64) as usize) + 2;

        // Run independent inner negacyclic NTT products concurrently where RAM transform allocation allows.
        let one_inner_bytes = (inner_ntt.k_primes as u64)
            .saturating_mul(inner_ntt.n as u64)
            .saturating_mul(24)
            .max(1);
        let allocation_conc = self
            .planner
            .map(|(_, _, p)| (p.ram_transform_allocation / one_inner_bytes).max(1) as usize)
            .unwrap_or(k_parts);
        let conc = if inner_ntt.out_of_core {
            1usize
        } else {
            k_parts.min(total_w).min(allocation_conc).max(1)
        };
        let mut inner_spec = inner_ntt;
        inner_spec.par_workers = (total_w / conc).max(1);

        let mut poly_c: Vec<LimbVec> = (0..k_parts).map(|_| empty_limb_vec()).collect();
        let compute_inner = |i: usize| -> Result<LimbVec, crate::store::StoreError> {
            let xa = &poly_a[i];
            let xb = match &poly_b {
                Some(pb) => &pb[i],
                None => xa,
            };
            if xa.is_empty() || xb.is_empty() {
                Ok(empty_limb_vec())
            } else if cmp_limbs(xa, &two_m) == std::cmp::Ordering::Equal {
                Ok(fermat_neg(kernels, xb, &modulus))
            } else if cmp_limbs(xb, &two_m) == std::cmp::Ordering::Equal {
                Ok(fermat_neg(kernels, xa, &modulus))
            } else {
                let mut fa =
                    ntt_forward(kernels, self.ntt_cache, self.sched, self.store, xa, inner_spec)?;
                if same {
                    let res = ntt_combine_and_inverse(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        self.telemetry,
                        &mut fa,
                        None,
                        None,
                        out_inner_limbs,
                    );
                    fa.release_store(self.store);
                    Ok(res?.0)
                } else {
                    let mut fb = ntt_forward(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        xb,
                        inner_spec,
                    )?;
                    let res = ntt_combine_and_inverse(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        self.telemetry,
                        &mut fa,
                        Some(NttOperand::Owned(&mut fb)),
                        None,
                        out_inner_limbs,
                    );
                    fa.release_store(self.store);
                    fb.release_store(self.store);
                    Ok(res?.0)
                }
            }
        };

        if conc > 1 {
            let poly_c_ptr = poly_c.as_mut_ptr() as usize;
            let first_err: std::sync::Mutex<Option<crate::store::StoreError>> =
                std::sync::Mutex::new(None);
            self.sched.par_for_max(k_parts, 1, conc, |i| {
                if first_err.lock().unwrap().is_some() {
                    return;
                }
                match compute_inner(i) {
                    Ok(v) => unsafe {
                        *(poly_c_ptr as *mut LimbVec).add(i) = v;
                    },
                    Err(e) => {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                for v in poly_a {
                    crate::limb::put_limb_buf(v);
                }
                if let Some(pb) = poly_b {
                    for v in pb {
                        crate::limb::put_limb_buf(v);
                    }
                }
                for v in poly_c {
                    crate::limb::put_limb_buf(v);
                }
                crate::limb::put_limb_buf(modulus);
                crate::limb::put_limb_buf(two_m);
                return Err(e);
            }
        } else {
            for (i, dst) in poly_c.iter_mut().enumerate() {
                *dst = compute_inner(i)?;
            }
        }

        for v in poly_a {
            crate::limb::put_limb_buf(v);
        }
        if let Some(pb) = poly_b.take() {
            for v in pb {
                crate::limb::put_limb_buf(v);
            }
        }
        crate::limb::put_limb_buf(modulus);
        crate::limb::put_limb_buf(two_m);

        fermat_outer_inv_par(kernels, self.sched, &mut poly_c, m_bits, total_w);

        // Reassemble `sum_{j=0}^{k-1} poly_c[j] * 2^{j * part_bits_w}`!
        let total_out_limbs = a.len() + b.len() + 4;
        let mut out = take_limb_buf_zeroed(total_out_limbs);
        for (j, coeff) in poly_c.into_iter().enumerate() {
            if coeff.is_empty() {
                crate::limb::put_limb_buf(coeff);
                continue;
            }
            let bit_off = (j as u64) * part_bits_w;
            let word_off = (bit_off >> 6) as usize;
            let bit_rem = bit_off & 63;
            if bit_rem == 0 {
                add_into_at(kernels, &mut out, word_off, &coeff);
            } else {
                let shifted = shl_limbs(&coeff, bit_rem);
                add_into_at(kernels, &mut out, word_off, &shifted);
                crate::limb::put_limb_buf(shifted);
            }
            crate::limb::put_limb_buf(coeff);
        }
        trim_limbs(&mut out);
        Ok(out)
    }

    /// Out-of-core `Store`-backed `SplitOuter` (`mod 2^m + 1`): keeps polynomial parts parked as
    /// verified `ParkedBigNum` extents in `Store`, holds at most one butterfly pair in RAM per
    /// outer pass, and streams parked parts straight into `ntt_forward_source` via
    /// `CompactLimbSource::InStore`.
    #[allow(clippy::too_many_arguments)]
    fn run_split_outer_ooc(
        &self,
        kernels: &Kernels,
        k_parts: usize,
        part_bits_w: u64,
        mut inner_ntt: NttSpec,
        a: &[u64],
        b: &[u64],
        same: bool,
        total_w: usize,
    ) -> Result<LimbVec, crate::store::StoreError> {
        let st = self.store.expect("run_split_outer_ooc requires Store");
        let m_bits = (inner_ntt.n as u64) * (inner_ntt.coeff_bits as u64);
        inner_ntt.par_workers = total_w;

        let mut poly_a: Vec<OuterPart<'a>> = Vec::with_capacity(k_parts);
        for j in 0..k_parts {
            let part = extract_part_limbs(a, j, part_bits_w);
            poly_a.push(self.park_outer_part(st, part, total_w)?);
        }
        self.fermat_outer_fwd_ooc(kernels, st, &mut poly_a, m_bits, total_w)?;

        let mut poly_b: Option<Vec<OuterPart<'a>>> = if same {
            None
        } else {
            let mut pb = Vec::with_capacity(k_parts);
            for j in 0..k_parts {
                let part = extract_part_limbs(b, j, part_bits_w);
                pb.push(self.park_outer_part(st, part, total_w)?);
            }
            self.fermat_outer_fwd_ooc(kernels, st, &mut pb, m_bits, total_w)?;
            Some(pb)
        };

        let modulus = make_fermat_modulus(m_bits);
        let two_m = make_pow2_limbs(m_bits);
        let two_m_w0 = crate::refk::mod61_pow2(m_bits);
        let out_inner_limbs = (m_bits.div_ceil(64) as usize) + 2;

        let mut poly_c: Vec<OuterPart<'a>> = Vec::with_capacity(k_parts);
        for i in 0..k_parts {
            let pa = std::mem::replace(&mut poly_a[i], OuterPart::Ram(empty_limb_vec()));
            let pb_opt = poly_b
                .as_mut()
                .map(|pb| std::mem::replace(&mut pb[i], OuterPart::Ram(empty_limb_vec())));

            let a_len = pa.limb_len();
            let b_len = pb_opt.as_ref().map_or(a_len, OuterPart::limb_len);
            if a_len == 0 || b_len == 0 {
                drop(pa);
                drop(pb_opt);
                poly_c.push(OuterPart::Ram(empty_limb_vec()));
                continue;
            }

            let a_might_be_two_m = pa.might_equal_two_m(two_m.len(), two_m_w0);
            let b_might_be_two_m = pb_opt
                .as_ref()
                .map_or(a_might_be_two_m, |p| p.might_equal_two_m(two_m.len(), two_m_w0));

            let prod_limbs = if a_might_be_two_m || b_might_be_two_m {
                let xa = self.unpark_outer_part(pa, total_w)?;
                let xb_opt = match pb_opt {
                    Some(pb) => Some(self.unpark_outer_part(pb, total_w)?),
                    None => None,
                };
                let xb_slice: &[u64] = xb_opt.as_deref().unwrap_or(&xa);
                let out_v = if cmp_limbs(&xa, &two_m) == std::cmp::Ordering::Equal {
                    fermat_neg(kernels, xb_slice, &modulus)
                } else if cmp_limbs(xb_slice, &two_m) == std::cmp::Ordering::Equal {
                    fermat_neg(kernels, &xa, &modulus)
                } else {
                    let mut fa = ntt_forward(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        &xa,
                        inner_ntt,
                    )?;
                    if same {
                        let res = ntt_combine_and_inverse(
                            kernels,
                            self.ntt_cache,
                            self.sched,
                            self.store,
                            self.telemetry,
                            &mut fa,
                            None,
                            None,
                            out_inner_limbs,
                        );
                        fa.release_store(self.store);
                        res?.0
                    } else {
                        let mut fb = ntt_forward(
                            kernels,
                            self.ntt_cache,
                            self.sched,
                            self.store,
                            xb_slice,
                            inner_ntt,
                        )?;
                        let res = ntt_combine_and_inverse(
                            kernels,
                            self.ntt_cache,
                            self.sched,
                            self.store,
                            self.telemetry,
                            &mut fa,
                            Some(NttOperand::Owned(&mut fb)),
                            None,
                            out_inner_limbs,
                        );
                        fa.release_store(self.store);
                        fb.release_store(self.store);
                        res?.0
                    }
                };
                crate::limb::put_limb_buf(xa);
                if let Some(xb) = xb_opt {
                    crate::limb::put_limb_buf(xb);
                }
                out_v
            } else {
                // Stream operand(s) straight from `Store` via `CompactLimbSource::InStore`
                // without unparking the full part into RAM!
                let mut fa = crate::ntt::ntt_forward_source(
                    kernels,
                    self.ntt_cache,
                    self.sched,
                    self.store,
                    pa.as_compact_source(self.telemetry),
                    inner_ntt,
                )?;
                drop(pa);
                if same {
                    let res = ntt_combine_and_inverse(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        self.telemetry,
                        &mut fa,
                        None,
                        None,
                        out_inner_limbs,
                    );
                    fa.release_store(self.store);
                    res?.0
                } else {
                    let pb = pb_opt.unwrap();
                    let fb_res = crate::ntt::ntt_forward_source(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        pb.as_compact_source(self.telemetry),
                        inner_ntt,
                    );
                    drop(pb);
                    let mut fb = match fb_res {
                        Ok(f) => f,
                        Err(e) => {
                            fa.release_store(self.store);
                            return Err(e);
                        }
                    };
                    let res = ntt_combine_and_inverse(
                        kernels,
                        self.ntt_cache,
                        self.sched,
                        self.store,
                        self.telemetry,
                        &mut fa,
                        Some(NttOperand::Owned(&mut fb)),
                        None,
                        out_inner_limbs,
                    );
                    fa.release_store(self.store);
                    fb.release_store(self.store);
                    res?.0
                }
            };
            poly_c.push(self.park_outer_part(st, prod_limbs, total_w)?);
        }

        drop(poly_a);
        drop(poly_b);
        crate::limb::put_limb_buf(modulus);
        crate::limb::put_limb_buf(two_m);

        self.fermat_outer_inv_ooc(kernels, st, &mut poly_c, m_bits, total_w)?;

        let total_out_limbs = a.len() + b.len() + 4;
        let mut out = take_limb_buf_zeroed(total_out_limbs);
        for (j, part) in poly_c.into_iter().enumerate() {
            let coeff = self.unpark_outer_part(part, total_w)?;
            if !coeff.is_empty() {
                let bit_off = (j as u64) * part_bits_w;
                let word_off = (bit_off >> 6) as usize;
                let bit_rem = bit_off & 63;
                if bit_rem == 0 {
                    add_into_at(kernels, &mut out, word_off, &coeff);
                } else {
                    let shifted = shl_limbs(&coeff, bit_rem);
                    add_into_at(kernels, &mut out, word_off, &shifted);
                    crate::limb::put_limb_buf(shifted);
                }
            }
            crate::limb::put_limb_buf(coeff);
        }
        trim_limbs(&mut out);
        Ok(out)
    }

    fn park_outer_part(
        &self,
        st: &'a Store,
        limbs: LimbVec,
        workers: usize,
    ) -> Result<OuterPart<'a>, crate::store::StoreError> {
        if limbs.is_empty() {
            return Ok(OuterPart::Ram(limbs));
        }
        let prep_res = PreparedParkWrite::prepare_raw_limbs(self, 0, limbs, workers)
            .map_err(|_| crate::store::StoreError::IntegrityBeyondRepair)?;
        match prep_res {
            Ok(prep) => {
                let (parked, job) = prep.split_write_job();
                st.submit_loader_scoped(|| job.execute(st)).wait()?;
                Ok(OuterPart::Parked(parked))
            }
            Err(limbs) => Ok(OuterPart::Ram(limbs)),
        }
    }

    fn unpark_outer_part(
        &self,
        part: OuterPart<'a>,
        workers: usize,
    ) -> Result<LimbVec, crate::store::StoreError> {
        match part {
            OuterPart::Ram(v) => Ok(v),
            OuterPart::Parked(p) => {
                let st = p.store();
                let mut stage = p
                    .prepare_read(0)
                    .map_err(|_| crate::store::StoreError::IntegrityBeyondRepair)?;
                if stage.plan.is_some() {
                    let stage_ref = &mut stage;
                    st.submit_loader_scoped(|| stage_ref.execute_read(st, self.telemetry))
                        .wait()?;
                }
                p.finish_unpark_raw_limbs(self, stage, 0, workers)
                    .map_err(|_| crate::store::StoreError::IntegrityBeyondRepair)
            }
        }
    }

    fn fermat_outer_fwd_ooc(
        &self,
        kernels: &Kernels,
        st: &'a Store,
        poly: &mut [OuterPart<'a>],
        m_bits: u64,
        workers: usize,
    ) -> Result<(), crate::store::StoreError> {
        let k = poly.len();
        let g = (2 * m_bits) / (k as u64);
        let two_m = make_pow2_limbs(m_bits);
        let modulus = make_fermat_modulus(m_bits);

        let mut b_blocks = 1usize;
        let mut half = k >> 1;
        while half >= 1 {
            let s_bits = b_blocks.ilog2();
            let step = k / (2 * b_blocks);
            for j in 0..b_blocks {
                let br_j = if s_bits == 0 {
                    0usize
                } else {
                    j.reverse_bits() >> (usize::BITS - s_bits)
                };
                let shift = ((br_j * step) as u64) * g;
                let base = j * 2 * half;
                for i in 0..half {
                    let idx0 = base + i;
                    let idx1 = base + half + i;
                    let p0 = std::mem::replace(&mut poly[idx0], OuterPart::Ram(empty_limb_vec()));
                    let p1 = std::mem::replace(&mut poly[idx1], OuterPart::Ram(empty_limb_vec()));
                    let u = self.unpark_outer_part(p0, workers)?;
                    let v_in = self.unpark_outer_part(p1, workers)?;
                    let v = fermat_mul_pow2(kernels, &v_in, shift, m_bits, &two_m, &modulus);
                    crate::limb::put_limb_buf(v_in);
                    let out0 = fermat_add(kernels, &u, &v, &modulus);
                    let out1 = fermat_sub(kernels, &u, &v, &modulus);
                    crate::limb::put_limb_buf(u);
                    crate::limb::put_limb_buf(v);
                    poly[idx0] = self.park_outer_part(st, out0, workers)?;
                    poly[idx1] = self.park_outer_part(st, out1, workers)?;
                }
            }
            b_blocks <<= 1;
            half >>= 1;
        }
        crate::limb::put_limb_buf(two_m);
        crate::limb::put_limb_buf(modulus);
        Ok(())
    }

    fn fermat_outer_inv_ooc(
        &self,
        kernels: &Kernels,
        st: &'a Store,
        poly: &mut [OuterPart<'a>],
        m_bits: u64,
        workers: usize,
    ) -> Result<(), crate::store::StoreError> {
        let k = poly.len();
        let g = (2 * m_bits) / (k as u64);
        let two_m = make_pow2_limbs(m_bits);
        let modulus = make_fermat_modulus(m_bits);

        let mut half = 1usize;
        while half < k {
            let b_blocks = k / (2 * half);
            let s_bits = b_blocks.ilog2();
            let step = k / (2 * b_blocks);
            for j in 0..b_blocks {
                let br_j = if s_bits == 0 {
                    0usize
                } else {
                    j.reverse_bits() >> (usize::BITS - s_bits)
                };
                let fwd_shift = (((br_j * step) as u64) * g) % (2 * m_bits);
                let inv_shift = if fwd_shift == 0 {
                    0
                } else {
                    2 * m_bits - fwd_shift
                };
                let base = j * 2 * half;
                for i in 0..half {
                    let idx0 = base + i;
                    let idx1 = base + half + i;
                    let p0 = std::mem::replace(&mut poly[idx0], OuterPart::Ram(empty_limb_vec()));
                    let p1 = std::mem::replace(&mut poly[idx1], OuterPart::Ram(empty_limb_vec()));
                    let u = self.unpark_outer_part(p0, workers)?;
                    let v = self.unpark_outer_part(p1, workers)?;
                    let out0 = fermat_add(kernels, &u, &v, &modulus);
                    let diff = fermat_sub(kernels, &u, &v, &modulus);
                    crate::limb::put_limb_buf(u);
                    crate::limb::put_limb_buf(v);
                    let out1 = fermat_mul_pow2(kernels, &diff, inv_shift, m_bits, &two_m, &modulus);
                    crate::limb::put_limb_buf(diff);
                    poly[idx0] = self.park_outer_part(st, out0, workers)?;
                    poly[idx1] = self.park_outer_part(st, out1, workers)?;
                }
            }
            half <<= 1;
        }

        let log_k = k.ilog2() as u64;
        let inv_k_shift = 2 * m_bits - log_k;
        for slot in poly.iter_mut() {
            let p = std::mem::replace(slot, OuterPart::Ram(empty_limb_vec()));
            let coeff = self.unpark_outer_part(p, workers)?;
            let scaled = fermat_mul_pow2(kernels, &coeff, inv_k_shift, m_bits, &two_m, &modulus);
            crate::limb::put_limb_buf(coeff);
            *slot = self.park_outer_part(st, scaled, workers)?;
        }
        crate::limb::put_limb_buf(two_m);
        crate::limb::put_limb_buf(modulus);
        Ok(())
    }
}

enum OuterPart<'a> {
    Ram(LimbVec),
    Parked(ParkedBigNum<'a>),
}

impl<'a> OuterPart<'a> {
    #[inline]
    fn limb_len(&self) -> usize {
        match self {
            OuterPart::Ram(v) => v.len(),
            OuterPart::Parked(p) => p.limb_len,
        }
    }

    #[inline]
    fn might_equal_two_m(&self, two_m_len: usize, two_m_w0: u64) -> bool {
        match self {
            OuterPart::Ram(v) => v.len() == two_m_len,
            OuterPart::Parked(p) => p.limb_len == two_m_len && p.chk.c0 == two_m_w0,
        }
    }

    #[inline]
    fn as_compact_source<'s>(&'s self, telemetry: &'s Telemetry) -> crate::ntt::CompactLimbSource<'s> {
        match self {
            OuterPart::Ram(v) => crate::ntt::CompactLimbSource::InRam(v),
            OuterPart::Parked(p) => crate::ntt::CompactLimbSource::InStore {
                parked: p,
                telemetry,
            },
        }
    }
}

/// Extract bits `[j * part_bits_w .. (j + 1) * part_bits_w)` in O(part_bits_w) time and space.
fn extract_part_limbs(limbs: &[u64], j: usize, part_bits_w: u64) -> LimbVec {
    let total_bits = (limbs.len() as u64) * 64;
    let start = (j as u64) * part_bits_w;
    if start >= total_bits || part_bits_w == 0 {
        return empty_limb_vec();
    }
    let end_bit = start.saturating_add(part_bits_w).min(total_bits);
    let w_lo = (start >> 6) as usize;
    let w_hi = (end_bit.div_ceil(64) as usize).min(limbs.len());
    let out_words = (part_bits_w.div_ceil(64) as usize).min(w_hi.saturating_sub(w_lo));
    if out_words == 0 {
        return empty_limb_vec();
    }
    let mut out = take_limb_buf_zeroed(out_words);
    let bit_off = (start & 63) as u32;
    if bit_off == 0 {
        out[..out_words].copy_from_slice(&limbs[w_lo..(w_lo + out_words)]);
    } else {
        let rev = 64 - bit_off;
        for i in 0..out_words {
            let lo = limbs[w_lo + i] >> bit_off;
            let hi = if w_lo + i + 1 < w_hi {
                limbs[w_lo + i + 1] << rev
            } else {
                0
            };
            out[i] = lo | hi;
        }
    }
    let top_word = (part_bits_w / 64) as usize;
    let top_bit = (part_bits_w & 63) as u32;
    if top_bit != 0 && top_word < out.len() {
        out[top_word] &= (1u64 << top_bit) - 1;
    }
    trim_limbs(&mut out);
    out
}

fn cut_into_parts_par(
    sched: &Scheduler,
    limbs: &[u64],
    k_parts: usize,
    part_bits_w: u64,
    workers: usize,
) -> Vec<LimbVec> {
    let mut parts: Vec<LimbVec> = (0..k_parts).map(|_| empty_limb_vec()).collect();
    if workers > 1 && k_parts >= 2 {
        let parts_ptr = parts.as_mut_ptr() as usize;
        sched.par_for_max(k_parts, 1, workers.min(k_parts), |j| {
            let v = extract_part_limbs(limbs, j, part_bits_w);
            unsafe {
                *(parts_ptr as *mut LimbVec).add(j) = v;
            }
        });
    } else {
        for (j, slot) in parts.iter_mut().enumerate() {
            *slot = extract_part_limbs(limbs, j, part_bits_w);
        }
    }
    parts
}

fn make_pow2_limbs(m_bits: u64) -> LimbVec {
    let mut v = take_limb_buf_zeroed((m_bits / 64 + 1) as usize);
    v[(m_bits / 64) as usize] = 1u64 << (m_bits & 63);
    v
}

fn make_fermat_modulus(m_bits: u64) -> LimbVec {
    let mut v = make_pow2_limbs(m_bits);
    v[0] |= 1;
    v
}

#[inline]
fn fermat_add(kernels: &Kernels, a: &[u64], b: &[u64], modulus: &[u64]) -> LimbVec {
    let sum = add_limbs(kernels, a, b);
    if cmp_limbs(&sum, modulus) != std::cmp::Ordering::Less {
        let red = sub_limbs(kernels, &sum, modulus);
        crate::limb::put_limb_buf(sum);
        red
    } else {
        sum
    }
}

#[inline]
fn fermat_sub(kernels: &Kernels, a: &[u64], b: &[u64], modulus: &[u64]) -> LimbVec {
    if cmp_limbs(a, b) != std::cmp::Ordering::Less {
        sub_limbs(kernels, a, b)
    } else {
        let diff = sub_limbs(kernels, b, a);
        let res = sub_limbs(kernels, modulus, &diff);
        crate::limb::put_limb_buf(diff);
        res
    }
}

#[inline]
fn fermat_neg(kernels: &Kernels, a: &[u64], modulus: &[u64]) -> LimbVec {
    if a.is_empty() {
        empty_limb_vec()
    } else {
        sub_limbs(kernels, modulus, a)
    }
}

/// Multiply `x in [0, 2^m]` by `2^shift_mod_2m` modulo `2^m + 1` using shifts and additions only.
fn fermat_mul_pow2(
    kernels: &Kernels,
    x: &[u64],
    shift_bits: u64,
    m_bits: u64,
    two_m: &[u64],
    modulus: &[u64],
) -> LimbVec {
    if x.is_empty() {
        return empty_limb_vec();
    }
    let s = shift_bits % (2 * m_bits);
    if s == 0 {
        return slice_to_limb_vec(x);
    }
    let neg_half = s >= m_bits;
    let r = s % m_bits;

    // Handle `x == 2^m == -1 (mod 2^m + 1)`.
    if cmp_limbs(x, two_m) == std::cmp::Ordering::Equal {
        let pow_r = make_pow2_limbs(r);
        // -1 * (-1)^{neg_half} * 2^r = (-1)^{1 + neg_half} * 2^r
        return if neg_half {
            pow_r
        } else {
            let res = sub_limbs(kernels, modulus, &pow_r);
            crate::limb::put_limb_buf(pow_r);
            res
        };
    }

    if r == 0 {
        return fermat_neg(kernels, x, modulus);
    }

    // Now `x < 2^m` and `0 < r < m`: `x * 2^r = lo + hi * 2^m == lo - hi (mod 2^m + 1)`.
    let mut lo = shl_limbs(x, r);
    let top_word = (m_bits / 64) as usize;
    let top_bit = (m_bits & 63) as u32;
    if top_word < lo.len() {
        if top_bit == 0 {
            lo.truncate(top_word);
        } else {
            lo[top_word] &= (1u64 << top_bit) - 1;
            lo.truncate(top_word + 1);
        }
    }
    trim_limbs(&mut lo);
    let hi = shr_limbs(x, m_bits - r);

    let res = if !neg_half {
        fermat_sub(kernels, &lo, &hi, modulus)
    } else {
        fermat_sub(kernels, &hi, &lo, modulus)
    };
    crate::limb::put_limb_buf(lo);
    crate::limb::put_limb_buf(hi);
    res
}

/// Parallel forward outer transform of length `k` over `Z / (2^m + 1) Z` using Cooley-Tukey DIF
/// with bit-reversed root shifts `2^{br(j) * step}` (zero permutations, zero clones).
fn fermat_outer_fwd_par(
    kernels: &Kernels,
    sched: &Scheduler,
    poly: &mut [LimbVec],
    m_bits: u64,
    workers: usize,
) {
    let k = poly.len();
    let g = (2 * m_bits) / (k as u64);
    let two_m = make_pow2_limbs(m_bits);
    let modulus = make_fermat_modulus(m_bits);
    let pairs = k >> 1;
    let par_w = workers.min(pairs).max(1);

    let mut b_blocks = 1usize;
    let mut half = pairs;
    while half >= 1 {
        let s_bits = b_blocks.ilog2();
        let step = k / (2 * b_blocks);
        let poly_ptr = poly.as_mut_ptr() as usize;
        let run_pair = |t: usize| {
            let j = t / half;
            let i = t % half;
            let br_j = if s_bits == 0 {
                0usize
            } else {
                j.reverse_bits() >> (usize::BITS - s_bits)
            };
            let shift = ((br_j * step) as u64) * g;
            let base = j * 2 * half;
            let idx0 = base + i;
            let idx1 = base + half + i;
            let (u, v_in) = unsafe {
                let p0 = (poly_ptr as *mut LimbVec).add(idx0);
                let p1 = (poly_ptr as *mut LimbVec).add(idx1);
                (
                    std::mem::replace(&mut *p0, empty_limb_vec()),
                    std::mem::replace(&mut *p1, empty_limb_vec()),
                )
            };
            let v = fermat_mul_pow2(kernels, &v_in, shift, m_bits, &two_m, &modulus);
            crate::limb::put_limb_buf(v_in);
            let out0 = fermat_add(kernels, &u, &v, &modulus);
            let out1 = fermat_sub(kernels, &u, &v, &modulus);
            crate::limb::put_limb_buf(u);
            crate::limb::put_limb_buf(v);
            unsafe {
                *(poly_ptr as *mut LimbVec).add(idx0) = out0;
                *(poly_ptr as *mut LimbVec).add(idx1) = out1;
            }
        };
        if par_w > 1 {
            sched.par_for_max(pairs, 1, par_w, run_pair);
        } else {
            for t in 0..pairs {
                run_pair(t);
            }
        }
        b_blocks <<= 1;
        half >>= 1;
    }
    crate::limb::put_limb_buf(two_m);
    crate::limb::put_limb_buf(modulus);
}

/// Parallel inverse outer transform of length `k` over `Z / (2^m + 1) Z` (Gentleman-Sande DIT +
/// `k^{-1}`, zero clones).
fn fermat_outer_inv_par(
    kernels: &Kernels,
    sched: &Scheduler,
    poly: &mut [LimbVec],
    m_bits: u64,
    workers: usize,
) {
    let k = poly.len();
    let g = (2 * m_bits) / (k as u64);
    let two_m = make_pow2_limbs(m_bits);
    let modulus = make_fermat_modulus(m_bits);
    let pairs = k >> 1;
    let par_w = workers.min(pairs).max(1);

    let mut half = 1usize;
    while half < k {
        let b_blocks = k / (2 * half);
        let s_bits = b_blocks.ilog2();
        let step = k / (2 * b_blocks);
        let poly_ptr = poly.as_mut_ptr() as usize;
        let run_pair = |t: usize| {
            let j = t / half;
            let i = t % half;
            let br_j = if s_bits == 0 {
                0usize
            } else {
                j.reverse_bits() >> (usize::BITS - s_bits)
            };
            let fwd_shift = (((br_j * step) as u64) * g) % (2 * m_bits);
            let inv_shift = if fwd_shift == 0 {
                0
            } else {
                2 * m_bits - fwd_shift
            };
            let base = j * 2 * half;
            let idx0 = base + i;
            let idx1 = base + half + i;
            let (u, v) = unsafe {
                let p0 = (poly_ptr as *mut LimbVec).add(idx0);
                let p1 = (poly_ptr as *mut LimbVec).add(idx1);
                (
                    std::mem::replace(&mut *p0, empty_limb_vec()),
                    std::mem::replace(&mut *p1, empty_limb_vec()),
                )
            };
            let out0 = fermat_add(kernels, &u, &v, &modulus);
            let diff = fermat_sub(kernels, &u, &v, &modulus);
            crate::limb::put_limb_buf(u);
            crate::limb::put_limb_buf(v);
            let out1 = fermat_mul_pow2(kernels, &diff, inv_shift, m_bits, &two_m, &modulus);
            crate::limb::put_limb_buf(diff);
            unsafe {
                *(poly_ptr as *mut LimbVec).add(idx0) = out0;
                *(poly_ptr as *mut LimbVec).add(idx1) = out1;
            }
        };
        if par_w > 1 {
            sched.par_for_max(pairs, 1, par_w, run_pair);
        } else {
            for t in 0..pairs {
                run_pair(t);
            }
        }
        half <<= 1;
    }

    // Scale by `k^{-1} == 2^{2m - log2(k)} (mod 2^m + 1)`.
    let log_k = k.ilog2() as u64;
    let inv_k_shift = 2 * m_bits - log_k;
    let scale_w = workers.min(k).max(1);
    if scale_w > 1 {
        let poly_ptr = poly.as_mut_ptr() as usize;
        sched.par_for_max(k, 1, scale_w, |i| {
            let coeff = unsafe { std::mem::replace(&mut *(poly_ptr as *mut LimbVec).add(i), empty_limb_vec()) };
            let scaled = fermat_mul_pow2(kernels, &coeff, inv_k_shift, m_bits, &two_m, &modulus);
            crate::limb::put_limb_buf(coeff);
            unsafe {
                *(poly_ptr as *mut LimbVec).add(i) = scaled;
            }
        });
    } else {
        for coeff_slot in poly.iter_mut() {
            let coeff = std::mem::replace(coeff_slot, empty_limb_vec());
            let scaled = fermat_mul_pow2(kernels, &coeff, inv_k_shift, m_bits, &two_m, &modulus);
            crate::limb::put_limb_buf(coeff);
            *coeff_slot = scaled;
        }
    }
    crate::limb::put_limb_buf(two_m);
    crate::limb::put_limb_buf(modulus);
}

impl<'a> MulCtx<'a> {
    /// Execute an exact wrapped NTT product modulo `2^L - 1`, where `L = spec.n * spec.coeff_bits`
    /// (Section 11: "Only the methods that section 5 marks exact may wrap a product or make part
    /// of one"). Returns `(wrapped_limbs_untrimmed_to_L, raw_w0, L_bits)`.
    pub fn mul_wrapped(
        &self,
        point_id: u64,
        mut spec: NttSpec,
        a_limbs: &[u64],
        b_limbs: &[u64],
    ) -> Result<(LimbVec, u64, u64), MulError> {
        debug_assert!(!spec.negacyclic);
        debug_assert_ne!(spec.coeff_bits % 61, 0);
        spec.wrap_cyclic = true;
        let l_bits = (spec.n as u64) * (spec.coeff_bits as u64);
        let out_limbs = (l_bits.div_ceil(64) as usize) + 1;

        let (mut limbs, mut w0) = ntt_mul_slices(
            self.kernels,
            self.ntt_cache,
            self.sched,
            self.store,
            self.telemetry,
            a_limbs,
            b_limbs,
            spec,
            out_limbs,
        )
        .map_err(|_| MulError::NeedRollback(point_id))?;
        let mut dummy_err = 0.0;
        if let Some(hook) = self.fault_hook {
            hook.on_product_limbs(point_id, 0, &mut limbs, &mut w0, &mut dummy_err);
        }
        Ok((limbs, w0, l_bits))
    }

    /// Execute an exact wrapped NTT product modulo `2^L - 1` against a cached forward transform.
    pub fn mul_wrapped_with_cached(
        &self,
        point_id: u64,
        a_limbs: &[u64],
        b_cached: &NttCachedFwd,
        par_workers: usize,
    ) -> Result<(LimbVec, u64, u64), MulError> {
        let mut spec = b_cached.spec;
        spec.par_workers = par_workers.max(1);
        spec.wrap_cyclic = true;
        debug_assert!(!spec.negacyclic);
        debug_assert_ne!(spec.coeff_bits % 61, 0);
        let l_bits = (spec.n as u64) * (spec.coeff_bits as u64);
        let out_limbs = (l_bits.div_ceil(64) as usize) + 1;

        let (mut limbs, mut w0) = ntt_mul_with_cached_op(
            self.kernels,
            self.ntt_cache,
            self.sched,
            self.store,
            self.telemetry,
            a_limbs,
            NttOperand::Shared(b_cached),
            spec,
            out_limbs,
        )
        .map_err(|_| MulError::NeedRollback(point_id))?;
        let mut dummy_err = 0.0;
        if let Some(hook) = self.fault_hook {
            hook.on_product_limbs(point_id, 0, &mut limbs, &mut w0, &mut dummy_err);
        }
        Ok((limbs, w0, l_bits))
    }

    /// Execute an exact wrapped NTT product modulo `2^L - 1` against a cached forward transform,
    /// completing `b_cached`'s row pass lazily in-place during Sweep 2 when not yet transformed.
    pub fn mul_wrapped_with_cached_reuse(
        &self,
        point_id: u64,
        a_limbs: &[u64],
        b_cached: &mut NttCachedFwd,
        par_workers: usize,
    ) -> Result<(LimbVec, u64, u64), MulError> {
        let mut spec = b_cached.spec;
        spec.par_workers = par_workers.max(1);
        spec.wrap_cyclic = true;
        debug_assert!(!spec.negacyclic);
        debug_assert_ne!(spec.coeff_bits % 61, 0);
        let l_bits = (spec.n as u64) * (spec.coeff_bits as u64);
        let out_limbs = (l_bits.div_ceil(64) as usize) + 1;

        let (mut limbs, mut w0) = ntt_mul_with_cached_op(
            self.kernels,
            self.ntt_cache,
            self.sched,
            self.store,
            self.telemetry,
            a_limbs,
            NttOperand::ReuseInPlace(b_cached),
            spec,
            out_limbs,
        )
        .map_err(|_| MulError::NeedRollback(point_id))?;
        let mut dummy_err = 0.0;
        if let Some(hook) = self.fault_hook {
            hook.on_product_limbs(point_id, 0, &mut limbs, &mut w0, &mut dummy_err);
        }
        Ok((limbs, w0, l_bits))
    }

    /// Fast L2/L3/DRAM-resident fused `(T, Q, P)` binary-splitting merge for `Fft` and `Ntt`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ntt_fused_merge_triple(
        &self,
        method: &MulMethod,
        par_workers: usize,
        ram_transform_allocation: u64,
        left_p: &BigNum,
        left_q: &BigNum,
        left_t: &BigNum,
        right_p: &BigNum,
        right_q: &BigNum,
        right_t: &BigNum,
        fuse_q: bool,
        fuse_p: bool,
    ) -> Option<(BigNum, Option<BigNum>, Option<BigNum>)> {
        if self.fault_hook.is_some() {
            return None;
        }
        if let MulMethod::Fft {
            n_complex,
            coeff_bits,
        } = *method
        {
            if left_t.shift != 0
                || left_p.shift != 0
                || right_t.shift != 0
                || right_q.is_zero()
                || left_t.is_zero()
                || left_p.is_zero()
                || right_t.is_zero()
            {
                return None;
            }
            let sign1 = right_q.neg ^ left_t.neg;
            let sign2 = left_p.neg ^ right_t.neg;
            let sub_second = sign1 != sign2;
            let est1 = right_q.total_bits() + left_t.body_bits();
            let est2 = left_p.body_bits() + right_t.body_bits();
            if sub_second && est2 + 2 >= est1 {
                return None;
            }
            let q2_full_len = right_q.limbs.len()
                + ((right_q.shift >> 6) as usize)
                + usize::from((right_q.shift & 63) != 0);
            let t_out_limbs = (q2_full_len + left_t.limbs.len())
                .max(left_p.limbs.len() + right_t.limbs.len())
                + 2;
            let q1_and_out = if fuse_q {
                Some((
                    left_q.limbs.as_slice(),
                    left_q.limbs.len() + q2_full_len + 2,
                ))
            } else {
                None
            };
            let p2_and_out = if fuse_p {
                Some((
                    right_p.limbs.as_slice(),
                    left_p.limbs.len() + right_p.limbs.len() + 2,
                ))
            } else {
                None
            };
            let raw = fft_fused_merge_triple(
                self.kernels,
                self.fft_cache,
                n_complex,
                coeff_bits,
                self.fft_err_bound,
                self.sched.min_l2_share(),
                &right_q.limbs,
                right_q.shift,
                &left_t.limbs,
                &left_p.limbs,
                &right_t.limbs,
                sub_second,
                t_out_limbs,
                q1_and_out,
                p2_and_out,
            )?;
            let q2_w0 = right_q.w0();
            let exp_t_w0 = mod61_add(
                mod61_mul(q2_w0, left_t.w0()),
                mod61_mul(left_p.w0(), right_t.w0()),
            );
            if whole_value_w0(raw.t.1, sign1, 0) != exp_t_w0 {
                self.telemetry.record_retry(
                    crate::par::current_core_id(),
                    slice_page_addr(&raw.t.0),
                    None,
                );
                crate::limb::put_limb_buf(raw.t.0);
                if let Some((qv, _)) = raw.q {
                    crate::limb::put_limb_buf(qv);
                }
                if let Some((pv, _)) = raw.p {
                    crate::limb::put_limb_buf(pv);
                }
                return None;
            }
            let q_opt = if let Some((qq_limbs, qq_lw0)) = raw.q {
                let exp_q_lw0 = mod61_mul(left_q.limbs_w0(), q2_w0);
                if qq_lw0 != exp_q_lw0 {
                    self.telemetry.record_retry(
                        crate::par::current_core_id(),
                        slice_page_addr(&qq_limbs),
                        None,
                    );
                    crate::limb::put_limb_buf(raw.t.0);
                    crate::limb::put_limb_buf(qq_limbs);
                    if let Some((pv, _)) = raw.p {
                        crate::limb::put_limb_buf(pv);
                    }
                    return None;
                }
                let mut q_bn = BigNum::from_limbs_with_w0(qq_limbs, false, left_q.shift, qq_lw0);
                q_bn.strip_zero_bits();
                Some(q_bn)
            } else {
                None
            };
            let p_opt = if let Some((pp_limbs, pp_lw0)) = raw.p {
                let exp_p_lw0 = mod61_mul(right_p.limbs_w0(), left_p.limbs_w0());
                if pp_lw0 != exp_p_lw0 {
                    self.telemetry.record_retry(
                        crate::par::current_core_id(),
                        slice_page_addr(&pp_limbs),
                        None,
                    );
                    crate::limb::put_limb_buf(raw.t.0);
                    crate::limb::put_limb_buf(pp_limbs);
                    if let Some(qb) = q_opt {
                        crate::limb::put_limb_buf(qb.into_limbs());
                    }
                    return None;
                }
                Some(BigNum::from_limbs_with_w0(
                    pp_limbs,
                    left_p.neg ^ right_p.neg,
                    0,
                    pp_lw0,
                ))
            } else {
                None
            };
            let t_bn = BigNum {
                limbs: raw.t.0,
                neg: sign1,
                shift: 0,
                chk: DualCheck::new(exp_t_w0),
            };
            return Some((t_bn, q_opt, p_opt));
        }

        let MulMethod::Ntt(mut spec) = *method else {
            return None;
        };
        spec.par_workers = par_workers.max(1);
        let n_out_grids = 1usize + usize::from(fuse_q) + usize::from(fuse_p);
        if !ntt_fused_merge_eligible(
            &spec,
            ram_transform_allocation,
            self.ntt_cache.l3_prime_cap_bytes(),
            self.sched.num_workers(),
            n_out_grids,
        ) {
            return None;
        }
        let pw = spec.par_workers;
        let q2_full = right_q.materialize_shift_par(self.kernels, self.sched, pw);
        let t1_sh = if !left_t.is_zero() && left_t.shift != 0 {
            Some(left_t.materialize_shift_par(self.kernels, self.sched, pw))
        } else {
            None
        };
        let p1_sh = if !left_p.is_zero() && left_p.shift != 0 {
            Some(left_p.materialize_shift_par(self.kernels, self.sched, pw))
        } else {
            None
        };
        let t2_sh = if !right_t.is_zero() && right_t.shift != 0 {
            Some(right_t.materialize_shift_par(self.kernels, self.sched, pw))
        } else {
            None
        };
        let t1_ref: &BigNum = t1_sh.as_ref().unwrap_or(left_t);
        let p1_ref: &BigNum = p1_sh.as_ref().unwrap_or(left_p);
        let t2_ref: &BigNum = t2_sh.as_ref().unwrap_or(right_t);

        if q2_full.is_zero() || t1_ref.is_zero() || p1_ref.is_zero() || t2_ref.is_zero() {
            crate::limb::put_limb_buf(q2_full.into_limbs());
            return None;
        }
        let sign1 = q2_full.neg ^ t1_ref.neg;
        let sign2 = p1_ref.neg ^ t2_ref.neg;
        let sub_second = sign1 != sign2;
        let est1 = q2_full.body_bits() + t1_ref.body_bits();
        let est2 = p1_ref.body_bits() + t2_ref.body_bits();
        if sub_second && est2 + 2 >= est1 {
            crate::limb::put_limb_buf(q2_full.into_limbs());
            return None;
        }

        let t_out_limbs = (q2_full.limbs.len() + t1_ref.limbs.len())
            .max(p1_ref.limbs.len() + t2_ref.limbs.len())
            + 2;
        let q1_and_out = if fuse_q {
            Some((
                left_q.limbs.as_slice(),
                left_q.limbs.len() + q2_full.limbs.len() + 2,
            ))
        } else {
            None
        };
        let p2_and_out = if fuse_p {
            Some((
                right_p.limbs.as_slice(),
                left_p.limbs.len() + right_p.limbs.len() + 2,
            ))
        } else {
            None
        };

        let raw_opt = ntt_fused_merge_triple(
            self.kernels,
            self.ntt_cache,
            self.sched,
            spec,
            ram_transform_allocation,
            &q2_full.limbs,
            &t1_ref.limbs,
            &p1_ref.limbs,
            &t2_ref.limbs,
            sub_second,
            t_out_limbs,
            q1_and_out,
            p2_and_out,
        );
        let q2_w0 = q2_full.w0();
        crate::limb::put_limb_buf(q2_full.into_limbs());
        let raw = raw_opt?;

        let exp_t_w0 = mod61_add(
            mod61_mul(q2_w0, t1_ref.w0()),
            mod61_mul(p1_ref.w0(), t2_ref.w0()),
        );
        if whole_value_w0(raw.t.1, sign1, 0) != exp_t_w0 {
            self.telemetry.record_retry(
                crate::par::current_core_id(),
                slice_page_addr(&raw.t.0),
                None,
            );
            return None;
        }
        let t_bn = BigNum {
            limbs: raw.t.0,
            neg: sign1,
            shift: 0,
            chk: DualCheck::new(exp_t_w0),
        };

        let q_opt = if let Some((qq_limbs, qq_lw0)) = raw.q {
            let exp_q_lw0 = mod61_mul(left_q.limbs_w0(), q2_w0);
            if qq_lw0 != exp_q_lw0 {
                self.telemetry.record_retry(
                    crate::par::current_core_id(),
                    slice_page_addr(&qq_limbs),
                    None,
                );
                return None;
            }
            let mut q_bn = BigNum::from_limbs_with_w0(qq_limbs, false, left_q.shift, qq_lw0);
            q_bn.strip_zero_bits_par(self.sched, pw);
            Some(q_bn)
        } else {
            None
        };

        let p_opt = if let Some((pp_limbs, pp_lw0)) = raw.p {
            let exp_p_lw0 = mod61_mul(right_p.limbs_w0(), left_p.limbs_w0());
            if pp_lw0 != exp_p_lw0 {
                self.telemetry.record_retry(
                    crate::par::current_core_id(),
                    slice_page_addr(&pp_limbs),
                    None,
                );
                return None;
            }
            Some(BigNum::from_limbs_with_w0(
                pp_limbs,
                left_p.neg ^ right_p.neg,
                0,
                pp_lw0,
            ))
        } else {
            None
        };

        Some((t_bn, q_opt, p_opt))
    }

    /// Fast 5-transform `(a1 * b, a2 * b)` sharing `fwd(b)` inside L2/L3 without allocating cached grids.
    pub fn try_mul_pair_shared_b(
        &self,
        method: &MulMethod,
        par_workers: usize,
        ram_transform_allocation: u64,
        a1: &BigNum,
        a2: &BigNum,
        b: &BigNum,
    ) -> Option<(BigNum, BigNum)> {
        if self.fault_hook.is_some() || a1.is_zero() || a2.is_zero() || b.is_zero() {
            return None;
        }
        let out1_limbs = a1.limbs.len() + b.limbs.len() + 2;
        let out2_limbs = a2.limbs.len() + b.limbs.len() + 2;
        let ((l1, lw0_1), (l2, lw0_2)) = match *method {
            MulMethod::Fft {
                n_complex,
                coeff_bits,
            } => fft_mul_pair_shared_b(
                self.kernels,
                self.fft_cache,
                n_complex,
                coeff_bits,
                self.fft_err_bound,
                &a1.limbs,
                out1_limbs,
                &a2.limbs,
                out2_limbs,
                &b.limbs,
            )?,
            MulMethod::Ntt(mut spec) => {
                spec.par_workers = par_workers.max(1);
                ntt_mul_pair_shared_b(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    spec,
                    ram_transform_allocation,
                    &a1.limbs,
                    out1_limbs,
                    &a2.limbs,
                    out2_limbs,
                    &b.limbs,
                )?
            }
            _ => return None,
        };

        let b_lw0 = b.limbs_w0();
        let exp1 = mod61_mul(a1.limbs_w0(), b_lw0);
        let exp2 = mod61_mul(a2.limbs_w0(), b_lw0);
        if lw0_1 != exp1 || lw0_2 != exp2 {
            let bad_page = if lw0_1 != exp1 {
                slice_page_addr(&l1)
            } else {
                slice_page_addr(&l2)
            };
            self.telemetry
                .record_retry(crate::par::current_core_id(), bad_page, None);
            crate::limb::put_limb_buf(l1);
            crate::limb::put_limb_buf(l2);
            return None;
        }
        let bn1 = BigNum::from_limbs_with_w0(l1, a1.neg ^ b.neg, a1.shift + b.shift, lw0_1);
        let bn2 = BigNum::from_limbs_with_w0(l2, a2.neg ^ b.neg, a2.shift + b.shift, lw0_2);
        Some((bn1, bn2))
    }

    /// Zero-copy slice version of `try_mul_pair_shared_b` (`(a1 * b, a2 * b)` sharing `fwd(b)`).
    pub fn try_mul_slices_pair_shared_b(
        &self,
        method: &MulMethod,
        par_workers: usize,
        ram_transform_allocation: u64,
        a1_limbs: &[u64],
        a2_limbs: &[u64],
        b_limbs: &[u64],
    ) -> Option<(LimbVec, LimbVec)> {
        self.try_mul_slices_pair_shared_b_with_w0(
            method,
            par_workers,
            ram_transform_allocation,
            a1_limbs,
            None,
            a2_limbs,
            b_limbs,
            None,
        )
    }

    /// Zero-copy slice `(a1 * b, a2 * b)` with optional precomputed `(a1_w0, b_w0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_slices_pair_shared_b_with_w0(
        &self,
        method: &MulMethod,
        par_workers: usize,
        ram_transform_allocation: u64,
        a1_limbs: &[u64],
        a1_w0_opt: Option<u64>,
        a2_limbs: &[u64],
        b_limbs: &[u64],
        b_w0_opt: Option<u64>,
    ) -> Option<(LimbVec, LimbVec)> {
        if self.fault_hook.is_some()
            || a1_limbs.is_empty()
            || a2_limbs.is_empty()
            || b_limbs.is_empty()
        {
            return None;
        }
        let pw = par_workers.max(1);
        let out1_limbs = a1_limbs.len() + b_limbs.len() + 2;
        let out2_limbs = a2_limbs.len() + b_limbs.len() + 2;
        let ((mut l1, lw0_1), (mut l2, lw0_2)) = match *method {
            MulMethod::Fft {
                n_complex,
                coeff_bits,
            } => fft_mul_pair_shared_b(
                self.kernels,
                self.fft_cache,
                n_complex,
                coeff_bits,
                self.fft_err_bound,
                a1_limbs,
                out1_limbs,
                a2_limbs,
                out2_limbs,
                b_limbs,
            )?,
            MulMethod::Ntt(mut spec) => {
                spec.par_workers = pw;
                ntt_mul_pair_shared_b(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    spec,
                    ram_transform_allocation,
                    a1_limbs,
                    out1_limbs,
                    a2_limbs,
                    out2_limbs,
                    b_limbs,
                )?
            }
            _ => return None,
        };

        let b_lw0 = b_w0_opt
            .unwrap_or_else(|| compute_limbs_w0_par(self.kernels, self.sched, b_limbs, pw));
        let a1_lw0 = a1_w0_opt
            .unwrap_or_else(|| compute_limbs_w0_par(self.kernels, self.sched, a1_limbs, pw));
        let exp1 = mod61_mul(a1_lw0, b_lw0);
        let exp2 = mod61_mul(
            compute_limbs_w0_par(self.kernels, self.sched, a2_limbs, pw),
            b_lw0,
        );
        if lw0_1 != exp1 || lw0_2 != exp2 {
            let bad_page = if lw0_1 != exp1 {
                slice_page_addr(&l1)
            } else {
                slice_page_addr(&l2)
            };
            self.telemetry
                .record_retry(crate::par::current_core_id(), bad_page, None);
            crate::limb::put_limb_buf(l1);
            crate::limb::put_limb_buf(l2);
            return None;
        }
        trim_limbs(&mut l1);
        trim_limbs(&mut l2);
        Some((l1, l2))
    }

    /// Zero-copy slice whole product (`a_limbs * b_limbs`) streaming in L2/L3 without cached grids.
    pub fn try_mul_slices(
        &self,
        method: &MulMethod,
        par_workers: usize,
        a_limbs: &[u64],
        b_limbs: &[u64],
    ) -> Option<LimbVec> {
        self.try_mul_slices_with_w0(method, par_workers, a_limbs, None, b_limbs, None)
    }

    /// Zero-copy slice whole product (`a_limbs * b_limbs`) with optional precomputed `(a_w0, b_w0)`.
    pub fn try_mul_slices_with_w0(
        &self,
        method: &MulMethod,
        par_workers: usize,
        a_limbs: &[u64],
        a_w0_opt: Option<u64>,
        b_limbs: &[u64],
        b_w0_opt: Option<u64>,
    ) -> Option<LimbVec> {
        if self.fault_hook.is_some()
            || a_limbs.is_empty()
            || b_limbs.is_empty()
            || matches!(method, MulMethod::Ntt(s) if s.out_of_core)
        {
            return None;
        }
        let pw = par_workers.max(1);
        let mut m = method.clone();
        if let MulMethod::Ntt(ref mut s) = m {
            s.par_workers = pw;
        }
        let (mut prod_limbs, emitted_w0, fft_err) =
            self.run_raw_whole(self.kernels, &m, a_limbs, b_limbs).ok()?;
        if matches!(m, MulMethod::Fft { .. }) && !(fft_err <= self.fft_err_bound) {
            crate::limb::put_limb_buf(prod_limbs);
            return None;
        }
        let a_w0 =
            a_w0_opt.unwrap_or_else(|| compute_limbs_w0_par(self.kernels, self.sched, a_limbs, pw));
        let b_w0 =
            b_w0_opt.unwrap_or_else(|| compute_limbs_w0_par(self.kernels, self.sched, b_limbs, pw));
        let exp_w0 = mod61_mul(a_w0, b_w0);
        if emitted_w0 != exp_w0 {
            self.telemetry.record_retry(
                crate::par::current_core_id(),
                slice_page_addr(&prod_limbs),
                None,
            );
            crate::limb::put_limb_buf(prod_limbs);
            return None;
        }
        trim_limbs(&mut prod_limbs);
        Some(prod_limbs)
    }
}

/// RAII handle for a `BigNum` (or raw `LimbVec` fraction) parked in an `ExtentDevice` of `Store`
/// until needed (`DESIGN.md` Section 6 & 10). Automatically frees its extent and decrements
/// `store.parked_live_bytes()` on `Drop` across both normal unparking and Rung-3 rollbacks.
pub struct ParkedBigNum<'a> {
    store: &'a Store,
    ext: Option<crate::store::ExtentHandle>,
    payload_bytes: u64,
    pub limb_len: usize,
    pub top_limb_bits: u32,
    pub neg: bool,
    pub shift: u64,
    pub chk: DualCheck,
}

impl<'a> Drop for ParkedBigNum<'a> {
    fn drop(&mut self) {
        if let Some(h) = self.ext.take() {
            self.store.free(h);
            self.store.note_parked_free(self.payload_bytes);
        }
    }
}

/// Reads a stretch of a parked number from its low end up, as many limbs at a time as its caller
/// asks for. Two batches are on their way while the workers unpack the one before them, from one
/// call to the next as well, so the device always has the next one at hand.
pub(crate) struct LimbReader<'r> {
    parked: &'r ParkedBigNum<'r>,
    kernels: &'r Kernels,
    sched: &'r Scheduler,
    par_workers: usize,
    telemetry: &'r Telemetry,
    /// The next limb to hand out and the end of the stretch.
    at: usize,
    end: usize,
    /// The pieces of a batch, the next piece to ask for and the one to stop before.
    batch_pieces: u64,
    next_piece: u64,
    end_piece: u64,
    /// Whether the loader reads ahead, and the batches on their way, the oldest first.
    look_ahead: bool,
    ahead: VecDeque<crate::store::BatchHandle<'r>>,
    /// The batch that holds the next limb, once it has come, and the buffer of the one before it.
    hand: Option<(SlotBatchPlan, AlignedSlotBuf)>,
    idle: AlignedSlotBuf,
}

impl<'r> LimbReader<'r> {
    pub(crate) fn new(
        parked: &'r ParkedBigNum<'r>,
        start_limb: usize,
        limbs: usize,
        kernels: &'r Kernels,
        sched: &'r Scheduler,
        par_workers: usize,
        telemetry: &'r Telemetry,
    ) -> Result<Self, StoreError> {
        let mut r = Self {
            parked,
            kernels,
            sched,
            par_workers,
            telemetry,
            at: 0,
            end: 0,
            batch_pieces: 1,
            next_piece: 0,
            end_piece: 0,
            look_ahead: false,
            ahead: VecDeque::new(),
            hand: None,
            idle: AlignedSlotBuf::none(),
        };
        let end = start_limb.saturating_add(limbs).min(parked.limb_len);
        let Some(ext) = parked.ext.filter(|_| start_limb < end) else {
            return Ok(r);
        };
        let dev = &parked.store.devices[ext.device_idx];
        let (live_now, _, cap_now) = crate::arena::active_arenas_live_and_cap();
        let batch_bytes = if cap_now > 0
            && (cap_now < 1536 * 1024 * 1024 || cap_now.saturating_sub(live_now) < 128 * 1024 * 1024)
        {
            4 * 1024 * 1024
        } else {
            8 * 1024 * 1024
        };
        (r.at, r.end) = (start_limb, end);
        r.batch_pieces = (batch_bytes / (dev.piece_slot_bytes as usize).max(1)).clamp(1, 256) as u64;
        r.next_piece = (start_limb / dev.piece_limbs) as u64;
        r.end_piece = (end.div_ceil(dev.piece_limbs) as u64).min(ext.num_pieces);
        r.look_ahead = parked.store.has_loader()
            && r.end_piece - r.next_piece > r.batch_pieces
            && (cap_now == 0 || cap_now >= 768 * 1024 * 1024);
        if r.look_ahead {
            r.ask(AlignedSlotBuf::none())?;
            r.ask(AlignedSlotBuf::none())?;
        }
        Ok(r)
    }

    /// The next batch to ask the device for.
    fn plan_next(&mut self) -> Result<Option<SlotBatchPlan>, StoreError> {
        let Some(ext) = self.parked.ext.filter(|_| self.next_piece < self.end_piece) else {
            return Ok(None);
        };
        let range = [ExtentRange {
            piece_start: self.next_piece,
            piece_count: (self.end_piece - self.next_piece).min(self.batch_pieces),
            host_limb_offset: 0,
        }];
        let plan = self.parked.store.devices[ext.device_idx].plan_slot_batch(&ext, &range)?;
        self.next_piece += range[0].piece_count;
        Ok(Some(plan))
    }

    /// Hand the loader the next batch, where there is one, to be read into `buf`.
    fn ask(&mut self, mut buf: AlignedSlotBuf) -> Result<(), StoreError> {
        if let Some(plan) = self.plan_next()? {
            buf.ensure_capacity(plan.required_buf_bytes);
            self.ahead.push_back(self.parked.store.hand_read(plan, buf, self.telemetry));
        }
        Ok(())
    }

    /// The batch that holds the next limb.
    fn bring(&mut self) -> Result<(SlotBatchPlan, AlignedSlotBuf), StoreError> {
        if let Some(batch) = self.hand.take() {
            return Ok(batch);
        }
        if let Some(first) = self.ahead.pop_front() {
            return first.wait();
        }
        let plan = self.plan_next()?.ok_or(StoreError::IoFailed)?;
        let mut buf = std::mem::replace(&mut self.idle, AlignedSlotBuf::none());
        buf.ensure_capacity(plan.required_buf_bytes);
        let store = self.parked.store;
        store.devices[plan.extent.device_idx].read_planned_slots(
            &plan,
            &mut buf,
            self.telemetry,
            &store.bytes_moved,
        )?;
        Ok((plan, buf))
    }

    /// Fill `dst` with the next limbs. Returns how many there were: less than `dst` holds only at
    /// the end of the stretch.
    pub(crate) fn read(&mut self, dst: &mut [u64]) -> Result<usize, StoreError> {
        let n = dst.len().min(self.end - self.at);
        let mut done = 0usize;
        while done < n {
            let (plan, mut buf) = self.bring()?;
            let batch_end = plan
                .pieces
                .last()
                .map_or(0, |pe| (pe.piece_id as usize + 1) * plan.piece_limbs)
                .min(self.end);
            let to = batch_end.min(self.at + (n - done));
            self.unpack(&plan, &mut buf, to, &mut dst[done..(done + to - self.at)])?;
            done += to - self.at;
            self.at = to;
            if to < batch_end {
                self.hand = Some((plan, buf));
            } else if self.look_ahead {
                self.ask(buf)?;
            } else {
                self.idle = buf;
            }
        }
        Ok(n)
    }

    /// Check the pieces of a batch that hold the limbs from the next one up to `to`, and copy
    /// these into `dst`.
    fn unpack(
        &self,
        plan: &SlotBatchPlan,
        buf: &mut AlignedSlotBuf,
        to: usize,
        dst: &mut [u64],
    ) -> Result<(), StoreError> {
        let store = self.parked.store;
        let dev = &store.devices[plan.extent.device_idx];
        let (from, p_limbs, slot) = (self.at, plan.piece_limbs, plan.piece_slot_bytes);
        let first = from / p_limbs - plan.pieces[0].piece_id as usize;
        let n_pieces = to.div_ceil(p_limbs) - from / p_limbs;
        let raw_addr = buf.as_mut_ptr() as usize;
        let dst_addr = dst.as_mut_ptr() as usize;
        let first_err: std::sync::Mutex<Option<StoreError>> = std::sync::Mutex::new(None);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let unpack_piece = |i: usize| {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            let pe = &plan.pieces[first + i];
            let slot_mut = unsafe {
                std::slice::from_raw_parts_mut((raw_addr + pe.buf_byte_off) as *mut u8, slot)
            };
            if let Err(e) = dev.scrub_or_repair_slot_in_place(
                &plan.extent,
                pe.piece_id,
                slot_mut,
                self.kernels,
                self.telemetry,
                &store.bytes_moved,
                false,
            ) {
                failed.store(true, Ordering::Relaxed);
                first_err.lock().unwrap().get_or_insert(e);
                return;
            }
            let piece_lo = (pe.piece_id as usize) * p_limbs;
            let (lo, hi) = (piece_lo.max(from), (piece_lo + p_limbs).min(to));
            unsafe {
                copy_slot_bytes_to_u64(
                    slot_mut.as_ptr().add((lo - piece_lo) * 8),
                    (dst_addr as *mut u64).add(lo - from),
                    hi - lo,
                );
            }
        };
        if self.par_workers > 1 && n_pieces >= 4 {
            self.sched.par_for_leaf_max(n_pieces, 1, self.par_workers, unpack_piece);
        } else {
            (0..n_pieces).for_each(unpack_piece);
        }
        match first_err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Limbs a loop over a stored number takes at a time.
const WINDOW_LIMBS: usize = 4 * 1024 * 1024 / 8;

/// A buffer for a window of a number of `limbs` limbs.
fn window_buf(limbs: usize) -> Vec<u64, crate::arena::TransformsAlloc> {
    let len = limbs.clamp(1, WINDOW_LIMBS);
    let mut buf = Vec::with_capacity_in(len, crate::arena::TransformsAlloc);
    buf.resize(len, 0);
    buf
}

/// A number moved by any number of bits and handed out from its low end up, a window of limbs at
/// a time, with zeros below and above it.
struct ShiftedReader<'r> {
    from: LimbsFrom<'r>,
    /// Zero limbs to hand out before the number begins.
    zeros: usize,
    /// How far each limb moves up, and the bits that come into the next one from below.
    bits: u32,
    carry: u64,
    sched: &'r Scheduler,
    par_workers: usize,
}

enum LimbsFrom<'r> {
    Ram(&'r [u64]),
    Store(LimbReader<'r>),
}

impl<'r> ShiftedReader<'r> {
    /// The `limbs` limbs that begin at bit `from_bit` of `src`.
    fn new(
        src: crate::ntt::CompactLimbSource<'r>,
        from_bit: i64,
        limbs: usize,
        kernels: &'r Kernels,
        sched: &'r Scheduler,
        par_workers: usize,
    ) -> Result<Self, StoreError> {
        let skip = from_bit.max(0) as usize / 64;
        let zeros = from_bit.min(0).unsigned_abs() as usize / 64;
        let bits = from_bit.wrapping_neg().rem_euclid(64) as u32;
        // Moved down within a limb, the first one starts with the high bits of limb `skip`.
        let begins_within = from_bit > 0 && bits > 0;
        let need = limbs.saturating_sub(zeros) + usize::from(begins_within);
        let from = match src {
            crate::ntt::CompactLimbSource::InRam(s) => LimbsFrom::Ram(&s[skip.min(s.len())..]),
            stored => {
                let (parked, base, len, telemetry) = stored.as_store_slice().unwrap();
                LimbsFrom::Store(LimbReader::new(
                    parked,
                    base + skip,
                    need.min(len.saturating_sub(skip)),
                    kernels,
                    sched,
                    par_workers,
                    telemetry,
                )?)
            }
        };
        let mut reader = Self {
            from,
            zeros,
            bits,
            carry: 0,
            sched,
            par_workers,
        };
        if begins_within {
            let mut low = [0u64; 1];
            reader.fill(&mut low)?;
            reader.carry = low[0] >> (64 - bits);
        }
        Ok(reader)
    }

    /// The number's next limbs as they are, and zeros after its end.
    fn fill(&mut self, dst: &mut [u64]) -> Result<(), StoreError> {
        let n = match &mut self.from {
            LimbsFrom::Ram(s) => {
                let (now, rest) = s.split_at(dst.len().min(s.len()));
                copy_par(self.sched, &mut dst[..now.len()], now, self.par_workers);
                *s = rest;
                now.len()
            }
            LimbsFrom::Store(r) => r.read(dst)?,
        };
        dst[n..].fill(0);
        Ok(())
    }

    /// The next window.
    fn next(&mut self, window: &mut [u64]) -> Result<(), StoreError> {
        let z = self.zeros.min(window.len());
        self.zeros -= z;
        window[..z].fill(0);
        let part = &mut window[z..];
        self.fill(part)?;
        if self.bits > 0 && !part.is_empty() {
            self.carry =
                shl_in_place_par(self.sched, part, self.bits, self.carry, self.par_workers);
        }
        Ok(())
    }
}

/// Copy `src` to `dst`, shared among the workers where it is long.
fn copy_par(sched: &Scheduler, dst: &mut [u64], src: &[u64], par_workers: usize) {
    const PART: usize = 16_384;
    let dst_addr = dst.as_mut_ptr() as usize;
    sched.par_for_leaf_max(src.len().div_ceil(PART), 1, par_workers, |i| {
        let part = &src[(i * PART)..((i + 1) * PART).min(src.len())];
        unsafe {
            std::ptr::copy_nonoverlapping(
                part.as_ptr(),
                (dst_addr as *mut u64).add(i * PART),
                part.len(),
            );
        }
    });
}

/// Borrowed handle to a live number either in RAM or parked in `Store` so checkpointing can
/// stream parked extents directly without unparking into RAM or cloning onto the system heap.
#[derive(Copy, Clone)]
pub enum CheckpointVal<'a> {
    Ram(&'a BigNum),
    Parked(&'a ParkedBigNum<'a>),
    RawLimbs {
        limbs: &'a [u64],
        neg: bool,
        shift: u64,
        w0: u64,
    },
}

/// Bounded-memory sequential reader over a `ParkedBigNum` that streams pieces from `Store`
/// without unparking the whole number into RAM.
pub struct ParkedLimbReader<'a> {
    parked: &'a ParkedBigNum<'a>,
    cursor: usize,
    buf: Vec<u64>,
    buf_start: usize,
    buf_len: usize,
}

impl<'a> ParkedLimbReader<'a> {
    #[inline]
    pub fn remaining(&self) -> usize {
        self.parked.limb_len.saturating_sub(self.cursor)
    }

    pub fn read_into(
        &mut self,
        mut dst: &mut [u64],
        kernels: &Kernels,
        telemetry: &Telemetry,
    ) -> Result<usize, crate::store::StoreError> {
        let mut total = 0usize;
        while !dst.is_empty() && self.cursor < self.parked.limb_len {
            if self.cursor < self.buf_start || self.cursor >= self.buf_start + self.buf_len {
                let chunk_limbs = if let Some(ext) = self.parked.ext {
                    let dev = &self.parked.store.devices[ext.device_idx];
                    let p_limbs = dev.piece_limbs.max(1);
                    let max_p = ((2 * 1024 * 1024) / (p_limbs * 8).max(1)).clamp(1, 64);
                    let aligned_start = (self.cursor / p_limbs) * p_limbs;
                    self.buf_start = aligned_start;
                    (max_p * p_limbs).min(self.parked.limb_len.saturating_sub(aligned_start))
                } else {
                    0
                };
                if chunk_limbs == 0 {
                    break;
                }
                if self.buf.len() < chunk_limbs {
                    self.buf.resize(chunk_limbs, 0);
                }
                let got = self.parked.read_limb_range(
                    self.buf_start,
                    &mut self.buf[..chunk_limbs],
                    kernels,
                    telemetry,
                )?;
                self.buf_len = got;
                if self.cursor >= self.buf_start + self.buf_len {
                    break;
                }
            }
            let off = self.cursor - self.buf_start;
            let avail = self.buf_len - off;
            let take = dst.len().min(avail);
            dst[..take].copy_from_slice(&self.buf[off..(off + take)]);
            self.cursor += take;
            total += take;
            dst = &mut dst[take..];
        }
        Ok(total)
    }
}

pub struct PreparedParkWrite<'a> {
    pub parked: ParkedBigNum<'a>,
    plan: Option<crate::store::SlotBatchPlan>,
    slot_buf: Option<crate::store::AlignedSlotBuf>,
}

impl<'a> PreparedParkWrite<'a> {
    /// Pack `bn` + 3 piece check words into an `AlignedSlotBuf` and immediately return `bn`'s
    /// `LimbVec` to `NumbersAlloc` so `execute_write` can stream the slots to `Store` on the
    /// `Loader` thread beside compute work (`Ok(None)` iff `ctx.store.is_none()` or `OutOfSpace`).
    pub fn prepare_bignum(
        ctx: &MulCtx<'a>,
        point_id: u64,
        bn: &mut BigNum,
        max_workers: usize,
    ) -> Result<Option<Self>, MulError> {
        let Some(st) = ctx.store else {
            return Ok(None);
        };
        if bn.is_zero() {
            return Ok(Some(Self {
                parked: ParkedBigNum {
                    store: st,
                    ext: None,
                    payload_bytes: 0,
                    limb_len: 0,
                    top_limb_bits: 0,
                    neg: false,
                    shift: 0,
                    chk: bn.chk,
                },
                plan: None,
                slot_buf: None,
            }));
        }
        if !bn.verify_at_rest_par(ctx.kernels, ctx.sched, max_workers, ctx.telemetry) {
            ctx.telemetry.record_failure(
                crate::par::current_core_id(),
                slice_page_addr(&bn.limbs),
                None,
            );
            return Err(MulError::NeedRollback(point_id));
        }
        let limb_len = bn.limbs.len();
        let top_bits = 64 - bn.limbs[limb_len - 1].leading_zeros();
        let neg = bn.neg;
        let shift = bn.shift;
        let chk = bn.chk;

        let Some((ext, payload_bytes, plan, slot_buf)) =
            pack_limbs_for_park(ctx, st, point_id, &bn.limbs, max_workers)?
        else {
            return Ok(None);
        };
        let old_limbs = crate::limb::take_limb_vec(&mut bn.limbs);
        crate::limb::put_limb_buf(old_limbs);
        *bn = BigNum::zero();

        Ok(Some(Self {
            parked: ParkedBigNum {
                store: st,
                ext: Some(ext),
                payload_bytes,
                limb_len,
                top_limb_bits: top_bits,
                neg,
                shift,
                chk,
            },
            plan: Some(plan),
            slot_buf: Some(slot_buf),
        }))
    }

    /// Variant for raw fixed-point `LimbVec` (preserving exact `limbs.len()` including any top
    /// zero limbs, e.g. `x_right` in `radix`). Consumes and frees `limbs` to `NumbersAlloc` iff
    /// parking succeeds; returns `Err(limbs)` unchanged if `ctx.store.is_none()` or `OutOfSpace`.
    pub fn prepare_raw_limbs(
        ctx: &MulCtx<'a>,
        point_id: u64,
        limbs: LimbVec,
        max_workers: usize,
    ) -> Result<Result<Self, LimbVec>, MulError> {
        let Some(st) = ctx.store else {
            return Ok(Err(limbs));
        };
        let limb_len = limbs.len();
        if limb_len == 0 {
            crate::limb::put_limb_buf(limbs);
            return Ok(Ok(Self {
                parked: ParkedBigNum {
                    store: st,
                    ext: None,
                    payload_bytes: 0,
                    limb_len: 0,
                    top_limb_bits: 0,
                    neg: false,
                    shift: 0,
                    chk: DualCheck::new(0),
                },
                plan: None,
                slot_buf: None,
            }));
        }
        let w0 = compute_limbs_w0_par(ctx.kernels, ctx.sched, &limbs, max_workers);
        let top_bits = 64 - limbs[limb_len - 1].leading_zeros();
        let Some((ext, payload_bytes, plan, slot_buf)) =
            pack_limbs_for_park(ctx, st, point_id, &limbs, max_workers)?
        else {
            return Ok(Err(limbs));
        };
        crate::limb::put_limb_buf(limbs);
        Ok(Ok(Self {
            parked: ParkedBigNum {
                store: st,
                ext: Some(ext),
                payload_bytes,
                limb_len,
                top_limb_bits: top_bits,
                neg: false,
                shift: 0,
                chk: DualCheck::new(w0),
            },
            plan: Some(plan),
            slot_buf: Some(slot_buf),
        }))
    }

    /// Split into `(ParkedBigNum, PreparedWriteJob)` so the caller can store `ParkedBigNum` in its
    /// tree/state while moving `PreparedWriteJob` onto the `Loader` thread (`submit_loader_scoped`).
    pub fn split_write_job(mut self) -> (ParkedBigNum<'a>, PreparedWriteJob) {
        let job = PreparedWriteJob {
            plan: self.plan.take(),
            slot_buf: self.slot_buf.take(),
        };
        (self.parked, job)
    }
}

pub struct PreparedWriteJob {
    plan: Option<crate::store::SlotBatchPlan>,
    slot_buf: Option<crate::store::AlignedSlotBuf>,
}

impl PreparedWriteJob {
    /// Bytes of memory that the packed slots hold until they are written.
    pub fn held_bytes(&self) -> u64 {
        self.slot_buf.as_ref().map_or(0, |b| b.byte_capacity() as u64)
    }

    pub fn execute(mut self, st: &Store) -> Result<(), crate::store::StoreError> {
        if let (Some(plan), Some(sbuf)) = (self.plan.take(), self.slot_buf.take()) {
            st.devices[plan.extent.device_idx].write_planned_slots(&plan, &sbuf, &st.bytes_moved)?;
        }
        Ok(())
    }
}

pub struct ParkedReadStage {
    plan: Option<crate::store::SlotBatchPlan>,
    slot_buf: Option<crate::store::AlignedSlotBuf>,
}

impl ParkedReadStage {
    pub fn execute_read(
        &mut self,
        st: &Store,
        telemetry: &Telemetry,
    ) -> Result<(), crate::store::StoreError> {
        if let (Some(plan), Some(sbuf)) = (self.plan.as_ref(), self.slot_buf.as_mut()) {
            st.devices[plan.extent.device_idx].read_planned_slots(
                plan,
                sbuf,
                telemetry,
                &st.bytes_moved,
            )?;
        }
        Ok(())
    }
    pub fn execute_read_owned(
        mut self,
        st: &Store,
        telemetry: &Telemetry,
    ) -> Result<Self, crate::store::StoreError> {
        self.execute_read(st, telemetry)?;
        Ok(self)
    }
}

impl<'a> ParkedBigNum<'a> {
    #[inline]
    pub fn body_bits(&self) -> u64 {
        if self.limb_len == 0 {
            0
        } else {
            ((self.limb_len - 1) as u64) * 64 + (self.top_limb_bits as u64)
        }
    }

    #[inline]
    pub fn extent_handle(&self) -> Option<crate::store::ExtentHandle> {
        self.ext
    }

    #[inline]
    pub fn store(&self) -> &'a Store {
        self.store
    }

    /// Wrap a compact product extent streamed directly to `Store` by
    /// `ntt::ntt_combine_and_inverse_to_store` as a managed `ParkedBigNum`, accounting for its
    /// parked bytes in `Store`.
    pub fn from_stored_product(
        store: &'a Store,
        sp: crate::ntt::StoredProductLimbs,
        neg: bool,
        shift: u64,
        whole_w0: u64,
    ) -> Self {
        if sp.extent.is_some() && sp.payload_bytes > 0 {
            store.note_parked_alloc(sp.payload_bytes);
        }
        Self {
            store,
            ext: sp.extent,
            payload_bytes: sp.payload_bytes,
            limb_len: sp.limb_len,
            top_limb_bits: sp.top_limb_bits,
            neg: if sp.limb_len == 0 { false } else { neg },
            shift: if sp.limb_len == 0 { 0 } else { shift },
            chk: DualCheck::new(whole_w0),
        }
    }

    /// Read a contiguous range of limbs `[start_limb .. start_limb + dst.len())` directly from
    /// `Store` without unparking the whole number into RAM, scrubbing every piece via its 3 check
    /// words (Rung 1/2). Returns the number of limbs actually read (`<= self.limb_len - start_limb`).
    pub fn read_limb_range(
        &self,
        start_limb: usize,
        dst: &mut [u64],
        kernels: &Kernels,
        telemetry: &Telemetry,
    ) -> Result<usize, crate::store::StoreError> {
        let avail = self.limb_len.saturating_sub(start_limb);
        let to_read = dst.len().min(avail);
        if to_read == 0 {
            return Ok(0);
        }
        let Some(ext) = self.ext else {
            return Ok(0);
        };
        let dev = &self.store.devices[ext.device_idx];
        let p_limbs = dev.piece_limbs.max(1);
        let slot = dev.piece_slot_bytes as usize;
        let max_batch_pieces = ((4 * 1024 * 1024) / slot.max(1)).clamp(1, 256) as u64;

        let first_piece = (start_limb / p_limbs) as u64;
        let end_limb = start_limb + to_read;
        let last_piece_excl = (end_limb.div_ceil(p_limbs) as u64).min(ext.num_pieces);

        let mut p_cur = first_piece;
        while p_cur < last_piece_excl {
            let p_cnt = (last_piece_excl - p_cur).min(max_batch_pieces);
            let range = [crate::store::ExtentRange {
                piece_start: p_cur,
                piece_count: p_cnt,
                host_limb_offset: 0,
            }];
            let plan = dev.plan_slot_batch(&ext, &range)?;
            let mut slot_buf = crate::store::AlignedSlotBuf::new_uninit(plan.required_buf_bytes);
            dev.read_planned_slots(&plan, &mut slot_buf, telemetry, &self.store.bytes_moved)?;
            let raw_bytes = unsafe { slot_buf.as_import_slice_mut() };
            for pe in &plan.pieces {
                let slot_mut = &mut raw_bytes[pe.buf_byte_off..(pe.buf_byte_off + slot)];
                dev.scrub_or_repair_slot_in_place(
                    &ext,
                    pe.piece_id,
                    slot_mut,
                    kernels,
                    telemetry,
                    &self.store.bytes_moved,
                    false,
                )?;
                let piece_limb_lo = (pe.piece_id as usize) * p_limbs;
                let piece_limb_hi = (piece_limb_lo + p_limbs).min(self.limb_len);
                let ov_lo = piece_limb_lo.max(start_limb);
                let ov_hi = piece_limb_hi.min(end_limb);
                if ov_lo < ov_hi {
                    let src_off_limbs = ov_lo - piece_limb_lo;
                    let dst_off_limbs = ov_lo - start_limb;
                    let cnt = ov_hi - ov_lo;
                    unsafe {
                        copy_slot_bytes_to_u64(
                            slot_mut.as_ptr().add(src_off_limbs * 8),
                            dst.as_mut_ptr().add(dst_off_limbs),
                            cnt,
                        );
                    }
                }
            }
            p_cur += p_cnt;
        }
        Ok(to_read)
    }

    /// Read `dst.len()` limbs from `start_limb` on, in batches that the workers check and unpack
    /// side by side while the next ones are on their way. Returns how many limbs there were.
    pub fn read_limb_range_par(
        &self,
        start_limb: usize,
        dst: &mut [u64],
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<usize, crate::store::StoreError> {
        LimbReader::new(self, start_limb, dst.len(), kernels, sched, par_workers, telemetry)?
            .read(dst)
    }

    /// Read many monotonic `(limb_lo, dst_off, len)` spans in coalesced DMA batches (up to
    /// `max_batch_bytes` per batch) with parallel per-piece scrubbing and cache-hot unpack into
    /// disjoint slices of `dst`. Eliminates per-row Store round-trips during Sweep 1 column strips.
    #[allow(clippy::too_many_arguments)]
    pub fn read_limb_spans_par(
        &self,
        spans: &[(usize, usize, usize)],
        dst: &mut [u64],
        max_batch_bytes: usize,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<(), crate::store::StoreError> {
        let Some(ext) = self.ext else {
            return Ok(());
        };
        let dev = &self.store.devices[ext.device_idx];
        let p_limbs = dev.piece_limbs.max(1);
        let slot = dev.piece_slot_bytes as usize;
        let max_batch_pieces =
            (max_batch_bytes.clamp(slot.max(4096), 32 * 1024 * 1024) / slot.max(1)).clamp(1, 512)
                as u64;

        let mut nz_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(spans.len());
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for &(l_lo, dst_off, len) in spans {
            if len == 0 || l_lo >= self.limb_len {
                continue;
            }
            let eff_len = len.min(self.limb_len - l_lo);
            if eff_len == 0 {
                continue;
            }
            nz_spans.push((l_lo, dst_off, eff_len));
            let p0 = (l_lo / p_limbs) as u64;
            let p1 = ((l_lo + eff_len).div_ceil(p_limbs) as u64).min(ext.num_pieces);
            if p0 >= p1 {
                continue;
            }
            if let Some(last) = runs.last_mut()
                && p0 <= last.0 + last.1
            {
                let new_end = (last.0 + last.1).max(p1);
                last.1 = new_end - last.0;
            } else {
                runs.push((p0, p1 - p0));
            }
        }
        if runs.is_empty() {
            return Ok(());
        }

        let total_pieces: u64 = runs.iter().map(|&(_, c)| c).sum();
        let init_pieces = total_pieces.min(max_batch_pieces).max(1) as usize;
        let mut slot_buf =
            crate::store::AlignedSlotBuf::new_uninit(dev.upper_slot_buf_bytes(init_pieces));
        let dst_addr = dst.as_mut_ptr() as usize;
        let limb_len = self.limb_len;

        let mut r_idx = 0usize;
        let mut r_off = 0u64;
        let mut batch_ranges: Vec<crate::store::ExtentRange> = Vec::new();
        while r_idx < runs.len() {
            batch_ranges.clear();
            let mut batch_p = 0u64;
            while r_idx < runs.len() && batch_p < max_batch_pieces {
                let (p_start, p_cnt) = runs[r_idx];
                let rem = p_cnt - r_off;
                let take = rem.min(max_batch_pieces - batch_p);
                batch_ranges.push(crate::store::ExtentRange {
                    piece_start: p_start + r_off,
                    piece_count: take,
                    host_limb_offset: 0,
                });
                batch_p += take;
                r_off += take;
                if r_off >= p_cnt {
                    r_idx += 1;
                    r_off = 0;
                }
            }
            let plan = dev.plan_slot_batch(&ext, &batch_ranges)?;
            slot_buf.ensure_capacity(plan.required_buf_bytes);
            dev.read_planned_slots(&plan, &mut slot_buf, telemetry, &self.store.bytes_moved)?;
            let raw_addr = slot_buf.as_mut_ptr() as usize;
            let n_pieces = plan.pieces.len();
            let err_flag = std::sync::atomic::AtomicBool::new(false);
            let first_err: std::sync::Mutex<Option<crate::store::StoreError>> =
                std::sync::Mutex::new(None);
            let nz_ref = nz_spans.as_slice();
            let process_piece = |i: usize| {
                if err_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let pe = &plan.pieces[i];
                let slot_mut = unsafe {
                    std::slice::from_raw_parts_mut((raw_addr + pe.buf_byte_off) as *mut u8, slot)
                };
                if let Err(e) = dev.scrub_or_repair_slot_in_place(
                    &ext,
                    pe.piece_id,
                    slot_mut,
                    kernels,
                    telemetry,
                    &self.store.bytes_moved,
                    false,
                ) {
                    err_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    return;
                }
                let piece_limb_lo = (pe.piece_id as usize) * p_limbs;
                let piece_limb_hi = (piece_limb_lo + p_limbs).min(limb_len);
                let mut s_idx = nz_ref.partition_point(|&(lo, _, len)| lo + len <= piece_limb_lo);
                while s_idx < nz_ref.len() {
                    let (lo, dst_off, len) = nz_ref[s_idx];
                    if lo >= piece_limb_hi {
                        break;
                    }
                    let ov_lo = piece_limb_lo.max(lo);
                    let ov_hi = piece_limb_hi.min(lo + len);
                    if ov_lo < ov_hi {
                        let src_off_limbs = ov_lo - piece_limb_lo;
                        let out_off_limbs = dst_off + (ov_lo - lo);
                        let cnt = ov_hi - ov_lo;
                        unsafe {
                            copy_slot_bytes_to_u64(
                                slot_mut.as_ptr().add(src_off_limbs * 8),
                                (dst_addr as *mut u64).add(out_off_limbs),
                                cnt,
                            );
                        }
                    }
                    s_idx += 1;
                }
            };
            if par_workers > 1 && n_pieces >= 4 {
                sched.par_for_leaf_max(n_pieces, 1, par_workers, process_piece);
            } else {
                for i in 0..n_pieces {
                    process_piece(i);
                }
            }
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        }
        Ok(())
    }

    /// Stream `self[start_limb..] * mul + carry_in` into a new `Store`-parked integer in bounded
    /// memory.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_slice_u64_with_carry_to_store(
        &self,
        start_limb: usize,
        mul: u64,
        carry_in: u64,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<ParkedBigNum<'a>, crate::store::StoreError> {
        let n_in = self.limb_len.saturating_sub(start_limb);
        let mut src =
            LimbReader::new(self, start_limb, n_in, kernels, sched, par_workers, telemetry)?;
        let mut writer = crate::ntt::StreamingProductWriter::new_with_allocation(
            self.store,
            n_in + 1,
            4 * 1024 * 1024,
        )?;
        let mut buf = window_buf(n_in);
        let mut carry = carry_in;
        loop {
            let take = src.read(&mut buf)?;
            if take == 0 {
                break;
            }
            carry =
                mul_1_in_place_par(kernels, sched, &mut buf[..take], mul, carry, par_workers);
            writer.push_slice_par(&buf[..take], kernels, sched, par_workers)?;
        }
        writer.push_slice_par(&[carry], kernels, sched, par_workers)?;
        let sp = writer.finish(kernels)?;
        let w0 = sp.w0;
        Ok(ParkedBigNum::from_stored_product(self.store, sp, false, 0, w0))
    }

    /// Create a bounded-memory sequential limb reader over this parked number (`<= 4 MiB` buffer).
    pub fn stream_reader(&self) -> ParkedLimbReader<'_> {
        ParkedLimbReader {
            parked: self,
            cursor: 0,
            buf: Vec::new(),
            buf_start: 0,
            buf_len: 0,
        }
    }

    pub fn prepare_read(&self, point_id: u64) -> Result<ParkedReadStage, MulError> {
        let Some(ext) = self.ext else {
            return Ok(ParkedReadStage {
                plan: None,
                slot_buf: None,
            });
        };
        let dev = &self.store.devices[ext.device_idx];
        let range = [crate::store::ExtentRange {
            piece_start: 0,
            piece_count: ext.num_pieces,
            host_limb_offset: 0,
        }];
        let plan = dev
            .plan_slot_batch(&ext, &range)
            .map_err(|_| MulError::NeedRollback(point_id))?;
        let slot_buf = crate::store::AlignedSlotBuf::new_uninit(plan.required_buf_bytes);
        Ok(ParkedReadStage {
            plan: Some(plan),
            slot_buf: Some(slot_buf),
        })
    }

    pub fn finish_unpark_bignum(
        mut self,
        ctx: &MulCtx<'_>,
        stage: ParkedReadStage,
        point_id: u64,
        max_workers: usize,
    ) -> Result<BigNum, MulError> {
        let neg = self.neg;
        let shift = self.shift;
        let chk = self.chk;
        let limbs = self.finish_unpark_raw_inner(ctx, stage, point_id, max_workers)?;
        if limbs.is_empty() {
            return Ok(BigNum::zero());
        }
        let mut bn = BigNum {
            limbs,
            neg,
            shift,
            chk,
        };
        if !bn.verify_at_rest_par(ctx.kernels, ctx.sched, max_workers, ctx.telemetry) {
            let page = slice_page_addr(&bn.limbs);
            crate::limb::put_limb_buf(bn.into_limbs());
            ctx.telemetry
                .record_failure(crate::par::current_core_id(), page, None);
            return Err(MulError::NeedRollback(point_id));
        }
        Ok(bn)
    }

    pub fn finish_unpark_raw_limbs(
        mut self,
        ctx: &MulCtx<'_>,
        stage: ParkedReadStage,
        point_id: u64,
        max_workers: usize,
    ) -> Result<LimbVec, MulError> {
        let mut chk = self.chk;
        let limbs = self.finish_unpark_raw_inner(ctx, stage, point_id, max_workers)?;
        if !limbs.is_empty() {
            let actual_w0 = compute_limbs_w0_par(ctx.kernels, ctx.sched, &limbs, max_workers);
            if !chk.verify_or_repair_at_rest(actual_w0, ctx.telemetry) {
                let page = slice_page_addr(&limbs);
                crate::limb::put_limb_buf(limbs);
                ctx.telemetry
                    .record_failure(crate::par::current_core_id(), page, None);
                return Err(MulError::NeedRollback(point_id));
            }
        }
        Ok(limbs)
    }

    pub fn unpark_bignum_sync(
        self,
        ctx: &MulCtx<'_>,
        point_id: u64,
        max_workers: usize,
    ) -> Result<BigNum, MulError> {
        if self.limb_len == 0 || self.ext.is_none() {
            return Ok(BigNum::zero());
        }
        // Stream large unparks a few batches at a time so we never allocate a second full-size
        // `AlignedSlotBuf` beside the destination `LimbVec`.
        if self.payload_bytes > 16 * 1024 * 1024 {
            return self.copy_to_ram(ctx, point_id, max_workers);
        }
        let st = self.store;
        let mut stage = self.prepare_read(point_id)?;
        if stage.plan.is_some() {
            let stage_ref = &mut stage;
            st.submit_loader_scoped(|| stage_ref.execute_read(st, ctx.telemetry))
                .wait()
                .map_err(|_| MulError::NeedRollback(point_id))?;
        }
        self.finish_unpark_bignum(ctx, stage, point_id, max_workers)
    }

    /// The number in memory, checked; it stays in the store as well.
    pub fn copy_to_ram(
        &self,
        ctx: &MulCtx<'_>,
        point_id: u64,
        max_workers: usize,
    ) -> Result<BigNum, MulError> {
        let mut limbs = crate::limb::take_limb_buf_uninit(self.limb_len);
        unsafe {
            limbs.set_len(self.limb_len);
        }
        if self
            .read_limb_range_par(0, &mut limbs, ctx.kernels, ctx.sched, max_workers, ctx.telemetry)
            .is_err()
        {
            crate::limb::put_limb_buf(limbs);
            return Err(MulError::NeedRollback(point_id));
        }
        let mut chk = self.chk;
        let raw_w0 = compute_limbs_w0_par(ctx.kernels, ctx.sched, &limbs, max_workers);
        let actual_w0 = whole_value_w0(raw_w0, self.neg, self.shift);
        if !chk.verify_or_repair_at_rest(actual_w0, ctx.telemetry) {
            let page = slice_page_addr(&limbs);
            crate::limb::put_limb_buf(limbs);
            ctx.telemetry
                .record_failure(crate::par::current_core_id(), page, None);
            return Err(MulError::NeedRollback(point_id));
        }
        Ok(BigNum::from_limbs_with_w0(limbs, self.neg, self.shift, raw_w0))
    }

    #[inline]
    pub fn zero(store: &'a Store) -> Self {
        Self {
            store,
            ext: None,
            payload_bytes: 0,
            limb_len: 0,
            top_limb_bits: 0,
            neg: false,
            shift: 0,
            chk: DualCheck::new(0),
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limb_len == 0 || self.ext.is_none()
    }

    /// Recover the raw limbs `w0` (without `neg` and `shift`) in `O(1)` using `2^61 == 1 (mod 2^61 - 1)`.
    #[inline]
    pub fn limbs_w0(&self) -> u64 {
        let unneg = if self.neg {
            mod61_sub(0, self.chk.c0)
        } else {
            self.chk.c0
        };
        let inv_sh = (61 - (self.shift % 61)) % 61;
        mod61_mul(unneg, mod61_pow2(inv_sh))
    }

    /// Park an owned `BigNum` into `Store` via bounded `<= 8 MiB` streaming chunks, immediately
    /// returning its `LimbVec` to the pool.
    pub fn park_bignum_sync(
        ctx: &MulCtx<'a>,
        point_id: u64,
        bn: BigNum,
        max_workers: usize,
    ) -> Result<Self, MulError> {
        if ctx.store.is_none() {
            return Err(MulError::NeedRollback(point_id));
        }
        let neg = bn.neg;
        let shift = bn.shift;
        let limbs = bn.into_limbs();
        Self::park_raw_limbs_sync(ctx, point_id, limbs, neg, shift, max_workers)
    }

    /// Park owned raw limbs into `Store` via bounded `<= 8 MiB` streaming chunks.
    pub fn park_raw_limbs_sync(
        ctx: &MulCtx<'a>,
        point_id: u64,
        limbs: LimbVec,
        neg: bool,
        shift: u64,
        max_workers: usize,
    ) -> Result<Self, MulError> {
        let Some(st) = ctx.store else {
            crate::limb::put_limb_buf(limbs);
            return Err(MulError::NeedRollback(point_id));
        };
        let len = limbs.len();
        if len == 0 {
            crate::limb::put_limb_buf(limbs);
            return Ok(Self::zero(st));
        }
        let mut writer = match crate::ntt::StreamingProductWriter::new_with_allocation(
            st,
            len,
            8 * 1024 * 1024,
        ) {
            Ok(w) => w,
            Err(_) => {
                crate::limb::put_limb_buf(limbs);
                return Err(MulError::NeedRollback(point_id));
            }
        };
        let push_res = writer.push_slice_par(&limbs, ctx.kernels, ctx.sched, max_workers);
        crate::limb::put_limb_buf(limbs);
        if push_res.is_err() {
            return Err(MulError::NeedRollback(point_id));
        }
        let sp = writer
            .finish(ctx.kernels)
            .map_err(|_| MulError::NeedRollback(point_id))?;
        let whole_w0 = whole_value_w0(sp.w0, neg, shift);
        Ok(Self::from_stored_product(st, sp, neg, shift, whole_w0))
    }

    /// Read the top `count` limbs (or fewer if `self.limb_len < count`) into a tiny `Vec<u64>`.
    pub fn read_top_limbs(
        &self,
        count: usize,
        kernels: &Kernels,
        telemetry: &Telemetry,
    ) -> Result<Vec<u64>, crate::store::StoreError> {
        let take = count.min(self.limb_len);
        if take == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u64; take];
        self.read_limb_range(self.limb_len - take, &mut out, kernels, telemetry)?;
        Ok(out)
    }

    /// Borrow this parked integer as a `CompactLimbSource` for store-to-store NTT or streaming ops.
    #[inline]
    pub fn as_compact_source<'s>(
        &'s self,
        telemetry: &'s Telemetry,
    ) -> crate::ntt::CompactLimbSource<'s> {
        crate::ntt::CompactLimbSource::InStore {
            parked: self,
            telemetry,
        }
    }

    /// Read a single limb at `idx` (`0` if `idx >= self.limb_len`).
    pub fn read_limb_at(
        &self,
        idx: usize,
        kernels: &Kernels,
        telemetry: &Telemetry,
    ) -> Result<u64, crate::store::StoreError> {
        if idx >= self.limb_len {
            return Ok(0);
        }
        let mut out = [0u64; 1];
        self.read_limb_range(idx, &mut out, kernels, telemetry)?;
        Ok(out[0])
    }

    /// Hand the loader the Store pieces that cover `[start_limb .. start_limb + len)`, which must
    /// hold a limb of this number, to read into `buf`. `pieces_read` gives the limbs out.
    pub fn launch_raw_limb_range_dma<'b>(
        &'b self,
        start_limb: usize,
        len: usize,
        mut buf: crate::store::AlignedSlotBuf,
        telemetry: &'b Telemetry,
    ) -> Result<crate::store::BatchHandle<'b>, crate::store::StoreError> {
        let ext = self.ext.ok_or(crate::store::StoreError::IoFailed)?;
        let d = &self.store.devices[ext.device_idx];
        let p_limbs = d.piece_limbs.max(1);
        let end_limb = (start_limb + len).min(self.limb_len);
        let first_piece = (start_limb / p_limbs) as u64;
        let last_piece_excl = (end_limb.div_ceil(p_limbs) as u64).min(ext.num_pieces);
        let range = [crate::store::ExtentRange {
            piece_start: first_piece,
            piece_count: last_piece_excl.saturating_sub(first_piece),
            host_limb_offset: 0,
        }];
        let plan = d.plan_slot_batch(&ext, &range)?;
        buf.ensure_capacity(plan.required_buf_bytes);
        Ok(self.store.hand_read(plan, buf, telemetry))
    }

    /// The pieces that a batch from `launch_raw_limb_range_dma` brought into `slot_buf`.
    pub fn pieces_read<'b>(
        &'b self,
        plan: &'b crate::store::SlotBatchPlan,
        slot_buf: &'b mut crate::store::AlignedSlotBuf,
        kernels: &'b Kernels,
        telemetry: &'b Telemetry,
    ) -> PiecesRead<'b> {
        PiecesRead {
            number: self,
            plan,
            raw_addr: slot_buf.as_mut_ptr() as usize,
            checked: plan.pieces.iter().map(|_| AtomicU8::new(PiecesRead::NEW)).collect(),
            lost: std::sync::Mutex::new(None),
            kernels,
            telemetry,
        }
    }

    /// Compute the exact raw-limb check word `mod (2^61 - 1)` of slice `[start_limb .. start_limb + limb_len]`.
    /// O(1) when covering the full integer; uses the shorter complement against `self.limbs_w0()`
    /// whenever a prefix/suffix covers `> 50%` of the integer; streams `<= 4 MiB` chunks otherwise.
    pub fn compute_slice_w0(
        &self,
        start_limb: usize,
        limb_len: usize,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<u64, crate::store::StoreError> {
        if limb_len == 0 || start_limb >= self.limb_len {
            return Ok(0);
        }
        let actual_len = limb_len.min(self.limb_len - start_limb);
        if start_limb == 0 && actual_len == self.limb_len {
            return Ok(self.limbs_w0());
        }
        // Fast path: combine cached per-piece `w0` values for every full `Store` piece inside
        // `[start_limb .. start_limb + actual_len)`, reading at most two partial edge pieces
        // (`<= 256 KiB`) instead of scanning hundreds of MiB from Store!
        if let Some(ext) = self.ext {
            let dev = &self.store.devices[ext.device_idx];
            let p_limbs = dev.piece_limbs.max(1);
            let end_limb = start_limb + actual_len;
            let p_first = start_limb.div_ceil(p_limbs);
            let p_last = if end_limb == self.limb_len {
                (ext.num_pieces as usize).min(self.limb_len.div_ceil(p_limbs))
            } else {
                end_limb / p_limbs
            };
            if p_last > p_first
                && let Some(mid_w0) = dev.extent_piece_w0s_sum(&ext, p_first, p_last)
            {
                let mut acc = 0u64;
                let mid_start = p_first * p_limbs;
                let mid_end = (p_last * p_limbs).min(end_limb);
                if start_limb < mid_start {
                    let head_len = mid_start - start_limb;
                    let mut hbuf: Vec<u64, crate::arena::TransformsAlloc> =
                        Vec::with_capacity_in(head_len, crate::arena::TransformsAlloc);
                    hbuf.resize(head_len, 0);
                    self.read_limb_range_par(
                        start_limb,
                        &mut hbuf[..head_len],
                        kernels,
                        sched,
                        par_workers,
                        telemetry,
                    )?;
                    acc = crate::check::compute_limbs_w0_par(
                        kernels,
                        sched,
                        &hbuf[..head_len],
                        par_workers,
                    );
                }
                let mid_sh = crate::refk::mod61_pow2(((mid_start - start_limb) as u64).saturating_mul(3));
                acc = mod61_add(acc, mod61_mul(mid_w0, mid_sh));
                if mid_end < end_limb {
                    let tail_len = end_limb - mid_end;
                    let mut tbuf: Vec<u64, crate::arena::TransformsAlloc> =
                        Vec::with_capacity_in(tail_len, crate::arena::TransformsAlloc);
                    tbuf.resize(tail_len, 0);
                    self.read_limb_range_par(
                        mid_end,
                        &mut tbuf[..tail_len],
                        kernels,
                        sched,
                        par_workers,
                        telemetry,
                    )?;
                    let tw0 = crate::check::compute_limbs_w0_par(
                        kernels,
                        sched,
                        &tbuf[..tail_len],
                        par_workers,
                    );
                    let tail_sh =
                        crate::refk::mod61_pow2(((mid_end - start_limb) as u64).saturating_mul(3));
                    acc = mod61_add(acc, mod61_mul(tw0, tail_sh));
                }
                return Ok(acc);
            }
        }
        // Prefix covering >50%: subtract the shorter suffix `[actual_len .. limb_len)` from `limbs_w0()`.
        if start_limb == 0 && actual_len > self.limb_len / 2 {
            let tail_len = self.limb_len - actual_len;
            let tail_w0 = self.compute_slice_w0(
                actual_len,
                tail_len,
                kernels,
                sched,
                par_workers,
                telemetry,
            )?;
            let sh = crate::refk::mod61_pow2((actual_len as u64).saturating_mul(3));
            return Ok(mod61_sub(self.limbs_w0(), mod61_mul(tail_w0, sh)));
        }
        // Suffix covering >50%: subtract the shorter prefix `[0 .. start_limb)` from `limbs_w0()`,
        // then multiply by `2^{-64*start_limb} = 2^{(61 - (3*start_limb % 61)) % 61} mod (2^61 - 1)`.
        if start_limb + actual_len == self.limb_len && start_limb < actual_len {
            let head_w0 = self.compute_slice_w0(
                0,
                start_limb,
                kernels,
                sched,
                par_workers,
                telemetry,
            )?;
            let diff = mod61_sub(self.limbs_w0(), head_w0);
            let r = ((start_limb as u64).saturating_mul(3)) % 61;
            let inv_sh = if r == 0 {
                1
            } else {
                crate::refk::mod61_pow2(61 - r)
            };
            return Ok(mod61_mul(diff, inv_sh));
        }
        let mut src =
            LimbReader::new(self, start_limb, actual_len, kernels, sched, par_workers, telemetry)?;
        let mut buf = window_buf(actual_len);
        let mut acc = 0u64;
        let mut off = 0usize;
        while off < actual_len {
            let take = src.read(&mut buf)?;
            if take == 0 {
                break;
            }
            let cw0 = crate::check::compute_limbs_w0_par(kernels, sched, &buf[..take], par_workers);
            let sh = crate::refk::mod61_pow2((off as u64).saturating_mul(3));
            acc = mod61_add(acc, mod61_mul(cw0, sh));
            off += take;
        }
        Ok(acc)
    }

    /// Stream a slice `[start_limb .. start_limb + len_limbs]` from `self` into a new `Store`-parked
    /// integer with optional sub-limb left shift (`shl_bits`), sub-limb right shift (`shr_bits`),
    /// exact output limb length `out_limbs`, and optional radix guard adjustment
    /// `guard_eta = Some((eta_word, eta_mask, move_up))`.
    /// Returns `(parked, top_word)` where `top_word` is either the carry-out (for `shl_bits > 0`)
    /// or the integer word at index `out_limbs` (for `shr_bits > 0` or truncation).
    /// Uses bounded RAM regardless of operand size.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_shifted_to_store(
        &self,
        start_limb: usize,
        len_limbs: usize,
        shl_bits: u32,
        shr_bits: u32,
        out_limbs: usize,
        out_neg: bool,
        out_shift: u64,
        guard_eta: Option<(usize, u64, bool)>,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<(ParkedBigNum<'a>, u64), crate::store::StoreError> {
        let (p, top, _) = self.slice_shifted_to_store_with_sub_w0(
            start_limb,
            len_limbs,
            shl_bits,
            shr_bits,
            out_limbs,
            out_neg,
            out_shift,
            guard_eta,
            None,
            kernels,
            sched,
            par_workers,
            telemetry,
        )?;
        Ok((p, top))
    }

    /// Stream `(self[start_limb..start_limb+len_limbs] << shl_bits | >> shr_bits)[0..out_limbs]`
    /// to `Store`, optionally computing `mod61` of the upper output slice `[sub_w0_from..out_limbs]`
    /// on the fly (eliminating an extra full Store read pass in Karp-Markstein!).
    #[allow(clippy::too_many_arguments)]
    pub fn slice_shifted_to_store_with_sub_w0(
        &self,
        start_limb: usize,
        len_limbs: usize,
        shl_bits: u32,
        shr_bits: u32,
        out_limbs: usize,
        out_neg: bool,
        out_shift: u64,
        guard_eta: Option<(usize, u64, bool)>,
        sub_w0_from: Option<usize>,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<(ParkedBigNum<'a>, u64, u64), crate::store::StoreError> {
        debug_assert!(shl_bits < 64 && shr_bits < 64 && (shl_bits == 0 || shr_bits == 0));
        if out_limbs == 0 {
            return Ok((Self::zero(self.store), 0, 0));
        }

        // For radix downward guard adjustment (`move_up == false`), check if `[eta_word..out_limbs]`
        // is >= `eta_mask` before streaming (almost always true on the very first top chunk!).
        let effective_guard = if let Some((ew, em, false)) = guard_eta {
            if ew >= out_limbs {
                None
            } else {
                let mut ge = false;
                let mut probe = [0u64; 1];
                let idx_ew = start_limb + ew;
                let w_ew = if idx_ew < self.limb_len && ew < len_limbs {
                    self.read_limb_range(idx_ew, &mut probe, kernels, telemetry)?;
                    probe[0]
                } else {
                    0
                };
                if w_ew >= em {
                    ge = true;
                } else {
                    // Check any nonzero limb above `ew`.
                    let hi_end = out_limbs.min(len_limbs);
                    let mut p = hi_end;
                    let mut pbuf: Vec<u64, crate::arena::ScratchAlloc> =
                        Vec::new_in(crate::arena::ScratchAlloc);
                    pbuf.resize(65_536.min(hi_end.saturating_sub(ew + 1)).max(1), 0);
                    while p > ew + 1 && !ge {
                        let lo = p.saturating_sub(pbuf.len()).max(ew + 1);
                        let cnt = p - lo;
                        let avail = self.limb_len.saturating_sub(start_limb + lo).min(cnt);
                        if avail > 0 {
                            self.read_limb_range(
                                start_limb + lo,
                                &mut pbuf[..avail],
                                kernels,
                                telemetry,
                            )?;
                            if pbuf[..avail].iter().any(|&w| w != 0) {
                                ge = true;
                            }
                        }
                        p = lo;
                    }
                }
                if ge {
                    Some((ew, em, false))
                } else {
                    // Matches `apply_guard_eta`: when `< eta`, clamp to exact zero!
                    return Ok((Self::zero(self.store), 0, 0));
                }
            }
        } else {
            guard_eta
        };

        let mut src = ShiftedReader::new(
            crate::ntt::CompactLimbSource::InStoreSlice {
                parked: self,
                start_limb,
                limb_len: len_limbs.min(self.limb_len.saturating_sub(start_limb)),
                telemetry,
            },
            i64::from(shr_bits) - i64::from(shl_bits),
            out_limbs + usize::from(shl_bits == 0),
            kernels,
            sched,
            par_workers,
        )?;
        let mut out_buf = window_buf(out_limbs);

        let mut writer = crate::ntt::StreamingProductWriter::new_with_allocation(
            self.store,
            out_limbs,
            4 * 1024 * 1024,
        )?;

        let mut guard_carry: bool = false;
        let mut guard_borrow: bool = false;
        let mut sub_w0_acc = 0u64;
        let mut off = 0usize;
        while off < out_limbs {
            let take = (out_limbs - off).min(out_buf.len());
            src.next(&mut out_buf[..take])?;

            if let Some((ew, em, move_up)) = effective_guard {
                if move_up {
                    if ew >= off && ew < off + take {
                        let loc = ew - off;
                        let (s, c) = out_buf[loc].overflowing_add(em);
                        out_buf[loc] = s;
                        guard_carry = c;
                        let mut k = loc + 1;
                        while guard_carry && k < take {
                            let (ns, nc) = out_buf[k].overflowing_add(1);
                            out_buf[k] = ns;
                            guard_carry = nc;
                            k += 1;
                        }
                    } else if guard_carry && off > ew {
                        let mut k = 0usize;
                        while guard_carry && k < take {
                            let (ns, nc) = out_buf[k].overflowing_add(1);
                            out_buf[k] = ns;
                            guard_carry = nc;
                            k += 1;
                        }
                    }
                } else if ew >= off && ew < off + take {
                    let loc = ew - off;
                    let (d, b) = out_buf[loc].overflowing_sub(em);
                    out_buf[loc] = d;
                    guard_borrow = b;
                    let mut k = loc + 1;
                    while guard_borrow && k < take {
                        let (nd, nb) = out_buf[k].overflowing_sub(1);
                        out_buf[k] = nd;
                        guard_borrow = nb;
                        k += 1;
                    }
                } else if guard_borrow && off > ew {
                    let mut k = 0usize;
                    while guard_borrow && k < take {
                        let (nd, nb) = out_buf[k].overflowing_sub(1);
                        out_buf[k] = nd;
                        guard_borrow = nb;
                        k += 1;
                    }
                }
            }

            if let Some(sub_lo) = sub_w0_from
                && off + take > sub_lo
            {
                let loc = sub_lo.saturating_sub(off);
                let sl = &out_buf[loc..take];
                let cw = crate::check::compute_limbs_w0_par(kernels, sched, sl, par_workers);
                let rel_shift = (off + loc - sub_lo) as u64;
                sub_w0_acc = mod61_add(
                    sub_w0_acc,
                    mod61_mul(cw, mod61_pow2(rel_shift.saturating_mul(64))),
                );
            }
            writer.push_slice_par(&out_buf[..take], kernels, sched, par_workers)?;
            off += take;
        }

        let top_word = if shl_bits > 0 {
            src.carry
        } else {
            let mut top = [0u64; 1];
            src.next(&mut top)?;
            top[0]
        };

        let sp = writer.finish(kernels)?;
        let out_n = if sp.limb_len == 0 { false } else { out_neg };
        let out_s = if sp.limb_len == 0 { 0 } else { out_shift };
        let whole_w0 = whole_value_w0(sp.w0, out_n, out_s);
        Ok((
            Self::from_stored_product(self.store, sp, out_n, out_s, whole_w0),
            top_word,
            sub_w0_acc,
        ))
    }

    /// Stream `A = chud_a * Q + T` (with `Q > 0`, `A > 0`) AND left-shift normalization `<< s_norm`
    /// directly into ONE `Store`-parked integer in a single pass (eliminating `aq_p` and `a_raw`
    /// Store writes/reads: 4 full-extent passes saved in Finish Step 1!), verifying exact
    /// `mod (2^61 - 1)` integrity of the unshifted sum `chud_a * Q + T`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_chud_a_norm_to_store(
        store: &'a Store,
        qp: &ParkedBigNum<'a>,
        tp: &ParkedBigNum<'a>,
        chud_a: u64,
        keep_top_limbs: usize,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<(ParkedBigNum<'a>, usize, usize, u64, (u64, u64)), crate::store::StoreError> {
        let la = qp.limb_len;
        let lb = tp.limb_len;
        let out_shift = qp.shift.min(tp.shift);
        let da = qp.shift - out_shift;
        let db = tp.shift - out_shift;
        let word_sh_a = (da / 64) as usize;
        let bit_sh_a = (da & 63) as u32;
        let word_sh_b = (db / 64) as usize;
        let bit_sh_b = (db & 63) as u32;
        // `aq = chud_a * Q` has at most `la + 1` limbs; shifted by `da` gives `total_a` limbs.
        let aq_max_limbs = la + 1;
        let total_a = word_sh_a + aq_max_limbs + usize::from(bit_sh_a > 0);
        let total_b = if lb == 0 {
            0
        } else {
            word_sh_b + lb + usize::from(bit_sh_b > 0)
        };
        let max_len = total_a.max(total_b);

        // Quick probe of top 2 limbs of `aq << da` and `T << db` so we can predict `s_norm`
        // (leading zeros of the top nonzero limb of `A_raw`) before streaming!
        let probe_k = 4usize;
        let mut q_top = [0u64; 6];
        let q_lo = la.saturating_sub(probe_k);
        let q_cnt = la - q_lo;
        if q_cnt > 0 {
            qp.read_limb_range(q_lo, &mut q_top[..q_cnt], kernels, telemetry)?;
        }
        // Compute top limbs of `chud_a * Q` from `q_lo..la` (carry from below is `< chud_a`).
        let mut aq_top = [0u64; 7];
        let mut mc = 0u128;
        for i in 0..q_cnt {
            let p = (q_top[i] as u128) * (chud_a as u128) + mc;
            aq_top[i] = p as u64;
            mc = p >> 64;
        }
        aq_top[q_cnt] = mc as u64;
        let aq_top_len = if aq_top[q_cnt] != 0 { q_cnt + 1 } else { q_cnt };
        let aq_eff_len = q_lo + aq_top_len;
        let est_n_a = word_sh_a + aq_eff_len + usize::from(bit_sh_a > 0);

        let est_s_norm: Option<(usize, u32)> = if est_n_a >= 3 && !qp.neg {
            // Read the top 3 aligned limbs of `aq << da` and `T << db` around `est_n_a`.
            let get_aq_at = |idx: usize| -> u64 {
                if idx < word_sh_a {
                    return 0;
                }
                let si = idx - word_sh_a;
                let get_raw = |r: usize| -> u64 {
                    if r >= q_lo && r < q_lo + aq_top_len {
                        aq_top[r - q_lo]
                    } else {
                        0
                    }
                };
                if bit_sh_a == 0 {
                    get_raw(si)
                } else {
                    let lo = get_raw(si) << bit_sh_a;
                    let hi = if si > 0 {
                        get_raw(si - 1) >> (64 - bit_sh_a)
                    } else {
                        0
                    };
                    lo | hi
                }
            };
            let base_idx = est_n_a - 3;
            let mut a3 = [get_aq_at(base_idx), get_aq_at(base_idx + 1), get_aq_at(base_idx + 2)];
            // Read corresponding top limbs of `T`.
            let mut b3 = [0u64; 3];
            if lb > 0 && base_idx + 3 > word_sh_b {
                let t_lo = base_idx.saturating_sub(word_sh_b).saturating_sub(1);
                let t_hi = (base_idx + 3).saturating_sub(word_sh_b).min(lb);
                let mut t_tmp = [0u64; 6];
                if t_hi > t_lo {
                    tp.read_limb_range(t_lo, &mut t_tmp[..(t_hi - t_lo)], kernels, telemetry)?;
                }
                for (k, slot) in b3.iter_mut().enumerate() {
                    let j = base_idx + k;
                    if j >= word_sh_b {
                        let si = j - word_sh_b;
                        let lo = if si >= t_lo && si < t_hi {
                            t_tmp[si - t_lo] << bit_sh_b
                        } else {
                            0
                        };
                        let hi = if bit_sh_b > 0 && si > 0 && (si - 1) >= t_lo && (si - 1) < t_hi {
                            t_tmp[(si - 1) - t_lo] >> (64 - bit_sh_b)
                        } else {
                            0
                        };
                        *slot = lo | hi;
                    }
                }
            }
            // Combine `a3 +/- b3` as 192-bit estimate; carry/borrow into `base_idx` is <= chud_a.
            let mut res3 = [0u64; 3];
            if tp.neg {
                let mut br = 0u64;
                for i in 0..3 {
                    let (d1, o1) = a3[i].overflowing_sub(b3[i]);
                    let (d2, o2) = d1.overflowing_sub(br);
                    res3[i] = d2;
                    br = u64::from(o1) + u64::from(o2);
                }
                if br > 0 {
                    a3 = [0; 3];
                }
            } else {
                let mut cr = 0u64;
                for i in 0..3 {
                    let (s1, o1) = a3[i].overflowing_add(b3[i]);
                    let (s2, o2) = s1.overflowing_add(cr);
                    res3[i] = s2;
                    cr = u64::from(o1) + u64::from(o2);
                }
                if cr > 0 {
                    a3 = [0; 3];
                }
            }
            if a3 != [0; 3] {
                let (top_idx, top_w, prev_w) = if res3[2] != 0 {
                    (est_n_a, res3[2], res3[1])
                } else if res3[1] != 0 {
                    (est_n_a - 1, res3[1], res3[0])
                } else {
                    (0, 0, 0)
                };
                // Safe whenever `prev_w` is far from `0` and `u64::MAX` (so any carry/borrow <= chud_a
                // into `base_idx` cannot propagate to `top_w`, keeping `top_idx` and `s_norm` exact!).
                if top_w != 0 && prev_w > chud_a.saturating_add(4) && prev_w < u64::MAX - chud_a.saturating_sub(4) {
                    Some((top_idx, top_w.leading_zeros()))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut buf_a = window_buf(max_len);
        let mut buf_b = window_buf(max_len);

        let exp_a_whole_w0 = mod61_add(
            mod61_mul(crate::refk::mod61_reduce(chud_a as u128), qp.chk.c0),
            tp.chk.c0,
        );
        let fused_shl = est_s_norm.map_or(0u32, |(_, s)| s);
        let fused_len = est_s_norm.map_or(max_len + 1, |(n, _)| n);
        let drop_lo = if let Some((pred_n, _)) = est_s_norm
            && keep_top_limbs > 0
            && pred_n > keep_top_limbs.saturating_add(65_536)
        {
            pred_n - keep_top_limbs
        } else {
            0
        };
        let writer_len = fused_len.saturating_sub(drop_lo).max(1);

        let mut writer = crate::ntt::StreamingProductWriter::new_with_allocation(
            store,
            writer_len,
            4 * 1024 * 1024,
        )?;

        // `(chud_a * Q) << da` is `chud_a * (Q << da)`: both numbers come moved, and one
        // carry of the product runs through all that comes.
        let shifted = |parked, sh: u64| {
            ShiftedReader::new(
                crate::ntt::CompactLimbSource::InStore { parked, telemetry },
                -(sh as i64),
                max_len,
                kernels,
                sched,
                par_workers,
            )
        };
        let mut q = shifted(qp, da)?;
        let mut t = shifted(tp, db)?;
        let mut mul_carry = 0u64;
        let mut add_carry_or_borrow = 0u64;
        let mut norm_shl_carry = 0u64;
        let mut raw_w0_acc = 0u64;
        let mut actual_raw_len = 0usize;
        let mut top2_norm = [0u64; 2];

        let mut off = 0usize;
        while off < max_len {
            let take = (max_len - off).min(buf_a.len());
            q.next(&mut buf_a[..take])?;
            mul_carry = mul_1_in_place_par(
                kernels,
                sched,
                &mut buf_a[..take],
                chud_a,
                mul_carry,
                par_workers,
            );
            t.next(&mut buf_b[..take])?;

            // `buf_a = buf_a +/- buf_b` (since `A = chud_a * Q + T > 0` and `Q > 0`).
            add_carry_or_borrow = add_or_sub_in_place_par(
                kernels,
                sched,
                &mut buf_a[..take],
                &buf_b[..take],
                tp.neg,
                add_carry_or_borrow,
                par_workers,
            );

            // Fold `mod61` of unshifted `A_raw` and track last nonzero limb.
            let cw = crate::check::compute_limbs_w0_par(kernels, sched, &buf_a[..take], par_workers);
            raw_w0_acc = mod61_add(
                raw_w0_acc,
                mod61_mul(cw, mod61_pow2((off as u64).saturating_mul(64))),
            );
            for i in (0..take).rev() {
                if buf_a[i] != 0 {
                    actual_raw_len = off + i + 1;
                    break;
                }
            }

            // Apply fused `<< fused_shl` on the fly when predicted, and emit!
            if fused_shl > 0 {
                norm_shl_carry = shl_in_place_par(
                    sched,
                    &mut buf_a[..take],
                    fused_shl,
                    norm_shl_carry,
                    par_workers,
                );
            }
            if let Some((pred_n, _)) = est_s_norm {
                let emit = pred_n.saturating_sub(off).min(take);
                if emit > 0 {
                    if off + emit >= pred_n {
                        let last = emit - 1;
                        top2_norm[0] = buf_a[last];
                        if last >= 1 {
                            top2_norm[1] = buf_a[last - 1];
                        }
                    } else if off + emit == pred_n - 1 {
                        top2_norm[1] = buf_a[emit - 1];
                    }
                    let emit_lo = drop_lo.saturating_sub(off).min(emit);
                    if emit_lo < emit {
                        writer.push_slice_par(&buf_a[emit_lo..emit], kernels, sched, par_workers)?;
                    }
                }
            } else {
                writer.push_slice_par(&buf_a[..take], kernels, sched, par_workers)?;
            }
            off += take;
        }
        if !tp.neg && add_carry_or_borrow != 0 {
            raw_w0_acc = mod61_add(
                raw_w0_acc,
                mod61_mul(
                    crate::refk::mod61_reduce(add_carry_or_borrow as u128),
                    mod61_pow2((max_len as u64).saturating_mul(64)),
                ),
            );
            actual_raw_len = max_len + 1;
            if est_s_norm.is_none() {
                writer.push_slice_par(&[add_carry_or_borrow], kernels, sched, par_workers)?;
            }
        } else if tp.neg && add_carry_or_borrow != 0 {
            let sp = writer.finish(kernels)?;
            if let Some(h) = sp.extent {
                store.free(h);
            }
            return Err(crate::store::StoreError::IntegrityBeyondRepair);
        }

        let cand_raw_w0 = whole_value_w0(raw_w0_acc, false, out_shift);
        let sp = writer.finish(kernels)?;
        if cand_raw_w0 != exp_a_whole_w0 {
            if let Some(h) = sp.extent {
                store.free(h);
            }
            return Err(crate::store::StoreError::IntegrityBeyondRepair);
        }

        if let Some((pred_n, pred_s)) = est_s_norm
            && actual_raw_len == pred_n
            && norm_shl_carry == 0
            && (top2_norm[0] >> 63) == 1
        {
            let norm_w0 = whole_value_w0(sp.w0, false, 0);
            let ap = Self::from_stored_product(store, sp, false, 0, norm_w0);
            return Ok((ap, pred_n, drop_lo, pred_s as u64, (top2_norm[0], top2_norm[1])));
        }

        // Rare fallback (prediction missed on 1-in-2^60 boundary or `est_s_norm == None`):
        // if we truncated `drop_lo > 0` on a misprediction, retry full un-truncated build once!
        if drop_lo > 0 {
            if let Some(h) = sp.extent {
                store.free(h);
            }
            return Self::build_chud_a_norm_to_store(
                store,
                qp,
                tp,
                chud_a,
                0,
                kernels,
                sched,
                par_workers,
                telemetry,
            );
        }
        // if we didn't fuse a shift, `sp` IS `a_raw`; normalize it now with `slice_shifted_to_store`.
        if fused_shl == 0 {
            let a_raw = Self::from_stored_product(store, sp, false, out_shift, cand_raw_w0);
            let n_a = a_raw.limb_len;
            let top_raw = a_raw.read_top_limbs(2, kernels, telemetry)?;
            let s_norm = top_raw.last().copied().unwrap_or(0).leading_zeros() as u64;
            let ap = if s_norm > 0 {
                let (shifted, _) = a_raw.slice_shifted_to_store(
                    0,
                    n_a,
                    s_norm as u32,
                    0,
                    n_a,
                    false,
                    0,
                    None,
                    kernels,
                    sched,
                    par_workers,
                    telemetry,
                )?;
                drop(a_raw);
                shifted
            } else {
                a_raw
            };
            let top_n = ap.read_top_limbs(2, kernels, telemetry)?;
            let a_top2 = if top_n.len() >= 2 {
                (top_n[1], top_n[0])
            } else {
                (top_n[0], 0)
            };
            return Ok((ap, n_a, 0, s_norm, a_top2));
        }

        // Prediction missed with `fused_shl > 0`: free and run clean 2-pass fallback.
        if let Some(h) = sp.extent {
            store.free(h);
        }
        let aq_p = qp.mul_slice_u64_with_carry_to_store(
            0,
            chud_a,
            0,
            kernels,
            sched,
            par_workers,
            telemetry,
        )?;
        let aq_whole_w0 = whole_value_w0(aq_p.limbs_w0(), qp.neg, qp.shift);
        let a_raw = Self::add_signed_shifted_to_store(
            store,
            aq_p.as_compact_source(telemetry),
            qp.neg,
            qp.shift,
            aq_whole_w0,
            tp.as_compact_source(telemetry),
            tp.neg,
            tp.shift,
            tp.chk.c0,
            kernels,
            sched,
            par_workers,
        )?;
        drop(aq_p);
        let n_a = a_raw.limb_len;
        let top_raw = a_raw.read_top_limbs(2, kernels, telemetry)?;
        let s_norm = top_raw.last().copied().unwrap_or(0).leading_zeros() as u64;
        let ap = if s_norm > 0 {
            let (shifted, _) = a_raw.slice_shifted_to_store(
                0,
                n_a,
                s_norm as u32,
                0,
                n_a,
                false,
                0,
                None,
                kernels,
                sched,
                par_workers,
                telemetry,
            )?;
            drop(a_raw);
            shifted
        } else {
            a_raw
        };
        let top_n = ap.read_top_limbs(2, kernels, telemetry)?;
        let a_top2 = if top_n.len() >= 2 {
            (top_n[1], top_n[0])
        } else {
            (top_n[0], 0)
        };
        Ok((ap, n_a, 0, s_norm, a_top2))
    }

    /// Stream signed shifted addition `a + b` (where `a = (-1)^a_neg * a_src * 2^a_shift` and
    /// `b = (-1)^b_neg * b_src * 2^b_shift`) directly into a new `Store`-parked integer in bounded
    /// RAM, verifying exact `mod (2^61 - 1)` integrity against `a_whole_w0 + b_whole_w0`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_signed_shifted_to_store(
        store: &'a Store,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b_src: crate::ntt::CompactLimbSource<'_>,
        b_neg: bool,
        b_shift: u64,
        b_whole_w0: u64,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
    ) -> Result<ParkedBigNum<'a>, crate::store::StoreError> {
        let la = a_src.limb_len();
        let lb = b_src.limb_len();
        if la == 0 && lb == 0 {
            return Ok(Self::zero(store));
        }

        let out_shift = if la == 0 {
            b_shift
        } else if lb == 0 {
            a_shift
        } else {
            a_shift.min(b_shift)
        };
        let da = if la == 0 { 0 } else { a_shift - out_shift };
        let db = if lb == 0 { 0 } else { b_shift - out_shift };
        let moved_len = |len: usize, sh: u64| {
            if len == 0 {
                0
            } else {
                (sh / 64) as usize + len + usize::from(sh % 64 > 0)
            }
        };
        let max_len = moved_len(la, da).max(moved_len(lb, db));
        // `limbs` limbs of `src << sh` from limb `from` on.
        let shifted = |src, sh: u64, from: usize, limbs: usize| {
            let from_bit = (from as i64) * 64 - sh as i64;
            ShiftedReader::new(src, from_bit, limbs, kernels, sched, par_workers)
        };
        let mut buf_a = window_buf(max_len);
        let mut buf_b = window_buf(max_len);

        let exp_whole_w0 = mod61_add(a_whole_w0, b_whole_w0);

        // With opposite signs the smaller magnitude is taken from the larger one, which the
        // highest limbs tell.
        let same_sign = la == 0 || lb == 0 || a_neg == b_neg;
        let mut order = std::cmp::Ordering::Equal;
        let mut hi = if same_sign { 0 } else { max_len };
        while hi > 0 && order == std::cmp::Ordering::Equal {
            let lo = hi.saturating_sub(buf_a.len());
            let (a, b) = (&mut buf_a[..(hi - lo)], &mut buf_b[..(hi - lo)]);
            shifted(a_src, da, lo, hi - lo)?.next(a)?;
            shifted(b_src, db, lo, hi - lo)?.next(b)?;
            order = a.iter().rev().cmp(b.iter().rev());
            hi = lo;
        }
        if !same_sign && order == std::cmp::Ordering::Equal {
            if exp_whole_w0 != 0 {
                return Err(crate::store::StoreError::IntegrityBeyondRepair);
            }
            return Ok(Self::zero(store));
        }
        let (big, small, out_neg) = if order == std::cmp::Ordering::Less || la == 0 {
            ((b_src, db), (a_src, da), b_neg)
        } else {
            ((a_src, da), (b_src, db), a_neg)
        };

        let mut writer = crate::ntt::StreamingProductWriter::new_with_allocation(
            store,
            max_len + usize::from(same_sign),
            4 * 1024 * 1024,
        )?;
        let mut big = shifted(big.0, big.1, 0, max_len)?;
        let mut small = shifted(small.0, small.1, 0, max_len)?;
        let mut carry = 0u64;
        let mut off = 0usize;
        while off < max_len {
            let take = (max_len - off).min(buf_a.len());
            big.next(&mut buf_a[..take])?;
            small.next(&mut buf_b[..take])?;
            carry = add_or_sub_in_place_par(
                kernels,
                sched,
                &mut buf_a[..take],
                &buf_b[..take],
                !same_sign,
                carry,
                par_workers,
            );
            writer.push_slice_par(&buf_a[..take], kernels, sched, par_workers)?;
            off += take;
        }
        debug_assert!(same_sign || carry == 0);
        if carry != 0 {
            writer.push_slice_par(&[carry], kernels, sched, par_workers)?;
        }
        let sp = writer.finish(kernels)?;
        let final_neg = if sp.limb_len == 0 { false } else { out_neg };
        let final_sh = if sp.limb_len == 0 { 0 } else { out_shift };
        let cand_w0 = whole_value_w0(sp.w0, final_neg, final_sh);
        if cand_w0 != exp_whole_w0 {
            if let Some(h) = sp.extent {
                store.free(h);
            }
            return Err(crate::store::StoreError::IntegrityBeyondRepair);
        }
        Ok(Self::from_stored_product(
            store,
            sp,
            final_neg,
            final_sh,
            exp_whole_w0,
        ))
    }

    /// Stream `base_src +/- (delta_src >> shift_bits)` truncated to `out_limbs` limbs directly into
    /// a new `Store`-parked integer, matching `apply_shifted_signed_delta_in_place_par`.
    /// When `base_pad_low > 0`, `base_src` is placed at `[base_pad_low ..]` with zero low limbs
    /// (for growing Newton `z`/`u` downward without allocating a full RAM buffer!).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_shifted_signed_delta_to_store(
        store: &'a Store,
        base_src: crate::ntt::CompactLimbSource<'_>,
        base_pad_low: usize,
        base_int_limb: Option<u64>,
        delta_src: crate::ntt::CompactLimbSource<'_>,
        delta_shift_bits: u64,
        delta_neg: bool,
        out_limbs: usize,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
    ) -> Result<(ParkedBigNum<'a>, u64), crate::store::StoreError> {
        let mut base = ShiftedReader::new(
            base_src,
            -64 * base_pad_low as i64,
            out_limbs,
            kernels,
            sched,
            par_workers,
        )?;
        let mut delta = ShiftedReader::new(
            delta_src,
            delta_shift_bits as i64,
            out_limbs + usize::from(base_int_limb.is_some()),
            kernels,
            sched,
            par_workers,
        )?;
        let mut buf_base = window_buf(out_limbs);
        let mut buf_d = window_buf(out_limbs);

        let mut writer = crate::ntt::StreamingProductWriter::new_with_allocation(
            store,
            out_limbs,
            4 * 1024 * 1024,
        )?;
        let mut carry_or_borrow = 0u64;
        let mut off = 0usize;
        while off < out_limbs {
            let take = (out_limbs - off).min(buf_base.len());
            base.next(&mut buf_base[..take])?;
            delta.next(&mut buf_d[..take])?;
            carry_or_borrow = add_or_sub_in_place_par(
                kernels,
                sched,
                &mut buf_base[..take],
                &buf_d[..take],
                delta_neg,
                carry_or_borrow,
                par_workers,
            );
            writer.push_slice_par(&buf_base[..take], kernels, sched, par_workers)?;
            off += take;
        }
        let int_out = if let Some(bi) = base_int_limb {
            let mut d_hi = [0u64; 1];
            delta.next(&mut d_hi)?;
            if delta_neg {
                bi.wrapping_sub(d_hi[0]).wrapping_sub(carry_or_borrow)
            } else {
                bi.wrapping_add(d_hi[0]).wrapping_add(carry_or_borrow)
            }
        } else {
            carry_or_borrow
        };
        let sp = writer.finish(kernels)?;
        let w0 = whole_value_w0(sp.w0, false, 0);
        Ok((Self::from_stored_product(store, sp, false, 0, w0), int_out))
    }

    /// Fused Karp-Markstein finalization: streams `y_updated = y_base +/- (dy_prod >> dy_shift_bits)`
    /// of length `l_y = out_frac_limbs + km_guard + 1`, captures `guard_w = y_updated[km_guard - 1]`
    /// and `int_part = y_updated[out_frac_limbs + km_guard]`, and writes ONLY the `out_frac_limbs`
    /// slice `[km_guard .. km_guard + out_frac_limbs)` directly to `Store` (eliminating the extra
    /// full-precision read+write `slice_shifted_to_store` pass!).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_shifted_signed_delta_km_to_store(
        store: &'a Store,
        base_src: crate::ntt::CompactLimbSource<'_>,
        base_shr_bits: u32,
        delta_src: crate::ntt::CompactLimbSource<'_>,
        delta_shift_bits: u64,
        delta_neg: bool,
        km_guard: usize,
        out_frac_limbs: usize,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
    ) -> Result<(ParkedBigNum<'a>, u64, u64), crate::store::StoreError> {
        let l_y = out_frac_limbs + km_guard + 1;
        let mut base = ShiftedReader::new(
            base_src,
            i64::from(base_shr_bits),
            l_y,
            kernels,
            sched,
            par_workers,
        )?;
        let mut delta = ShiftedReader::new(
            delta_src,
            delta_shift_bits as i64,
            l_y,
            kernels,
            sched,
            par_workers,
        )?;
        let has_delta = delta_src.limb_len() > 0;
        let mut buf_base = window_buf(l_y);
        let mut buf_d = window_buf(l_y);

        let mut writer = crate::ntt::StreamingProductWriter::new_with_allocation(
            store,
            out_frac_limbs,
            4 * 1024 * 1024,
        )?;
        let mut carry_or_borrow = 0u64;
        let mut guard_w = 0u64;
        let mut int_part = 0u64;
        let mut off = 0usize;
        while off < l_y {
            let take = (l_y - off).min(buf_base.len());
            base.next(&mut buf_base[..take])?;
            if has_delta {
                delta.next(&mut buf_d[..take])?;
                carry_or_borrow = add_or_sub_in_place_par(
                    kernels,
                    sched,
                    &mut buf_base[..take],
                    &buf_d[..take],
                    delta_neg,
                    carry_or_borrow,
                    par_workers,
                );
            }
            if km_guard > 0 && (km_guard - 1) >= off && (km_guard - 1) < off + take {
                guard_w = buf_base[(km_guard - 1) - off];
            }
            let int_idx = out_frac_limbs + km_guard;
            if int_idx >= off && int_idx < off + take {
                int_part = buf_base[int_idx - off];
            }
            let emit_lo = km_guard.saturating_sub(off).min(take);
            let emit_hi = int_idx.saturating_sub(off).min(take);
            if emit_hi > emit_lo {
                writer.push_slice_par(&buf_base[emit_lo..emit_hi], kernels, sched, par_workers)?;
            }
            off += take;
        }
        let sp = writer.finish(kernels)?;
        let w0 = whole_value_w0(sp.w0, false, 0);
        Ok((
            Self::from_stored_product(store, sp, false, 0, w0),
            guard_w,
            int_part,
        ))
    }
}

/// Modular inverse modulo `M61 = 2^61 - 1` (prime), via `a^(M61 - 2) mod M61`.
pub(crate) fn mul_1_in_place_par(
    kernels: &Kernels,
    sched: &Scheduler,
    buf: &mut [u64],
    scalar: u64,
    carry_in: u64,
    par_workers: usize,
) -> u64 {
    let n = buf.len();
    if n == 0 {
        return carry_in;
    }
    let pw = par_workers.max(1);
    if pw <= 1 || n < 16_384 {
        let mut c_out =
            unsafe { (kernels.active.mul_1)(buf.as_mut_ptr(), buf.as_ptr(), n as u64, scalar) };
        if carry_in != 0 {
            let mut c = carry_in;
            for w in buf.iter_mut() {
                let (s, ov) = w.overflowing_add(c);
                *w = s;
                c = u64::from(ov);
                if c == 0 {
                    break;
                }
            }
            c_out += c;
        }
        return c_out;
    }
    let blocks = pw.min(n / 4096).max(1);
    let blk = n.div_ceil(blocks);
    let mut carries = vec![0u64; blocks];
    let buf_addr = buf.as_mut_ptr() as usize;
    let car_addr = carries.as_mut_ptr() as usize;
    sched.par_for_leaf_max(blocks, 1, pw, |bi| {
        let lo = bi * blk;
        if lo >= n {
            return;
        }
        let cnt = (n - lo).min(blk);
        let ptr = unsafe { (buf_addr as *mut u64).add(lo) };
        let c = unsafe { (kernels.active.mul_1)(ptr, ptr as *const u64, cnt as u64, scalar) };
        unsafe {
            *(car_addr as *mut u64).add(bi) = c;
        }
    });
    let mut carry = carry_in;
    for bi in 0..blocks {
        let lo = bi * blk;
        if lo >= n {
            break;
        }
        let hi = (lo + blk).min(n);
        let mut c_out = carries[bi];
        if carry != 0 {
            let mut c = carry;
            for w in &mut buf[lo..hi] {
                let (s, ov) = w.overflowing_add(c);
                *w = s;
                c = u64::from(ov);
                if c == 0 {
                    break;
                }
            }
            c_out += c;
        }
        carry = c_out;
    }
    carry
}

fn add_or_sub_in_place_par(
    kernels: &Kernels,
    sched: &Scheduler,
    dst: &mut [u64],
    rhs: &[u64],
    is_sub: bool,
    carry_in: u64,
    par_workers: usize,
) -> u64 {
    let n = dst.len();
    debug_assert!(rhs.len() >= n);
    if n == 0 {
        return carry_in;
    }
    let pw = par_workers.max(1);
    if pw <= 1 || n < 16_384 {
        if is_sub {
            let mut b_out = unsafe {
                (kernels.active.sub_n)(dst.as_mut_ptr(), dst.as_ptr(), rhs.as_ptr(), n as u64)
            };
            if carry_in != 0 {
                let mut br = carry_in;
                for w in dst.iter_mut() {
                    let (d, ov) = w.overflowing_sub(br);
                    *w = d;
                    br = u64::from(ov);
                    if br == 0 {
                        break;
                    }
                }
                b_out += br;
            }
            return b_out;
        } else {
            let mut c_out = unsafe {
                (kernels.active.add_n)(dst.as_mut_ptr(), dst.as_ptr(), rhs.as_ptr(), n as u64)
            };
            if carry_in != 0 {
                let mut c = carry_in;
                for w in dst.iter_mut() {
                    let (s, ov) = w.overflowing_add(c);
                    *w = s;
                    c = u64::from(ov);
                    if c == 0 {
                        break;
                    }
                }
                c_out += c;
            }
            return c_out;
        }
    }
    let blocks = pw.min(n / 4096).max(1);
    let blk = n.div_ceil(blocks);
    let mut carries = vec![0u64; blocks];
    let dst_addr = dst.as_mut_ptr() as usize;
    let rhs_addr = rhs.as_ptr() as usize;
    let car_addr = carries.as_mut_ptr() as usize;
    sched.par_for_leaf_max(blocks, 1, pw, |bi| {
        let lo = bi * blk;
        if lo >= n {
            return;
        }
        let cnt = (n - lo).min(blk);
        let d_ptr = unsafe { (dst_addr as *mut u64).add(lo) };
        let r_ptr = unsafe { (rhs_addr as *const u64).add(lo) };
        let c = if is_sub {
            unsafe { (kernels.active.sub_n)(d_ptr, d_ptr as *const u64, r_ptr, cnt as u64) }
        } else {
            unsafe { (kernels.active.add_n)(d_ptr, d_ptr as *const u64, r_ptr, cnt as u64) }
        };
        unsafe {
            *(car_addr as *mut u64).add(bi) = c;
        }
    });
    let mut carry = carry_in;
    for bi in 0..blocks {
        let lo = bi * blk;
        if lo >= n {
            break;
        }
        let hi = (lo + blk).min(n);
        let mut c_out = carries[bi];
        if carry != 0 {
            if is_sub {
                let mut br = carry;
                for w in &mut dst[lo..hi] {
                    let (d, ov) = w.overflowing_sub(br);
                    *w = d;
                    br = u64::from(ov);
                    if br == 0 {
                        break;
                    }
                }
                c_out += br;
            } else {
                let mut c = carry;
                for w in &mut dst[lo..hi] {
                    let (s, ov) = w.overflowing_add(c);
                    *w = s;
                    c = u64::from(ov);
                    if c == 0 {
                        break;
                    }
                }
                c_out += c;
            }
        }
        carry = c_out;
    }
    carry
}

pub(crate) fn shl_in_place_par(
    sched: &Scheduler,
    buf: &mut [u64],
    sh: u32,
    carry_in: u64,
    par_workers: usize,
) -> u64 {
    let n = buf.len();
    if n == 0 || sh == 0 {
        return 0;
    }
    let rsh = 64 - sh;
    let next_carry = buf[n - 1] >> rsh;
    let pw = par_workers.max(1);
    if pw <= 1 || n < 16_384 {
        let mut c = carry_in;
        for w in buf.iter_mut() {
            let v = *w;
            *w = (v << sh) | c;
            c = v >> rsh;
        }
        return next_carry;
    }
    let blocks = pw.min(n / 4096).max(1);
    let blk = n.div_ceil(blocks);
    let mut boundary_in = vec![0u64; blocks];
    boundary_in[0] = carry_in;
    for bi in 1..blocks {
        let lo = bi * blk;
        if lo < n {
            boundary_in[bi] = buf[lo - 1] >> rsh;
        }
    }
    let buf_addr = buf.as_mut_ptr() as usize;
    let bin_addr = boundary_in.as_ptr() as usize;
    sched.par_for_leaf_max(blocks, 1, pw, |bi| {
        let lo = bi * blk;
        if lo >= n {
            return;
        }
        let hi = (lo + blk).min(n);
        let b_in = unsafe { *(bin_addr as *const u64).add(bi) };
        let sl = unsafe { std::slice::from_raw_parts_mut((buf_addr as *mut u64).add(lo), hi - lo) };
        for i in (1..sl.len()).rev() {
            sl[i] = (sl[i] << sh) | (sl[i - 1] >> rsh);
        }
        sl[0] = (sl[0] << sh) | b_in;
    });
    next_carry
}

/// Modular inverse modulo `M61 = 2^61 - 1` (prime), via `a^(M61 - 2) mod M61`.
#[inline]
pub fn mod61_inv(a: u64) -> u64 {
    if a == 0 {
        return 0;
    }
    let mut exp = ((1u64 << 61) - 1) - 2;
    let mut base = a;
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = mod61_mul(acc, base);
        }
        base = mod61_mul(base, base);
        exp >>= 1;
    }
    acc
}

/// An integer held either in `numbers` RAM (`BigNum`) or parked in `Store` (`ParkedBigNum`),
/// enabling zero-unpark handoff across Series, Finish, and Convert when out of core.
pub enum MaybeParked<'a> {
    Ram(BigNum),
    Parked(ParkedBigNum<'a>),
}

impl<'a> MaybeParked<'a> {
    #[inline]
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Ram(bn) => bn.is_zero(),
            Self::Parked(pb) => pb.is_zero(),
        }
    }

    #[inline]
    pub fn is_parked(&self) -> bool {
        matches!(self, Self::Parked(_))
    }

    #[inline]
    pub fn limb_len(&self) -> usize {
        match self {
            Self::Ram(bn) => bn.limbs.len(),
            Self::Parked(pb) => pb.limb_len,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        (self.limb_len() as u64).saturating_mul(8)
    }

    #[inline]
    pub fn body_bits(&self) -> u64 {
        match self {
            Self::Ram(bn) => bn.body_bits(),
            Self::Parked(pb) => pb.body_bits(),
        }
    }

    #[inline]
    pub fn neg(&self) -> bool {
        match self {
            Self::Ram(bn) => bn.neg,
            Self::Parked(pb) => pb.neg,
        }
    }

    #[inline]
    pub fn shift(&self) -> u64 {
        match self {
            Self::Ram(bn) => bn.shift,
            Self::Parked(pb) => pb.shift,
        }
    }

    #[inline]
    pub fn whole_w0(&self) -> u64 {
        match self {
            Self::Ram(bn) => bn.w0(),
            Self::Parked(pb) => pb.chk.c0,
        }
    }

    #[inline]
    pub fn limbs_w0(&self) -> u64 {
        match self {
            Self::Ram(bn) => bn.limbs_w0(),
            Self::Parked(pb) => pb.limbs_w0(),
        }
    }

    #[inline]
    pub fn as_compact_source<'s>(
        &'s self,
        telemetry: &'s Telemetry,
    ) -> crate::ntt::CompactLimbSource<'s> {
        match self {
            Self::Ram(bn) => crate::ntt::CompactLimbSource::InRam(&bn.limbs),
            Self::Parked(pb) => crate::ntt::CompactLimbSource::InStore {
                parked: pb,
                telemetry,
            },
        }
    }

    #[inline]
    pub fn as_compact_slice<'s>(
        &'s self,
        start_limb: usize,
        limb_len: usize,
        telemetry: &'s Telemetry,
    ) -> crate::ntt::CompactLimbSource<'s> {
        match self {
            Self::Ram(bn) => {
                let lo = start_limb.min(bn.limbs.len());
                let hi = (lo + limb_len).min(bn.limbs.len());
                crate::ntt::CompactLimbSource::InRam(&bn.limbs[lo..hi])
            }
            Self::Parked(pb) => {
                let lo = start_limb.min(pb.limb_len);
                let len = limb_len.min(pb.limb_len - lo);
                crate::ntt::CompactLimbSource::InStoreSlice {
                    parked: pb,
                    start_limb: lo,
                    limb_len: len,
                    telemetry,
                }
            }
        }
    }

    #[inline]
    pub fn as_ckpt_val(&self) -> CheckpointVal<'_> {
        match self {
            Self::Ram(bn) => CheckpointVal::Ram(bn),
            Self::Parked(pb) => CheckpointVal::Parked(pb),
        }
    }

    pub fn read_limb_at(
        &self,
        idx: usize,
        kernels: &Kernels,
        telemetry: &Telemetry,
    ) -> Result<u64, crate::store::StoreError> {
        match self {
            Self::Ram(bn) => Ok(bn.limbs.get(idx).copied().unwrap_or(0)),
            Self::Parked(pb) => pb.read_limb_at(idx, kernels, telemetry),
        }
    }

    pub fn compute_slice_w0(
        &self,
        start_limb: usize,
        limb_len: usize,
        kernels: &Kernels,
        sched: &Scheduler,
        par_workers: usize,
        telemetry: &Telemetry,
    ) -> Result<u64, crate::store::StoreError> {
        match self {
            Self::Ram(bn) => {
                if limb_len == 0 || start_limb >= bn.limbs.len() {
                    return Ok(0);
                }
                let actual = limb_len.min(bn.limbs.len() - start_limb);
                if start_limb == 0 && actual == bn.limbs.len() {
                    Ok(bn.limbs_w0())
                } else {
                    Ok(crate::check::compute_limbs_w0_par(
                        kernels,
                        sched,
                        &bn.limbs[start_limb..(start_limb + actual)],
                        par_workers,
                    ))
                }
            }
            Self::Parked(pb) => {
                pb.compute_slice_w0(start_limb, limb_len, kernels, sched, par_workers, telemetry)
            }
        }
    }

    pub fn ensure_parked(
        self,
        ctx: &MulCtx<'a>,
        point_id: u64,
        max_workers: usize,
    ) -> Result<ParkedBigNum<'a>, MulError> {
        match self {
            Self::Parked(pb) => Ok(pb),
            Self::Ram(bn) => ParkedBigNum::park_bignum_sync(ctx, point_id, bn, max_workers),
        }
    }

    pub fn into_bignum(
        self,
        ctx: &MulCtx<'_>,
        point_id: u64,
        max_workers: usize,
    ) -> Result<BigNum, MulError> {
        match self {
            Self::Ram(bn) => Ok(bn),
            Self::Parked(pb) => pb.unpark_bignum_sync(ctx, point_id, max_workers),
        }
    }
}

impl<'a> ParkedBigNum<'a> {

    fn finish_unpark_raw_inner(
        &mut self,
        ctx: &MulCtx<'_>,
        mut stage: ParkedReadStage,
        point_id: u64,
        max_workers: usize,
    ) -> Result<LimbVec, MulError> {
        let Some(ext) = self.ext.take() else {
            return Ok(empty_limb_vec());
        };
        let st = self.store;
        let payload_bytes = self.payload_bytes;
        let limb_len = self.limb_len;
        let (Some(plan), Some(mut slot_buf)) = (stage.plan.take(), stage.slot_buf.take()) else {
            st.free(ext);
            st.note_parked_free(payload_bytes);
            return Err(MulError::NeedRollback(point_id));
        };

        let dev = &st.devices[plan.extent.device_idx];
        let slot = plan.piece_slot_bytes;
        let p_limbs = plan.piece_limbs;
        let mut out = crate::limb::take_limb_buf_uninit(limb_len);
        unsafe {
            out.set_len(limb_len);
        }

        let scrub_res: Result<(), crate::store::StoreError> =
            if max_workers > 1 && plan.pieces.len() >= 4 {
                let base_addr = slot_buf.as_mut_ptr() as usize;
                let dst_addr = out.as_mut_ptr() as usize;
                let err_flag = std::sync::atomic::AtomicBool::new(false);
                let first_err: std::sync::Mutex<Option<crate::store::StoreError>> =
                    std::sync::Mutex::new(None);
                ctx.sched.par_for_max(plan.pieces.len(), 1, max_workers, |idx| {
                    if err_flag.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let pe = &plan.pieces[idx];
                    let slot_mut = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + pe.buf_byte_off) as *mut u8, slot)
                    };
                    if let Err(e) = dev.scrub_or_repair_slot_in_place(
                        &ext,
                        pe.piece_id,
                        slot_mut,
                        ctx.kernels,
                        ctx.telemetry,
                        &st.bytes_moved,
                        false,
                    ) {
                        err_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        return;
                    }
                    let copy_l = limb_len.saturating_sub(pe.host_limb_offset).min(p_limbs);
                    if copy_l > 0 {
                        unsafe {
                            copy_slot_bytes_to_u64(
                                slot_mut.as_ptr(),
                                (dst_addr as *mut u64).add(pe.host_limb_offset),
                                copy_l,
                            );
                        }
                    }
                });
                match first_err.into_inner().unwrap() {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            } else {
                let raw_bytes = unsafe { slot_buf.as_import_slice_mut() };
                let mut res = Ok(());
                for pe in &plan.pieces {
                    let slot_mut = &mut raw_bytes[pe.buf_byte_off..(pe.buf_byte_off + slot)];
                    if let Err(e) = dev.scrub_or_repair_slot_in_place(
                        &ext,
                        pe.piece_id,
                        slot_mut,
                        ctx.kernels,
                        ctx.telemetry,
                        &st.bytes_moved,
                        false,
                    ) {
                        res = Err(e);
                        break;
                    }
                    let copy_l = limb_len.saturating_sub(pe.host_limb_offset).min(p_limbs);
                    if copy_l > 0 {
                        unsafe {
                            copy_slot_bytes_to_u64(
                                slot_mut.as_ptr(),
                                out.as_mut_ptr().add(pe.host_limb_offset),
                                copy_l,
                            );
                        }
                    }
                }
                res
            };

        st.free(ext);
        st.note_parked_free(payload_bytes);
        drop(slot_buf);

        if scrub_res.is_err() {
            crate::limb::put_limb_buf(out);
            let rung = ctx.ladder.claim_rung(point_id, Rung::GoBack);
            return match rung {
                Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                _ => Err(MulError::FatalStop(
                    "Parked number piece failed beyond rollback ladder".to_string(),
                )),
            };
        }
        Ok(out)
    }
}

impl<'a> MulCtx<'a> {
    /// Multiply two operands (either in RAM or parked in `Store`) via out-of-core NTT, streaming
    /// inputs directly into `ntt_split` and streaming the CRT + carry-propagated product directly
    /// into a `Store` extent (`ParkedBigNum`) without materializing whole operands or product in
    /// RAM (Section 6 & 10). Enforces Section 11's whole-product `w0` check and Rung 2/3 recovery.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_compact_to_parked(
        &self,
        point_id: u64,
        spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b_src: crate::ntt::CompactLimbSource<'_>,
        b_neg: bool,
        b_shift: u64,
        b_whole_w0: u64,
    ) -> Result<ParkedBigNum<'a>, MulError> {
        self.mul_compact_to_parked_ext(
            point_id,
            spec,
            a_src,
            a_neg,
            a_shift,
            a_whole_w0,
            Some((b_src, b_neg, b_shift, b_whole_w0)),
            None,
            None,
        )
    }

    /// Unified out-of-core store-to-store NTT product/square (`b_opt == None` squares `a_src` with
    /// one forward transform!), with optional output limb cap (`out_limbs_cap`) and optional
    /// expected raw-limbs check word (`expected_limbs_w0`, used for truncated exact division).
    #[allow(clippy::too_many_arguments)]
    pub fn mul_compact_to_parked_ext(
        &self,
        point_id: u64,
        spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b_opt: Option<(crate::ntt::CompactLimbSource<'_>, bool, u64, u64)>,
        out_limbs_cap: Option<usize>,
        expected_limbs_w0: Option<u64>,
    ) -> Result<ParkedBigNum<'a>, MulError> {
        let Some(st) = self.store else {
            return Err(MulError::NeedRollback(point_id));
        };
        let la = a_src.limb_len();
        let (lb, out_neg, out_shift, exp_whole_w0) = match b_opt {
            Some((b_src, b_neg, b_shift, b_whole_w0)) => (
                b_src.limb_len(),
                a_neg ^ b_neg,
                a_shift + b_shift,
                mod61_mul(a_whole_w0, b_whole_w0),
            ),
            None => (la, false, a_shift.saturating_mul(2), mod61_mul(a_whole_w0, a_whole_w0)),
        };
        if la == 0 || lb == 0 || out_limbs_cap == Some(0) {
            return Ok(ParkedBigNum::zero(st));
        }
        let full_out = la + lb;
        let out_limbs = out_limbs_cap.map_or(full_out, |c| c.min(full_out));

        let mut ooc_spec = spec;
        ooc_spec.out_of_core = true;
        {
            let (live_now, _backed, cap_live) = crate::arena::active_arenas_live_and_cap();
            if cap_live > 0 && cap_live < (usize::MAX as u64) && live_now > cap_live / 16 {
                self.clear_ooc_tls_scratch();
                let (l2, _, _) = crate::arena::active_arenas_live_and_cap();
                if l2 > cap_live / 4 {
                    self.clear_ooc_transient_caches();
                }
            }
        }

        loop {
            let k_ref = self.kernels_at(point_id);
            let fwd_a = crate::ntt::ntt_forward_source(
                k_ref,
                self.ntt_cache,
                self.sched,
                Some(st),
                a_src,
                ooc_spec,
            );
            let mut fa = match fwd_a {
                Ok(f) => f,
                Err(_) => {
                    return match self.ladder.claim_rung(point_id, Rung::GoBack) {
                        Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                        _ => Err(MulError::FatalStop(
                            "Out-of-core parked forward transform failed beyond ladder".to_string(),
                        )),
                    };
                }
            };
            let mut fb_opt = if let Some((b_src, _, _, _)) = b_opt {
                match crate::ntt::ntt_forward_source(
                    k_ref,
                    self.ntt_cache,
                    self.sched,
                    Some(st),
                    b_src,
                    ooc_spec,
                ) {
                    Ok(f) => Some(f),
                    Err(_) => {
                        fa.release_store(Some(st));
                        return match self.ladder.claim_rung(point_id, Rung::GoBack) {
                            Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                            _ => Err(MulError::FatalStop(
                                "Out-of-core parked forward transform failed beyond ladder"
                                    .to_string(),
                            )),
                        };
                    }
                }
            } else {
                None
            };
            let comb_res = crate::ntt::ntt_combine_and_inverse_to_store(
                k_ref,
                self.ntt_cache,
                self.sched,
                st,
                self.telemetry,
                &mut fa,
                fb_opt.as_mut().map(crate::ntt::NttOperand::Owned),
                None,
                out_limbs,
            );
            fa.release_store(Some(st));
            if let Some(mut fb) = fb_opt {
                fb.release_store(Some(st));
            }

            match comb_res {
                Ok(sp) => {
                    let check_ok = if let Some(exp_raw) = expected_limbs_w0 {
                        sp.w0 == exp_raw
                    } else if out_limbs_cap.is_none() {
                        whole_value_w0(sp.w0, out_neg, out_shift) == exp_whole_w0
                    } else {
                        true
                    };
                    if check_ok {
                        let final_neg = if sp.limb_len == 0 { false } else { out_neg };
                        let final_sh = if sp.limb_len == 0 { 0 } else { out_shift };
                        let final_w0 = whole_value_w0(sp.w0, final_neg, final_sh);
                        return Ok(ParkedBigNum::from_stored_product(
                            st, sp, final_neg, final_sh, final_w0,
                        ));
                    }
                    if let Some(h) = sp.extent {
                        st.free(h);
                    }
                    self.telemetry
                        .record_retry(crate::par::current_core_id(), 0, None);
                    let rung = self.ladder.claim_rung(point_id, Rung::MakeAgain);
                    match rung {
                        Rung::Correct | Rung::MakeAgain => continue,
                        Rung::GoBack => return Err(MulError::NeedRollback(point_id)),
                        Rung::Stop => {
                            return Err(MulError::FatalStop(
                                "Out-of-core parked product check failed across all ladder rungs"
                                    .to_string(),
                            ));
                        }
                    }
                }
                Err(_) => {
                    return match self.ladder.claim_rung(point_id, Rung::GoBack) {
                        Rung::GoBack => Err(MulError::NeedRollback(point_id)),
                        _ => Err(MulError::FatalStop(
                            "Out-of-core parked combine failed beyond rollback ladder".to_string(),
                        )),
                    };
                }
            }
        }
    }

    /// Release idle per-worker TLS scratch and `STAGE_BUF_POOL` buffers back to `ArenaSet` while
    /// keeping precomputed NTT twiddle tables (`NttTableCache` + `TLS_TW`) warm (~50 us, zero
    /// OS decommits, zero twiddle rebuilds).
    pub fn clear_ooc_tls_scratch(&self) {
        let clear_one = || {
            crate::limb::clear_tls_scratch();
            crate::splitting::clear_tls_scratch();
            crate::radix::clear_tls_scratch();
            crate::fft::clear_tls_fwd_pool();
            crate::ntt::clear_tls_scratch_only();
            crate::store::clear_tls_stage_buf();
        };
        if self.sched.is_top_level() {
            self.sched.on_each_worker(clear_one);
        } else {
            clear_one();
        }
    }

    /// Release dynamic NTT twiddle caches and per-worker TLS scratch / stage buffers when running
    /// top-level out-of-core steps so live arena memory stays minimal across stages and large
    /// staggered/OOC products (zero-cost no-op for in-RAM runs; deadlock-free when called nested).
    pub fn clear_ooc_transient_caches(&self) {
        self.ntt_cache.clear_dynamic_caches();
        let clear_one = || {
            crate::limb::clear_tls_scratch();
            crate::splitting::clear_tls_scratch();
            crate::radix::clear_tls_scratch();
            crate::fft::clear_tls_fwd_pool();
            crate::ntt::clear_tls_bufs();
            crate::store::clear_tls_stage_buf();
        };
        if self.sched.is_top_level() {
            self.sched.on_each_worker(clear_one);
        } else {
            clear_one();
        }
    }

    /// Reclaim idle TLS scratch/stage pools (keeping twiddles warm unless still over `eff_cap / 10`)
    /// and return the remaining safe headroom (bytes) inside the active `ArenaSet`'s `soft_cap`.
    pub fn staggered_safe_cap_bytes(&self, plan: &crate::plan::Plan) -> u64 {
        let rem_ram = plan
            .ram_numbers_allocation
            .saturating_add(plan.ram_transform_allocation);
        let (mut live_now, _backed, cap_live) = crate::arena::active_arenas_live_and_cap();
        let eff_cap = if cap_live > 0 && cap_live < (usize::MAX as u64) {
            cap_live
        } else {
            rem_ram
        };
        let cache_clear_thresh = if eff_cap < 768 * 1024 * 1024 {
            eff_cap / 10
        } else if eff_cap <= 2560 * 1024 * 1024 {
            12 * 1024 * 1024
        } else {
            eff_cap / 8
        };
        if plan.out_of_core && live_now > cache_clear_thresh.min(eff_cap / 24) {
            self.clear_ooc_tls_scratch();
            let (l2, _, _) = crate::arena::active_arenas_live_and_cap();
            live_now = l2;
            if live_now > cache_clear_thresh {
                self.clear_ooc_transient_caches();
                let (l3, _, _) = crate::arena::active_arenas_live_and_cap();
                live_now = l3;
            }
        }
        crate::plan::compute_staggered_safe_cap(eff_cap, self.sched.num_workers(), live_now)
    }

    /// Select a staggered in-RAM 2D `NttSpec` for `ntt_mul_sources_in_ram_to_limbs` (trying
    /// `packed = true` if unpacked exceeds headroom) whose peak RAM fits within `safe_cap`.
    fn pick_staggered_in_ram_spec(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        la: usize,
        lb_opt: Option<usize>,
        out_limbs: usize,
        a_in_store: bool,
        b_in_store: bool,
    ) -> Option<NttSpec> {
        if base_spec.out_of_core
            || base_spec.rows <= 1
            || base_spec.cols < 64
            || base_spec.extra_sweeps != 0
        {
            return None;
        }
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let mut cands = [Some(base_spec), None];
        if !base_spec.packed
            && base_spec.cols.is_multiple_of(8)
            && base_spec.tile_cols.is_multiple_of(8)
        {
            let mut sp = base_spec;
            sp.packed = true;
            cands[1] = Some(sp);
        }
        for sp in cands.into_iter().flatten() {
            if let Some(peak) = crate::ntt::ntt_staggered_in_ram_peak_bytes(
                &sp,
                la,
                lb_opt,
                out_limbs,
                a_in_store,
                b_in_store,
            ) && peak <= safe_cap
            {
                return Some(sp);
            }
        }
        None
    }

    /// Select a staggered in-RAM 2D `NttSpec` for `ntt_mul_sources_in_ram_to_store` (in-place
    /// Sweep 3 + streaming row-by-row CRT, zero full `out_vec`!), returning `(spec, safe_cap)`.
    fn pick_staggered_in_ram_spec_to_store(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        has_b: bool,
    ) -> Option<(NttSpec, u64)> {
        if base_spec.out_of_core
            || base_spec.negacyclic
            || base_spec.wrap_cyclic
            || base_spec.rows <= 1
            || base_spec.cols < 64
            || base_spec.extra_sweeps != 0
        {
            return None;
        }
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let mut cands = [Some(base_spec), None];
        if !base_spec.packed
            && base_spec.cols.is_multiple_of(8)
            && base_spec.tile_cols.is_multiple_of(8)
        {
            let mut sp = base_spec;
            sp.packed = true;
            cands[1] = Some(sp);
        }
        for sp in cands.into_iter().flatten() {
            if let Some(peak) = crate::ntt::ntt_staggered_in_ram_to_store_peak_bytes(&sp, has_b)
                && peak <= safe_cap
            {
                return Some((sp, safe_cap));
            }
        }
        None
    }

    /// Make the whole product of `point_id` by a route that serves only some products, and once
    /// more as it was where `is_right` finds its check word wrong. `discard` gives back what was
    /// made and tells the page it lay in, `0` for the store. `None` where the route has no room
    /// for the product or it has come out wrong twice: the general route then makes it, with the
    /// reference kernels in the second case (Section 11).
    fn once_more<T>(
        &self,
        point_id: u64,
        make: impl Fn() -> Option<T>,
        is_right: impl Fn(&T) -> bool,
        discard: impl Fn(T) -> usize,
    ) -> Option<T> {
        while self.ladder.recomputes(point_id) < 2 {
            let made = make()?;
            if is_right(&made) {
                return Some(made);
            }
            self.telemetry
                .record_retry(crate::par::current_core_id(), discard(made), None);
            self.ladder.claim_rung(point_id, Rung::MakeAgain);
        }
        None
    }

    /// `try_mul_compact_in_ram_staggered_to_limbs` for a whole product, whose check word is `exp_w0`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_whole_in_ram_staggered_to_limbs(
        &self,
        point_id: u64,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        b_src: crate::ntt::CompactLimbSource<'_>,
        out_limbs: usize,
        exp_w0: u64,
    ) -> Option<LimbVec> {
        let made = self.once_more(
            point_id,
            || {
                self.try_mul_compact_in_ram_staggered_to_limbs(
                    plan,
                    base_spec,
                    a_src,
                    Some(b_src),
                    0,
                    out_limbs,
                )
                .ok()
                .flatten()
            },
            |&(_, w0)| w0 == exp_w0,
            |(limbs, _)| {
                let page = slice_page_addr(&limbs);
                crate::limb::put_limb_buf(limbs);
                page
            },
        );
        made.map(|(limbs, _)| limbs)
    }

    /// Multiply (or square when `b_opt.is_none()`) compact RAM/Store sources through the staggered
    /// in-RAM 2D NTT path into a `LimbVec`, returning `Ok(None)` if `spec` does not fit the safe
    /// RAM cap (so caller can fall back cleanly to out-of-core NTT).
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_compact_in_ram_staggered_to_limbs(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        b_opt: Option<crate::ntt::CompactLimbSource<'_>>,
        b_shift_bits: u64,
        out_limbs: usize,
    ) -> Result<Option<(LimbVec, u64)>, MulError> {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(spec) = self.pick_staggered_in_ram_spec(
            plan,
            base_spec,
            a_src.limb_len(),
            b_opt.map(|b| if b_shift_bits > 0 { 0 } else { b.limb_len() }),
            out_limbs,
            a_src.as_store_slice().is_some(),
            b_shift_bits == 0 && b_opt.is_some_and(|b| b.as_store_slice().is_some()),
        ) else {
            return Ok(None);
        };
        match crate::ntt::ntt_mul_sources_in_ram_to_limbs(
            self.kernels,
            self.ntt_cache,
            self.sched,
            a_src,
            b_opt,
            b_shift_bits,
            spec,
            out_limbs,
        ) {
            Ok(res) => Ok(Some(res)),
            Err(_) => Ok(None),
        }
    }

    /// Multiply/square wrapped (`mod 2^L - 1`, `L % 64 == 0`) compact sources through staggered
    /// in-RAM 2D NTT streaming CRT to a temporary `Store` extent so `prod_grid` and `out_vec` are
    /// never live simultaneously in RAM.
    #[allow(clippy::too_many_arguments)]
    /// Staggered in-RAM wrapped (`mod 2^L - 1`, `L % 64 == 0`) 2D NTT extracting ONLY `[win_start..l_limbs)`
    /// and the folded bottom 8 limbs directly into RAM (zero Store I/O!), or via a bounded `win_len`
    /// Store extent when `prod_grid + win_buf` exceeds `safe_cap`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_compact_wrapped_window_to_limbs(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        use_prime_batched: bool,
        a_src: crate::ntt::CompactLimbSource<'_>,
        b_opt: Option<crate::ntt::CompactLimbSource<'_>>,
        b_shift_bits: u64,
        l_limbs: usize,
        win_start: usize,
    ) -> Result<Option<([u64; 8], LimbVec, usize, u64)>, MulError> {
        if self.fault_hook.is_some() || win_start < 32 || win_start >= l_limbs {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        if base_spec.out_of_core
            || base_spec.negacyclic
            || !base_spec.wrap_cyclic
            || base_spec.rows <= 1
            || base_spec.cols < 64
            || base_spec.extra_sweeps != 0
        {
            return Ok(None);
        }
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let row_limbs = if (base_spec.cols * (base_spec.coeff_bits as usize)).is_multiple_of(64) {
            (base_spec.cols * (base_spec.coeff_bits as usize)) / 64
        } else {
            0
        };
        let aligned_start = if row_limbs > 0 && win_start >= row_limbs {
            (win_start / row_limbs) * row_limbs
        } else {
            win_start
        };
        let win_len = l_limbs - win_start;
        let win_bytes = (win_len as u64).saturating_mul(8);
        let aligned_bytes = ((l_limbs - aligned_start) as u64).saturating_mul(8);
        if win_bytes > safe_cap {
            return Ok(None);
        }
        if !use_prime_batched {
            let planes = base_spec.k_primes + usize::from(b_opt.is_some());
            if let Some(pk) = crate::ntt::ntt_staggered_planes_peak_bytes(&base_spec, planes, true)
                && pk
                    .saturating_add(aligned_bytes)
                    .saturating_add(4 * 1024 * 1024)
                    <= safe_cap
            {
                return match crate::ntt::ntt_mul_sources_in_ram_wrapped_window_to_limbs(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    st,
                    a_src,
                    b_opt,
                    b_shift_bits,
                    base_spec,
                    l_limbs,
                    win_start,
                    safe_cap,
                ) {
                    Ok(res) => Ok(res),
                    Err(_) => Ok(None),
                };
            }
        } else if win_bytes.saturating_add(48 * 1024 * 1024) <= safe_cap {
            return match crate::ntt::ntt_mul_sources_prime_batched_wrapped_window_to_limbs(
                self.kernels,
                self.ntt_cache,
                self.sched,
                st,
                self.telemetry,
                a_src,
                b_opt,
                b_shift_bits,
                base_spec,
                l_limbs,
                win_start,
                safe_cap,
            ) {
                Ok(res) => Ok(res),
                Err(_) => Ok(None),
            };
        }
        let guard_lo_bit = (win_start as u64).saturating_mul(64);
        let hi_res = if use_prime_batched {
            crate::ntt::ntt_mul_sources_prime_batched_wrapped_extract_hi_to_store(
                self.kernels,
                self.ntt_cache,
                self.sched,
                st,
                self.telemetry,
                a_src,
                b_opt,
                b_shift_bits,
                base_spec,
                l_limbs,
                guard_lo_bit,
                win_start,
                safe_cap,
            )
        } else {
            let planes = base_spec.k_primes + usize::from(b_opt.is_some());
            if !crate::ntt::ntt_staggered_planes_peak_bytes(&base_spec, planes, true)
                .is_some_and(|pk| pk <= safe_cap)
            {
                return Ok(None);
            }
            crate::ntt::ntt_mul_sources_in_ram_wrapped_extract_hi_to_store(
                self.kernels,
                self.ntt_cache,
                self.sched,
                st,
                a_src,
                b_opt,
                b_shift_bits,
                base_spec,
                l_limbs,
                guard_lo_bit,
                win_start,
                safe_cap,
            )
        };
        let Ok(out) = hi_res else {
            return Ok(None);
        };
        let pb = ParkedBigNum::from_stored_product(st, out.hi_out, false, 0, out.wrapped_w0);
        if !out.carry_ok {
            drop(pb);
            return Ok(None);
        }
        let mut win_buf = crate::limb::take_limb_buf_uninit(win_len);
        unsafe {
            win_buf.set_len(win_len);
        }
        let have = pb.limb_len.min(win_len);
        if have > 0
            && pb
                .read_limb_range_par(
                    0,
                    &mut win_buf[..have],
                    self.kernels,
                    self.sched,
                    base_spec.par_workers.max(1),
                    self.telemetry,
                )
                .is_err()
        {
            crate::limb::put_limb_buf(win_buf);
            drop(pb);
            return Ok(None);
        }
        drop(pb);
        if have < win_len {
            win_buf[have..win_len].fill(0);
        }
        Ok(Some((out.lo8, win_buf, win_start, out.wrapped_w0)))
    }

    pub fn try_mul_compact_in_ram_wrapped_via_store(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        b_opt: Option<crate::ntt::CompactLimbSource<'_>>,
        b_shift_bits: u64,
        l_limbs: usize,
    ) -> Result<Option<(LimbVec, u64)>, MulError> {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        if base_spec.out_of_core
            || base_spec.negacyclic
            || !base_spec.wrap_cyclic
            || base_spec.rows <= 1
            || base_spec.cols < 64
            || base_spec.extra_sweeps != 0
        {
            return Ok(None);
        }
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let planes = base_spec.k_primes + usize::from(b_opt.is_some());
        if (l_limbs as u64).saturating_mul(8) > safe_cap
            || !crate::ntt::ntt_staggered_planes_peak_bytes(&base_spec, planes, true)
                .is_some_and(|pk| pk <= safe_cap)
        {
            return Ok(None);
        }
        match crate::ntt::ntt_mul_sources_in_ram_wrapped_to_limbs_via_store(
            self.kernels,
            self.ntt_cache,
            self.sched,
            st,
            a_src,
            b_opt,
            b_shift_bits,
            base_spec,
            l_limbs,
            safe_cap,
            self.telemetry,
        ) {
            Ok(res) => Ok(Some(res)),
            Err(_) => Ok(None),
        }
    }

    /// Multiply/square wrapped (`mod 2^L - 1`, `L % 64 == 0`) compact sources through prime-batched
    /// in-RAM Sweep 1+2+3A -> Store-CRT (`1` plane for squaring, `2` for multiply), writing CRT
    /// output directly into `LimbVec` when it fits `safe_cap` after sweep planes are freed!
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_compact_prime_batched_wrapped_to_limbs(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        b_opt: Option<crate::ntt::CompactLimbSource<'_>>,
        b_shift_bits: u64,
        l_limbs: usize,
    ) -> Result<Option<(LimbVec, u64)>, MulError> {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        if base_spec.out_of_core
            || base_spec.negacyclic
            || !base_spec.wrap_cyclic
            || base_spec.rows <= 1
            || base_spec.cols < 64
            || base_spec.extra_sweeps != 0
        {
            return Ok(None);
        }
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let min_planes = if b_opt.is_some() { 2usize } else { 1usize };
        if (l_limbs as u64).saturating_mul(8) > safe_cap
            || !crate::ntt::ntt_prime_batched_peak_bytes(&base_spec, min_planes, true)
                .is_some_and(|pk| pk <= safe_cap)
        {
            return Ok(None);
        }
        match crate::ntt::ntt_mul_sources_prime_batched_wrapped_to_limbs(
            self.kernels,
            self.ntt_cache,
            self.sched,
            st,
            self.telemetry,
            a_src,
            b_opt,
            b_shift_bits,
            base_spec,
            l_limbs,
            safe_cap,
        ) {
            Ok(res) => Ok(Some(res)),
            Err(_) => Ok(None),
        }
    }

    /// Staggered in-RAM wrapped (`mod 2^L - 1`, `L % 64 == 0`) 2D NTT streaming ONLY the top
    /// slice `[r_start_word .. l_limbs)` directly into `Store` (never materializes `l_limbs`!).
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_compact_in_ram_wrapped_extract_hi_to_store(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        b_opt: Option<crate::ntt::CompactLimbSource<'_>>,
        b_shift_bits: u64,
        l_limbs: usize,
        guard_lo_bit: u64,
        r_start_word: usize,
    ) -> Result<Option<crate::ntt::WrappedExtractHiOut>, MulError> {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let planes = base_spec.k_primes + usize::from(b_opt.is_some());
        if !crate::ntt::ntt_staggered_planes_peak_bytes(&base_spec, planes, true)
            .is_some_and(|pk| pk <= safe_cap)
        {
            return Ok(None);
        }
        match crate::ntt::ntt_mul_sources_in_ram_wrapped_extract_hi_to_store(
            self.kernels,
            self.ntt_cache,
            self.sched,
            st,
            a_src,
            b_opt,
            b_shift_bits,
            base_spec,
            l_limbs,
            guard_lo_bit,
            r_start_word,
            safe_cap,
        ) {
            Ok(res) => Ok(Some(res)),
            Err(_) => Ok(None),
        }
    }

    /// Prime-batched wrapped (`mod 2^L - 1`, `L % 64 == 0`) 2D NTT streaming ONLY the top slice
    /// `[r_start_word .. l_limbs)` directly into `Store` (works even when `l_bytes > safe_cap`!).
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_compact_prime_batched_wrapped_extract_hi_to_store(
        &self,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        b_opt: Option<crate::ntt::CompactLimbSource<'_>>,
        b_shift_bits: u64,
        l_limbs: usize,
        guard_lo_bit: u64,
        r_start_word: usize,
    ) -> Result<Option<crate::ntt::WrappedExtractHiOut>, MulError> {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let min_planes = if b_opt.is_some() { 2usize } else { 1usize };
        if !crate::ntt::ntt_prime_batched_peak_bytes(&base_spec, min_planes, true)
            .is_some_and(|pk| pk <= safe_cap)
        {
            return Ok(None);
        }
        match crate::ntt::ntt_mul_sources_prime_batched_wrapped_extract_hi_to_store(
            self.kernels,
            self.ntt_cache,
            self.sched,
            st,
            self.telemetry,
            a_src,
            b_opt,
            b_shift_bits,
            base_spec,
            l_limbs,
            guard_lo_bit,
            r_start_word,
            safe_cap,
        ) {
            Ok(res) => Ok(Some(res)),
            Err(_) => Ok(None),
        }
    }

    /// Try a fused staggered in-RAM binary-splitting merge directly between `Store`-parked
    /// children and `Store`-parked parents:
    /// - When `(2*k + 1)` planes fit RAM: returns `Ok(Some((t_out, Some(q_out), p_out_opt)))` in
    ///   9 transforms (7 at root), matching full-RAM `ntt_fused_merge`.
    /// - When `(k + 2)` planes fit RAM: returns `Ok(Some((t_out, None, None)))` (fused `T_out`
    ///   with zero intermediate `qt1`/`pt2`/`add` Store I/O; caller computes `q_out` / `p_out`).
    /// Every returned extent is verified against its exact `mod61` check word!
    #[allow(clippy::too_many_arguments)]
    pub fn try_fused_merge_parked_staggered(
        &self,
        point_id: u64,
        plan: &crate::plan::Plan,
        shares: &crate::tier::Shares,
        cal: &crate::plan::Calibration,
        par_workers: usize,
        lp: &MaybeParked<'a>,
        lq: &MaybeParked<'a>,
        lt: &MaybeParked<'a>,
        rp_opt: Option<&MaybeParked<'a>>,
        rq: &MaybeParked<'a>,
        rt: &MaybeParked<'a>,
    ) -> Result<Option<(ParkedBigNum<'a>, Option<ParkedBigNum<'a>>, Option<ParkedBigNum<'a>>)>, MulError>
    {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        let q2_src = rq.as_compact_source(self.telemetry);
        let t1_src = lt.as_compact_source(self.telemetry);
        let q1_src = lq.as_compact_source(self.telemetry);
        let p1_src = lp.as_compact_source(self.telemetry);
        let t2_src = rt.as_compact_source(self.telemetry);
        let p2_src_opt = rp_opt.map(|rp| rp.as_compact_source(self.telemetry));
        if q2_src.limb_len() == 0
            || t1_src.limb_len() == 0
            || q1_src.limb_len() == 0
            || p1_src.limb_len() == 0
            || t2_src.limb_len() == 0
            || p2_src_opt.is_some_and(|s| s.limb_len() == 0)
        {
            return Ok(None);
        }
        let sh_qt = rq.shift().saturating_add(lt.shift());
        let sh_pt = lp.shift().saturating_add(rt.shift());
        let base_sh = sh_qt.min(sh_pt);
        let q2_extra_sh = sh_qt - base_sh;
        let p1_extra_sh = sh_pt - base_sh;
        if q2_extra_sh > rq.shift().saturating_add(lq.shift())
            || rp_opt.is_some_and(|rp| p1_extra_sh > lp.shift().saturating_add(rp.shift()))
        {
            return Ok(None);
        }
        let q2_eff_limbs = q2_src.limb_len().saturating_add(q2_extra_sh.div_ceil(64) as usize);
        let p1_eff_limbs = p1_src.limb_len().saturating_add(p1_extra_sh.div_ceil(64) as usize);
        let t_out_limbs = (q2_eff_limbs + t1_src.limb_len())
            .max(p1_eff_limbs + t2_src.limb_len())
            .saturating_add(1);
        let q_out_limbs = q2_eff_limbs + q1_src.limb_len();
        let p_out_limbs = p2_src_opt.map_or(0, |s| p1_eff_limbs + s.limb_len());
        let t_out_bits = (t_out_limbs as u64).saturating_mul(64);
        let q_out_bits = (q_out_limbs as u64).saturating_mul(64);
        let p_out_bits = (p_out_limbs as u64).saturating_mul(64);
        // Never bloat a half-sized `P_out = L.p * R.p` onto `T_out`'s much wider NTT grid: only
        // include `P_out` inside the fused pass when `P_out` is at least 3/4 of `T_out`'s bit
        // length (otherwise `merge_pair_parked` computes `P_out` at half the NTT length!).
        let fuse_p = p2_src_opt.is_some() && p_out_bits.saturating_mul(4) >= t_out_bits.saturating_mul(3);

        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let neg_qt1 = rq.neg() ^ lt.neg();
        let neg_pt2 = lp.neg() ^ rt.neg();
        let sub_second = neg_qt1 != neg_pt2;
        let pb_cand = plan.select_prime_batched_fused_merge_spec(
            t_out_bits,
            q_out_bits,
            if fuse_p { p_out_bits } else { 0 },
            par_workers.max(1),
            shares,
            cal,
            safe_cap,
        );
        let fast_vram = st.devices.first().is_some_and(|d| {
            d.is_vram()
                && d.beside_sweep_rate_bps >= 8.0e9
                && pb_cand.is_some_and(|(pb_s, _)| {
                    let out_grids = 2u64 + u64::from(p2_src_opt.is_some() && fuse_p);
                    let pb_planes = out_grids
                        .saturating_mul(pb_s.k_primes as u64)
                        .saturating_mul(pb_s.rows as u64)
                        .saturating_mul(pb_s.outer_row_bytes() as u64);
                    shares.total_vram >= pb_planes
                })
        });
        let stag_cand = plan.select_staggered_fused_merge_spec(
            t_out_bits,
            q_out_bits,
            if fuse_p { p_out_bits } else { 0 },
            par_workers.max(1),
            shares,
            cal,
            safe_cap,
        );
        // Prime-batched fused merge shares `fwd(Q2)` and `fwd(P1)` (9 vs 11 transforms at non-root,
        // 7 vs 8 at root) and overlaps async plane writes. Prefer it over `!share_fa` staggered:
        // - whenever `k_primes > 11` (avoids `max_k_full` high-prime re-read/CRT fallback);
        // - at non-root merges when `fast_vram` is active or `!share_fa` needs `(k+1)` spill-1 mode;
        // - at root when `fast_vram` is active and `!share_fa` needs `(k+1)` spill-1 mode.
        let nosha_needs_spill = stag_cand.is_some_and(|(s, share_fa)| {
            !share_fa
                && crate::ntt::ntt_staggered_planes_peak_bytes(&s, s.k_primes + 2, false)
                    .is_none_or(|pk2| pk2 > safe_cap)
        });
        let prefer_pb_over_nosha = pb_cand.is_some()
            && stag_cand.is_some_and(|(s, share_fa)| {
                !share_fa
                    && (s.k_primes > 11
                        || if p2_src_opt.is_some() {
                            fast_vram || nosha_needs_spill
                        } else {
                            fast_vram && nosha_needs_spill
                        })
            });
        let make = || {
            if let Some((spec, share_fa)) = stag_cand.filter(|_| !prefer_pb_over_nosha) {
                crate::ntt::ntt_fused_merge_sources_in_ram_to_store(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    st,
                    self.telemetry,
                    q2_src,
                    q2_extra_sh,
                    t1_src,
                    if share_fa {
                        Some((q1_src, q_out_limbs))
                    } else {
                        None
                    },
                    p1_src,
                    p1_extra_sh,
                    t2_src,
                    if share_fa && fuse_p {
                        p2_src_opt.map(|s| (s, p_out_limbs))
                    } else {
                        None
                    },
                    sub_second,
                    t_out_limbs,
                    spec,
                    share_fa,
                    safe_cap,
                )
                .ok()
            } else if let Some((spec, transform_sec)) = pb_cand {
                crate::ntt::ntt_fused_merge_prime_batched_to_store(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    st,
                    self.telemetry,
                    q2_src,
                    q2_extra_sh,
                    t1_src,
                    Some((q1_src, q_out_limbs)),
                    p1_src,
                    p1_extra_sh,
                    t2_src,
                    if fuse_p {
                        p2_src_opt.map(|s| (s, p_out_limbs))
                    } else {
                        None
                    },
                    sub_second,
                    t_out_limbs,
                    spec,
                    safe_cap,
                    transform_sec * if fuse_p { 9.0 } else { 7.0 },
                )
                .ok()
            } else {
                None
            }
        };
        // The sign, the shift, and the check word of each result; a zero has neither sign nor shift.
        let t_is = (
            neg_qt1,
            base_sh,
            mod61_add(
                mod61_mul(rq.whole_w0(), lt.whole_w0()),
                mod61_mul(lp.whole_w0(), rt.whole_w0()),
            ),
        );
        let q_is = (
            rq.neg() ^ lq.neg(),
            lq.shift().saturating_add(rq.shift()),
            mod61_mul(rq.whole_w0(), lq.whole_w0()),
        );
        let p_is = rp_opt.map_or((false, 0, 0), |rp| {
            (
                lp.neg() ^ rp.neg(),
                lp.shift().saturating_add(rp.shift()),
                mod61_mul(lp.whole_w0(), rp.whole_w0()),
            )
        });
        let form = |sp: &crate::ntt::StoredProductLimbs, neg: bool, sh: u64| {
            if sp.limb_len == 0 { (false, 0) } else { (neg, sh) }
        };
        let is_right = |sp: &crate::ntt::StoredProductLimbs, (neg, sh, w0): (bool, u64, u64)| {
            let (neg, sh) = form(sp, neg, sh);
            whole_value_w0(sp.w0, neg, sh) == w0
        };
        let park = |sp: crate::ntt::StoredProductLimbs, (neg, sh, w0): (bool, u64, u64)| {
            let (neg, sh) = form(&sp, neg, sh);
            ParkedBigNum::from_stored_product(st, sp, neg, sh, w0)
        };
        let made = self.once_more(
            point_id,
            make,
            |out| {
                is_right(&out.t_out, t_is)
                    && out.q_out.as_ref().is_none_or(|sp| is_right(sp, q_is))
                    && out.p_out.as_ref().is_none_or(|sp| is_right(sp, p_is))
            },
            |out| {
                for sp in [Some(out.t_out), out.q_out, out.p_out].into_iter().flatten() {
                    if let Some(h) = sp.extent {
                        st.free(h);
                    }
                }
                0
            },
        );
        Ok(made.map(|out| {
            (
                park(out.t_out, t_is),
                out.q_out.map(|sp| park(sp, q_is)),
                out.p_out.map(|sp| park(sp, p_is)),
            )
        }))
    }

    /// Multiply (or square when `b_opt.is_none()`) compact RAM/Store sources through the staggered
    /// in-RAM 2D NTT path and stream the verified product into `Store`, returning `Ok(None)` if
    /// `base_spec` does not fit safely in RAM or needs Rung-2 OOC fallback.
    #[allow(clippy::too_many_arguments)]
    fn try_mul_compact_in_ram_staggered_to_parked(
        &self,
        point_id: u64,
        plan: &crate::plan::Plan,
        base_spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b_opt: Option<(crate::ntt::CompactLimbSource<'_>, bool, u64, u64)>,
        out_limbs_cap: Option<usize>,
        expected_limbs_w0: Option<u64>,
        skip_lo_bits: u64,
    ) -> Result<Option<ParkedBigNum<'a>>, MulError> {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        let la = a_src.limb_len();
        let lb = b_opt.map_or(la, |(b, _, _, _)| b.limb_len());
        let full_out = la + lb;
        let out_limbs = out_limbs_cap.map_or(full_out, |c| c.min(full_out));
        let Some((spec, safe_cap)) =
            self.pick_staggered_in_ram_spec_to_store(plan, base_spec, b_opt.is_some())
        else {
            return Ok(None);
        };
        let (b_src_opt, b_neg, b_shift, b_w0) = match b_opt {
            Some((bs, bn, bsh, bw)) => (Some(bs), bn, bsh, bw),
            None => (None, a_neg, a_shift, a_whole_w0),
        };
        let out_neg = a_neg ^ b_neg;
        let out_shift = a_shift + b_shift;
        let exp_whole_w0 = mod61_mul(a_whole_w0, b_w0);
        let made = self.once_more(
            point_id,
            || {
                crate::ntt::ntt_mul_sources_in_ram_to_store_skip_lo(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    st,
                    a_src,
                    b_src_opt,
                    spec,
                    out_limbs,
                    skip_lo_bits,
                    safe_cap,
                )
                .ok()
            },
            |&(_, full_w0)| {
                if let Some(exp_raw) = expected_limbs_w0 {
                    full_w0 == exp_raw
                } else if out_limbs_cap.is_none() {
                    whole_value_w0(full_w0, out_neg, out_shift) == exp_whole_w0
                } else {
                    true
                }
            },
            |(sp, _)| {
                if let Some(h) = sp.extent {
                    st.free(h);
                }
                0
            },
        );
        Ok(made.map(|(sp, _)| {
            let final_neg = if sp.limb_len == 0 { false } else { out_neg };
            let final_sh = if sp.limb_len == 0 { 0 } else { out_shift };
            let final_w0 = whole_value_w0(sp.w0, final_neg, final_sh);
            ParkedBigNum::from_stored_product(st, sp, final_neg, final_sh, final_w0)
        }))
    }

    /// Multiply (or square when `b_opt.is_none()`) compact RAM/Store sources through prime-batched
    /// in-RAM Sweep 1+2+3A -> sequential Store-CRT (`1` RAM plane for squaring, `2` for multiply),
    /// cutting Store traffic from 6x-Grid 5-sweep Store NTT down to 2x-Grid sequential I/O.
    #[allow(clippy::too_many_arguments)]
    fn try_mul_compact_prime_batched_to_parked(
        &self,
        point_id: u64,
        plan: &crate::plan::Plan,
        spec: NttSpec,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b_opt: Option<(crate::ntt::CompactLimbSource<'_>, bool, u64, u64)>,
        out_limbs_cap: Option<usize>,
        expected_limbs_w0: Option<u64>,
        skip_lo_bits: u64,
    ) -> Result<Option<ParkedBigNum<'a>>, MulError> {
        if self.fault_hook.is_some() {
            return Ok(None);
        }
        let Some(st) = self.store else {
            return Ok(None);
        };
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let min_planes = if b_opt.is_some() { 2usize } else { 1usize };
        if !crate::ntt::ntt_prime_batched_peak_bytes(&spec, min_planes, false)
            .is_some_and(|pk| pk <= safe_cap)
        {
            return Ok(None);
        }
        let la = a_src.limb_len();
        let lb = b_opt.map_or(la, |(b, _, _, _)| b.limb_len());
        let full_out = la + lb;
        let out_limbs = out_limbs_cap.map_or(full_out, |c| c.min(full_out));
        let (b_src_opt, b_neg, b_shift, b_w0) = match b_opt {
            Some((bs, bn, bsh, bw)) => (Some(bs), bn, bsh, bw),
            None => (None, a_neg, a_shift, a_whole_w0),
        };
        let out_neg = a_neg ^ b_neg;
        let out_shift = a_shift + b_shift;
        let exp_whole_w0 = mod61_mul(a_whole_w0, b_w0);
        let made = self.once_more(
            point_id,
            || {
                crate::ntt::ntt_mul_sources_prime_batched_to_store_skip_lo(
                    self.kernels,
                    self.ntt_cache,
                    self.sched,
                    st,
                    self.telemetry,
                    a_src,
                    b_src_opt,
                    spec,
                    out_limbs,
                    skip_lo_bits,
                    safe_cap,
                )
                .ok()
            },
            |&(_, full_w0)| {
                if let Some(exp_raw) = expected_limbs_w0 {
                    full_w0 == exp_raw
                } else if out_limbs_cap.is_none() {
                    whole_value_w0(full_w0, out_neg, out_shift) == exp_whole_w0
                } else {
                    true
                }
            },
            |(sp, _)| {
                if let Some(h) = sp.extent {
                    st.free(h);
                }
                0
            },
        );
        Ok(made.map(|(sp, _)| {
            let final_neg = if sp.limb_len == 0 { false } else { out_neg };
            let final_sh = if sp.limb_len == 0 { 0 } else { out_shift };
            let final_w0 = whole_value_w0(sp.w0, final_neg, final_sh);
            ParkedBigNum::from_stored_product(st, sp, final_neg, final_sh, final_w0)
        }))
    }

    /// Multiply (or square when `b_opt.is_none()`) compact store/RAM sources directly into a
    /// `ParkedBigNum`, optionally streaming `floor(prod / 2^{skip_lo_bits})` directly into `Store`
    /// while verifying the exact unshifted full-product `w0`! Returns `(parked, applied_skip)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_compact_to_parked_auto_skip_lo(
        &self,
        point_id: u64,
        plan: &crate::plan::Plan,
        shares: &crate::tier::Shares,
        cal: &crate::plan::Calibration,
        par_workers: usize,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b_opt: Option<(crate::ntt::CompactLimbSource<'_>, bool, u64, u64)>,
        out_limbs_cap: Option<usize>,
        expected_limbs_w0: Option<u64>,
        skip_lo_bits: u64,
    ) -> Result<(ParkedBigNum<'a>, bool), MulError> {
        let Some(st) = self.store else {
            return Err(MulError::NeedRollback(point_id));
        };
        let la = a_src.limb_len();
        let lb = b_opt.map_or(la, |(b, _, _, _)| b.limb_len());
        if la == 0 || lb == 0 || out_limbs_cap == Some(0) {
            return Ok((ParkedBigNum::zero(st), skip_lo_bits > 0));
        }
        let a_bits = (la as u64).saturating_mul(64);
        let b_bits = (lb as u64).saturating_mul(64);
        let full_out_bits = a_bits.saturating_add(b_bits);
        let max_term_bits = a_bits.min(b_bits);
        let m = plan.select_mul_method(
            a_bits,
            b_bits,
            false,
            b_opt.is_none(),
            par_workers.max(1),
            shares,
            cal,
        );
        let ops_bytes = ((la + lb) as u64).saturating_mul(8);
        let allow_in_ram = !matches!(m, MulMethod::Ntt(ref s) if s.out_of_core)
            && !matches!(m, MulMethod::SplitOuter { ref inner_ntt, .. } if inner_ntt.out_of_core)
            && ops_bytes <= plan.ram_numbers_allocation * 3 / 8;
        if !allow_in_ram || skip_lo_bits > 0 {
            let safe_cap = self.staggered_safe_cap_bytes(plan);
            if let Some(s) = plan.select_staggered_ntt_spec_to_store(
                full_out_bits,
                max_term_bits,
                b_opt.is_none(),
                par_workers.max(1),
                shares,
                cal,
                safe_cap,
            ) && let Some(parked) = self.try_mul_compact_in_ram_staggered_to_parked(
                point_id,
                plan,
                s,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                b_opt,
                out_limbs_cap,
                expected_limbs_w0,
                skip_lo_bits,
            )? {
                return Ok((parked, skip_lo_bits > 0));
            }
            if let Some(s) = plan.select_prime_batched_ntt_spec_to_store(
                full_out_bits,
                max_term_bits,
                b_opt.is_none(),
                par_workers.max(1),
                shares,
                cal,
                safe_cap,
            ) && let Some(parked) = self.try_mul_compact_prime_batched_to_parked(
                point_id,
                plan,
                s,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                b_opt,
                out_limbs_cap,
                expected_limbs_w0,
                skip_lo_bits,
            )? {
                return Ok((parked, skip_lo_bits > 0));
            }
        }
        let pb = self.mul_compact_to_parked_auto(
            point_id,
            plan,
            shares,
            cal,
            par_workers,
            a_src,
            a_neg,
            a_shift,
            a_whole_w0,
            b_opt,
            out_limbs_cap,
            expected_limbs_w0,
        )?;
        Ok((pb, false))
    }

    /// Multiply (or square when `b_opt.is_none()`) compact store/RAM sources directly into a
    /// `ParkedBigNum`, choosing an exact out-of-core NTT for large operands and falling back to
    /// in-RAM `mul_whole` + park for tiny operands (e.g., synthetic Gate 2 tests).
    #[allow(clippy::too_many_arguments)]
    pub fn mul_compact_to_parked_auto(
        &self,
        point_id: u64,
        plan: &crate::plan::Plan,
        shares: &crate::tier::Shares,
        cal: &crate::plan::Calibration,
        par_workers: usize,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b_opt: Option<(crate::ntt::CompactLimbSource<'_>, bool, u64, u64)>,
        out_limbs_cap: Option<usize>,
        expected_limbs_w0: Option<u64>,
    ) -> Result<ParkedBigNum<'a>, MulError> {
        let Some(st) = self.store else {
            return Err(MulError::NeedRollback(point_id));
        };
        let la = a_src.limb_len();
        let lb = b_opt.map_or(la, |(b, _, _, _)| b.limb_len());
        if la == 0 || lb == 0 || out_limbs_cap == Some(0) {
            return Ok(ParkedBigNum::zero(st));
        }
        let a_bits = (la as u64).saturating_mul(64);
        let b_bits = (lb as u64).saturating_mul(64);
        let full_out_bits = a_bits.saturating_add(b_bits);
        let max_term_bits = a_bits.min(b_bits);
        let m = plan.select_mul_method(
            a_bits,
            b_bits,
            false,
            b_opt.is_none(),
            par_workers.max(1),
            shares,
            cal,
        );
        let ops_bytes = ((la + lb) as u64).saturating_mul(8);
        let allow_in_ram = !matches!(m, MulMethod::Ntt(ref s) if s.out_of_core)
            && !matches!(m, MulMethod::SplitOuter { ref inner_ntt, .. } if inner_ntt.out_of_core)
            && ops_bytes <= plan.ram_numbers_allocation * 3 / 8;
        if !allow_in_ram {
            // Fast staggered in-RAM 2D NTT when the transform fits within the full available RAM
            // cap (since `Numbers` is parked in Store): avoids all Store transform I/O and picks
            // the fastest `k <= 9` / unpacked candidate that fits exact staggered peak RAM!
            let safe_cap = self.staggered_safe_cap_bytes(plan);
            if let Some(s) = plan.select_staggered_ntt_spec_to_store(
                full_out_bits,
                max_term_bits,
                b_opt.is_none(),
                par_workers.max(1),
                shares,
                cal,
                safe_cap,
            ) && let Some(parked) = self.try_mul_compact_in_ram_staggered_to_parked(
                point_id,
                plan,
                s,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                b_opt,
                out_limbs_cap,
                expected_limbs_w0,
                0,
            )? {
                return Ok(parked);
            }
            if let Some(s) = plan.select_prime_batched_ntt_spec_to_store(
                full_out_bits,
                max_term_bits,
                b_opt.is_none(),
                par_workers.max(1),
                shares,
                cal,
                safe_cap,
            ) && let Some(parked) = self.try_mul_compact_prime_batched_to_parked(
                point_id,
                plan,
                s,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                b_opt,
                out_limbs_cap,
                expected_limbs_w0,
                0,
            )? {
                return Ok(parked);
            }
            let spec_opt = match m {
                MulMethod::Ntt(s)
                    if s.out_of_core
                        && !s.negacyclic
                        && !s.wrap_cyclic
                        && (s.n as u64).saturating_mul(s.coeff_bits as u64) >= full_out_bits =>
                {
                    Some(s)
                }
                _ => crate::plan::choose_exact_ntt_ooc(
                    full_out_bits,
                    max_term_bits,
                    false,
                    par_workers.max(1),
                    shares,
                    cal,
                    plan,
                ),
            };
            if let Some(spec) = spec_opt {
                return self.mul_compact_to_parked_ext(
                    point_id,
                    spec,
                    a_src,
                    a_neg,
                    a_shift,
                    a_whole_w0,
                    b_opt,
                    out_limbs_cap,
                    expected_limbs_w0,
                );
            }
        }

        // In-RAM fast path (when both inputs + product fit strictly within
        // `ram_numbers_allocation / 2` and the transform fits in `ram_transform_allocation`) or
        // tiny-operand fallback:
        let load_bn = |src: crate::ntt::CompactLimbSource<'_>,
                       neg: bool,
                       shift: u64,
                       w0: u64|
         -> Result<BigNum, MulError> {
            let len = src.limb_len();
            let mut v = crate::limb::take_limb_buf_uninit(len);
            unsafe {
                v.set_len(len);
            }
            match src {
                crate::ntt::CompactLimbSource::InRam(s) => v.copy_from_slice(s),
                crate::ntt::CompactLimbSource::InStore { .. }
                | crate::ntt::CompactLimbSource::InStoreSlice { .. } => {
                    let (pb, base, slen, telemetry) = src.as_store_slice().unwrap();
                    pb.read_limb_range_par(
                        base,
                        &mut v[..slen],
                        self.kernels,
                        self.sched,
                        par_workers.max(1),
                        telemetry,
                    )
                    .map_err(|_| MulError::NeedRollback(point_id))?;
                }
            }
            trim_limbs(&mut v);
            let need_recompute = v.len() != len
                || matches!(src, crate::ntt::CompactLimbSource::InStoreSlice { .. })
                || out_limbs_cap.is_some();
            let raw_limbs_w0 = if !need_recompute
                && let crate::ntt::CompactLimbSource::InStore { parked, .. } = src
            {
                parked.limbs_w0()
            } else if !need_recompute && !neg && shift == 0 {
                w0
            } else {
                crate::check::compute_limbs_w0_par(
                    self.kernels,
                    self.sched,
                    &v,
                    par_workers.max(1),
                )
            };
            Ok(BigNum::from_limbs_with_w0(v, neg, shift, raw_limbs_w0))
        };
        let mut a_bn = load_bn(a_src, a_neg, a_shift, a_whole_w0)?;
        let mut res = if let Some((b_src, b_neg, b_shift, b_w0)) = b_opt {
            let mut b_bn = load_bn(b_src, b_neg, b_shift, b_w0)?;
            let r = self.mul_whole(point_id, &m, &mut a_bn, &mut b_bn)?;
            crate::limb::put_limb_buf(b_bn.into_limbs());
            r
        } else {
            self.sqr_whole(point_id, &m, &mut a_bn)?
        };
        crate::limb::put_limb_buf(a_bn.into_limbs());
        if let Some(cap) = out_limbs_cap {
            if res.limbs.len() > cap {
                res.limbs.truncate(cap);
                trim_limbs(&mut res.limbs);
                res.chk = DualCheck::new(whole_value_w0(
                    compute_limbs_w0(self.kernels, &res.limbs),
                    res.neg,
                    res.shift,
                ));
            }
            if let Some(exp_raw) = expected_limbs_w0
                && res.limbs_w0() != exp_raw
            {
                crate::limb::put_limb_buf(res.into_limbs());
                return Err(MulError::NeedRollback(point_id));
            }
        }
        ParkedBigNum::park_bignum_sync(self, point_id, res, par_workers.max(1))
    }

    /// Compute two store-to-store products `(a * b1, a * b2)` sharing ONE forward transform `fwd(a)`
    /// in `Store` whenever both products run out of core on the same NTT grid (saving 1/6 of Store
    /// transform traffic and compute per pair with zero extra RAM and at most 2 live transform extents).
    #[allow(clippy::too_many_arguments)]
    pub fn mul_compact_pair_shared_a_to_parked(
        &self,
        pid1: u64,
        pid2: u64,
        plan: &crate::plan::Plan,
        shares: &crate::tier::Shares,
        cal: &crate::plan::Calibration,
        par_workers: usize,
        a_src: crate::ntt::CompactLimbSource<'_>,
        a_neg: bool,
        a_shift: u64,
        a_whole_w0: u64,
        b1_src: crate::ntt::CompactLimbSource<'_>,
        b1_neg: bool,
        b1_shift: u64,
        b1_whole_w0: u64,
        b2_src: crate::ntt::CompactLimbSource<'_>,
        b2_neg: bool,
        b2_shift: u64,
        b2_whole_w0: u64,
    ) -> Result<(ParkedBigNum<'a>, ParkedBigNum<'a>), MulError> {
        let Some(st) = self.store else {
            return Err(MulError::NeedRollback(pid1));
        };
        let la = a_src.limb_len();
        let lb1 = b1_src.limb_len();
        let lb2 = b2_src.limb_len();
        let pw = par_workers.max(1);
        let ops_bytes = ((la + lb1.max(lb2)) as u64).saturating_mul(8);
        let a_bits = (la as u64).saturating_mul(64);
        let b_max_bits = (lb1.max(lb2) as u64).saturating_mul(64);
        let m_big = plan.select_mul_method(a_bits, b_max_bits, false, false, pw, shares, cal);
        let allow_in_ram = !matches!(m_big, MulMethod::Ntt(ref s) if s.out_of_core)
            && !matches!(m_big, MulMethod::SplitOuter { ref inner_ntt, .. } if inner_ntt.out_of_core)
            && ops_bytes <= plan.ram_numbers_allocation * 3 / 8;
        let safe_cap = self.staggered_safe_cap_bytes(plan);
        let fits_stagger_or_pb = |b_len: usize| -> bool {
            let b_bits = (b_len as u64).saturating_mul(64);
            plan.select_staggered_ntt_spec_to_store(
                a_bits.saturating_add(b_bits),
                a_bits.min(b_bits),
                false,
                pw,
                shares,
                cal,
                safe_cap,
            )
            .is_some()
                || plan
                    .select_prime_batched_ntt_spec_to_store(
                        a_bits.saturating_add(b_bits),
                        a_bits.min(b_bits),
                        false,
                        pw,
                        shares,
                        cal,
                        safe_cap,
                    )
                    .is_some()
        };
        let can_stagger_in_ram = fits_stagger_or_pb(lb1) || fits_stagger_or_pb(lb2);

        if la == 0 || lb1 == 0 || lb2 == 0 || allow_in_ram || can_stagger_in_ram {
            let p1 = self.mul_compact_to_parked_auto(
                pid1,
                plan,
                shares,
                cal,
                pw,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                Some((b1_src, b1_neg, b1_shift, b1_whole_w0)),
                None,
                None,
            )?;
            let p2 = self.mul_compact_to_parked_auto(
                pid2,
                plan,
                shares,
                cal,
                pw,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                Some((b2_src, b2_neg, b2_shift, b2_whole_w0)),
                None,
                None,
            )?;
            return Ok((p1, p2));
        }

        let full_out_bits = a_bits.saturating_add(b_max_bits);
        let spec_opt = match m_big {
            MulMethod::Ntt(s)
                if s.out_of_core
                    && !s.negacyclic
                    && !s.wrap_cyclic
                    && (s.n as u64).saturating_mul(s.coeff_bits as u64) >= full_out_bits =>
            {
                Some(s)
            }
            _ => crate::plan::choose_exact_ntt_ooc(
                full_out_bits,
                a_bits.min(b_max_bits),
                false,
                pw,
                shares,
                cal,
                plan,
            ),
        };
        let Some(mut spec) = spec_opt else {
            let p1 = self.mul_compact_to_parked_auto(
                pid1,
                plan,
                shares,
                cal,
                pw,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                Some((b1_src, b1_neg, b1_shift, b1_whole_w0)),
                None,
                None,
            )?;
            let p2 = self.mul_compact_to_parked_auto(
                pid2,
                plan,
                shares,
                cal,
                pw,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                Some((b2_src, b2_neg, b2_shift, b2_whole_w0)),
                None,
                None,
            )?;
            return Ok((p1, p2));
        };
        spec.out_of_core = true;
        {
            let (live_now, _backed, cap_live) = crate::arena::active_arenas_live_and_cap();
            if cap_live > 0 && cap_live < (usize::MAX as u64) && live_now > cap_live / 16 {
                self.clear_ooc_tls_scratch();
                let (l2, _, _) = crate::arena::active_arenas_live_and_cap();
                if l2 > cap_live / 4 {
                    self.clear_ooc_transient_caches();
                }
            }
        }

        // Compute `fwd(a)` once in `Store`, then run `(fa * fwd(b1))` and `(fa * fwd(b2))`
        // sequentially (reusing `fa` and dropping `fb1` before creating `fb2`)!
        let mut fa = match crate::ntt::ntt_forward_source(
            self.kernels,
            self.ntt_cache,
            self.sched,
            Some(st),
            a_src,
            spec,
        ) {
            Ok(f) => f,
            Err(_) => {
                return match self.ladder.claim_rung(pid1, Rung::GoBack) {
                    Rung::GoBack => Err(MulError::NeedRollback(pid1)),
                    _ => Err(MulError::FatalStop(
                        "Out-of-core shared forward transform failed beyond ladder".to_string(),
                    )),
                };
            }
        };

        let finish_one = |pid: u64,
                              fa_ref: &NttCachedFwd,
                              b_src: crate::ntt::CompactLimbSource<'_>,
                              b_neg: bool,
                              b_shift: u64,
                              b_whole_w0: u64|
         -> Result<ParkedBigNum<'a>, MulError> {
            let mut fb = match crate::ntt::ntt_forward_source(
                self.kernels,
                self.ntt_cache,
                self.sched,
                Some(st),
                b_src,
                spec,
            ) {
                Ok(f) => f,
                Err(_) => {
                    return match self.ladder.claim_rung(pid, Rung::GoBack) {
                        Rung::GoBack => Err(MulError::NeedRollback(pid)),
                        _ => Err(MulError::FatalStop(
                            "Out-of-core operand forward transform failed beyond ladder".to_string(),
                        )),
                    };
                }
            };
            let out_limbs = la + b_src.limb_len();
            let comb_res = crate::ntt::ntt_combine_and_inverse_to_store(
                self.kernels,
                self.ntt_cache,
                self.sched,
                st,
                self.telemetry,
                &mut fb,
                Some(crate::ntt::NttOperand::Shared(fa_ref)),
                None,
                out_limbs,
            );
            fb.release_store(Some(st));
            let out_neg = a_neg ^ b_neg;
            let out_shift = a_shift + b_shift;
            let exp_whole_w0 = mod61_mul(a_whole_w0, b_whole_w0);
            if let Ok(sp) = comb_res {
                let final_neg = if sp.limb_len == 0 { false } else { out_neg };
                let final_sh = if sp.limb_len == 0 { 0 } else { out_shift };
                if whole_value_w0(sp.w0, final_neg, final_sh) == exp_whole_w0 {
                    return Ok(ParkedBigNum::from_stored_product(
                        st,
                        sp,
                        final_neg,
                        final_sh,
                        exp_whole_w0,
                    ));
                }
                if let Some(h) = sp.extent {
                    st.free(h);
                }
                self.telemetry
                    .record_retry(crate::par::current_core_id(), 0, None);
                self.ladder.claim_rung(pid, Rung::MakeAgain);
            }
            // Fall back to full Rung-2 independent retry on any mismatch!
            self.mul_compact_to_parked_ext(
                pid,
                spec,
                a_src,
                a_neg,
                a_shift,
                a_whole_w0,
                Some((b_src, b_neg, b_shift, b_whole_w0)),
                None,
                None,
            )
        };

        let p1_res = finish_one(pid1, &fa, b1_src, b1_neg, b1_shift, b1_whole_w0);
        let p1 = match p1_res {
            Ok(v) => v,
            Err(e) => {
                fa.release_store(Some(st));
                return Err(e);
            }
        };
        let p2_res = finish_one(pid2, &fa, b2_src, b2_neg, b2_shift, b2_whole_w0);
        fa.release_store(Some(st));
        let p2 = p2_res?;
        Ok((p1, p2))
    }
}

fn pack_limbs_for_park(
    ctx: &MulCtx<'_>,
    st: &Store,
    point_id: u64,
    src_limbs: &[u64],
    max_workers: usize,
) -> Result<
    Option<(
        crate::store::ExtentHandle,
        u64,
        crate::store::SlotBatchPlan,
        crate::store::AlignedSlotBuf,
    )>,
    MulError,
> {
    let payload_bytes = (src_limbs.len() * 8) as u64;
    let ext = match st.try_allocate(payload_bytes) {
        Ok(h) => h,
        Err(crate::store::StoreError::OutOfSpace) => return Ok(None),
        Err(_) => return Err(MulError::NeedRollback(point_id)),
    };
    let dev = &st.devices[ext.device_idx];
    let range = [crate::store::ExtentRange {
        piece_start: 0,
        piece_count: ext.num_pieces,
        host_limb_offset: 0,
    }];
    let plan = match dev.plan_slot_batch(&ext, &range) {
        Ok(p) => p,
        Err(_) => {
            st.free(ext);
            return Err(MulError::NeedRollback(point_id));
        }
    };
    st.note_parked_alloc(payload_bytes);

    let mut slot_buf = crate::store::AlignedSlotBuf::new_uninit(plan.required_buf_bytes);
    let slot = plan.piece_slot_bytes;
    let p_limbs = plan.piece_limbs;
    let base_addr = slot_buf.as_mut_ptr() as usize;

    let pack_one = |pe: &crate::store::SlotPieceEntry| {
        let avail = src_limbs.len().saturating_sub(pe.host_limb_offset).min(p_limbs);
        let dst_slot =
            unsafe { std::slice::from_raw_parts_mut((base_addr + pe.buf_byte_off) as *mut u8, slot) };
        unsafe {
            if avail > 0 {
                copy_u64_to_slot_bytes(
                    src_limbs.as_ptr().add(pe.host_limb_offset),
                    dst_slot.as_mut_ptr(),
                    avail,
                );
            }
            if avail < p_limbs {
                std::ptr::write_bytes(dst_slot.as_mut_ptr().add(avail * 8), 0, (p_limbs - avail) * 8);
            }
        }
        dev.compute_slot_check_in_place(dst_slot, ctx.kernels, false);
    };

    if max_workers > 1 && plan.pieces.len() >= 4 {
        ctx.sched.par_for_max(plan.pieces.len(), 1, max_workers, |idx| {
            pack_one(&plan.pieces[idx]);
        });
    } else {
        for pe in &plan.pieces {
            pack_one(pe);
        }
    }

    Ok(Some((ext, payload_bytes, plan, slot_buf)))
}

#[inline]
unsafe fn copy_u64_to_slot_bytes(src: *const u64, dst_bytes: *mut u8, count: usize) {
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(src as *const u8, dst_bytes, count * 8);
    }
    #[cfg(not(target_endian = "little"))]
    unsafe {
        for i in 0..count {
            let w = *src.add(i);
            std::ptr::copy_nonoverlapping(w.to_le_bytes().as_ptr(), dst_bytes.add(i * 8), 8);
        }
    }
}

/// Pieces of a stored number that a batch brought into memory. The first worker that takes limbs
/// from a piece checks it against its 3 check words and repairs it (Rung 1), so the check needs
/// no pass of its own over the memory.
pub struct PiecesRead<'a> {
    number: &'a ParkedBigNum<'a>,
    plan: &'a crate::store::SlotBatchPlan,
    raw_addr: usize,
    checked: Vec<AtomicU8>,
    lost: std::sync::Mutex<Option<crate::store::StoreError>>,
    kernels: &'a Kernels,
    telemetry: &'a Telemetry,
}

impl PiecesRead<'_> {
    const NEW: u8 = 0;
    const UNDER_WAY: u8 = 1;
    const GOOD: u8 = 2;
    const LOST: u8 = 3;

    /// Copies the limbs from `start` on, all of them in the batch, to `dst`; `false` when a piece
    /// is lost.
    pub fn copy(&self, start: usize, dst: &mut [u64]) -> bool {
        let Some(first) = self.plan.pieces.first() else {
            return false;
        };
        let p_limbs = self.plan.piece_limbs;
        let mut done = 0usize;
        while done < dst.len() {
            let at = start + done;
            let i = at / p_limbs - first.piece_id as usize;
            let within = at % p_limbs;
            let count = (p_limbs - within).min(dst.len() - done);
            if !self.good(i) {
                return false;
            }
            let from = self.raw_addr + self.plan.pieces[i].buf_byte_off + within * 8;
            unsafe {
                copy_slot_bytes_to_u64(from as *const u8, dst[done..].as_mut_ptr(), count);
            }
            done += count;
        }
        true
    }

    /// Whether piece `i` of the batch is good, checking it first if no worker has.
    fn good(&self, i: usize) -> bool {
        let state = &self.checked[i];
        match state.compare_exchange(Self::NEW, Self::UNDER_WAY, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                let pe = &self.plan.pieces[i];
                let store = self.number.store;
                let slot = unsafe {
                    std::slice::from_raw_parts_mut(
                        (self.raw_addr + pe.buf_byte_off) as *mut u8,
                        self.plan.piece_slot_bytes,
                    )
                };
                let checked = store.devices[self.plan.extent.device_idx].scrub_or_repair_slot_in_place(
                    &self.plan.extent,
                    pe.piece_id,
                    slot,
                    self.kernels,
                    self.telemetry,
                    &store.bytes_moved,
                    false,
                );
                let now = if let Err(e) = checked {
                    self.lost.lock().unwrap().get_or_insert(e);
                    Self::LOST
                } else {
                    Self::GOOD
                };
                state.store(now, Ordering::Release);
                now == Self::GOOD
            }
            Err(mut seen) => {
                while seen == Self::UNDER_WAY {
                    std::hint::spin_loop();
                    seen = state.load(Ordering::Acquire);
                }
                seen == Self::GOOD
            }
        }
    }

    /// The first piece that was lost, if one was.
    pub fn result(self) -> Result<(), crate::store::StoreError> {
        self.lost.into_inner().unwrap().map_or(Ok(()), Err)
    }
}

#[inline]
unsafe fn copy_slot_bytes_to_u64(src_bytes: *const u8, dst: *mut u64, count: usize) {
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(src_bytes, dst as *mut u8, count * 8);
    }
    #[cfg(not(target_endian = "little"))]
    unsafe {
        for i in 0..count {
            let b = std::slice::from_raw_parts(src_bytes.add(i * 8), 8);
            *dst.add(i) = u64::from_le_bytes(b.try_into().unwrap());
        }
    }
}

#[cfg(test)]
mod split_outer_tests {
    use super::*;
    use crate::store::{ExtentMember, MemberKind, TestMember, form_stripes};
    use crate::tier::{Profile, Shares};
    use std::sync::Arc;

    #[test]
    fn parallel_and_ooc_split_outer_match_exact_basecase_for_k4_k8_k16() {
        let kernels = Kernels::reference_only();
        let prof = Profile::synthetic(
            4,
            4,
            32 * 1024,
            256 * 1024,
            4 * 1024 * 1024,
            256 * 1024 * 1024,
            &[],
            &[16 * 1024 * 1024],
        );
        let shares = Shares::from_profile(&prof);
        let sched = Scheduler::new(&shares, None);
        let fft_cache = FftTableCache::default();
        let ntt_cache = NttTableCache::default();
        let ladder = Ladder::new(4);
        let tel = Telemetry::default();

        let mem: Arc<dyn ExtentMember> =
            Arc::new(TestMember::new("split-outer-mem", MemberKind::Ssd, 16 * 1024 * 1024));
        let devs = form_stripes(vec![(mem, 4.0e9)], 512);
        let store = Store::new(devs);

        let ctx_ram = MulCtx::new(&kernels, &fft_cache, &ntt_cache, &sched, None, &ladder, &tel);
        let ctx_ooc = MulCtx::new(
            &kernels,
            &fft_cache,
            &ntt_cache,
            &sched,
            Some(&store),
            &ladder,
            &tel,
        );

        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let a: Vec<u64> = (0..180).map(|_| next()).collect();
        let b: Vec<u64> = (0..165).map(|_| next()).collect();
        let exp_ab = mul_limbs_basecase(&kernels, &a, &b);
        let exp_aa = mul_limbs_basecase(&kernels, &a, &a);
        let exp_ab_w0 = compute_limbs_w0(&kernels, &exp_ab);
        let exp_aa_w0 = compute_limbs_w0(&kernels, &exp_aa);

        let mut a_bn = BigNum::from_limbs(a.clone(), false, 0, &kernels);
        let mut b_bn = BigNum::from_limbs(b.clone(), false, 0, &kernels);

        for &k_parts in &[4usize, 8, 16] {
            let max_op_bits = (a.len().max(b.len()) as u64) * 64;
            let mut part_bits_w = max_op_bits.div_ceil((k_parts / 2) as u64).max(16);
            if part_bits_w % 61 == 0 {
                part_bits_w += 1;
            }
            let min_m = 2 * part_bits_w + (k_parts.ilog2() as u64) + 8;
            let n_inner = min_m.div_ceil(48).max(k_parts as u64).max(16).next_power_of_two() as usize;
            let mut cb = min_m.div_ceil(n_inner as u64).max(16);
            while cb % 61 == 0 || ((n_inner as u64) * cb) % 61 == 0 {
                cb += 1;
            }
            let rows = if n_inner >= 64 { 4 } else { 1 };
            let cols = n_inner / rows;

            // 1. Parallel in-RAM SplitOuter (both `a * b` and squaring `a * a`).
            let method_ram = MulMethod::SplitOuter {
                k_parts,
                part_bits_w,
                inner_ntt: NttSpec {
                    n: n_inner,
                    rows,
                    cols,
                    tile_cols: cols.min(8),
                    extra_sweeps: 0,
                    k_primes: 4,
                    coeff_bits: cb as u32,
                    packed: false,
                    use_nt: false,
                    negacyclic: true,
                    wrap_cyclic: false,
                    out_of_core: false,
                    par_workers: 4,
                },
            };
            let got_ab = ctx_ram
                .mul_whole(100 + k_parts as u64, &method_ram, &mut a_bn, &mut b_bn)
                .expect("in-RAM parallel SplitOuter a*b");
            assert_eq!(&got_ab.limbs[..], &exp_ab[..], "in-RAM SplitOuter a*b k={k_parts}");
            assert_eq!(got_ab.chk.c0, exp_ab_w0);
            let got_aa = ctx_ram
                .mul_whole_immut(200 + k_parts as u64, &method_ram, &a_bn, &a_bn)
                .expect("in-RAM parallel SplitOuter a*a");
            assert_eq!(&got_aa.limbs[..], &exp_aa[..], "in-RAM SplitOuter a*a k={k_parts}");
            assert_eq!(got_aa.chk.c0, exp_aa_w0);

            // 2. Out-of-core Store-backed SplitOuter (`a * b` and `a * a`).
            let method_ooc = MulMethod::SplitOuter {
                k_parts,
                part_bits_w,
                inner_ntt: NttSpec {
                    n: n_inner,
                    rows,
                    cols,
                    tile_cols: cols.min(8),
                    extra_sweeps: 0,
                    k_primes: 4,
                    coeff_bits: cb as u32,
                    packed: false,
                    use_nt: false,
                    negacyclic: true,
                    wrap_cyclic: false,
                    out_of_core: true,
                    par_workers: 4,
                },
            };
            let before_moved = store.bytes_moved.load(std::sync::atomic::Ordering::Relaxed);
            let got_ooc_ab = ctx_ooc
                .mul_whole(300 + k_parts as u64, &method_ooc, &mut a_bn, &mut b_bn)
                .expect("OOC SplitOuter a*b");
            assert_eq!(&got_ooc_ab.limbs[..], &exp_ab[..], "OOC SplitOuter a*b k={k_parts}");
            assert_eq!(got_ooc_ab.chk.c0, exp_ab_w0);
            let got_ooc_aa = ctx_ooc
                .mul_whole_immut(400 + k_parts as u64, &method_ooc, &a_bn, &a_bn)
                .expect("OOC SplitOuter a*a");
            assert_eq!(&got_ooc_aa.limbs[..], &exp_aa[..], "OOC SplitOuter a*a k={k_parts}");
            assert_eq!(got_ooc_aa.chk.c0, exp_aa_w0);
            let after_moved = store.bytes_moved.load(std::sync::atomic::Ordering::Relaxed);
            assert!(
                after_moved > before_moved,
                "OOC SplitOuter k={k_parts} must stream polynomial parts through Store"
            );
            assert_eq!(
                store.parked_live_bytes(),
                0,
                "OOC SplitOuter k={k_parts} must release all parked Store extents"
            );
        }
    }
}

#[cfg(test)]
mod repeat_tests {
    use super::*;
    use crate::plan::{Calibration, OutputFormat, Plan, PlanOverrides};
    use crate::refk::MOD_W0;
    use crate::store::{ExtentMember, MemberKind, TestMember, form_stripes};
    use crate::tier::{Profile, Shares};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Damages two limbs, more than can be corrected in place, in the first `bad` attempts.
    struct FirstAttempts {
        bad: u32,
        made: AtomicU32,
    }

    impl MulFaultHook for FirstAttempts {
        fn on_product_limbs(
            &self,
            _point_id: u64,
            attempt: u32,
            limbs: &mut LimbVec,
            emitted_w0: &mut u64,
            _fft_err: &mut f64,
        ) {
            self.made.fetch_add(1, Ordering::Relaxed);
            if attempt < self.bad {
                limbs[1] ^= 0x1111_2222;
                limbs[5] ^= 0x3333_4444;
                *emitted_w0 = (*emitted_w0 + 29) % MOD_W0;
            }
        }
    }

    /// A product that fails its check is made once more as it was, or as an NTT product if it was
    /// an FFT product, then with the reference kernels, and then the run goes back (Section 11).
    /// The counts of the kernels in use tell which attempts they made.
    #[test]
    fn a_product_that_fails_its_check_is_made_again_as_it_was_first() {
        let mut kernels = Kernels::reference_only();
        kernels.count_work = true;
        let ntt_work = || kernels.stats.ntt_butterflies.swap(0, Ordering::Relaxed);
        let prof = Profile::synthetic(
            2,
            2,
            32 * 1024,
            256 * 1024,
            4 * 1024 * 1024,
            256 * 1024 * 1024,
            &[],
            &[16 * 1024 * 1024],
        );
        let shares = Shares::from_profile(&prof);
        let sched = Scheduler::new(&shares, None);
        let fft_cache = FftTableCache::default();
        let ntt_cache = NttTableCache::default();
        let mem: Arc<dyn ExtentMember> =
            Arc::new(TestMember::new("repeat-mem", MemberKind::Ssd, 16 * 1024 * 1024));
        let store = Store::new(form_stripes(vec![(mem, 4.0e9)], 512));

        let limbs = |seed: u64| -> Vec<u64> {
            (1..=96u64).map(|i| (i ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect()
        };
        let (a, b) = (limbs(3), limbs(5));
        let mut a_bn = BigNum::from_limbs(a.clone(), false, 0, &kernels);
        let mut b_bn = BigNum::from_limbs(b.clone(), false, 0, &kernels);
        let exact = mul_limbs_basecase(&kernels, &a, &b);
        let exact_sq = mul_limbs_basecase(&kernels, &a, &a);

        // In memory. `bad` attempts fail: the kernels in use make the first two, the reference
        // kernels the third, and there is no fourth.
        for bad in 0..=3u32 {
            for form in 0..4 {
                let (ladder, tel) = (Ladder::default(), Telemetry::default());
                let hook = FirstAttempts { bad, made: AtomicU32::new(0) };
                let mut ctx =
                    MulCtx::new(&kernels, &fft_cache, &ntt_cache, &sched, None, &ladder, &tel);
                ctx.fault_hook = Some(&hook);
                let ntt = MulMethod::Ntt(ctx.fallback_ntt_spec(96 * 128 + 64, false));
                let fft = MulMethod::Fft { n_complex: 512, coeff_bits: 16 };
                let mut product = |id: u64| match form {
                    0 => ctx.mul_whole(id, &ntt, &mut a_bn, &mut b_bn),
                    1 => ctx.mul_whole_immut(id, &ntt, &a_bn, &b_bn),
                    2 => ctx.sqr_whole(id, &ntt, &mut a_bn),
                    _ => ctx.mul_whole(id, &fft, &mut a_bn, &mut b_bn),
                };
                let exact = if form == 2 { &exact_sq } else { &exact };
                let what = format!("form {form}, {bad} bad attempts");

                ntt_work();
                let got = product(7);
                let (made, work) = (hook.made.load(Ordering::Relaxed), ntt_work());
                assert_eq!(made, bad.min(2) + 1, "{what}: attempts");
                assert_eq!(tel.retries.load(Ordering::Relaxed), bad as u64, "{what}: counted");
                match got {
                    Ok(got) => assert_eq!(&got.limbs[..], &exact[..], "{what}"),
                    Err(e) => assert!(bad == 3 && matches!(e, MulError::NeedRollback(7)), "{what}: {e:?}"),
                }

                // What one NTT product costs, at a point where nothing has failed.
                let clean = MulCtx::new(&kernels, &fft_cache, &ntt_cache, &sched, None, &ladder, &tel);
                if form == 2 {
                    clean.sqr_whole(8, &ntt, &mut a_bn).unwrap();
                } else {
                    clean.mul_whole(8, &ntt, &mut a_bn, &mut b_bn).unwrap();
                }
                let one = ntt_work();
                // An FFT product takes no part in this count until it is made again as an NTT one.
                let by_kernels_in_use = if form == 3 { bad.min(1) } else { bad.min(1) + 1 };
                assert!(one > 0);
                assert_eq!(work, one * by_kernels_in_use as u64, "{what}: work of the kernels in use");
            }
        }

        // To the store: a factor with a wrong word makes every attempt fail.
        let spec = NttSpec {
            n: 2048,
            rows: 8,
            cols: 256,
            tile_cols: 32,
            extra_sweeps: 1,
            k_primes: 3,
            coeff_bits: 32,
            packed: false,
            use_nt: false,
            negacyclic: false,
            wrap_cyclic: false,
            out_of_core: true,
            par_workers: 2,
        };
        let (ladder, tel) = (Ladder::default(), Telemetry::default());
        let ctx =
            MulCtx::new(&kernels, &fft_cache, &ntt_cache, &sched, Some(&store), &ladder, &tel);
        let to_store = |id: u64, a_w0: u64| {
            ctx.mul_compact_to_parked_ext(
                id,
                spec,
                crate::ntt::CompactLimbSource::InRam(&a),
                false,
                0,
                a_w0,
                Some((crate::ntt::CompactLimbSource::InRam(&b), false, 0, b_bn.w0())),
                None,
                None,
            )
        };
        ntt_work();
        let parked = to_store(9, a_bn.w0()).unwrap();
        let one = ntt_work();
        assert!(one > 0);
        assert_eq!(&parked.unpark_bignum_sync(&ctx, 9, 2).unwrap().limbs[..], &exact[..]);
        let failed = to_store(10, (a_bn.w0() + 1) % MOD_W0);
        assert!(matches!(failed, Err(MulError::NeedRollback(10))));
        assert_eq!(ntt_work(), 2 * one, "to the store: work of the kernels in use");
        assert_eq!(tel.retries.load(Ordering::Relaxed), 3);
        assert_eq!(store.parked_live_bytes(), 0);

        // The routes that serve only some products make one that comes out wrong twice, and leave
        // the third making to the general route.
        let cal = Calibration::synthetic(3.0e9, 20.0e9, true, Vec::new());
        let mut plan =
            Plan::build(1_000_000, OutputFormat::Text, &shares, &cal, PlanOverrides::default())
                .unwrap();
        plan.ram_numbers_allocation = 0;
        let spec = NttSpec { extra_sweeps: 0, out_of_core: false, ..spec };
        let long = |seed: u64| -> Vec<u64> {
            (1..=8192u64).map(|i| (i ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect()
        };
        let (c, d) = (long(7), long(11));
        let cd = mul_limbs_karatsuba(&kernels, &c, &d, 32);
        let merged = [&add_limbs(&kernels, &cd, &cd)[..], &cd[..]].concat();
        for route in 0..5 {
            let mut one = 0;
            for wrong in [0u64, 1] {
                let what = format!("route {route}, {wrong} in the word of a factor");
                let (ladder, tel) = (Ladder::default(), Telemetry::default());
                let ctx = MulCtx::new(
                    &kernels, &fft_cache, &ntt_cache, &sched, Some(&store), &ladder, &tel,
                );
                let word = |limbs: &[u64], wrong: u64| {
                    (compute_limbs_w0(&kernels, limbs) + wrong) % MOD_W0
                };
                let src = |limbs| crate::ntt::CompactLimbSource::InRam(limbs);
                let factor = |limbs| Some((src(limbs), false, 0, word(limbs, 0)));
                let number = |limbs: &[u64], wrong: u64| {
                    MaybeParked::Ram(BigNum::from_limbs_with_w0(
                        slice_to_limb_vec(limbs), false, 0, word(limbs, wrong),
                    ))
                };
                let limbs_of = |made: ParkedBigNum| -> Vec<u64> {
                    made.unpark_bignum_sync(&ctx, 12, 2).unwrap().limbs.to_vec()
                };
                ntt_work();
                let got = match route {
                    0 => ctx
                        .try_mul_compact_in_ram_staggered_to_parked(
                            11, &plan, spec, src(&a), false, 0, word(&a, wrong), factor(&b), None,
                            None, 0,
                        )
                        .map(|made| made.map(limbs_of)),
                    1 => ctx
                        .try_mul_compact_prime_batched_to_parked(
                            11, &plan, spec, src(&a), false, 0, word(&a, wrong), factor(&b), None,
                            None, 0,
                        )
                        .map(|made| made.map(limbs_of)),
                    2 => Ok(ctx
                        .try_mul_whole_in_ram_staggered_to_limbs(
                            11, &plan, spec, src(&a), src(&b), 192,
                            mod61_mul(word(&a, wrong), word(&b, 0)),
                        )
                        .map(|limbs| limbs.to_vec())),
                    // `T = Q2*T1 + P1*T2` and `Q = Q1*Q2`, with `c` for `P1` and `Q2` and `d` for
                    // the others.
                    3 => ctx
                        .try_fused_merge_parked_staggered(
                            11, &plan, &shares, &cal, 2, &number(&c, 0), &number(&d, 0),
                            &number(&d, 0), None, &number(&c, wrong), &number(&d, 0),
                        )
                        .map(|made| made.map(|(t, q, _)| [limbs_of(t), limbs_of(q.unwrap())].concat())),
                    // The whole way: such a route, the reference kernels, and back.
                    _ => ctx
                        .mul_compact_to_parked_auto(
                            11, &plan, &shares, &cal, 2, src(&c), false, 0, word(&c, wrong),
                            factor(&d), None, None,
                        )
                        .map(|made| Some(limbs_of(made))),
                };
                let (work, retries) = (ntt_work(), tel.retries.load(Ordering::Relaxed));
                assert_eq!(store.parked_live_bytes(), 0, "{what}");
                assert_eq!(ladder.recomputes(11), 2 * wrong as u32, "{what}: claimed");
                if wrong == 0 {
                    let exact = [&exact[..], &merged[..], &cd[..]][(route as usize).max(2) - 2];
                    assert_eq!(got.unwrap().as_deref(), Some(exact), "{what}");
                    assert_eq!(retries, 0, "{what}: counted");
                    one = work;
                    assert!(one > 0);
                    continue;
                }
                assert_eq!(work, 2 * one, "{what}: work of the kernels in use");
                if route < 4 {
                    assert!(got.unwrap().is_none(), "{what}");
                    assert_eq!(retries, 2, "{what}: counted");
                } else {
                    assert!(matches!(got, Err(MulError::NeedRollback(11))), "{what}");
                    assert_eq!(retries, 2 + 1, "{what}: counted");
                }
            }
        }
        // A second making that comes out right is taken.
        let makes = AtomicU32::new(0);
        let make = || Some(makes.fetch_add(1, Ordering::Relaxed));
        assert_eq!(ctx.once_more(13, make, |&n| n == 1, |_| 0), Some(1));
        assert_eq!(makes.load(Ordering::Relaxed), 2);
    }

    /// A number handed out moved by any number of bits, as many limbs at a time as its reader
    /// likes, is the number moved at once, whether it is in memory, in the store, or a stretch of
    /// one in the store; the store's batches are ahead of it or not.
    #[test]
    fn a_number_read_moved_is_the_number_moved() {
        use crate::ntt::CompactLimbSource;
        let kernels = Kernels::reference_only();
        let prof = Profile::synthetic(
            2,
            2,
            32 * 1024,
            256 * 1024,
            4 * 1024 * 1024,
            256 * 1024 * 1024,
            &[],
            &[16 * 1024 * 1024],
        );
        let sched = Scheduler::new(&Shares::from_profile(&prof), None);
        let (fft_cache, ntt_cache) = (FftTableCache::default(), NttTableCache::default());
        let mem: Arc<dyn ExtentMember> =
            Arc::new(TestMember::new("moved-mem", MemberKind::Ssd, 16 * 1024 * 1024));
        let store = Store::new(form_stripes(vec![(mem, 4.0e9)], 512));
        let (ladder, telemetry) = (Ladder::new(2), Telemetry::default());
        let ctx = MulCtx::new(
            &kernels,
            &fft_cache,
            &ntt_cache,
            &sched,
            Some(&store),
            &ladder,
            &telemetry,
        );
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        // More than the 256 pieces of a batch, so that the reader looks ahead.
        let limbs: Vec<u64> = (0..300_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            })
            .collect();
        let parked = ParkedBigNum::park_raw_limbs_sync(
            &ctx,
            7,
            crate::limb::slice_to_limb_vec(&limbs),
            false,
            0,
            2,
        )
        .unwrap();
        let telemetry = &telemetry;
        let (part_at, part_len) = (70_700usize, 1300usize);
        let part =
            CompactLimbSource::InStoreSlice { parked: &parked, start_limb: part_at, limb_len: part_len, telemetry };
        for (src, own) in [
            (CompactLimbSource::InRam(&limbs[..]), &limbs[..]),
            (CompactLimbSource::InStore { parked: &parked, telemetry }, &limbs[..]),
            (part, &limbs[part_at..(part_at + part_len)]),
        ] {
            let limb_at = |i: i64| usize::try_from(i).ok().and_then(|i| own.get(i)).copied().unwrap_or(0);
            let end = own.len() as i64 * 64;
            for from_bit in [0, 1, 63, 64, 327, -1, -64, -200, -64 * 513 - 9, end - 119, end + 70] {
                for (total, step) in [(own.len() + 700, 99_991), (1500, 512), (90, 7), (3, 1)] {
                    let mut reader =
                        ShiftedReader::new(src, from_bit, total, &kernels, &sched, 2).unwrap();
                    let mut got = vec![0u64; total];
                    for part in got.chunks_mut(step) {
                        reader.next(part).unwrap();
                    }
                    for (i, &limb) in got.iter().enumerate() {
                        let bit = from_bit + i as i64 * 64;
                        let (at, sh) = (bit.div_euclid(64), bit.rem_euclid(64) as u32);
                        let high = limb_at(at + 1).checked_shl(64 - sh).unwrap_or(0);
                        assert_eq!(limb, (limb_at(at) >> sh) | high, "limb {i} from bit {from_bit}");
                    }
                }
            }
        }
    }
}
