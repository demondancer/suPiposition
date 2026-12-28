//! Contract:
//! - Inputs: `Plan` (term count, balanced tree height `H`, `leaf_len`, `dividing_levels`, merge
//!   selector), `Shares`, `Calibration`, `MulCtx`, and optional resumed `SeriesResumeState` +
//!   checkpoint writer callback.
//! - Outputs: Root Chudnovsky pair `(Q, T)` over `(0, 2^H * leaf_len]` reduced by `R_{L_last}`,
//!   with `Q` held odd (`Q_val = Q_odd * 2^{Q.shift}`) and exact `DualCheck` words on both, plus
//!   atomic count of segmented-sieve operations.
//! - Data format: `BlockTriple { p, q, t }` of `BigNum`s; `p` omitted (`zero`) on the rightmost
//!   node of every level including the root; level factors `F_ell = R_{L_ell} / R_{L_prev}^{2^m}`
//!   as odd `BigNum`s.
//! - Work & bytes moved: Plain binary splitting inside L1-sized leaves; 7-transform fused merges or
//!   5+3-transform separate stripped-Q merges above leaves; out of core, subtrees of one worker
//!   each, small enough that all that are computed at once fit the RAM together; inactive
//!   `BlockTriple`s parked in `Store` and moved on `Loader` beside `merge_pair` on out-of-core
//!   levels; segmented sieve +
//!   balanced factor tree + exact-checked Hensel division (`SequentialHensel` or cached-inverse
//!   `SingleProduct`, climbing Rung 1 repair and Rung 2 factor+inverse remake) once per dividing
//!   level.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::arena::{ScratchAlloc, SubtreeLifoScope};
use crate::check::{
    CorrectionOutcome, DualCheck, Rung, compute_limbs_all3, compute_limbs_w0, compute_limbs_w0_par,
    try_correct_single_limb, whole_value_w0,
};
use crate::limb::{
    BigNum, LimbVec, add_bignum_into_par, add_limbs_par, cmp_limbs, div_exact_hensel_seq,
    empty_limb_vec, inv_mod_u64, mul_base_dispatched, mul_bignum_u64, mul_limbs_basecase,
    mul_limbs_karatsuba_into, put_limb_buf, shl_limbs, shr_limbs_par, slice_to_limb_vec,
    sub_limbs, take_limb_buf_uninit, trim_limbs,
};
use crate::mul::{CachedTransform, MulCtx, MulError, MulMethod, copy_par};
use crate::plan::{
    Calibration, DivForm, DivLevelPlan, MergeForm, Plan, SplitFormOverride,
    choose_wrapped_ntt_spec_amortized,
};
use crate::refk::{
    Kernels, MOD_W0, PRIME_LOC1, PRIME_LOC2, fma_mul_mod, mod_pow_u64, mod61_mul, mod61_sub,
};
use crate::tier::Shares;

/// Constant odd part of `10939058860032000 = 2^15 * 333833583375`.
pub const CHUD_Q_ODD_CONST: u64 = 333_833_583_375;
pub const CHUD_A: u64 = 13_591_409;
pub const CHUD_B: u64 = 545_140_134;

#[derive(Clone, Debug)]
pub struct BlockTriple {
    pub p: BigNum,
    pub q: BigNum,
    pub t: BigNum,
    /// Highest dividing level whose factor has already been removed from this block (0 before any).
    pub factor_removed_level: u32,
}

/// The nodes a resumed run takes over from its checkpoint, each with its numbers where they
/// were loaded: in memory, or in the store for an out-of-core run. A node is taken once, by the
/// level that goes on from it, and it stays known as saved after that.
#[derive(Default)]
pub struct SeriesResumeState<'a> {
    nodes: HashMap<(u32, u64), Mutex<Option<ParkedTriple<'a>>>>,
}

impl<'a> SeriesResumeState<'a> {
    /// Add one saved number: `which` is 0 for P, 1 for Q and 2 for T of node `index` at `level`.
    pub(crate) fn put(
        &mut self,
        level: u32,
        index: u64,
        which: u64,
        number: crate::mul::MaybeParked<'a>,
        factor_removed_level: u32,
    ) {
        let slot = self.nodes.entry((level, index)).or_insert_with(|| {
            Mutex::new(Some(ParkedTriple {
                p: crate::mul::MaybeParked::Ram(BigNum::zero()),
                q: crate::mul::MaybeParked::Ram(BigNum::zero()),
                t: crate::mul::MaybeParked::Ram(BigNum::zero()),
                factor_removed_level: 0,
            }))
        });
        let Some(node) = slot.get_mut().unwrap().as_mut() else {
            return;
        };
        node.factor_removed_level = node.factor_removed_level.max(factor_removed_level);
        match which {
            0 => node.p = number,
            1 => node.q = number,
            2 => node.t = number,
            _ => {}
        }
    }

    fn has(&self, level: u32, index: u64) -> bool {
        self.nodes.contains_key(&(level, index))
    }

    fn lowest_level(&self) -> Option<u32> {
        self.nodes.keys().map(|&(level, _)| level).min()
    }

    /// Whether the checkpoint held no node.
    fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Whether a saved node still waits for the level that takes it.
    fn any_waiting(&self) -> bool {
        self.nodes
            .values()
            .any(|slot| slot.lock().unwrap().is_some())
    }

    fn take(&self, level: u32, index: u64) -> Option<ParkedTriple<'a>> {
        self.nodes
            .get(&(level, index))
            .and_then(|slot| slot.lock().unwrap().take())
    }
}

/// Borrowed reference to a live Series value either in RAM or parked in `Store`, allowing
/// checkpointing to stream parked values directly without unparking into RAM (Section 11).
pub enum SeriesCkptVal<'a> {
    Ram(&'a BigNum),
    Parked(&'a crate::mul::ParkedBigNum<'a>),
}

pub struct SeriesCkptNode<'a> {
    pub level: u32,
    pub index: u64,
    pub factor_removed_level: u32,
    pub p: SeriesCkptVal<'a>,
    pub q: SeriesCkptVal<'a>,
    pub t: SeriesCkptVal<'a>,
}

pub trait SeriesCheckpointSink: Send + Sync {
    fn maybe_checkpoint_series(
        &self,
        completed_level: u32,
        live_nodes: &[SeriesCkptNode<'_>],
        work_sec_since_last: f64,
    ) -> Result<bool, MulError>;
}

/// Odd-only segmented Eratosthenes sieve up to `limit`, allocating primes in `NumbersAlloc` and
/// sieve scratch buffers in `ScratchAlloc` (Section 10) sized to half of `min_l1_share` while
/// recording exact inner-loop operations in `sieve_ops_counter` for Gate 4 deterministic accounting.
pub fn segmented_primes_up_to(
    limit: u64,
    min_l1_share: u64,
    sieve_ops_counter: &AtomicU64,
) -> crate::limb::LimbVec {
    if limit < 2 {
        return crate::limb::empty_limb_vec();
    }
    let mut primes = crate::limb::empty_limb_vec();
    primes.push(2u64);
    if limit == 2 {
        return primes;
    }

    let root = (limit as f64).sqrt() as usize + 1;
    let small_max = root.min(limit as usize);
    let small_odds = (small_max.saturating_sub(1)) / 2; // odd numbers `2*i + 3` for `i = 0..small_odds`
    let mut is_comp_small: Vec<u64, ScratchAlloc> = Vec::new_in(ScratchAlloc);
    is_comp_small.resize(small_odds.div_ceil(64), 0u64);
    let mut ops = 0u64;

    let mut i = 0usize;
    while (2 * i + 3) * (2 * i + 3) <= small_max {
        if (is_comp_small[i >> 6] & (1u64 << (i & 63))) == 0 {
            let p = 2 * i + 3;
            let mut m = (p * p - 3) / 2;
            while m < small_odds {
                is_comp_small[m >> 6] |= 1u64 << (m & 63);
                m += p;
                ops += 1;
            }
        }
        i += 1;
    }

    let mut base_primes: Vec<u64, ScratchAlloc> = Vec::new_in(ScratchAlloc);
    for idx in 0..small_odds {
        if (is_comp_small[idx >> 6] & (1u64 << (idx & 63))) == 0 {
            let p = (2 * idx + 3) as u64;
            primes.push(p);
            base_primes.push(p);
        }
    }

    if (small_max as u64) >= limit {
        sieve_ops_counter.fetch_add(ops, Ordering::Relaxed);
        return primes;
    }

    // Segmented sieve over `(small_max ..= limit]` sized to half of the smallest worker L1 share
    // so the bitmap stays strictly L1-resident alongside `base_primes` (Section 6).
    let seg_bytes = crate::tier::largest_pow2_le((min_l1_share / 2).max(4096)).clamp(4096, 65_536);
    let seg_words = (seg_bytes / 8) as usize;
    let seg_odds = (seg_words * 64) as u64;

    let mut seg_buf: Vec<u64, ScratchAlloc> = Vec::new_in(ScratchAlloc);
    seg_buf.resize(seg_words, 0u64);
    let first_odd = ((small_max as u64) + 1) | 1;
    let last_odd = if (limit & 1) == 1 { limit } else { limit - 1 };

    let mut low_odd = first_odd;
    while low_odd <= last_odd {
        let count_odds = (((last_odd - low_odd) / 2) + 1).min(seg_odds);
        let used_words = (count_odds as usize).div_ceil(64);
        seg_buf[..used_words].fill(0);
        let high_odd = low_odd + 2 * (count_odds - 1);

        for &p in &base_primes {
            let p2 = p * p;
            if p2 > high_odd {
                break;
            }
            let mut start = if p2 >= low_odd {
                p2
            } else {
                let rem = low_odd % p;
                let mut s = if rem == 0 { low_odd } else { low_odd + (p - rem) };
                if (s & 1) == 0 {
                    s += p;
                }
                s
            };
            let mut bit_idx = ((start - low_odd) >> 1) as usize;
            let step = p as usize;
            let lim_bits = count_odds as usize;
            while bit_idx < lim_bits {
                seg_buf[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
                bit_idx += step;
                ops += 1;
            }
            let _ = &mut start;
        }

        for idx in 0..(count_odds as usize) {
            if (seg_buf[idx >> 6] & (1u64 << (idx & 63))) == 0 {
                primes.push(low_odd + 2 * (idx as u64));
            }
        }
        low_odd = high_odd + 2;
    }

    sieve_ops_counter.fetch_add(ops, Ordering::Relaxed);
    primes
}

/// Compute `e_r(L) = v_r(L!) - floor(log_r(L))` for an odd prime `r` and block length `L` (Section 4).
#[inline]
pub fn prime_reduction_exp(l: u64, r: u64) -> u64 {
    if r > l || l == 0 {
        return 0;
    }
    let mut v_fact = 0u64;
    let mut cur = l / r;
    let mut floor_log = 0u64;
    while cur > 0 {
        v_fact += cur;
        floor_log += 1;
        cur /= r;
    }
    debug_assert!(v_fact >= floor_log);
    v_fact - floor_log
}

/// Evaluate single Chudnovsky term `k >= 1`:
/// - `p(k) = -(6k - 5)(2k - 1)(6k - 1)`
/// - `q(k) = 10939058860032000 * k^3 = (333833583375 * k_odd^3) * 2^{15 + 3*v_2(k)}`
/// - `t(k) = (13591409 + 545140134 * k) * p(k)`
pub fn single_term_triple(ctx: &MulCtx<'_>, k: u64) -> BlockTriple {
    debug_assert!(k >= 1);
    let six_k = (k as u128) * 6;
    let f1 = six_k - 5;
    let f2 = (k as u128) * 2 - 1;
    let f3 = six_k - 1;

    // `f1 * f2` fits in u128 for all `k < 2^61` (`12 * k^2 < 2^{126}`).
    let f12 = f1 * f2;
    let p_pos = mul_u128_by_u128(ctx, f12, f3, true); // neg = true

    // `q_odd = 333833583375 * k_odd^3`, `shift = 15 + 3 * v2(k)`.
    let v2 = k.trailing_zeros() as u64;
    let k_odd = (k >> v2) as u128;
    let k_odd_sq = k_odd * k_odd;
    let c_k = (CHUD_Q_ODD_CONST as u128) * k_odd;
    let mut q_bn = mul_u128_by_u128(ctx, k_odd_sq, c_k, false);
    q_bn.shift = 15 + 3 * v2;
    if !q_bn.limbs.is_empty() {
        let lw0 = compute_limbs_w0(ctx.kernels, &q_bn.limbs);
        q_bn.chk = DualCheck::new(whole_value_w0(lw0, false, q_bn.shift));
    }

    // `t(k) = (13591409 + 545140134 * k) * p(k)`
    let lin = (CHUD_A as u128) + (CHUD_B as u128) * (k as u128);
    let lin_bn = u128_to_bignum(lin, false);
    let t_limbs = mul_limbs_basecase(ctx.kernels, &p_pos.limbs, &lin_bn.limbs);
    let t_w0 = mod61_mul(p_pos.w0(), lin_bn.w0());
    let t_bn = BigNum {
        limbs: t_limbs,
        neg: true,
        shift: 0,
        chk: DualCheck::new(t_w0),
    };

    BlockTriple {
        p: p_pos,
        q: q_bn,
        t: t_bn,
        factor_removed_level: 0,
    }
}

fn u128_to_bignum(val: u128, neg: bool) -> BigNum {
    if val == 0 {
        return BigNum::zero();
    }
    let lo = val as u64;
    let hi = (val >> 64) as u64;
    let limbs = if hi == 0 {
        crate::limb::slice_to_limb_vec(&[lo])
    } else {
        crate::limb::slice_to_limb_vec(&[lo, hi])
    };
    let lw0 = crate::refk::mod61_reduce(val);
    let w0 = whole_value_w0(lw0, neg, 0);
    BigNum {
        limbs,
        neg,
        shift: 0,
        chk: DualCheck::new(w0),
    }
}

fn mul_u128_by_u128(ctx: &MulCtx<'_>, a: u128, b: u128, neg: bool) -> BigNum {
    if a == 0 || b == 0 {
        return BigNum::zero();
    }
    if a <= (u64::MAX as u128) && b <= (u64::MAX as u128) {
        return u128_to_bignum(a * b, neg);
    }
    let ba = u128_to_bignum(a, false);
    let bb = u128_to_bignum(b, false);
    let limbs = mul_limbs_basecase(ctx.kernels, &ba.limbs, &bb.limbs);
    let lw0 = mod61_mul(ba.w0(), bb.w0());
    let w0 = whole_value_w0(lw0, neg, 0);
    BigNum {
        limbs,
        neg,
        shift: 0,
        chk: DualCheck::new(w0),
    }
}

std::thread_local! {
    static LEAF_POOL: std::cell::RefCell<Vec<u64, ScratchAlloc>> =
        std::cell::RefCell::new(Vec::new_in(ScratchAlloc));
}

pub fn clear_tls_scratch() {
    let _ = LEAF_POOL.try_with(|cell| {
        let old = std::mem::replace(&mut *cell.borrow_mut(), Vec::new_in(ScratchAlloc));
        drop(old);
    });
}

#[derive(Clone, Copy)]
struct SmallSpan {
    off: usize,
    len: usize,
    neg: bool,
    shift: u64,
}

impl SmallSpan {
    const ZERO: Self = Self {
        off: 0,
        len: 0,
        neg: false,
        shift: 0,
    };
}

#[derive(Clone, Copy)]
struct SmallTriple {
    p: SmallSpan,
    q: SmallSpan,
    t: SmallSpan,
}

#[inline]
fn u128_to_arr(v: u128) -> ([u64; 2], usize) {
    if v == 0 {
        ([0, 0], 0)
    } else {
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        if hi == 0 {
            ([lo, 0], 1)
        } else {
            ([lo, hi], 2)
        }
    }
}

#[inline]
fn mul_u128_into_arr(kernels: &crate::refk::Kernels, a: u128, b: u128) -> ([u64; 4], usize) {
    if a == 0 || b == 0 {
        return ([0; 4], 0);
    }
    if a <= (u64::MAX as u128) && b <= (u64::MAX as u128) {
        let (arr2, l2) = u128_to_arr(a * b);
        return ([arr2[0], arr2[1], 0, 0], l2);
    }
    let (aa, la) = u128_to_arr(a);
    let (bb, lb) = u128_to_arr(b);
    let (long, nl, short, ns) = if la >= lb {
        (&aa, la, &bb, lb)
    } else {
        (&bb, lb, &aa, la)
    };
    let mut out = [0u64; 4];
    let lens = kernels.mul_base_lens(nl, ns);
    if kernels.count_work {
        kernels
            .stats
            .limb_ops
            .fetch_add((nl * ns) as u64, Ordering::Relaxed);
    }
    unsafe {
        (kernels.active.mul_base)(out.as_mut_ptr(), long.as_ptr(), short.as_ptr(), &lens);
    }
    let mut olen = nl + ns;
    while olen > 0 && out[olen - 1] == 0 {
        olen -= 1;
    }
    (out, olen)
}

#[inline]
fn push_slice<A: std::alloc::Allocator>(pool: &mut Vec<u64, A>, s: &[u64]) -> (usize, usize) {
    let mut len = s.len();
    while len > 0 && s[len - 1] == 0 {
        len -= 1;
    }
    let off = pool.len();
    if len > 0 {
        pool.extend_from_slice(&s[..len]);
    }
    (off, len)
}

#[inline]
fn mul_pool_spans<A: std::alloc::Allocator>(
    kernels: &crate::refk::Kernels,
    pool: &mut Vec<u64, A>,
    a_off: usize,
    a_len: usize,
    b_off: usize,
    b_len: usize,
    basecase_cutoff: usize,
) -> (usize, usize) {
    if a_len == 0 || b_len == 0 {
        return (pool.len(), 0);
    }
    if a_len.min(b_len) > basecase_cutoff {
        let out_off = pool.len();
        let cap = a_len + b_len + 1;
        if pool.capacity() < out_off + cap {
            pool.resize(out_off + cap, 0);
            pool.truncate(out_off);
        }
        let olen = unsafe {
            let base_ptr = pool.as_mut_ptr();
            let src_part = std::slice::from_raw_parts(base_ptr, out_off);
            let dst_part = std::slice::from_raw_parts_mut(base_ptr.add(out_off), cap);
            let olen = mul_limbs_karatsuba_into(
                kernels,
                dst_part,
                &src_part[a_off..(a_off + a_len)],
                &src_part[b_off..(b_off + b_len)],
                basecase_cutoff,
            );
            pool.set_len(out_off + olen);
            olen
        };
        return (out_off, olen);
    }
    let (l_off, nl, s_off, ns) = if a_len >= b_len {
        (a_off, a_len, b_off, b_len)
    } else {
        (b_off, b_len, a_off, a_len)
    };
    let out_off = pool.len();
    let cap = nl + ns;
    pool.reserve(cap);
    unsafe {
        let base_ptr = pool.as_mut_ptr();
        let src_part = std::slice::from_raw_parts(base_ptr, out_off);
        let dst_part = std::slice::from_raw_parts_mut(base_ptr.add(out_off), cap);
        if ns == 1 {
            if kernels.count_work {
                kernels
                    .stats
                    .limb_ops
                    .fetch_add(nl as u64, Ordering::Relaxed);
            }
            let carry = (kernels.active.mul_1)(
                dst_part.as_mut_ptr(),
                src_part.as_ptr().add(l_off),
                nl as u64,
                *src_part.get_unchecked(s_off),
            );
            *dst_part.get_unchecked_mut(nl) = carry;
        } else {
            crate::limb::mul_base_dispatched(
                kernels,
                dst_part,
                &src_part[l_off..(l_off + nl)],
                &src_part[s_off..(s_off + ns)],
            );
        }
        pool.set_len(out_off + cap);
    }
    let mut olen = cap;
    while olen > 0 && pool[out_off + olen - 1] == 0 {
        olen -= 1;
    }
    pool.truncate(out_off + olen);
    (out_off, olen)
}

#[inline]
fn eval_pair_stack(
    start_k: u64,
    need_p: bool,
) -> ([u64; 4], usize, [u64; 6], usize, u64, [u64; 8], usize) {
    let k1 = start_k + 1;
    let k2 = start_k + 2;

    let six_k1 = k1 * 6;
    let six_k2 = k2 * 6;
    let (p1, p2) = if k2 <= 715_827_882 {
        (
            (((six_k1 - 5) * (six_k1 - 1)) as u128) * ((k1 * 2 - 1) as u128),
            (((six_k2 - 5) * (six_k2 - 1)) as u128) * ((k2 * 2 - 1) as u128),
        )
    } else {
        (
            ((six_k1 - 5) as u128 * (k1 * 2 - 1) as u128) * (six_k1 - 1) as u128,
            ((six_k2 - 5) as u128 * (k2 * 2 - 1) as u128) * (six_k2 - 1) as u128,
        )
    };
    let p1_0 = p1 as u64;
    let p1_1 = (p1 >> 64) as u64;
    let p2_0 = p2 as u64;
    let p2_1 = (p2 >> 64) as u64;

    let v2_1 = k1.trailing_zeros() as u64;
    let k1_odd_u64 = k1 >> v2_1;
    let k1_cb = if k1_odd_u64 < (1u64 << 32) {
        ((k1_odd_u64 * k1_odd_u64) as u128) * (k1_odd_u64 as u128)
    } else {
        let k1_odd = k1_odd_u64 as u128;
        (k1_odd * k1_odd) * k1_odd
    };
    let q1_lo = ((k1_cb as u64) as u128) * (CHUD_Q_ODD_CONST as u128);
    let q1_hi = ((k1_cb >> 64) as u128) * (CHUD_Q_ODD_CONST as u128) + (q1_lo >> 64);
    let q1 = [q1_lo as u64, q1_hi as u64, (q1_hi >> 64) as u64];

    let v2_2 = k2.trailing_zeros() as u64;
    let q2_shift = 15 + 3 * v2_2;
    let q_shift = 30 + 3 * (v2_1 + v2_2);
    let k2_odd_u64 = k2 >> v2_2;
    let k2_cb = if k2_odd_u64 < (1u64 << 32) {
        ((k2_odd_u64 * k2_odd_u64) as u128) * (k2_odd_u64 as u128)
    } else {
        let k2_odd = k2_odd_u64 as u128;
        (k2_odd * k2_odd) * k2_odd
    };
    let q2_lo = ((k2_cb as u64) as u128) * (CHUD_Q_ODD_CONST as u128);
    let q2_hi = ((k2_cb >> 64) as u128) * (CHUD_Q_ODD_CONST as u128) + (q2_lo >> 64);
    let q2 = [q2_lo as u64, q2_hi as u64, (q2_hi >> 64) as u64];

    let lin1 = (CHUD_A + CHUD_B * k1) as u128;
    let t1_lo = (p1_0 as u128) * lin1;
    let t1_hi = (p1_1 as u128) * lin1 + (t1_lo >> 64);
    let t1 = [t1_lo as u64, t1_hi as u64, (t1_hi >> 64) as u64];

    let lin2 = (CHUD_A + CHUD_B * k2) as u128;
    let t2_lo = (p2_0 as u128) * lin2;
    let t2_hi = (p2_1 as u128) * lin2 + (t2_lo >> 64);
    let t2 = [t2_lo as u64, t2_hi as u64, (t2_hi >> 64) as u64];

    let mut q_arr = [0u64; 6];
    for j in 0..3 {
        let bj = q2[j] as u128;
        if bj == 0 {
            continue;
        }
        let r0 = (q1[0] as u128) * bj + (q_arr[j] as u128);
        q_arr[j] = r0 as u64;
        let r1 = (q1[1] as u128) * bj + (q_arr[j + 1] as u128) + (r0 >> 64);
        q_arr[j + 1] = r1 as u64;
        let r2 = (q1[2] as u128) * bj + (q_arr[j + 2] as u128) + (r1 >> 64);
        q_arr[j + 2] = r2 as u64;
        q_arr[j + 3] = (r2 >> 64) as u64;
    }
    let mut q_len = 6;
    while q_len > 0 && q_arr[q_len - 1] == 0 {
        q_len -= 1;
    }

    let mut qt_raw = [0u64; 6];
    for j in 0..3 {
        let bj = t1[j] as u128;
        if bj == 0 {
            continue;
        }
        let r0 = (q2[0] as u128) * bj + (qt_raw[j] as u128);
        qt_raw[j] = r0 as u64;
        let r1 = (q2[1] as u128) * bj + (qt_raw[j + 1] as u128) + (r0 >> 64);
        qt_raw[j + 1] = r1 as u64;
        let r2 = (q2[2] as u128) * bj + (qt_raw[j + 2] as u128) + (r1 >> 64);
        qt_raw[j + 2] = r2 as u64;
        qt_raw[j + 3] = (r2 >> 64) as u64;
    }
    let ws = (q2_shift >> 6) as usize;
    let bs = (q2_shift & 63) as u32;
    let mut t_arr = [0u64; 8];
    if bs == 0 {
        t_arr[ws..(ws + 6)].copy_from_slice(&qt_raw);
    } else {
        let mut c = 0u64;
        for i in 0..6 {
            let w = qt_raw[i];
            t_arr[ws + i] = (w << bs) | c;
            c = w >> (64 - bs);
        }
        t_arr[ws + 6] = c;
    }

    let mut pt_arr = [0u64; 5];
    {
        let b0 = p1_0 as u128;
        let r0 = (t2[0] as u128) * b0;
        pt_arr[0] = r0 as u64;
        let r1 = (t2[1] as u128) * b0 + (r0 >> 64);
        pt_arr[1] = r1 as u64;
        let r2 = (t2[2] as u128) * b0 + (r1 >> 64);
        pt_arr[2] = r2 as u64;
        pt_arr[3] = (r2 >> 64) as u64;
        if p1_1 != 0 {
            let b1 = p1_1 as u128;
            let s0 = (t2[0] as u128) * b1 + (pt_arr[1] as u128);
            pt_arr[1] = s0 as u64;
            let s1 = (t2[1] as u128) * b1 + (pt_arr[2] as u128) + (s0 >> 64);
            pt_arr[2] = s1 as u64;
            let s2 = (t2[2] as u128) * b1 + (pt_arr[3] as u128) + (s1 >> 64);
            pt_arr[3] = s2 as u64;
            pt_arr[4] = (s2 >> 64) as u64;
        }
    }
    let mut borrow = false;
    for i in 0..8 {
        let sub_w = if i < 5 { pt_arr[i] } else { 0 };
        let (d1, b1) = t_arr[i].overflowing_sub(sub_w);
        let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
        t_arr[i] = d2;
        borrow = b1 | b2;
    }
    debug_assert!(!borrow);
    let mut t_len = 8;
    while t_len > 0 && t_arr[t_len - 1] == 0 {
        t_len -= 1;
    }

    let (p_arr, p_len) = if need_p {
        let pp0 = (p1_0 as u128) * (p2_0 as u128);
        let pp1 = (p1_1 as u128) * (p2_0 as u128) + (pp0 >> 64);
        let pp2 = (p1_0 as u128) * (p2_1 as u128) + (pp1 as u64 as u128);
        let pp3 = (p1_1 as u128) * (p2_1 as u128) + (pp1 >> 64) + (pp2 >> 64);
        let pa = [pp0 as u64, pp2 as u64, pp3 as u64, (pp3 >> 64) as u64];
        let mut pl = 4;
        while pl > 0 && pa[pl - 1] == 0 {
            pl -= 1;
        }
        (pa, pl)
    } else {
        ([0; 4], 0)
    };
    (p_arr, p_len, q_arr, q_len, q_shift, t_arr, t_len)
}

#[inline]
fn mul_stack_small(
    kernels: &crate::refk::Kernels,
    out: &mut [std::mem::MaybeUninit<u64>],
    a: &[u64],
    b: &[u64],
) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (long, nl, short, ns) = if a.len() >= b.len() {
        (a, a.len(), b, b.len())
    } else {
        (b, b.len(), a, a.len())
    };
    if kernels.count_work {
        kernels
            .stats
            .limb_ops
            .fetch_add((nl * ns) as u64, Ordering::Relaxed);
    }
    let out_ptr = out.as_mut_ptr() as *mut u64;
    unsafe {
        if ns == 1 {
            let carry = (kernels.active.mul_1)(out_ptr, long.as_ptr(), nl as u64, short[0]);
            *out_ptr.add(nl) = carry;
        } else {
            let lens = kernels.mul_base_lens(nl, ns);
            (kernels.active.mul_base)(out_ptr, long.as_ptr(), short.as_ptr(), &lens);
        }
        let mut olen = nl + ns;
        while olen > 0 && *out_ptr.add(olen - 1) == 0 {
            olen -= 1;
        }
        olen
    }
}

#[inline]
fn eval_4_stack(
    kernels: &crate::refk::Kernels,
    start_k: u64,
    need_p: bool,
) -> (
    [std::mem::MaybeUninit<u64>; 8],
    usize,
    [std::mem::MaybeUninit<u64>; 12],
    usize,
    u64,
    [std::mem::MaybeUninit<u64>; 18],
    usize,
) {
    use std::mem::MaybeUninit;
    let (p1, pl1, q1, ql1, qs1, t1, tl1) = eval_pair_stack(start_k, true);
    let (p2, pl2, q2, ql2, qs2, t2, tl2) = eval_pair_stack(start_k + 2, need_p);
    let q_shift = qs1 + qs2;

    let mut q_arr = [MaybeUninit::uninit(); 12];
    let q_len = mul_stack_small(kernels, &mut q_arr, &q1[..ql1], &q2[..ql2]);

    let mut qt_raw = [MaybeUninit::uninit(); 14];
    let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, &q2[..ql2], &t1[..tl1]);
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let mut t_arr = [MaybeUninit::uninit(); 18];
    let t_ptr = t_arr.as_mut_ptr() as *mut u64;
    let qt_ptr = qt_raw.as_ptr() as *const u64;
    let qt_len = unsafe {
        if qt_raw_len == 0 {
            0
        } else if bs == 0 {
            std::ptr::write_bytes(t_ptr, 0, ws);
            std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
            ws + qt_raw_len
        } else {
            std::ptr::write_bytes(t_ptr, 0, ws);
            let mut c = 0u64;
            for i in 0..qt_raw_len {
                let w = *qt_ptr.add(i);
                *t_ptr.add(ws + i) = (w << bs) | c;
                c = w >> (64 - bs);
            }
            *t_ptr.add(ws + qt_raw_len) = c;
            ws + qt_raw_len + 1
        }
    };

    let mut pt_arr = [MaybeUninit::uninit(); 12];
    let pt_len = mul_stack_small(kernels, &mut pt_arr, &p1[..pl1], &t2[..tl2]);
    let pt_ptr = pt_arr.as_ptr() as *const u64;
    let clear_end = (qt_len.max(pt_len) + 2).min(18);
    let t_len = unsafe {
        if qt_len < clear_end {
            std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
        }
        let mut carry = false;
        for i in 0..pt_len {
            let (s1, o1) = (*t_ptr.add(i)).overflowing_add(*pt_ptr.add(i));
            let (s2, o2) = s1.overflowing_add(u64::from(carry));
            *t_ptr.add(i) = s2;
            carry = o1 | o2;
        }
        let mut idx = pt_len;
        while carry {
            let (s, ov) = (*t_ptr.add(idx)).overflowing_add(1);
            *t_ptr.add(idx) = s;
            carry = ov;
            idx += 1;
        }
        let mut tl = qt_len.max(idx);
        while tl > 0 && *t_ptr.add(tl - 1) == 0 {
            tl -= 1;
        }
        tl
    };

    let mut p_arr = [MaybeUninit::uninit(); 8];
    let p_len = if need_p {
        mul_stack_small(kernels, &mut p_arr, &p1[..pl1], &p2[..pl2])
    } else {
        0
    };
    (p_arr, p_len, q_arr, q_len, q_shift, t_arr, t_len)
}

#[inline]
fn eval_3_stack(
    start_k: u64,
    need_p: bool,
) -> (
    [u64; 6],
    usize,
    [u64; 9],
    usize,
    u64,
    [u64; 14],
    usize,
) {
    let k1 = start_k + 1;
    let six_k1 = k1 * 6;
    let p1_u128 = if k1 <= 715_827_882 {
        (((six_k1 - 5) * (six_k1 - 1)) as u128) * ((k1 * 2 - 1) as u128)
    } else {
        (((six_k1 - 5) as u128) * ((k1 * 2 - 1) as u128)) * ((six_k1 - 1) as u128)
    };
    let p1_0 = p1_u128 as u64;
    let p1_1 = (p1_u128 >> 64) as u64;
    let p1_arr = [p1_0, p1_1];
    let pl1 = if p1_1 != 0 { 2 } else { usize::from(p1_0 != 0) };

    let v2_1 = k1.trailing_zeros() as u64;
    let qs1 = 15 + 3 * v2_1;
    let k1_odd_u64 = k1 >> v2_1;
    let k1_cb = if k1_odd_u64 < (1u64 << 32) {
        ((k1_odd_u64 * k1_odd_u64) as u128) * (k1_odd_u64 as u128)
    } else {
        let k1_odd = k1_odd_u64 as u128;
        (k1_odd * k1_odd) * k1_odd
    };
    let q1_lo = ((k1_cb as u64) as u128) * (CHUD_Q_ODD_CONST as u128);
    let q1_hi = ((k1_cb >> 64) as u128) * (CHUD_Q_ODD_CONST as u128) + (q1_lo >> 64);
    let q1_arr = [q1_lo as u64, q1_hi as u64, (q1_hi >> 64) as u64];
    let ql1 = if q1_arr[2] != 0 {
        3
    } else if q1_arr[1] != 0 {
        2
    } else {
        usize::from(q1_arr[0] != 0)
    };

    let lin1 = (CHUD_A + CHUD_B * k1) as u128;
    let t1_lo = (p1_0 as u128) * lin1;
    let t1_hi = (p1_1 as u128) * lin1 + (t1_lo >> 64);
    let t1_arr = [t1_lo as u64, t1_hi as u64, (t1_hi >> 64) as u64];
    let tl1 = if t1_arr[2] != 0 {
        3
    } else if t1_arr[1] != 0 {
        2
    } else {
        usize::from(t1_arr[0] != 0)
    };

    let (p2_arr, pl2, q2_arr, ql2, qs2, t2_arr, tl2) = eval_pair_stack(start_k + 1, need_p);
    let q_shift = qs1 + qs2;

    let mut q_buf = [0u64; 9];
    for i in 0..ql1 {
        let ai = q1_arr[i] as u128;
        if ai == 0 {
            continue;
        }
        let mut c = 0u128;
        for j in 0..ql2 {
            let prod = ai * (q2_arr[j] as u128) + (q_buf[i + j] as u128) + c;
            q_buf[i + j] = prod as u64;
            c = prod >> 64;
        }
        q_buf[i + ql2] = c as u64;
    }
    let mut q_len = ql1 + ql2;
    while q_len > 0 && q_buf[q_len - 1] == 0 {
        q_len -= 1;
    }

    let mut qt_raw = [0u64; 9];
    for i in 0..tl1 {
        let ai = t1_arr[i] as u128;
        if ai == 0 {
            continue;
        }
        let mut c = 0u128;
        for j in 0..ql2 {
            let prod = ai * (q2_arr[j] as u128) + (qt_raw[i + j] as u128) + c;
            qt_raw[i + j] = prod as u64;
            c = prod >> 64;
        }
        qt_raw[i + ql2] = c as u64;
    }
    let qt_raw_len = tl1 + ql2;
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let mut t_arr = [0u64; 14];
    let qt_len = if bs == 0 {
        t_arr[ws..(ws + qt_raw_len)].copy_from_slice(&qt_raw[..qt_raw_len]);
        ws + qt_raw_len
    } else {
        let mut c = 0u64;
        for i in 0..qt_raw_len {
            let w = qt_raw[i];
            t_arr[ws + i] = (w << bs) | c;
            c = w >> (64 - bs);
        }
        t_arr[ws + qt_raw_len] = c;
        ws + qt_raw_len + 1
    };

    let mut pt_buf = [0u64; 10];
    for i in 0..pl1 {
        let ai = p1_arr[i] as u128;
        if ai == 0 {
            continue;
        }
        let mut c = 0u128;
        for j in 0..tl2 {
            let prod = ai * (t2_arr[j] as u128) + (pt_buf[i + j] as u128) + c;
            pt_buf[i + j] = prod as u64;
            c = prod >> 64;
        }
        pt_buf[i + tl2] = c as u64;
    }
    let pt_len = pl1 + tl2;
    let mut borrow = false;
    for i in 0..qt_len {
        let sub_w = if i < pt_len { pt_buf[i] } else { 0 };
        let (d1, b1) = t_arr[i].overflowing_sub(sub_w);
        let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
        t_arr[i] = d2;
        borrow = b1 | b2;
    }
    debug_assert!(!borrow);
    let mut t_len = qt_len;
    while t_len > 0 && t_arr[t_len - 1] == 0 {
        t_len -= 1;
    }

    let mut p_buf = [0u64; 6];
    let p_len = if need_p {
        for i in 0..pl1 {
            let ai = p1_arr[i] as u128;
            if ai == 0 {
                continue;
            }
            let mut c = 0u128;
            for j in 0..pl2 {
                let prod = ai * (p2_arr[j] as u128) + (p_buf[i + j] as u128) + c;
                p_buf[i + j] = prod as u64;
                c = prod >> 64;
            }
            p_buf[i + pl2] = c as u64;
        }
        let mut pl = pl1 + pl2;
        while pl > 0 && p_buf[pl - 1] == 0 {
            pl -= 1;
        }
        pl
    } else {
        0
    };
    (p_buf, p_len, q_buf, q_len, q_shift, t_arr, t_len)
}

#[inline]
fn eval_5_stack(
    kernels: &crate::refk::Kernels,
    start_k: u64,
    need_p: bool,
) -> (
    [std::mem::MaybeUninit<u64>; 10],
    usize,
    [std::mem::MaybeUninit<u64>; 15],
    usize,
    u64,
    [std::mem::MaybeUninit<u64>; 24],
    usize,
) {
    use std::mem::MaybeUninit;
    let (p1, pl1, q1, ql1, qs1, t1, tl1) = eval_pair_stack(start_k, true);
    let (p2, pl2, q2, ql2, qs2, t2, tl2) = eval_3_stack(start_k + 2, need_p);
    let q_shift = qs1 + qs2;

    let mut q_arr = [MaybeUninit::uninit(); 15];
    let q_len = mul_stack_small(kernels, &mut q_arr, &q1[..ql1], &q2[..ql2]);

    let mut qt_raw = [MaybeUninit::uninit(); 18];
    let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, &q2[..ql2], &t1[..tl1]);
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let mut t_arr = [MaybeUninit::uninit(); 24];
    let t_ptr = t_arr.as_mut_ptr() as *mut u64;
    let qt_ptr = qt_raw.as_ptr() as *const u64;
    let qt_len = unsafe {
        if qt_raw_len == 0 {
            0
        } else if bs == 0 {
            std::ptr::write_bytes(t_ptr, 0, ws);
            std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
            ws + qt_raw_len
        } else {
            std::ptr::write_bytes(t_ptr, 0, ws);
            let mut c = 0u64;
            for i in 0..qt_raw_len {
                let w = *qt_ptr.add(i);
                *t_ptr.add(ws + i) = (w << bs) | c;
                c = w >> (64 - bs);
            }
            *t_ptr.add(ws + qt_raw_len) = c;
            ws + qt_raw_len + 1
        }
    };

    let mut pt_arr = [MaybeUninit::uninit(); 18];
    let pt_len = mul_stack_small(kernels, &mut pt_arr, &p1[..pl1], &t2[..tl2]);
    let pt_ptr = pt_arr.as_ptr() as *const u64;
    let clear_end = (qt_len.max(pt_len) + 2).min(24);
    let t_len = unsafe {
        if qt_len < clear_end {
            std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
        }
        let mut carry = false;
        for i in 0..pt_len {
            let (s1, o1) = (*t_ptr.add(i)).overflowing_add(*pt_ptr.add(i));
            let (s2, o2) = s1.overflowing_add(u64::from(carry));
            *t_ptr.add(i) = s2;
            carry = o1 | o2;
        }
        let mut idx = pt_len;
        while carry {
            let (s, ov) = (*t_ptr.add(idx)).overflowing_add(1);
            *t_ptr.add(idx) = s;
            carry = ov;
            idx += 1;
        }
        let mut tl = qt_len.max(idx);
        while tl > 0 && *t_ptr.add(tl - 1) == 0 {
            tl -= 1;
        }
        tl
    };

    let mut p_arr = [MaybeUninit::uninit(); 10];
    let p_len = if need_p {
        mul_stack_small(kernels, &mut p_arr, &p1[..pl1], &p2[..pl2])
    } else {
        0
    };
    (p_arr, p_len, q_arr, q_len, q_shift, t_arr, t_len)
}

#[inline(never)]
fn eval_6_into(
    kernels: &crate::refk::Kernels,
    start_k: u64,
    need_p: bool,
    p_out: &mut [std::mem::MaybeUninit<u64>],
    q_out: &mut [std::mem::MaybeUninit<u64>],
    t_out: &mut [std::mem::MaybeUninit<u64>],
) -> (usize, usize, u64, usize) {
    use std::mem::MaybeUninit;
    let (p1, pl1, q1, ql1, qs1, t1, tl1) = eval_3_stack(start_k, true);
    let (p2, pl2, q2, ql2, qs2, t2, tl2) = eval_3_stack(start_k + 3, need_p);
    let q_shift = qs1 + qs2;
    let q_len = mul_stack_small(kernels, q_out, &q1[..ql1], &q2[..ql2]);
    let mut qt_raw = [MaybeUninit::uninit(); 24];
    let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, &q2[..ql2], &t1[..tl1]);
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let t_ptr = t_out.as_mut_ptr() as *mut u64;
    let qt_ptr = qt_raw.as_ptr() as *const u64;
    let qt_len = unsafe {
        if qt_raw_len == 0 {
            0
        } else if bs == 0 {
            std::ptr::write_bytes(t_ptr, 0, ws);
            std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
            ws + qt_raw_len
        } else {
            std::ptr::write_bytes(t_ptr, 0, ws);
            let mut c = 0u64;
            for i in 0..qt_raw_len {
                let w = *qt_ptr.add(i);
                *t_ptr.add(ws + i) = (w << bs) | c;
                c = w >> (64 - bs);
            }
            *t_ptr.add(ws + qt_raw_len) = c;
            ws + qt_raw_len + 1
        }
    };
    let mut pt_arr = [MaybeUninit::uninit(); 20];
    let pt_len = mul_stack_small(kernels, &mut pt_arr, &p1[..pl1], &t2[..tl2]);
    let pt_ptr = pt_arr.as_ptr() as *const u64;
    let t_len = unsafe {
        let mut borrow = false;
        for i in 0..qt_len {
            let sub_w = if i < pt_len { *pt_ptr.add(i) } else { 0 };
            let (d1, b1) = (*t_ptr.add(i)).overflowing_sub(sub_w);
            let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
            *t_ptr.add(i) = d2;
            borrow = b1 | b2;
        }
        debug_assert!(!borrow);
        let mut tl = qt_len;
        while tl > 0 && *t_ptr.add(tl - 1) == 0 {
            tl -= 1;
        }
        tl
    };
    let p_len = if need_p {
        mul_stack_small(kernels, p_out, &p1[..pl1], &p2[..pl2])
    } else {
        0
    };
    (p_len, q_len, q_shift, t_len)
}

#[inline(never)]
fn eval_10_12_into(
    kernels: &crate::refk::Kernels,
    start_k: u64,
    len: u64,
    need_p: bool,
    p_out: &mut [std::mem::MaybeUninit<u64>; 24],
    q_out: &mut [std::mem::MaybeUninit<u64>; 32],
    t_out: &mut [std::mem::MaybeUninit<u64>; 48],
) -> (usize, usize, u64, usize) {
    use std::mem::MaybeUninit;
    let half = len / 2;
    let rlen = len - half;
    let mut p1 = [MaybeUninit::uninit(); 12];
    let mut q1 = [MaybeUninit::uninit(); 18];
    let mut t1 = [MaybeUninit::uninit(); 28];
    let mut p2 = [MaybeUninit::uninit(); 12];
    let mut q2 = [MaybeUninit::uninit(); 18];
    let mut t2 = [MaybeUninit::uninit(); 28];
    let (pl1, ql1, qs1, tl1) = if half == 5 {
        let (pa, pl, qa, ql, qs, ta, tl) = eval_5_stack(kernels, start_k, true);
        unsafe {
            std::ptr::copy_nonoverlapping(pa.as_ptr(), p1.as_mut_ptr(), pl);
            std::ptr::copy_nonoverlapping(qa.as_ptr(), q1.as_mut_ptr(), ql);
            std::ptr::copy_nonoverlapping(ta.as_ptr(), t1.as_mut_ptr(), tl);
        }
        (pl, ql, qs, tl)
    } else {
        eval_6_into(kernels, start_k, true, &mut p1, &mut q1, &mut t1)
    };
    let (pl2, ql2, qs2, tl2) = if rlen == 5 {
        let (pa, pl, qa, ql, qs, ta, tl) = eval_5_stack(kernels, start_k + half, need_p);
        unsafe {
            std::ptr::copy_nonoverlapping(pa.as_ptr(), p2.as_mut_ptr(), pl);
            std::ptr::copy_nonoverlapping(qa.as_ptr(), q2.as_mut_ptr(), ql);
            std::ptr::copy_nonoverlapping(ta.as_ptr(), t2.as_mut_ptr(), tl);
        }
        (pl, ql, qs, tl)
    } else {
        eval_6_into(kernels, start_k + half, need_p, &mut p2, &mut q2, &mut t2)
    };
    let q_shift = qs1 + qs2;
    let (p1s, q1s, t1s, p2s, q2s, t2s) = unsafe {
        (
            std::slice::from_raw_parts(p1.as_ptr() as *const u64, pl1),
            std::slice::from_raw_parts(q1.as_ptr() as *const u64, ql1),
            std::slice::from_raw_parts(t1.as_ptr() as *const u64, tl1),
            std::slice::from_raw_parts(p2.as_ptr() as *const u64, pl2),
            std::slice::from_raw_parts(q2.as_ptr() as *const u64, ql2),
            std::slice::from_raw_parts(t2.as_ptr() as *const u64, tl2),
        )
    };
    let q_len = mul_stack_small(kernels, q_out, q1s, q2s);
    let mut qt_raw = [MaybeUninit::uninit(); 44];
    let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, q2s, t1s);
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let t_ptr = t_out.as_mut_ptr() as *mut u64;
    let qt_ptr = qt_raw.as_ptr() as *const u64;
    let qt_len = unsafe {
        if qt_raw_len == 0 {
            0
        } else if bs == 0 {
            std::ptr::write_bytes(t_ptr, 0, ws);
            std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
            ws + qt_raw_len
        } else {
            std::ptr::write_bytes(t_ptr, 0, ws);
            let mut c = 0u64;
            for i in 0..qt_raw_len {
                let w = *qt_ptr.add(i);
                *t_ptr.add(ws + i) = (w << bs) | c;
                c = w >> (64 - bs);
            }
            *t_ptr.add(ws + qt_raw_len) = c;
            ws + qt_raw_len + 1
        }
    };
    let mut pt_arr = [MaybeUninit::uninit(); 38];
    let pt_len = mul_stack_small(kernels, &mut pt_arr, p1s, t2s);
    let pt_ptr = pt_arr.as_ptr() as *const u64;
    let clear_end = (qt_len.max(pt_len) + 2).min(48);
    let t_len = unsafe {
        if qt_len < clear_end {
            std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
        }
        let mut tl = if (half & 1) == 0 {
            let mut carry = false;
            for i in 0..pt_len {
                let (s1, o1) = (*t_ptr.add(i)).overflowing_add(*pt_ptr.add(i));
                let (s2, o2) = s1.overflowing_add(u64::from(carry));
                *t_ptr.add(i) = s2;
                carry = o1 | o2;
            }
            let mut idx = pt_len;
            while carry {
                let (s, ov) = (*t_ptr.add(idx)).overflowing_add(1);
                *t_ptr.add(idx) = s;
                carry = ov;
                idx += 1;
            }
            qt_len.max(idx)
        } else {
            let mut borrow = false;
            for i in 0..qt_len {
                let sub_w = if i < pt_len { *pt_ptr.add(i) } else { 0 };
                let (d1, b1) = (*t_ptr.add(i)).overflowing_sub(sub_w);
                let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
                *t_ptr.add(i) = d2;
                borrow = b1 | b2;
            }
            debug_assert!(!borrow);
            qt_len
        };
        while tl > 0 && *t_ptr.add(tl - 1) == 0 {
            tl -= 1;
        }
        tl
    };
    let p_len = if need_p {
        mul_stack_small(kernels, p_out, p1s, p2s)
    } else {
        0
    };
    (p_len, q_len, q_shift, t_len)
}

fn eval_small_stack_into(
    kernels: &crate::refk::Kernels,
    start_k: u64,
    len: u64,
    need_p: bool,
    p_out: &mut [std::mem::MaybeUninit<u64>; 22],
    q_out: &mut [std::mem::MaybeUninit<u64>; 30],
    t_out: &mut [std::mem::MaybeUninit<u64>; 44],
) -> (usize, usize, u64, usize) {
    use std::mem::MaybeUninit;
    if len == 6 {
        return eval_6_into(kernels, start_k, need_p, p_out, q_out, t_out);
    }
    if len == 9 {
        let (p1, pl1, q1, ql1, qs1, t1, tl1) = eval_4_stack(kernels, start_k, true);
        let (p2, pl2, q2, ql2, qs2, t2, tl2) = eval_5_stack(kernels, start_k + 4, need_p);
        let q_shift = qs1 + qs2;
        let (p1s, q1s, t1s, p2s, q2s, t2s) = unsafe {
            (
                std::slice::from_raw_parts(p1.as_ptr() as *const u64, pl1),
                std::slice::from_raw_parts(q1.as_ptr() as *const u64, ql1),
                std::slice::from_raw_parts(t1.as_ptr() as *const u64, tl1),
                std::slice::from_raw_parts(p2.as_ptr() as *const u64, pl2),
                std::slice::from_raw_parts(q2.as_ptr() as *const u64, ql2),
                std::slice::from_raw_parts(t2.as_ptr() as *const u64, tl2),
            )
        };
        let q_len = mul_stack_small(kernels, q_out, q1s, q2s);
        let mut qt_raw = [MaybeUninit::uninit(); 38];
        let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, q2s, t1s);
        let ws = (qs2 >> 6) as usize;
        let bs = (qs2 & 63) as u32;
        let t_ptr = t_out.as_mut_ptr() as *mut u64;
        let qt_ptr = qt_raw.as_ptr() as *const u64;
        let qt_len = unsafe {
            if qt_raw_len == 0 {
                0
            } else if bs == 0 {
                std::ptr::write_bytes(t_ptr, 0, ws);
                std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
                ws + qt_raw_len
            } else {
                std::ptr::write_bytes(t_ptr, 0, ws);
                let mut c = 0u64;
                for i in 0..qt_raw_len {
                    let w = *qt_ptr.add(i);
                    *t_ptr.add(ws + i) = (w << bs) | c;
                    c = w >> (64 - bs);
                }
                *t_ptr.add(ws + qt_raw_len) = c;
                ws + qt_raw_len + 1
            }
        };
        let mut pt_arr = [MaybeUninit::uninit(); 34];
        let pt_len = mul_stack_small(kernels, &mut pt_arr, p1s, t2s);
        let pt_ptr = pt_arr.as_ptr() as *const u64;
        let clear_end = (qt_len.max(pt_len) + 2).min(44);
        let t_len = unsafe {
            if qt_len < clear_end {
                std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
            }
            let mut carry = false;
            for i in 0..pt_len {
                let (s1, o1) = (*t_ptr.add(i)).overflowing_add(*pt_ptr.add(i));
                let (s2, o2) = s1.overflowing_add(u64::from(carry));
                *t_ptr.add(i) = s2;
                carry = o1 | o2;
            }
            let mut idx = pt_len;
            while carry {
                let (s, ov) = (*t_ptr.add(idx)).overflowing_add(1);
                *t_ptr.add(idx) = s;
                carry = ov;
                idx += 1;
            }
            let mut tl = qt_len.max(idx);
            while tl > 0 && *t_ptr.add(tl - 1) == 0 {
                tl -= 1;
            }
            tl
        };
        let p_len = if need_p {
            mul_stack_small(kernels, p_out, p1s, p2s)
        } else {
            0
        };
        return (p_len, q_len, q_shift, t_len);
    }
    if len == 5 {
        let (pa, pl, qa, ql, qs, ta, tl) = eval_5_stack(kernels, start_k, need_p);
        unsafe {
            std::ptr::copy_nonoverlapping(pa.as_ptr(), p_out.as_mut_ptr(), pl);
            std::ptr::copy_nonoverlapping(qa.as_ptr(), q_out.as_mut_ptr(), ql);
            std::ptr::copy_nonoverlapping(ta.as_ptr(), t_out.as_mut_ptr(), tl);
        }
        return (pl, ql, qs, tl);
    }
    if len == 8 {
        let (p1, pl1, q1, ql1, qs1, t1, tl1) = eval_4_stack(kernels, start_k, true);
        let (p2, pl2, q2, ql2, qs2, t2, tl2) = eval_4_stack(kernels, start_k + 4, need_p);
        let q_shift = qs1 + qs2;
        let (p1s, q1s, t1s, p2s, q2s, t2s) = unsafe {
            (
                std::slice::from_raw_parts(p1.as_ptr() as *const u64, pl1),
                std::slice::from_raw_parts(q1.as_ptr() as *const u64, ql1),
                std::slice::from_raw_parts(t1.as_ptr() as *const u64, tl1),
                std::slice::from_raw_parts(p2.as_ptr() as *const u64, pl2),
                std::slice::from_raw_parts(q2.as_ptr() as *const u64, ql2),
                std::slice::from_raw_parts(t2.as_ptr() as *const u64, tl2),
            )
        };
        let q_len = mul_stack_small(kernels, q_out, q1s, q2s);
        let mut qt_raw = [MaybeUninit::uninit(); 38];
        let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, q2s, t1s);
        let ws = (qs2 >> 6) as usize;
        let bs = (qs2 & 63) as u32;
        let t_ptr = t_out.as_mut_ptr() as *mut u64;
        let qt_ptr = qt_raw.as_ptr() as *const u64;
        let qt_len = unsafe {
            if qt_raw_len == 0 {
                0
            } else if bs == 0 {
                std::ptr::write_bytes(t_ptr, 0, ws);
                std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
                ws + qt_raw_len
            } else {
                std::ptr::write_bytes(t_ptr, 0, ws);
                let mut c = 0u64;
                for i in 0..qt_raw_len {
                    let w = *qt_ptr.add(i);
                    *t_ptr.add(ws + i) = (w << bs) | c;
                    c = w >> (64 - bs);
                }
                *t_ptr.add(ws + qt_raw_len) = c;
                ws + qt_raw_len + 1
            }
        };
        let mut pt_arr = [MaybeUninit::uninit(); 34];
        let pt_len = mul_stack_small(kernels, &mut pt_arr, p1s, t2s);
        let pt_ptr = pt_arr.as_ptr() as *const u64;
        let clear_end = (qt_len.max(pt_len) + 2).min(44);
        let t_len = unsafe {
            if qt_len < clear_end {
                std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
            }
            let mut carry = false;
            for i in 0..pt_len {
                let (s1, o1) = (*t_ptr.add(i)).overflowing_add(*pt_ptr.add(i));
                let (s2, o2) = s1.overflowing_add(u64::from(carry));
                *t_ptr.add(i) = s2;
                carry = o1 | o2;
            }
            let mut idx = pt_len;
            while carry {
                let (s, ov) = (*t_ptr.add(idx)).overflowing_add(1);
                *t_ptr.add(idx) = s;
                carry = ov;
                idx += 1;
            }
            let mut tl = qt_len.max(idx);
            while tl > 0 && *t_ptr.add(tl - 1) == 0 {
                tl -= 1;
            }
            tl
        };
        let p_len = if need_p {
            mul_stack_small(kernels, p_out, p1s, p2s)
        } else {
            0
        };
        return (p_len, q_len, q_shift, t_len);
    }
    if len == 4 {
        let (pa, pl, qa, ql, qs, ta, tl) = eval_4_stack(kernels, start_k, need_p);
        unsafe {
            std::ptr::copy_nonoverlapping(pa.as_ptr(), p_out.as_mut_ptr(), pl);
            std::ptr::copy_nonoverlapping(qa.as_ptr(), q_out.as_mut_ptr(), ql);
            std::ptr::copy_nonoverlapping(ta.as_ptr(), t_out.as_mut_ptr(), tl);
        }
        return (pl, ql, qs, tl);
    }
    if len == 1 {
        let k = start_k + 1;
        let six_k = k * 6;
        let p_u128 = if k <= 715_827_882 {
            (((six_k - 5) * (six_k - 1)) as u128) * ((k * 2 - 1) as u128)
        } else {
            (((six_k - 5) as u128) * ((k * 2 - 1) as u128)) * ((six_k - 1) as u128)
        };
        let p0 = p_u128 as u64;
        let p1 = (p_u128 >> 64) as u64;
        let p_len = if need_p {
            p_out[0].write(p0);
            p_out[1].write(p1);
            if p1 != 0 {
                2
            } else {
                usize::from(p0 != 0)
            }
        } else {
            0
        };

        let v2 = k.trailing_zeros() as u64;
        let q_shift = 15 + 3 * v2;
        let k_odd_u64 = k >> v2;
        let k_odd_cb = if k_odd_u64 < (1u64 << 32) {
            ((k_odd_u64 * k_odd_u64) as u128) * (k_odd_u64 as u128)
        } else {
            let k_odd = k_odd_u64 as u128;
            (k_odd * k_odd) * k_odd
        };
        let q_lo = ((k_odd_cb as u64) as u128) * (CHUD_Q_ODD_CONST as u128);
        let q_hi = ((k_odd_cb >> 64) as u128) * (CHUD_Q_ODD_CONST as u128) + (q_lo >> 64);
        let q0 = q_lo as u64;
        let q1 = q_hi as u64;
        let q2 = (q_hi >> 64) as u64;
        q_out[0].write(q0);
        q_out[1].write(q1);
        q_out[2].write(q2);
        let q_len = if q2 != 0 {
            3
        } else if q1 != 0 {
            2
        } else {
            usize::from(q0 != 0)
        };

        let lin = (CHUD_A + CHUD_B * k) as u128;
        let t_lo = (p0 as u128) * lin;
        let t_hi = (p1 as u128) * lin + (t_lo >> 64);
        let tw0 = t_lo as u64;
        let tw1 = t_hi as u64;
        let tw2 = (t_hi >> 64) as u64;
        t_out[0].write(tw0);
        t_out[1].write(tw1);
        t_out[2].write(tw2);
        let t_len = if tw2 != 0 {
            3
        } else if tw1 != 0 {
            2
        } else {
            usize::from(tw0 != 0)
        };
        return (p_len, q_len, q_shift, t_len);
    }

    if len == 2 {
        let (pa, pl, qa, ql, qs, ta, tl) = eval_pair_stack(start_k, need_p);
        unsafe {
            std::ptr::copy_nonoverlapping(pa.as_ptr(), p_out.as_mut_ptr() as *mut u64, pl);
            std::ptr::copy_nonoverlapping(qa.as_ptr(), q_out.as_mut_ptr() as *mut u64, ql);
            std::ptr::copy_nonoverlapping(ta.as_ptr(), t_out.as_mut_ptr() as *mut u64, tl);
        }
        return (pl, ql, qs, tl);
    }

    if len == 3 {
        let (pa, pl, qa, ql, qs, ta, tl) = eval_3_stack(start_k, need_p);
        unsafe {
            std::ptr::copy_nonoverlapping(pa.as_ptr(), p_out.as_mut_ptr() as *mut u64, pl);
            std::ptr::copy_nonoverlapping(qa.as_ptr(), q_out.as_mut_ptr() as *mut u64, ql);
            std::ptr::copy_nonoverlapping(ta.as_ptr(), t_out.as_mut_ptr() as *mut u64, tl);
        }
        return (pl, ql, qs, tl);
    }

    let half = len / 2;
    let (mut p1, mut q1, mut t1) = (
        [MaybeUninit::uninit(); 22],
        [MaybeUninit::uninit(); 30],
        [MaybeUninit::uninit(); 44],
    );
    let (mut p2, mut q2, mut t2) = (
        [MaybeUninit::uninit(); 22],
        [MaybeUninit::uninit(); 30],
        [MaybeUninit::uninit(); 44],
    );
    let (pl1, ql1, qs1, tl1) =
        eval_small_stack_into(kernels, start_k, half, true, &mut p1, &mut q1, &mut t1);
    let (pl2, ql2, qs2, tl2) = eval_small_stack_into(
        kernels,
        start_k + half,
        len - half,
        need_p,
        &mut p2,
        &mut q2,
        &mut t2,
    );
    let q_shift = qs1 + qs2;
    let (p1s, q1s, t1s, p2s, q2s, t2s) = unsafe {
        (
            std::slice::from_raw_parts(p1.as_ptr() as *const u64, pl1),
            std::slice::from_raw_parts(q1.as_ptr() as *const u64, ql1),
            std::slice::from_raw_parts(t1.as_ptr() as *const u64, tl1),
            std::slice::from_raw_parts(p2.as_ptr() as *const u64, pl2),
            std::slice::from_raw_parts(q2.as_ptr() as *const u64, ql2),
            std::slice::from_raw_parts(t2.as_ptr() as *const u64, tl2),
        )
    };

    let q_len = mul_stack_small(kernels, q_out, q1s, q2s);

    let mut qt_raw = [MaybeUninit::uninit(); 38];
    let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, q2s, t1s);
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let t_ptr = t_out.as_mut_ptr() as *mut u64;
    let qt_ptr = qt_raw.as_ptr() as *const u64;
    let qt_len = unsafe {
        if qt_raw_len == 0 {
            0
        } else if bs == 0 {
            std::ptr::write_bytes(t_ptr, 0, ws);
            std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
            ws + qt_raw_len
        } else {
            std::ptr::write_bytes(t_ptr, 0, ws);
            let mut c = 0u64;
            for i in 0..qt_raw_len {
                let w = *qt_ptr.add(i);
                *t_ptr.add(ws + i) = (w << bs) | c;
                c = w >> (64 - bs);
            }
            *t_ptr.add(ws + qt_raw_len) = c;
            ws + qt_raw_len + 1
        }
    };

    let mut pt_arr = [MaybeUninit::uninit(); 34];
    let pt_len = mul_stack_small(kernels, &mut pt_arr, p1s, t2s);
    let pt_ptr = pt_arr.as_ptr() as *const u64;
    let clear_end = (qt_len.max(pt_len) + 2).min(44);
    let t_len = unsafe {
        if qt_len < clear_end {
            std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
        }
        let mut tl = if (half & 1) == 0 {
            let mut carry = false;
            for i in 0..pt_len {
                let (s1, o1) = (*t_ptr.add(i)).overflowing_add(*pt_ptr.add(i));
                let (s2, o2) = s1.overflowing_add(u64::from(carry));
                *t_ptr.add(i) = s2;
                carry = o1 | o2;
            }
            let mut idx = pt_len;
            while carry {
                let (s, ov) = (*t_ptr.add(idx)).overflowing_add(1);
                *t_ptr.add(idx) = s;
                carry = ov;
                idx += 1;
            }
            qt_len.max(idx)
        } else {
            let mut borrow = false;
            for i in 0..qt_len {
                let sub_w = if i < pt_len { *pt_ptr.add(i) } else { 0 };
                let (d1, b1) = (*t_ptr.add(i)).overflowing_sub(sub_w);
                let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
                *t_ptr.add(i) = d2;
                borrow = b1 | b2;
            }
            debug_assert!(!borrow);
            qt_len
        };
        while tl > 0 && *t_ptr.add(tl - 1) == 0 {
            tl -= 1;
        }
        tl
    };

    let p_len = if need_p {
        mul_stack_small(kernels, p_out, p1s, p2s)
    } else {
        0
    };
    (p_len, q_len, q_shift, t_len)
}

fn leaf_rec_pool<A: std::alloc::Allocator>(
    ctx: &MulCtx<'_>,
    pool: &mut Vec<u64, A>,
    start_k: u64,
    len: u64,
    need_p: bool,
    basecase_cutoff: usize,
) -> SmallTriple {
    let mark = pool.len();
    if len == 1 {
        let k = start_k + 1;
        if k < (1u64 << 34) {
            let six_k = k * 6;
            let p_u128 = if k <= 715_827_882 {
                (((six_k - 5) * (six_k - 1)) as u128) * ((k * 2 - 1) as u128)
            } else {
                (((six_k - 5) as u128) * ((k * 2 - 1) as u128)) * ((six_k - 1) as u128)
            };
            let p0 = p_u128 as u64;
            let p1 = (p_u128 >> 64) as u64;
            let p_arr = [p0, p1];
            let p_len = if p1 != 0 { 2 } else { usize::from(p0 != 0) };

            let v2 = k.trailing_zeros() as u64;
            let q_shift = 15 + 3 * v2;
            let k_odd_u64 = k >> v2;
            let k_odd_cb = if k_odd_u64 < (1u64 << 32) {
                ((k_odd_u64 * k_odd_u64) as u128) * (k_odd_u64 as u128)
            } else {
                let k_odd = k_odd_u64 as u128;
                (k_odd * k_odd) * k_odd
            };
            let q_lo = ((k_odd_cb as u64) as u128) * (CHUD_Q_ODD_CONST as u128);
            let q_hi = ((k_odd_cb >> 64) as u128) * (CHUD_Q_ODD_CONST as u128) + (q_lo >> 64);
            let q_arr = [q_lo as u64, q_hi as u64, (q_hi >> 64) as u64];
            let q_len = if q_arr[2] != 0 {
                3
            } else if q_arr[1] != 0 {
                2
            } else {
                usize::from(q_arr[0] != 0)
            };

            let lin = (CHUD_A + CHUD_B * k) as u128;
            let t_lo = (p0 as u128) * lin;
            let t_hi = (p1 as u128) * lin + (t_lo >> 64);
            let t_arr = [t_lo as u64, t_hi as u64, (t_hi >> 64) as u64];
            let t_len = if t_arr[2] != 0 {
                3
            } else if t_arr[1] != 0 {
                2
            } else {
                usize::from(t_arr[0] != 0)
            };

            if ctx.kernels.count_work {
                ctx.kernels.stats.limb_ops.fetch_add(6, Ordering::Relaxed);
            }

            let p_span = if need_p && p_len > 0 {
                let (po, pl) = push_slice(pool, &p_arr[..p_len]);
                SmallSpan {
                    off: po,
                    len: pl,
                    neg: true,
                    shift: 0,
                }
            } else {
                SmallSpan::ZERO
            };
            let (qo, ql) = push_slice(pool, &q_arr[..q_len]);
            let (to, tl) = push_slice(pool, &t_arr[..t_len]);
            return SmallTriple {
                p: p_span,
                q: SmallSpan {
                    off: qo,
                    len: ql,
                    neg: false,
                    shift: q_shift,
                },
                t: SmallSpan {
                    off: to,
                    len: tl,
                    neg: tl > 0,
                    shift: 0,
                },
            };
        }

        let six_k = (k as u128) * 6;
        let f1 = six_k - 5;
        let f2 = (k as u128) * 2 - 1;
        let f3 = six_k - 1;
        let f12 = f1 * f2;
        let (p_arr, p_len) = mul_u128_into_arr(ctx.kernels, f12, f3);

        let v2 = k.trailing_zeros() as u64;
        let k_odd = (k >> v2) as u128;
        let k_odd_sq = k_odd * k_odd;
        let c_k = (CHUD_Q_ODD_CONST as u128) * k_odd;
        let (q_arr, q_len) = mul_u128_into_arr(ctx.kernels, k_odd_sq, c_k);
        let q_shift = 15 + 3 * v2;

        let lin = (CHUD_A as u128) + (CHUD_B as u128) * (k as u128);
        let (lin_arr, lin_len) = u128_to_arr(lin);
        let mut t_arr = [0u64; 6];
        let t_len = if p_len > 0 && lin_len > 0 {
            let (long_p, nl, short_p, ns) = if p_len >= lin_len {
                (p_arr.as_ptr(), p_len, lin_arr.as_ptr(), lin_len)
            } else {
                (lin_arr.as_ptr(), lin_len, p_arr.as_ptr(), p_len)
            };
            let lens = ctx.kernels.mul_base_lens(nl, ns);
            if ctx.kernels.count_work {
                ctx.kernels
                    .stats
                    .limb_ops
                    .fetch_add((nl * ns) as u64, Ordering::Relaxed);
            }
            unsafe {
                (ctx.kernels.active.mul_base)(t_arr.as_mut_ptr(), long_p, short_p, &lens);
            }
            let mut tl = nl + ns;
            while tl > 0 && t_arr[tl - 1] == 0 {
                tl -= 1;
            }
            tl
        } else {
            0
        };

        let p_span = if need_p && p_len > 0 {
            let (po, pl) = push_slice(pool, &p_arr[..p_len]);
            SmallSpan {
                off: po,
                len: pl,
                neg: true,
                shift: 0,
            }
        } else {
            SmallSpan::ZERO
        };
        let (qo, ql) = push_slice(pool, &q_arr[..q_len]);
        let (to, tl) = push_slice(pool, &t_arr[..t_len]);
        return SmallTriple {
            p: p_span,
            q: SmallSpan {
                off: qo,
                len: ql,
                neg: false,
                shift: q_shift,
            },
            t: SmallSpan {
                off: to,
                len: tl,
                neg: tl > 0,
                shift: 0,
            },
        };
    }

    if len == 2 && !ctx.kernels.count_work && start_k + 2 < (1u64 << 34) {
        let (p_arr, p_len, q_arr, q_len, q_shift, t_arr, t_len) =
            eval_pair_stack(start_k, need_p);
        let (qo, ql) = push_slice(pool, &q_arr[..q_len]);
        let (to, tl) = push_slice(pool, &t_arr[..t_len]);
        let p_span = if need_p && p_len > 0 {
            let (po, pl) = push_slice(pool, &p_arr[..p_len]);
            SmallSpan {
                off: po,
                len: pl,
                neg: false,
                shift: 0,
            }
        } else {
            SmallSpan::ZERO
        };
        return SmallTriple {
            p: p_span,
            q: SmallSpan {
                off: qo,
                len: ql,
                neg: false,
                shift: q_shift,
            },
            t: SmallSpan {
                off: to,
                len: tl,
                neg: tl > 0,
                shift: 0,
            },
        };
    }

    if len == 4 && !ctx.kernels.count_work && start_k + 4 < (1u64 << 34) {
        let (p_arr, p_len, q_arr, q_len, q_shift, t_arr, t_len) =
            eval_4_stack(ctx.kernels, start_k, need_p);
        let (qs, ts, ps) = unsafe {
            (
                std::slice::from_raw_parts(q_arr.as_ptr() as *const u64, q_len),
                std::slice::from_raw_parts(t_arr.as_ptr() as *const u64, t_len),
                std::slice::from_raw_parts(p_arr.as_ptr() as *const u64, p_len),
            )
        };
        let (qo, ql) = push_slice(pool, qs);
        let (to, tl) = push_slice(pool, ts);
        let p_span = if need_p && p_len > 0 {
            let (po, pl) = push_slice(pool, ps);
            SmallSpan {
                off: po,
                len: pl,
                neg: false,
                shift: 0,
            }
        } else {
            SmallSpan::ZERO
        };
        return SmallTriple {
            p: p_span,
            q: SmallSpan {
                off: qo,
                len: ql,
                neg: false,
                shift: q_shift,
            },
            t: SmallSpan {
                off: to,
                len: tl,
                neg: tl > 0,
                shift: 0,
            },
        };
    }

    if (21..=24).contains(&len)
        && !ctx.kernels.count_work
        && start_k + len < (1u64 << 34)
    {
        return eval_21_24_into_pool(ctx.kernels, pool, mark, start_k, len, need_p);
    }

    if (11..=20).contains(&len)
        && !ctx.kernels.count_work
        && start_k + len < (1u64 << 34)
    {
        return eval_11_20_into_pool(ctx.kernels, pool, mark, start_k, len, need_p);
    }

    if (3..=10).contains(&len) && !ctx.kernels.count_work && start_k + len < (1u64 << 34) {
        use std::mem::MaybeUninit;
        let (mut p_arr, mut q_arr, mut t_arr) = (
            [MaybeUninit::uninit(); 22],
            [MaybeUninit::uninit(); 30],
            [MaybeUninit::uninit(); 44],
        );
        let (p_len, q_len, q_shift, t_len) = eval_small_stack_into(
            ctx.kernels,
            start_k,
            len,
            need_p,
            &mut p_arr,
            &mut q_arr,
            &mut t_arr,
        );
        let (qs, ts, ps) = unsafe {
            (
                std::slice::from_raw_parts(q_arr.as_ptr() as *const u64, q_len),
                std::slice::from_raw_parts(t_arr.as_ptr() as *const u64, t_len),
                std::slice::from_raw_parts(p_arr.as_ptr() as *const u64, p_len),
            )
        };
        let (qo, ql) = push_slice(pool, qs);
        let (to, tl) = push_slice(pool, ts);
        let p_span = if need_p && p_len > 0 {
            let (po, pl) = push_slice(pool, ps);
            SmallSpan {
                off: po,
                len: pl,
                neg: (len & 1) == 1,
                shift: 0,
            }
        } else {
            SmallSpan::ZERO
        };
        return SmallTriple {
            p: p_span,
            q: SmallSpan {
                off: qo,
                len: ql,
                neg: false,
                shift: q_shift,
            },
            t: SmallSpan {
                off: to,
                len: tl,
                neg: tl > 0,
                shift: 0,
            },
        };
    }

    let half = len / 2;
    let left = leaf_rec_pool(ctx, pool, start_k, half, true, basecase_cutoff);
    let right = leaf_rec_pool(ctx, pool, start_k + half, len - half, need_p, basecase_cutoff);

    let (q_off, q_len) = mul_pool_spans(
        ctx.kernels,
        pool,
        left.q.off,
        left.q.len,
        right.q.off,
        right.q.len,
        basecase_cutoff,
    );
    let q_shift = left.q.shift + right.q.shift;

    // qt1 = (right.q * left.t) << qt_shift, pre-padding `ws` zero limbs before `qt_raw` and
    // shifting in place via `mul_1` so `qt` lands directly after `q` with zero extra copies.
    let qt_shift = right.q.shift + left.t.shift;
    let (qt_off, qt_len) = if right.q.len == 0 || left.t.len == 0 {
        (pool.len(), 0)
    } else {
        let ws = (qt_shift >> 6) as usize;
        let bs = (qt_shift & 63) as u32;
        let out_o = pool.len();
        if ws > 0 {
            pool.resize(out_o + ws, 0);
        }
        let (qt_raw_off, qt_raw_len) = mul_pool_spans(
            ctx.kernels,
            pool,
            right.q.off,
            right.q.len,
            left.t.off,
            left.t.len,
            basecase_cutoff,
        );
        debug_assert_eq!(qt_raw_off, out_o + ws);
        if qt_raw_len == 0 {
            pool.truncate(out_o);
            (out_o, 0)
        } else if bs == 0 {
            (out_o, ws + qt_raw_len)
        } else {
            pool.reserve(1);
            let mut sl = ws + qt_raw_len;
            unsafe {
                let p = pool.as_mut_ptr().add(out_o + ws);
                let hi = (ctx.kernels.active.mul_1)(p, p, qt_raw_len as u64, 1u64 << bs);
                if hi != 0 {
                    *p.add(qt_raw_len) = hi;
                    sl += 1;
                }
                pool.set_len(out_o + sl);
            }
            while sl > 0 && pool[out_o + sl - 1] == 0 {
                sl -= 1;
            }
            pool.truncate(out_o + sl);
            (out_o, sl)
        }
    };
    let qt_neg = left.t.neg && qt_len > 0;

    // pt2 = left.p * right.t (shift == 0 inside plain leaf), placed immediately at `qt_off + qt_len`.
    let (pt_off, pt_len) = mul_pool_spans(
        ctx.kernels,
        pool,
        left.p.off,
        left.p.len,
        right.t.off,
        right.t.len,
        basecase_cutoff,
    );
    let pt_neg = (left.p.neg ^ right.t.neg) && pt_len > 0;

    // t = qt1 + pt2 accumulated in place at `qt_off` (`pt_off == qt_off + qt_len`), avoiding a
    // third temporary buffer and truncating `pt2` immediately before computing `p`.
    let (t_off, t_len, t_neg) = if qt_len == 0 {
        (pt_off, pt_len, pt_neg)
    } else if pt_len == 0 {
        pool.truncate(qt_off + qt_len);
        (qt_off, qt_len, qt_neg)
    } else if qt_neg == pt_neg {
        let nl = qt_len.max(pt_len);
        let ns = qt_len.min(pt_len);
        if ctx.kernels.count_work {
            ctx.kernels
                .stats
                .limb_ops
                .fetch_add(nl as u64, Ordering::Relaxed);
        }
        pool.reserve(1);
        unsafe {
            let bp = pool.as_mut_ptr();
            let mut carry = if ns <= 16 {
                let mut c = false;
                for i in 0..ns {
                    let (s1, o1) = (*bp.add(qt_off + i)).overflowing_add(*bp.add(pt_off + i));
                    let (s2, o2) = s1.overflowing_add(u64::from(c));
                    *bp.add(qt_off + i) = s2;
                    c = o1 | o2;
                }
                u64::from(c)
            } else {
                (ctx.kernels.active.add_n)(
                    bp.add(qt_off),
                    bp.add(qt_off),
                    bp.add(pt_off),
                    ns as u64,
                )
            };
            if pt_len > qt_len {
                for i in qt_len..pt_len {
                    let (s, ov) = (*bp.add(pt_off + i)).overflowing_add(carry);
                    *bp.add(qt_off + i) = s;
                    carry = ov as u64;
                }
            } else {
                for i in pt_len..qt_len {
                    if carry == 0 {
                        break;
                    }
                    let (s, ov) = (*bp.add(qt_off + i)).overflowing_add(carry);
                    *bp.add(qt_off + i) = s;
                    carry = ov as u64;
                }
            }
            let mut tl = nl;
            if carry != 0 {
                *bp.add(qt_off + nl) = carry;
                tl += 1;
            }
            pool.set_len(qt_off + tl);
            while tl > 0 && *bp.add(qt_off + tl - 1) == 0 {
                tl -= 1;
            }
            pool.truncate(qt_off + tl);
            (qt_off, tl, qt_neg && tl > 0)
        }
    } else {
        let ord = cmp_limbs(&pool[qt_off..(qt_off + qt_len)], &pool[pt_off..(pt_off + pt_len)]);
        match ord {
            std::cmp::Ordering::Equal => {
                pool.truncate(qt_off);
                (qt_off, 0, false)
            }
            std::cmp::Ordering::Greater => {
                if ctx.kernels.count_work {
                    ctx.kernels
                        .stats
                        .limb_ops
                        .fetch_add(qt_len as u64, Ordering::Relaxed);
                }
                unsafe {
                    let bp = pool.as_mut_ptr();
                    let mut borrow = if pt_len <= 16 {
                        let mut b = false;
                        for i in 0..pt_len {
                            let (d1, u1) =
                                (*bp.add(qt_off + i)).overflowing_sub(*bp.add(pt_off + i));
                            let (d2, u2) = d1.overflowing_sub(u64::from(b));
                            *bp.add(qt_off + i) = d2;
                            b = u1 | u2;
                        }
                        u64::from(b)
                    } else {
                        (ctx.kernels.active.sub_n)(
                            bp.add(qt_off),
                            bp.add(qt_off),
                            bp.add(pt_off),
                            pt_len as u64,
                        )
                    };
                    for i in pt_len..qt_len {
                        if borrow == 0 {
                            break;
                        }
                        let (d, un) = (*bp.add(qt_off + i)).overflowing_sub(borrow);
                        *bp.add(qt_off + i) = d;
                        borrow = un as u64;
                    }
                    let mut tl = qt_len;
                    while tl > 0 && *bp.add(qt_off + tl - 1) == 0 {
                        tl -= 1;
                    }
                    pool.truncate(qt_off + tl);
                    (qt_off, tl, qt_neg && tl > 0)
                }
            }
            std::cmp::Ordering::Less => {
                if ctx.kernels.count_work {
                    ctx.kernels
                        .stats
                        .limb_ops
                        .fetch_add(pt_len as u64, Ordering::Relaxed);
                }
                unsafe {
                    let bp = pool.as_mut_ptr();
                    let mut borrow = if qt_len <= 16 {
                        let mut b = false;
                        for i in 0..qt_len {
                            let (d1, u1) =
                                (*bp.add(pt_off + i)).overflowing_sub(*bp.add(qt_off + i));
                            let (d2, u2) = d1.overflowing_sub(u64::from(b));
                            *bp.add(qt_off + i) = d2;
                            b = u1 | u2;
                        }
                        u64::from(b)
                    } else {
                        (ctx.kernels.active.sub_n)(
                            bp.add(qt_off),
                            bp.add(pt_off),
                            bp.add(qt_off),
                            qt_len as u64,
                        )
                    };
                    for i in qt_len..pt_len {
                        let (d, un) = (*bp.add(pt_off + i)).overflowing_sub(borrow);
                        *bp.add(qt_off + i) = d;
                        borrow = un as u64;
                    }
                    let mut tl = pt_len;
                    while tl > 0 && *bp.add(qt_off + tl - 1) == 0 {
                        tl -= 1;
                    }
                    pool.truncate(qt_off + tl);
                    (qt_off, tl, pt_neg && tl > 0)
                }
            }
        }
    };

    let (p_off, p_len, p_neg) = if need_p {
        let (po, pl) = mul_pool_spans(
            ctx.kernels,
            pool,
            left.p.off,
            left.p.len,
            right.p.off,
            right.p.len,
            basecase_cutoff,
        );
        (po, pl, (left.p.neg ^ right.p.neg) && pl > 0)
    } else {
        (pool.len(), 0, false)
    };

    // Compact `(q, t, p)` down to `mark`: when contiguous (`t_off == q_off + q_len` and
    // `p_off == t_off + t_len`), coalesce into a single `copy_within` keeping `pool` hot in L1d!
    let final_q_off = mark;
    let final_t_off = final_q_off + q_len;
    let final_p_off = final_t_off + t_len;
    let total_out_len = q_len + t_len + p_len;
    if total_out_len > 0
        && (t_len == 0 || t_off == q_off + q_len)
        && (p_len == 0 || p_off == t_off + t_len)
    {
        let src_start = if q_len > 0 {
            q_off
        } else if t_len > 0 {
            t_off
        } else {
            p_off
        };
        if src_start != mark {
            pool.copy_within(src_start..(src_start + total_out_len), mark);
        }
    } else {
        if q_len > 0 && q_off != final_q_off {
            pool.copy_within(q_off..(q_off + q_len), final_q_off);
        }
        if t_len > 0 && t_off != final_t_off {
            pool.copy_within(t_off..(t_off + t_len), final_t_off);
        }
        if p_len > 0 && p_off != final_p_off {
            pool.copy_within(p_off..(p_off + p_len), final_p_off);
        }
    }
    pool.truncate(final_p_off + p_len);

    SmallTriple {
        p: SmallSpan {
            off: final_p_off,
            len: p_len,
            neg: p_neg,
            shift: 0,
        },
        q: SmallSpan {
            off: final_q_off,
            len: q_len,
            neg: false,
            shift: q_shift,
        },
        t: SmallSpan {
            off: final_t_off,
            len: t_len,
            neg: t_neg,
            shift: 0,
        },
    }
}

#[inline(never)]
fn eval_11_20_into_pool<A: std::alloc::Allocator>(
    kernels: &crate::refk::Kernels,
    pool: &mut Vec<u64, A>,
    mark: usize,
    start_k: u64,
    len: u64,
    need_p: bool,
) -> SmallTriple {
    use std::mem::MaybeUninit;
    let half = len / 2;
    let rlen = len - half;
    let (mut p1_arr, mut q1_arr, mut t1_arr) = (
        [MaybeUninit::uninit(); 22],
        [MaybeUninit::uninit(); 30],
        [MaybeUninit::uninit(); 44],
    );
    let (mut p2_arr, mut q2_arr, mut t2_arr) = (
        [MaybeUninit::uninit(); 22],
        [MaybeUninit::uninit(); 30],
        [MaybeUninit::uninit(); 44],
    );
    let (pl1, ql1, qs1, tl1) = eval_small_stack_into(
        kernels,
        start_k,
        half,
        true,
        &mut p1_arr,
        &mut q1_arr,
        &mut t1_arr,
    );
    let (pl2, ql2, qs2, tl2) = eval_small_stack_into(
        kernels,
        start_k + half,
        rlen,
        need_p,
        &mut p2_arr,
        &mut q2_arr,
        &mut t2_arr,
    );
    let q_shift = qs1 + qs2;
    let (p1s, q1s, t1s, p2s, q2s, t2s) = unsafe {
        (
            std::slice::from_raw_parts(p1_arr.as_ptr() as *const u64, pl1),
            std::slice::from_raw_parts(q1_arr.as_ptr() as *const u64, ql1),
            std::slice::from_raw_parts(t1_arr.as_ptr() as *const u64, tl1),
            std::slice::from_raw_parts(p2_arr.as_ptr() as *const u64, pl2),
            std::slice::from_raw_parts(q2_arr.as_ptr() as *const u64, ql2),
            std::slice::from_raw_parts(t2_arr.as_ptr() as *const u64, tl2),
        )
    };
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let need_cap = ql1 + ql2 + tl1 + ql2 + ws + pl1 + tl2 + pl1 + pl2 + 8;
    pool.reserve(need_cap);
    let (final_q_off, q_len, final_t_off, t_len, final_p_off, p_len) = unsafe {
        let bp = pool.as_mut_ptr();
        let q_dst =
            std::slice::from_raw_parts_mut(bp.add(mark) as *mut MaybeUninit<u64>, ql1 + ql2);
        let ql = mul_stack_small(kernels, q_dst, q1s, q2s);

        let mut qt_raw = [MaybeUninit::uninit(); 74];
        let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, q2s, t1s);
        let mut pt_arr = [MaybeUninit::uninit(); 66];
        let pt_len = mul_stack_small(kernels, &mut pt_arr, p1s, t2s);

        let t_off = mark + ql;
        let t_ptr = bp.add(t_off);
        let qt_ptr = qt_raw.as_ptr() as *const u64;
        let qt_len = if qt_raw_len == 0 {
            0
        } else if bs == 0 {
            std::ptr::write_bytes(t_ptr, 0, ws);
            std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
            ws + qt_raw_len
        } else {
            std::ptr::write_bytes(t_ptr, 0, ws);
            let mut c = 0u64;
            for i in 0..qt_raw_len {
                let w = *qt_ptr.add(i);
                *t_ptr.add(ws + i) = (w << bs) | c;
                c = w >> (64 - bs);
            }
            *t_ptr.add(ws + qt_raw_len) = c;
            ws + qt_raw_len + 1
        };
        let pt_ptr = pt_arr.as_ptr() as *const u64;
        let tl = if (half & 1) == 0 {
            let clear_end = qt_len.max(pt_len) + 2;
            if qt_len < clear_end {
                std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
            }
            let mut cy = if pt_len == 0 {
                0u64
            } else {
                (kernels.active.add_n)(t_ptr, t_ptr, pt_ptr, pt_len as u64)
            };
            let mut idx = pt_len;
            while cy != 0 {
                let (s, ov) = (*t_ptr.add(idx)).overflowing_add(cy);
                *t_ptr.add(idx) = s;
                cy = u64::from(ov);
                idx += 1;
            }
            let mut len_t = qt_len.max(idx);
            while len_t > 0 && *t_ptr.add(len_t - 1) == 0 {
                len_t -= 1;
            }
            len_t
        } else {
            let mut br = if pt_len == 0 {
                0u64
            } else {
                (kernels.active.sub_n)(t_ptr, t_ptr, pt_ptr, pt_len as u64)
            };
            let mut idx = pt_len;
            while br != 0 {
                let (d, un) = (*t_ptr.add(idx)).overflowing_sub(br);
                *t_ptr.add(idx) = d;
                br = u64::from(un);
                idx += 1;
            }
            let mut len_t = qt_len;
            while len_t > 0 && *t_ptr.add(len_t - 1) == 0 {
                len_t -= 1;
            }
            len_t
        };

        let p_off = t_off + tl;
        let pl = if need_p {
            let p_dst =
                std::slice::from_raw_parts_mut(bp.add(p_off) as *mut MaybeUninit<u64>, pl1 + pl2);
            mul_stack_small(kernels, p_dst, p1s, p2s)
        } else {
            0
        };
        pool.set_len(p_off + pl);
        (mark, ql, t_off, tl, p_off, pl)
    };
    SmallTriple {
        p: if need_p && p_len > 0 {
            SmallSpan {
                off: final_p_off,
                len: p_len,
                neg: (len & 1) == 1,
                shift: 0,
            }
        } else {
            SmallSpan::ZERO
        },
        q: SmallSpan {
            off: final_q_off,
            len: q_len,
            neg: false,
            shift: q_shift,
        },
        t: SmallSpan {
            off: final_t_off,
            len: t_len,
            neg: t_len > 0,
            shift: 0,
        },
    }
}

#[inline(never)]
fn eval_21_24_into_pool<A: std::alloc::Allocator>(
    kernels: &crate::refk::Kernels,
    pool: &mut Vec<u64, A>,
    mark: usize,
    start_k: u64,
    len: u64,
    need_p: bool,
) -> SmallTriple {
    use std::mem::MaybeUninit;
    let half = len / 2;
    let rlen = len - half;
    let (mut p1_arr, mut q1_arr, mut t1_arr) = (
        [MaybeUninit::uninit(); 24],
        [MaybeUninit::uninit(); 32],
        [MaybeUninit::uninit(); 48],
    );
    let (mut p2_arr, mut q2_arr, mut t2_arr) = (
        [MaybeUninit::uninit(); 24],
        [MaybeUninit::uninit(); 32],
        [MaybeUninit::uninit(); 48],
    );
    let (pl1, ql1, qs1, tl1) = eval_10_12_into(
        kernels,
        start_k,
        half,
        true,
        &mut p1_arr,
        &mut q1_arr,
        &mut t1_arr,
    );
    let (pl2, ql2, qs2, tl2) = eval_10_12_into(
        kernels,
        start_k + half,
        rlen,
        need_p,
        &mut p2_arr,
        &mut q2_arr,
        &mut t2_arr,
    );
    let q_shift = qs1 + qs2;
    let (p1s, q1s, t1s, p2s, q2s, t2s) = unsafe {
        (
            std::slice::from_raw_parts(p1_arr.as_ptr() as *const u64, pl1),
            std::slice::from_raw_parts(q1_arr.as_ptr() as *const u64, ql1),
            std::slice::from_raw_parts(t1_arr.as_ptr() as *const u64, tl1),
            std::slice::from_raw_parts(p2_arr.as_ptr() as *const u64, pl2),
            std::slice::from_raw_parts(q2_arr.as_ptr() as *const u64, ql2),
            std::slice::from_raw_parts(t2_arr.as_ptr() as *const u64, tl2),
        )
    };
    let ws = (qs2 >> 6) as usize;
    let bs = (qs2 & 63) as u32;
    let need_cap = ql1 + ql2 + tl1 + ql2 + ws + pl1 + tl2 + pl1 + pl2 + 8;
    pool.reserve(need_cap);
    let (final_q_off, q_len, final_t_off, t_len, final_p_off, p_len) = unsafe {
        let bp = pool.as_mut_ptr();
        let q_dst =
            std::slice::from_raw_parts_mut(bp.add(mark) as *mut MaybeUninit<u64>, ql1 + ql2);
        let ql = mul_stack_small(kernels, q_dst, q1s, q2s);

        let mut qt_raw = [MaybeUninit::uninit(); 84];
        let qt_raw_len = mul_stack_small(kernels, &mut qt_raw, q2s, t1s);
        let mut pt_arr = [MaybeUninit::uninit(); 76];
        let pt_len = mul_stack_small(kernels, &mut pt_arr, p1s, t2s);

        let t_off = mark + ql;
        let t_ptr = bp.add(t_off);
        let qt_ptr = qt_raw.as_ptr() as *const u64;
        let qt_len = if qt_raw_len == 0 {
            0
        } else if bs == 0 {
            std::ptr::write_bytes(t_ptr, 0, ws);
            std::ptr::copy_nonoverlapping(qt_ptr, t_ptr.add(ws), qt_raw_len);
            ws + qt_raw_len
        } else {
            std::ptr::write_bytes(t_ptr, 0, ws);
            let mut c = 0u64;
            for i in 0..qt_raw_len {
                let w = *qt_ptr.add(i);
                *t_ptr.add(ws + i) = (w << bs) | c;
                c = w >> (64 - bs);
            }
            *t_ptr.add(ws + qt_raw_len) = c;
            ws + qt_raw_len + 1
        };
        let pt_ptr = pt_arr.as_ptr() as *const u64;
        let tl = if (half & 1) == 0 {
            let clear_end = qt_len.max(pt_len) + 2;
            if qt_len < clear_end {
                std::ptr::write_bytes(t_ptr.add(qt_len), 0, clear_end - qt_len);
            }
            let mut cy = if pt_len == 0 {
                0u64
            } else {
                (kernels.active.add_n)(t_ptr, t_ptr, pt_ptr, pt_len as u64)
            };
            let mut idx = pt_len;
            while cy != 0 {
                let (s, ov) = (*t_ptr.add(idx)).overflowing_add(cy);
                *t_ptr.add(idx) = s;
                cy = u64::from(ov);
                idx += 1;
            }
            let mut len_t = qt_len.max(idx);
            while len_t > 0 && *t_ptr.add(len_t - 1) == 0 {
                len_t -= 1;
            }
            len_t
        } else {
            let mut br = if pt_len == 0 {
                0u64
            } else {
                (kernels.active.sub_n)(t_ptr, t_ptr, pt_ptr, pt_len as u64)
            };
            let mut idx = pt_len;
            while br != 0 {
                let (d, un) = (*t_ptr.add(idx)).overflowing_sub(br);
                *t_ptr.add(idx) = d;
                br = u64::from(un);
                idx += 1;
            }
            let mut len_t = qt_len;
            while len_t > 0 && *t_ptr.add(len_t - 1) == 0 {
                len_t -= 1;
            }
            len_t
        };

        let p_off = t_off + tl;
        let pl = if need_p {
            let p_dst =
                std::slice::from_raw_parts_mut(bp.add(p_off) as *mut MaybeUninit<u64>, pl1 + pl2);
            mul_stack_small(kernels, p_dst, p1s, p2s)
        } else {
            0
        };
        pool.set_len(p_off + pl);
        (mark, ql, t_off, tl, p_off, pl)
    };
    SmallTriple {
        p: if need_p && p_len > 0 {
            SmallSpan {
                off: final_p_off,
                len: p_len,
                neg: (len & 1) == 1,
                shift: 0,
            }
        } else {
            SmallSpan::ZERO
        },
        q: SmallSpan {
            off: final_q_off,
            len: q_len,
            neg: false,
            shift: q_shift,
        },
        t: SmallSpan {
            off: final_t_off,
            len: t_len,
            neg: t_len > 0,
            shift: 0,
        },
    }
}

#[inline]
fn span_to_bignum(pool: &[u64], sp: SmallSpan, kernels: &crate::refk::Kernels) -> BigNum {
    if sp.len == 0 {
        return BigNum::zero();
    }
    let mut v = crate::limb::take_limb_buf_uninit(sp.len);
    v.extend_from_slice(&pool[sp.off..(sp.off + sp.len)]);
    BigNum::from_limbs(v, sp.neg, sp.shift, kernels)
}

/// Plain binary splitting inside an L1-sized leaf `(start_k, start_k + len]`.
fn compute_leaf_plain(
    ctx: &MulCtx<'_>,
    start_k: u64,
    len: u64,
    need_p: bool,
    basecase_cutoff: usize,
) -> BlockTriple {
    debug_assert!(len >= 1);
    LEAF_POOL.with(|cell| {
        if let Ok(mut pool) = cell.try_borrow_mut() {
            pool.clear();
            if pool.capacity() < 8192 {
                pool.resize(8192, 0);
                pool.clear();
            }
            let st = leaf_rec_pool(ctx, &mut pool, start_k, len, need_p, basecase_cutoff);
            let p = span_to_bignum(&pool, st.p, ctx.kernels);
            let q = span_to_bignum(&pool, st.q, ctx.kernels);
            let t = span_to_bignum(&pool, st.t, ctx.kernels);
            pool.clear();
            BlockTriple {
                p,
                q,
                t,
                factor_removed_level: 0,
            }
        } else {
            let mut pool = vec![0u64; 8192];
            pool.clear();
            let st = leaf_rec_pool(ctx, &mut pool, start_k, len, need_p, basecase_cutoff);
            BlockTriple {
                p: span_to_bignum(&pool, st.p, ctx.kernels),
                q: span_to_bignum(&pool, st.q, ctx.kernels),
                t: span_to_bignum(&pool, st.t, ctx.kernels),
                factor_removed_level: 0,
            }
        }
    })
}

/// Words in one leaf of a level factor's product tree.
const FACTOR_LEAF_WORDS: usize = 256;
/// Primes whose powers are multiplied into leaves at a time.
const FACTOR_TASK_PRIMES: usize = 64;

/// Multiply `words`, at most a leaf of them, in `out`, which has as many limbs, and return the
/// product's length: by halves, down to 16 words, which are taken in one after the other.
fn product_of_words(kernels: &Kernels, words: &[u64], out: &mut [u64]) -> usize {
    if words.len() <= 16 {
        let mut len = 1usize;
        out[0] = words[0];
        for &w in &words[1..] {
            let dst = out.as_mut_ptr();
            let top = unsafe { (kernels.active.mul_1)(dst, dst, len as u64, w) };
            if top != 0 {
                out[len] = top;
                len += 1;
            }
        }
        return len;
    }
    let (lower, upper) = words.split_at(words.len().div_ceil(2));
    let mut a = [0u64; FACTOR_LEAF_WORDS / 2];
    let mut b = [0u64; FACTOR_LEAF_WORDS / 2];
    let a_len = product_of_words(kernels, lower, &mut a);
    let b_len = product_of_words(kernels, upper, &mut b);
    let (mut long, mut short) = (&a[..a_len], &b[..b_len]);
    if long.len() < short.len() {
        std::mem::swap(&mut long, &mut short);
    }
    mul_base_dispatched(kernels, out, long, short);
    let len = long.len() + short.len();
    len - usize::from(out[len - 1] == 0)
}

/// Multiply the words `r^e` of a level factor, for the primes `r` of `primes`, into leaves.
fn factor_leaves(
    kernels: &Kernels,
    primes: &[u64],
    l_cur: u64,
    l_prev: u64,
    scale_prev: u64,
) -> Vec<BigNum> {
    let mut leaves = Vec::new();
    let mut leaf = |words: &[u64]| {
        let mut limbs = take_limb_buf_uninit(words.len());
        limbs.resize(words.len(), 0);
        let len = product_of_words(kernels, words, &mut limbs);
        limbs.truncate(len);
        let w0 = words.iter().fold(1, |w0, &w| mod61_mul(w0, w % MOD_W0));
        leaves.push(BigNum::from_limbs_with_w0(limbs, false, 0, w0));
    };
    let mut words = [0u64; FACTOR_LEAF_WORDS];
    let mut count = 0usize;
    let mut word = 1u64;
    for &r in primes.iter().filter(|&&r| r >= 3) {
        let e_cur = prime_reduction_exp(l_cur, r);
        let e_prev = prime_reduction_exp(l_prev, r);
        debug_assert!(e_cur >= scale_prev * e_prev);
        let delta = e_cur - scale_prev * e_prev;
        for _ in 0..(if r == 3 { delta } else { 3 * delta }) {
            if let Some(more) = word.checked_mul(r) {
                word = more;
                continue;
            }
            words[count] = word;
            count += 1;
            word = r;
            if count == FACTOR_LEAF_WORDS {
                leaf(&words);
                count = 0;
            }
        }
    }
    if word > 1 {
        words[count] = word;
        count += 1;
    }
    if count > 0 {
        leaf(&words[..count]);
    }
    leaves
}

/// Build the odd level factor `F_ell = R_{L_ell} / R_{L_prev}^{2^m}` from primes `<= L_ell` using
/// a balanced binary product tree (Section 4).
pub fn build_level_factor(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    primes: &[u64],
    l_cur: u64,
    l_prev: u64,
    span_m: u32,
) -> Result<BigNum, MulError> {
    let scale_prev = if l_prev == 0 { 0u64 } else { 1u64 << span_m };
    // The exponent of a prime above half of the block's length is 0.
    let in_use = &primes[..primes.partition_point(|&r| r <= l_cur / 2)];
    let mut made: Vec<Vec<BigNum>> = Vec::new();
    made.resize_with(in_use.len().div_ceil(FACTOR_TASK_PRIMES), Vec::new);
    let made_ptr = made.as_mut_ptr() as usize;
    ctx.sched.par_for(made.len(), 1, |i| {
        let start = i * FACTOR_TASK_PRIMES;
        let part = &in_use[start..(start + FACTOR_TASK_PRIMES).min(in_use.len())];
        let leaves = factor_leaves(ctx.kernels, part, l_cur, l_prev, scale_prev);
        unsafe {
            *(made_ptr as *mut Vec<BigNum>).add(i) = leaves;
        }
    });
    let mut leaves: Vec<BigNum> = made.into_iter().flatten().collect();
    if leaves.is_empty() {
        return Ok(BigNum::from_u64(1));
    }
    let active_w = shares.active_workers.max(1);

    // Balanced product tree over `leaves`.
    let mut step_id = 0xFA00_0000u64 ^ l_cur;
    while leaves.len() > 1 {
        let pairs = leaves.len() / 2;
        let cand_pw = if pairs >= active_w {
            1
        } else {
            (active_w / pairs.max(1)).max(1)
        };
        let sample_m = plan.select_mul_method(
            leaves[0].body_bits(),
            leaves[1].body_bits(),
            false,
            false,
            cand_pw,
            shares,
            cal,
        );
        let is_2d_ntt = matches!(sample_m, MulMethod::Ntt(s) if s.rows > 1);
        let par_pairs = if !matches!(sample_m, MulMethod::Ntt(s) if s.out_of_core) {
            pairs >= 2 && !is_2d_ntt
        } else {
            (pairs >= active_w && !is_2d_ntt)
                || (pairs >= 2 && !matches!(sample_m, MulMethod::Ntt(_)))
        };
        let pair_workers = if par_pairs {
            (active_w / pairs).max(1)
        } else {
            active_w
        };

        if par_pairs {
            let mut next_opts: Vec<Option<BigNum>> = (0..leaves.len().div_ceil(2)).map(|_| None).collect();
            if leaves.len() % 2 == 1 {
                let last_idx = leaves.len() - 1;
                next_opts[pairs] = Some(std::mem::replace(&mut leaves[last_idx], BigNum::zero()));
            }
            let leaves_ptr = leaves.as_mut_ptr() as usize;
            let next_ptr = next_opts.as_mut_ptr() as usize;
            let base_step = step_id;
            let tree_err: Mutex<Option<MulError>> = Mutex::new(None);
            let has_tree_err = AtomicBool::new(false);

            ctx.sched.par_for(pairs, 1, |p_idx| {
                if has_tree_err.load(Ordering::Relaxed) {
                    return;
                }
                let (mut a, mut b) = unsafe {
                    let lp = leaves_ptr as *mut BigNum;
                    (
                        std::mem::replace(&mut *lp.add(2 * p_idx), BigNum::zero()),
                        std::mem::replace(&mut *lp.add(2 * p_idx + 1), BigNum::zero()),
                    )
                };
                let m = plan.select_mul_method(
                    a.body_bits(),
                    b.body_bits(),
                    false,
                    false,
                    pair_workers,
                    shares,
                    cal,
                );
                match ctx.mul_whole(base_step.wrapping_add(p_idx as u64), &m, &mut a, &mut b) {
                    Ok(prod) => unsafe {
                        *(next_ptr as *mut Option<BigNum>).add(p_idx) = Some(prod);
                    },
                    Err(e) => {
                        has_tree_err.store(true, Ordering::Relaxed);
                        let mut g = tree_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            });
            if let Some(e) = tree_err.into_inner().unwrap() {
                return Err(e);
            }
            step_id = step_id.wrapping_add(pairs as u64);
            leaves = next_opts.into_iter().map(|o| o.unwrap()).collect();
        } else {
            let mut next = Vec::with_capacity(leaves.len().div_ceil(2));
            let mut idx = 0usize;
            while idx + 1 < leaves.len() {
                let mut a = std::mem::replace(&mut leaves[idx], BigNum::zero());
                let mut b = std::mem::replace(&mut leaves[idx + 1], BigNum::zero());
                let m = plan.select_mul_method(
                    a.body_bits(),
                    b.body_bits(),
                    false,
                    false,
                    pair_workers,
                    shares,
                    cal,
                );
                let p = ctx.mul_whole(step_id, &m, &mut a, &mut b)?;
                step_id = step_id.wrapping_add(1);
                next.push(p);
                idx += 2;
            }
            if idx < leaves.len() {
                next.push(std::mem::replace(&mut leaves[idx], BigNum::zero()));
            }
            leaves = next;
        }
    }

    Ok(leaves.pop().unwrap())
}

/// Compute the 2-adic modular inverse `V == factor^{-1} (mod 2^{64 * target_limbs})` of an odd
/// `factor` by Newton doubling `V' == V * (2 - factor * V) (mod 2^{64 * cur_limbs})` (Section 4).
pub fn build_hensel_inverse(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    factor: &BigNum,
    target_limbs: usize,
) -> Result<BigNum, MulError> {
    debug_assert!(!factor.limbs.is_empty() && (factor.limbs[0] & 1) == 1);
    let v0 = BigNum::from_u64(inv_mod_u64(factor.limbs[0]));
    extend_hensel_inverse(ctx, plan, shares, cal, factor, v0, target_limbs)
}

/// `factor^{-1} (mod 2^{64 * target_limbs})` from `v`, an inverse modulo as many limbs as it has:
/// a longer one is cut off, a shorter one doubled until it is long enough.
///
/// A doubling takes two products: the limbs of `factor * v` above those known, which are 1, 0, ..,
/// 0, are `k`, and the low limbs of `v * k`, subtracted, are the new limbs of the inverse. The
/// divisions by the factor check them (Section 11).
fn extend_hensel_inverse(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    factor: &BigNum,
    mut v: BigNum,
    target_limbs: usize,
) -> Result<BigNum, MulError> {
    let n_tgt = target_limbs.max(1);
    let max_w = shares.active_workers.max(1);
    let number = |limbs: LimbVec| {
        BigNum::from_limbs_par(limbs, false, 0, ctx.kernels, ctx.sched, max_w)
    };
    let mut prec = v.limbs.len();
    if prec > n_tgt {
        let mut limbs = v.into_limbs();
        limbs.truncate(n_tgt);
        return Ok(number(limbs));
    }
    let mut pid = 0xFB00_0000u64 ^ (n_tgt as u64);

    while prec < n_tgt {
        let next_prec = (prec * 2).min(n_tgt);
        let f = &factor.limbs[..factor.limbs.len().min(next_prec)];
        let method_for = |a_bits: u64, b_bits: u64| {
            plan.select_mul_method(a_bits, b_bits, false, false, max_w, shares, cal)
        };
        let m1 = method_for((f.len() as u64) * 64, v.body_bits());
        let shared = if ctx.fault_hook.is_none() && matches!(m1, MulMethod::Ntt(_)) {
            double_with_shared_transform(ctx, plan, shares, cal, pid, f, &v.limbs, prec, next_prec)
        } else {
            None
        };
        let vk = match shared {
            Some(vk) => vk,
            None => {
                let fv = ctx.mul_whole_immut(pid, &m1, &number(slice_to_limb_vec(f)), &v)?;
                let end = fv.limbs.len().min(next_prec);
                let k = number(slice_to_limb_vec(&fv.limbs[prec.min(end)..end]));
                let m2 = method_for(v.body_bits(), k.body_bits());
                ctx.mul_whole_immut(pid.wrapping_add(1), &m2, &v, &k)?.into_limbs()
            }
        };
        pid = pid.wrapping_add(2);

        // The new limbs are those of `-(v * k)`, which is the complement plus one.
        const PART: usize = 16_384;
        let mut next = take_limb_buf_uninit(next_prec);
        let next_ptr = next.as_mut_ptr() as usize;
        ctx.sched.par_for_leaf_max(next_prec.div_ceil(PART), 1, max_w, |i| {
            for j in (i * PART)..((i + 1) * PART).min(next_prec) {
                let limb = if j < prec {
                    v.limbs.get(j).copied().unwrap_or(0)
                } else {
                    !vk.get(j - prec).copied().unwrap_or(0)
                };
                unsafe {
                    (next_ptr as *mut u64).add(j).write(limb);
                }
            }
        });
        unsafe {
            next.set_len(next_prec);
        }
        for limb in &mut next[prec..] {
            *limb = limb.wrapping_add(1);
            if *limb != 0 {
                break;
            }
        }
        v = number(next);
        prec = next_prec;
    }

    Ok(v)
}

/// `v * k` of one doubling of `v`, an inverse of `f` modulo `prec` limbs, with one transform of `v`
/// for both products; `None` where its transforms do not fit the RAM or a product fails.
///
/// Both products wrap at a length just above `next_prec` limbs. What wraps round in `f * v` is
/// shorter than `prec` limbs, so it changes only those that are known; `v * k` does not wrap.
#[allow(clippy::too_many_arguments)]
fn double_with_shared_transform(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    point_id: u64,
    f: &[u64],
    v: &[u64],
    prec: usize,
    next_prec: usize,
) -> Option<LimbVec> {
    let max_w = shares.active_workers.max(1);
    let bits = |limbs: usize| (limbs as u64) * 64;
    let min_l = bits(next_prec) + 128;
    let spec = choose_wrapped_ntt_spec_amortized(
        min_l,
        bits(f.len().max(prec)),
        bits(prec),
        max_w,
        shares,
        cal,
        plan.ram_transform_allocation,
        plan.overrides.max_ntt_primes,
        1,
    );
    let method = MulMethod::Ntt(spec);
    if spec.out_of_core
        || (spec.n as u64) * (spec.coeff_bits as u64) < min_l
        || ram_transform_bytes(&method).saturating_mul(2) > plan.ram_transform_allocation
    {
        return None;
    }
    let CachedTransform::Ntt(mut v_fwd) = ctx.forward_cached(&method, v).ok()? else {
        return None;
    };
    let (fv, _, _) = ctx.mul_wrapped_with_cached_reuse(point_id, f, &mut v_fwd, max_w).ok()?;
    let end = fv.len().min(next_prec);
    let k = &fv[prec.min(end)..end];
    let k = &k[..k.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1)];
    if k.is_empty() {
        return Some(empty_limb_vec());
    }
    let (vk, _, _) =
        ctx.mul_wrapped_with_cached(point_id.wrapping_add(1), k, &v_fwd, max_w).ok()?;
    Some(vk)
}

/// Compute the low `m_hi_limbs` limbs `R_lo = floor(2^{b_F + 64 * m_hi_limbs} / factor) - 2^{64 * m_hi_limbs}`
/// of the Barrett reciprocal of an odd `factor > 1` (with exact bit-length `b_F = factor.body_bits()`),
/// so `R = 2^{64 * m_hi_limbs} + R_lo` satisfies `R * factor <= 2^{b_F + 64 * m_hi_limbs} < (R + 1) * factor`.
pub fn build_barrett_recip_lo(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    factor: &BigNum,
    m_hi_limbs: usize,
) -> Result<LimbVec, MulError> {
    let m_hi = m_hi_limbs.max(1);
    let f_len = factor.limbs.len();
    debug_assert!(f_len >= 1 && (factor.limbs[0] & 1) == 1 && !(f_len == 1 && factor.limbs[0] == 1));
    let b_f = factor.body_bits();
    let lz = (64 - (b_f & 63)) & 63;
    let f_norm = if lz == 0 {
        slice_to_limb_vec(&factor.limbs)
    } else {
        shl_limbs(&factor.limbs, lz)
    };
    debug_assert_eq!(f_norm.len(), f_len);
    debug_assert!((f_norm[f_len - 1] >> 63) == 1);

    // Exact 1-limb seed `x_1 = 2^64 + lo <= floor(2^{64 * (f_len + 1)} / f_norm)`.
    let d1 = f_norm[f_len - 1] as u128;
    let d0 = if f_len >= 2 {
        f_norm[f_len - 2] as u128
    } else {
        0u128
    };
    let d128 = (d1 << 64) | d0;
    let lo_seed = if f_len > 2 && d128 == u128::MAX {
        0u64
    } else {
        let d_ceil = d128 + u128::from(f_len > 2);
        let mut rem = (!d_ceil).wrapping_add(1);
        let mut q_lo = 0u64;
        for bit in (0..64).rev() {
            let top = rem >> 127;
            rem <<= 1;
            if top != 0 || rem >= d_ceil {
                rem = rem.wrapping_sub(d_ceil);
                q_lo |= 1u64 << bit;
            }
        }
        q_lo
    };

    let pw = shares.active_workers.max(1);
    let mut x = BigNum::from_limbs_par(
        slice_to_limb_vec(&[lo_seed, 1u64]),
        false,
        0,
        ctx.kernels,
        ctx.sched,
        1,
    );
    let mut prec = 1usize;
    let mut pid = 0xFC00_0000u64 ^ (m_hi as u64);

    while prec < m_hi {
        let next_prec = (prec * 2).min(m_hi);
        let take_f = f_len.min(next_prec + 2);
        let mut f_ceil_limbs = slice_to_limb_vec(&f_norm[(f_len - take_f)..f_len]);
        if take_f < f_len {
            let mut carry = 1u64;
            for w in &mut f_ceil_limbs {
                let (s, c) = w.overflowing_add(carry);
                *w = s;
                carry = u64::from(c);
                if carry == 0 {
                    break;
                }
            }
            if carry != 0 {
                f_ceil_limbs.push(carry);
            }
        }
        let mut f_ceil_bn =
            BigNum::from_limbs_par(f_ceil_limbs, false, 0, ctx.kernels, ctx.sched, pw);
        let m1 = plan.select_mul_method(
            f_ceil_bn.body_bits(),
            x.body_bits(),
            false,
            false,
            pw,
            shares,
            cal,
        );
        let prod1 = ctx.mul_whole(pid, &m1, &mut f_ceil_bn, &mut x)?;
        pid = pid.wrapping_add(1);
        put_limb_buf(f_ceil_bn.into_limbs());

        let two_pos = take_f + prec;
        let mut two_b = crate::limb::take_limb_buf_zeroed(two_pos + 1);
        two_b[two_pos] = 2;
        let e = sub_limbs(ctx.kernels, &two_b, &prod1.limbs);
        put_limb_buf(two_b);
        put_limb_buf(prod1.into_limbs());

        let shift_e = two_pos.saturating_sub(next_prec + 2);
        let e_top_limbs = if shift_e < e.len() {
            slice_to_limb_vec(&e[shift_e..])
        } else {
            empty_limb_vec()
        };
        put_limb_buf(e);
        let mut e_top_bn =
            BigNum::from_limbs_par(e_top_limbs, false, 0, ctx.kernels, ctx.sched, pw);
        let m2 = plan.select_mul_method(
            x.body_bits(),
            e_top_bn.body_bits(),
            false,
            false,
            pw,
            shares,
            cal,
        );
        let prod2 = ctx.mul_whole(pid, &m2, &mut x, &mut e_top_bn)?;
        pid = pid.wrapping_add(1);
        put_limb_buf(e_top_bn.into_limbs());

        let shift_out = take_f + 2 * prec - next_prec - shift_e;
        let mut x_new = if shift_out < prod2.limbs.len() {
            slice_to_limb_vec(&prod2.limbs[shift_out..])
        } else {
            empty_limb_vec()
        };
        put_limb_buf(prod2.into_limbs());
        trim_limbs(&mut x_new);
        put_limb_buf(x.into_limbs());
        x = BigNum::from_limbs_par(x_new, false, 0, ctx.kernels, ctx.sched, pw);
        prec = next_prec;
    }

    // Final exact polish: verify `f_norm * x <= 2^{64 * (f_len + m_hi)} < f_norm * (x + 1)`.
    let mut f_norm_bn = BigNum::from_limbs_par(f_norm, false, 0, ctx.kernels, ctx.sched, pw);
    let m_fin = plan.select_mul_method(
        f_norm_bn.body_bits(),
        x.body_bits(),
        false,
        false,
        pw,
        shares,
        cal,
    );
    let fx = ctx.mul_whole(pid, &m_fin, &mut f_norm_bn, &mut x)?;
    let f_norm_limbs = f_norm_bn.into_limbs();
    let mut x_limbs = x.into_limbs();
    let tgt_pos = f_len + m_hi;
    let mut target = crate::limb::take_limb_buf_zeroed(tgt_pos + 1);
    target[tgt_pos] = 1;

    let mut fx_limbs = fx.into_limbs();
    while cmp_limbs(&fx_limbs, &target) == std::cmp::Ordering::Greater {
        let next_fx = sub_limbs(ctx.kernels, &fx_limbs, &f_norm_limbs);
        put_limb_buf(fx_limbs);
        fx_limbs = next_fx;
        let mut borrow = 1u64;
        for w in &mut x_limbs {
            let (d, b) = w.overflowing_sub(borrow);
            *w = d;
            borrow = u64::from(b);
            if borrow == 0 {
                break;
            }
        }
        trim_limbs(&mut x_limbs);
    }
    let mut rem = sub_limbs(ctx.kernels, &target, &fx_limbs);
    put_limb_buf(target);
    put_limb_buf(fx_limbs);
    while cmp_limbs(&rem, &f_norm_limbs) != std::cmp::Ordering::Less {
        let next_rem = sub_limbs(ctx.kernels, &rem, &f_norm_limbs);
        put_limb_buf(rem);
        rem = next_rem;
        let mut carry = 1u64;
        for w in &mut x_limbs {
            let (s, c) = w.overflowing_add(carry);
            *w = s;
            carry = u64::from(c);
            if carry == 0 {
                break;
            }
        }
        if carry != 0 {
            x_limbs.push(carry);
        }
    }
    put_limb_buf(rem);
    put_limb_buf(f_norm_limbs);
    debug_assert_eq!(x_limbs.len(), m_hi + 1);
    debug_assert_eq!(x_limbs[m_hi], 1);
    x_limbs.truncate(m_hi);
    trim_limbs(&mut x_limbs);
    Ok(x_limbs)
}

/// Half-width bidirectional exact division slot: computes low half `q_lo` via Hensel (`inv_lo`)
/// and high half `q_hi` via Barrett (`recip_lo`), stitching on 1 exact overlap limb (`0..=3`
/// error) before the mandatory `w0(factor) * w0(q) == w0(num)` Section 11 check.
pub struct BidiDivSlot {
    pub max_quot_limbs: usize,
    pub m_lo: usize,
    pub m_hi: usize,
    pub conc: usize,
    pub method: MulMethod,
    pub inv_lo_limbs: LimbVec,
    pub inv_lo_w0: u64,
    pub inv_lo_cached: CachedTransform,
    pub recip_lo_limbs: LimbVec,
    pub recip_lo_w0: u64,
    pub recip_lo_cached: CachedTransform,
}

impl BidiDivSlot {
    pub fn release_store(&mut self, store: Option<&crate::store::Store>) {
        self.inv_lo_cached.release_store(store);
        self.recip_lo_cached.release_store(store);
        put_limb_buf(crate::limb::take_limb_vec(&mut self.inv_lo_limbs));
        put_limb_buf(crate::limb::take_limb_vec(&mut self.recip_lo_limbs));
    }
}

/// Shared L3-aware concurrency selector for SingleProduct 2D NTT divisions across both top-level
/// `run_series` and subtree-block `eval_in_ram_subtree_block`.
#[allow(clippy::too_many_arguments)]
fn choose_div_conc_for_bits(
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    div_form: DivForm,
    comp_bits: u64,
    node_cap: usize,
    div_reuse: u64,
    active_w: usize,
    conc_cands: &[usize],
    roomy_run: bool,
) -> usize {
    let cand_div_pw = if node_cap >= active_w {
        1
    } else {
        (active_w / node_cap.max(1)).max(1)
    };
    let est_div_m = plan.select_mul_method_amortized(
        comp_bits,
        comp_bits,
        false,
        false,
        cand_div_pw,
        shares,
        cal,
        div_reuse,
    );
    let div_is_2d =
        div_form == DivForm::SingleProduct && matches!(est_div_m, MulMethod::Ntt(s) if s.rows > 1);
    if !matches!(est_div_m, MulMethod::Ntt(s) if s.out_of_core) {
        if !div_is_2d {
            node_cap.min(active_w).max(1)
        } else if let MulMethod::Ntt(s) = est_div_m {
            let mut chosen = 1usize;
            let mut chosen_l3 = false;
            let mut chosen_up_l3 = false;
            let mut best_div_cost = f64::INFINITY;
            for &c in conc_cands {
                if c < 1
                    || c > node_cap
                    || c > active_w
                    || (c > 1 && node_cap < c.saturating_mul(2) && !node_cap.is_multiple_of(c))
                {
                    continue;
                }
                let pw_c = (active_w / c).max(1);
                let sc = if pw_c == cand_div_pw {
                    s
                } else if let MulMethod::Ntt(sf) = plan.select_mul_method_amortized(
                    comp_bits,
                    comp_bits,
                    false,
                    false,
                    pw_c,
                    shares,
                    cal,
                    div_reuse,
                ) {
                    sf
                } else {
                    continue;
                };
                if sc.out_of_core || pw_c > sc.rows.max(1) {
                    continue;
                }
                let grid_1 = (sc.k_primes as u64)
                    .saturating_mul(sc.rows as u64)
                    .saturating_mul(sc.outer_row_bytes() as u64)
                    .max(1);
                let div_room = if c > 1 && !roomy_run {
                    plan.ram_transform_allocation / 2
                } else {
                    plan.ram_transform_allocation
                };
                if (c as u64).saturating_mul(grid_1.saturating_mul(2)) > div_room {
                    continue;
                }
                let cost = plan.product_worker_sec_amortized(
                    comp_bits, comp_bits, false, pw_c, shares, cal, div_reuse,
                );
                let raw_io_b = comp_bits.div_ceil(8).saturating_mul(2);
                let up_rb = if sc.cols >= 512 {
                    sc.cols * 8 + 512
                } else {
                    sc.cols * 8
                };
                let up_grid = (sc.k_primes as u64)
                    .saturating_mul(sc.rows as u64)
                    .saturating_mul(up_rb as u64);
                let up_shared = up_grid.saturating_add(up_grid / (c as u64).max(1));
                // Several at once are faster where their transforms, the shared one of the
                // inverse, and the numbers take up to two thirds of the last-level cache: measured
                // on quotients of 4 to 66 Mbit, the fastest count took 62% at most, and twice as
                // many, with 70% and more, were 6 to 35% slower.
                let up_l3_fits = div_form == DivForm::SingleProduct
                    && !sc.out_of_core
                    && sc.rows > 1
                    && sc.extra_sweeps == 0
                    && shares.total_l3 > 0
                    && if c == 1 {
                        shares.fits_l3_domains(1, up_shared, sc.rows, 9, 10)
                    } else {
                        let all = up_shared.saturating_add(raw_io_b);
                        shares.fits_l3_domains(c as u64, all, sc.rows, 2, 3)
                    };
                let shared_l3_fits = div_form == DivForm::SingleProduct
                    && if c == 1 {
                        let pbp_grid = grid_1 / (sc.k_primes.max(1) as u64);
                        shares.fits_l3_domains(
                            1,
                            grid_1
                                .saturating_add(pbp_grid.saturating_mul(2))
                                .saturating_add(raw_io_b),
                            sc.rows,
                            9,
                            10,
                        )
                    } else {
                        sc.rows <= 128
                            && sc.rows >= pw_c * 2
                            && up_l3_fits
                            && ((c as u64 + 1).saturating_mul(grid_1)
                                <= plan.ram_transform_allocation / 2)
                    };
                let margin = if chosen_up_l3 && !up_l3_fits {
                    0.88
                } else if c >= 2 && (shared_l3_fits || up_l3_fits) {
                    1.35
                } else if !chosen_l3
                    && c >= 2
                    && c <= (active_w / 4).max(1)
                    && sc.cols >= 4096
                    && sc.rows <= active_w * 64
                    && sc.rows >= pw_c * 4
                {
                    if sc.rows <= active_w * 4 {
                        1.28
                    } else if sc.rows < active_w * 16 {
                        1.18
                    } else {
                        1.10
                    }
                } else {
                    crate::plan::MORE_AT_ONCE_MARGIN
                };
                if cost < best_div_cost * margin {
                    best_div_cost = cost.min(best_div_cost);
                    chosen = c;
                    chosen_l3 = shared_l3_fits;
                    chosen_up_l3 = up_l3_fits;
                }
            }
            chosen
        } else {
            1
        }
    } else if node_cap >= active_w && !div_is_2d {
        node_cap.min(active_w).max(1)
    } else if node_cap >= 2
        && (div_form == DivForm::SequentialHensel || !matches!(est_div_m, MulMethod::Ntt(_)))
    {
        node_cap.min(active_w).max(1)
    } else {
        1
    }
}

pub struct PreparedLevelDivisor {
    pub div_plan: DivLevelPlan,
    pub factor: BigNum,
    pub factor_limbs_w0: u64,
    pub form: DivForm,
    pub max_quot_limbs: usize,
    pub inv_limbs: LimbVec,
    pub inv_limbs_w0: u64,
    pub inv_method: Option<MulMethod>,
    pub inv_cached: Option<CachedTransform>,
    pub t_bidi: Option<BidiDivSlot>,
    pub q_max_quot_limbs: usize,
    pub q_inv_limbs: LimbVec,
    pub q_inv_limbs_w0: u64,
    pub q_inv_method: Option<MulMethod>,
    pub q_inv_cached: Option<CachedTransform>,
    pub q_bidi: Option<BidiDivSlot>,
    pub p_max_quot_limbs: usize,
    pub p_inv_limbs: LimbVec,
    pub p_inv_limbs_w0: u64,
    pub p_inv_method: Option<MulMethod>,
    pub p_inv_cached: Option<CachedTransform>,
    pub p_bidi: Option<BidiDivSlot>,
}

impl PreparedLevelDivisor {
    pub fn release_store(&mut self, store: Option<&crate::store::Store>) {
        if let Some(c) = &mut self.inv_cached {
            c.release_store(store);
        }
        self.inv_cached = None;
        if let Some(b) = &mut self.t_bidi {
            b.release_store(store);
        }
        self.t_bidi = None;
        if let Some(c) = &mut self.q_inv_cached {
            c.release_store(store);
        }
        self.q_inv_cached = None;
        if let Some(b) = &mut self.q_bidi {
            b.release_store(store);
        }
        self.q_bidi = None;
        if let Some(c) = &mut self.p_inv_cached {
            c.release_store(store);
        }
        self.p_inv_cached = None;
        if let Some(b) = &mut self.p_bidi {
            b.release_store(store);
        }
        self.p_bidi = None;
        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut self.inv_limbs));
        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut self.q_inv_limbs));
        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut self.p_inv_limbs));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_level_divisor(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    primes: &[u64],
    div_plan: &DivLevelPlan,
    sample_max_num_limbs: usize,
    sample_max_q_limbs: usize,
    sample_max_p_limbs: usize,
    div_par_workers: usize,
) -> Result<PreparedLevelDivisor, MulError> {
    prepare_level_divisor_ext(
        ctx,
        plan,
        shares,
        cal,
        primes,
        div_plan,
        None,
        sample_max_num_limbs,
        sample_max_q_limbs,
        sample_max_p_limbs,
        div_par_workers,
        div_par_workers,
        div_par_workers,
        1,
        plan.roomy_run(),
    )
}

/// `known`: the factor and an inverse of it, where they have been made before.
#[allow(clippy::too_many_arguments)]
fn prepare_level_divisor_ext(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    primes: &[u64],
    div_plan: &DivLevelPlan,
    known: Option<(BigNum, BigNum)>,
    sample_max_num_limbs: usize,
    sample_max_q_limbs: usize,
    sample_max_p_limbs: usize,
    t_par_workers: usize,
    q_par_workers: usize,
    p_par_workers: usize,
    node_cap: usize,
    roomy_run: bool,
) -> Result<PreparedLevelDivisor, MulError> {
    let l_cur = div_plan.block_terms;
    let l_prev = if div_plan.prev_div_level == 0 {
        0
    } else {
        plan.leaf_len.saturating_mul(1u64 << div_plan.prev_div_level)
    };
    let span_m = div_plan.level - div_plan.prev_div_level;
    let (factor, known_inv) = match known {
        Some((factor, inv)) => (factor, Some(inv).filter(|v| !v.is_zero())),
        None => (build_level_factor(ctx, plan, shares, cal, primes, l_cur, l_prev, span_m)?, None),
    };
    let factor_limbs_w0 = compute_limbs_w0_par(
        ctx.kernels,
        ctx.sched,
        &factor.limbs,
        shares.active_workers.max(1),
    );
    if factor.limbs.len() == 1 && factor.limbs[0] == 1 {
        return Ok(PreparedLevelDivisor {
            div_plan: *div_plan,
            factor,
            factor_limbs_w0: 1,
            form: DivForm::SequentialHensel,
            max_quot_limbs: 1,
            inv_limbs: slice_to_limb_vec(&[1]),
            inv_limbs_w0: 1,
            inv_method: None,
            inv_cached: None,
            t_bidi: None,
            q_max_quot_limbs: 0,
            q_inv_limbs: empty_limb_vec(),
            q_inv_limbs_w0: 0,
            q_inv_method: None,
            q_inv_cached: None,
            q_bidi: None,
            p_max_quot_limbs: 0,
            p_inv_limbs: empty_limb_vec(),
            p_inv_limbs_w0: 0,
            p_inv_method: None,
            p_inv_cached: None,
            p_bidi: None,
        });
    }

    let max_quot_limbs = sample_max_num_limbs
        .saturating_sub(factor.limbs.len())
        .saturating_add(2)
        .max(2);

    if div_plan.form == DivForm::SequentialHensel {
        return Ok(PreparedLevelDivisor {
            div_plan: *div_plan,
            factor,
            factor_limbs_w0,
            form: DivForm::SequentialHensel,
            max_quot_limbs,
            inv_limbs: empty_limb_vec(),
            inv_limbs_w0: 0,
            inv_method: None,
            inv_cached: None,
            t_bidi: None,
            q_max_quot_limbs: 0,
            q_inv_limbs: empty_limb_vec(),
            q_inv_limbs_w0: 0,
            q_inv_method: None,
            q_inv_cached: None,
            q_bidi: None,
            p_max_quot_limbs: 0,
            p_inv_limbs: empty_limb_vec(),
            p_inv_limbs_w0: 0,
            p_inv_method: None,
            p_inv_cached: None,
            p_bidi: None,
        });
    }

    let active_w = shares.active_workers.max(1);
    let conc_cands = crate::tier::even_splits(active_w);
    let div_nodes = 1u64 << plan.tree_height.saturating_sub(div_plan.level);
    let unpack_if_l3_fits = |m: &mut MulMethod| {
        if let MulMethod::Ntt(s) = m
            && !s.out_of_core
            && s.rows > 1
            && s.extra_sweeps == 0
            && shares.total_l3 > 0
        {
            let up_rb = if s.cols >= 512 { s.cols * 8 + 512 } else { s.cols * 8 };
            let up_grid = (s.k_primes as u64)
                .saturating_mul(s.rows as u64)
                .saturating_mul(up_rb as u64);
            let conc = (active_w / s.par_workers.max(1)).max(1) as u64;
            let shared_per_node = up_grid.saturating_add(up_grid / conc);
            let (up_num, up_den) = if conc <= 2 { (9, 10) } else { (7, 8) };
            if shares.fits_l3_domains(conc, shared_per_node, s.rows, up_num, up_den) {
                s.packed = false;
            }
        }
    };

    let prod_bits = (max_quot_limbs as u64) * 64;
    let mut method = plan.select_mul_method_amortized(
        prod_bits,
        prod_bits,
        false,
        false,
        t_par_workers.max(1),
        shares,
        cal,
        div_nodes,
    );
    unpack_if_l3_fits(&mut method);
    if !method.is_transform_checked()
        || matches!(method, MulMethod::SplitHalving { .. } | MulMethod::SplitOuter { .. })
    {
        if !method.is_transform_checked() {
            let inv_bn = build_hensel_inverse(ctx, plan, shares, cal, &factor, max_quot_limbs)?;
            let inv_limbs_w0 = inv_bn.limbs_w0();
            return Ok(PreparedLevelDivisor {
                div_plan: *div_plan,
                factor,
                factor_limbs_w0,
                form: DivForm::SingleProduct,
                max_quot_limbs,
                inv_limbs: inv_bn.into_limbs(),
                inv_limbs_w0,
                inv_method: Some(method),
                inv_cached: None,
                t_bidi: None,
                q_max_quot_limbs: 0,
                q_inv_limbs: empty_limb_vec(),
                q_inv_limbs_w0: 0,
                q_inv_method: None,
                q_inv_cached: None,
                q_bidi: None,
                p_max_quot_limbs: 0,
                p_inv_limbs: empty_limb_vec(),
                p_inv_limbs_w0: 0,
                p_inv_method: None,
                p_inv_cached: None,
                p_bidi: None,
            });
        }
        method = MulMethod::Ntt(ctx.fallback_ntt_spec(prod_bits * 2 + 64, false));
        unpack_if_l3_fits(&mut method);
    }

    let q_max_quot_limbs = if sample_max_q_limbs > factor.limbs.len() {
        sample_max_q_limbs
            .saturating_sub(factor.limbs.len())
            .saturating_add(2)
            .max(2)
    } else {
        0
    };
    let p_max_quot_limbs = if sample_max_p_limbs > factor.limbs.len() {
        sample_max_p_limbs
            .saturating_sub(factor.limbs.len())
            .saturating_add(2)
            .max(2)
    } else {
        0
    };

    // Evaluate whether half-width bidirectional exact division (`q_lo` Hensel + `q_hi` Barrett)
    // beats full-width SingleProduct for a component of `comp_q_limbs`.
    let eval_bidi = |comp_q_limbs: usize,
                     comp_pw: usize,
                     full_m: &MulMethod|
     -> Option<(usize, usize, usize, MulMethod)> {
        if comp_q_limbs < 256
            || plan.out_of_core
            || !full_m.is_transform_checked()
        {
            return None;
        }
        let m_lo = comp_q_limbs.div_ceil(2);
        let m_hi = comp_q_limbs - m_lo + 1;
        let full_bits = (comp_q_limbs as u64) * 64;
        let half_bits = (m_hi as u64) * 64;
        let (bidi_conc, bidi_pw) = if node_cap <= 1 || comp_pw <= 1 {
            (node_cap.clamp(1, active_w), 1usize)
        } else {
            let c = choose_div_conc_for_bits(
                plan,
                shares,
                cal,
                DivForm::SingleProduct,
                half_bits,
                node_cap,
                div_nodes,
                active_w,
                &conc_cands,
                roomy_run,
            );
            (c, (active_w / c.max(1)).max(1))
        };
        let mut half_m = plan.select_mul_method_amortized(
            half_bits,
            half_bits,
            false,
            false,
            bidi_pw,
            shares,
            cal,
            div_nodes,
        );
        unpack_if_l3_fits(&mut half_m);
        if !half_m.is_transform_checked()
            || matches!(
                half_m,
                MulMethod::SplitHalving { .. } | MulMethod::SplitOuter { .. }
            )
            || matches!(half_m, MulMethod::Ntt(s) if s.out_of_core)
        {
            return None;
        }
        if matches!(half_m, MulMethod::Ntt(s) if s.rows > 1) {
            let need_lo_ram = (node_cap as u64)
                .saturating_mul(m_lo as u64)
                .saturating_mul(8);
            if need_lo_ram > plan.ram_numbers_allocation / 4 {
                return None;
            }
        }
        let full_sec = plan.product_worker_sec_amortized(
            full_bits, full_bits, false, comp_pw.max(1), shares, cal, div_nodes,
        );
        let half_sec = plan.product_worker_sec_amortized(
            half_bits, half_bits, false, bidi_pw, shares, cal, div_nodes,
        );
        let wins = match (full_m, &half_m) {
            (
                MulMethod::Fft { n_complex: nf, .. },
                MulMethod::Fft { n_complex: nh, .. },
            ) => nh.saturating_mul(4) <= *nf,
            (MulMethod::Ntt(sf), MulMethod::Fft { .. }) if sf.rows == 1 => {
                half_sec * 2.0 < full_sec * 0.96
            }
            // The level's nodes share the reciprocal, which costs about five products of half the
            // length more than the half of the inverse that it replaces.
            _ => (full_sec * 0.88 - half_sec * 2.0) * (div_nodes as f64) > half_sec * 5.0,
        };
        if wins {
            Some((m_lo, m_hi, bidi_conc, half_m))
        } else {
            None
        }
    };

    let t_bidi_plan = eval_bidi(max_quot_limbs, t_par_workers.max(1), &method);

    let mut q_full_m: Option<MulMethod> = None;
    let mut q_bidi_plan: Option<(usize, usize, usize, MulMethod)> = None;
    if q_max_quot_limbs >= 16 && q_max_quot_limbs < max_quot_limbs {
        let q_bits = (q_max_quot_limbs as u64) * 64;
        let mut qm = plan.select_mul_method_amortized(
            q_bits,
            q_bits,
            false,
            false,
            q_par_workers.max(1),
            shares,
            cal,
            div_nodes,
        );
        unpack_if_l3_fits(&mut qm);
        if let Some(qb) = eval_bidi(q_max_quot_limbs, q_par_workers.max(1), &qm) {
            let same_as_t = t_bidi_plan
                .as_ref()
                .is_some_and(|tb| tb.3 == qb.3 && tb.1 == qb.1);
            if !same_as_t {
                q_bidi_plan = Some(qb);
            }
        } else if (qm.is_transform_checked()
            && !matches!(qm, MulMethod::SplitHalving { .. } | MulMethod::SplitOuter { .. })
            && (t_bidi_plan.is_some() || qm != method))
            || !qm.is_transform_checked()
        {
            q_full_m = Some(qm);
        }
    }

    let mut p_full_m: Option<MulMethod> = None;
    let mut p_bidi_plan: Option<(usize, usize, usize, MulMethod)> = None;
    if p_max_quot_limbs >= 16 && p_max_quot_limbs < max_quot_limbs {
        let p_bits = (p_max_quot_limbs as u64) * 64;
        let mut pm = plan.select_mul_method_amortized(
            p_bits,
            p_bits,
            false,
            false,
            p_par_workers.max(1),
            shares,
            cal,
            div_nodes,
        );
        unpack_if_l3_fits(&mut pm);
        if let Some(pb) = eval_bidi(p_max_quot_limbs, p_par_workers.max(1), &pm) {
            let same_as_t = t_bidi_plan
                .as_ref()
                .is_some_and(|tb| tb.3 == pb.3 && tb.1 == pb.1);
            let same_as_q = q_bidi_plan
                .as_ref()
                .is_some_and(|qb| qb.3 == pb.3 && qb.1 == pb.1);
            if !same_as_t && !same_as_q {
                p_bidi_plan = Some(pb);
            }
        } else {
            let same_as_t = t_bidi_plan.is_none() && pm == method;
            let same_as_q = q_bidi_plan.is_none() && Some(&pm) == q_full_m.as_ref();
            if (pm.is_transform_checked()
                && !matches!(pm, MulMethod::SplitHalving { .. } | MulMethod::SplitOuter { .. })
                && !same_as_t
                && !same_as_q)
                || (!pm.is_transform_checked() && !same_as_q)
            {
                p_full_m = Some(pm);
            }
        }
    }

    // Out of core, `Q` and `P` get an inverse of their own only where its transform fits beside what
    // the arenas hold, the inverse for `T`, and the products made at the same time. That one is
    // long enough for both of them.
    if plan.out_of_core && (q_full_m.is_some() || p_full_m.is_some()) {
        let (live_now, _, cap_live) = crate::arena::active_arenas_live_and_cap();
        let eff_cap = if cap_live > 0 && cap_live < (usize::MAX as u64) {
            cap_live
        } else {
            shares.usable_ram()
        };
        let with_transform = |m: &MulMethod, limbs: usize| {
            ram_transform_bytes(m).saturating_add((limbs as u64).saturating_mul(8))
        };
        let at_once = (active_w / t_par_workers.max(1)).min(node_cap).max(1) as u64;
        let mut room = eff_cap.saturating_sub(
            live_now
                .saturating_add(block_fixed_bytes(active_w, eff_cap))
                .saturating_add(with_transform(&method, max_quot_limbs).saturating_mul(1 + at_once)),
        );
        for (m, limbs) in [(&mut p_full_m, p_max_quot_limbs), (&mut q_full_m, q_max_quot_limbs)] {
            let own = m.as_ref().map_or(0, |m| with_transform(m, limbs));
            if own > room {
                *m = None;
            } else {
                room -= own;
            }
        }
    }

    // Build `factor^{-1} mod 2^{64 * need_inv_limbs}` only to the largest Hensel length required,
    // and build `R_lo` at most once (smaller components slice its top limbs directly!).
    let need_inv_limbs = [
        if let Some((ml, _, _, _)) = &t_bidi_plan {
            *ml
        } else {
            max_quot_limbs
        },
        if let Some((ml, _, _, _)) = &q_bidi_plan {
            *ml
        } else if q_full_m.is_some() {
            q_max_quot_limbs
        } else {
            0
        },
        if let Some((ml, _, _, _)) = &p_bidi_plan {
            *ml
        } else if p_full_m.is_some() {
            p_max_quot_limbs
        } else {
            0
        },
    ]
    .into_iter()
    .max()
    .unwrap_or(max_quot_limbs)
    .max(2);

    let inv_bn = match known_inv {
        Some(v) => extend_hensel_inverse(ctx, plan, shares, cal, &factor, v, need_inv_limbs)?,
        None => build_hensel_inverse(ctx, plan, shares, cal, &factor, need_inv_limbs)?,
    };
    let inv_limbs_w0 = inv_bn.limbs_w0();

    let max_bidi_m_hi = [
        t_bidi_plan.as_ref().map_or(0, |b| b.1),
        q_bidi_plan.as_ref().map_or(0, |b| b.1),
        p_bidi_plan.as_ref().map_or(0, |b| b.1),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let recip_max: Option<LimbVec> = if max_bidi_m_hi > 0 {
        Some(build_barrett_recip_lo(
            ctx,
            plan,
            shares,
            cal,
            &factor,
            max_bidi_m_hi,
        )?)
    } else {
        None
    };

    let build_bidi_slot = |comp_q_limbs: usize,
                           m_lo: usize,
                           m_hi: usize,
                           conc: usize,
                           half_m: MulMethod|
     -> Result<BidiDivSlot, MulError> {
        let mut inv_lo = slice_to_limb_vec(&inv_bn.limbs[..inv_bn.limbs.len().min(m_lo)]);
        trim_limbs(&mut inv_lo);
        let inv_lo_w0 = compute_limbs_w0_par(ctx.kernels, ctx.sched, &inv_lo, active_w);

        let r_max = recip_max.as_ref().unwrap();
        let drop_lo = max_bidi_m_hi - m_hi;
        let mut recip_lo = if drop_lo < r_max.len() {
            slice_to_limb_vec(&r_max[drop_lo..])
        } else {
            empty_limb_vec()
        };
        trim_limbs(&mut recip_lo);
        let recip_lo_w0 = compute_limbs_w0_par(ctx.kernels, ctx.sched, &recip_lo, active_w);

        let mut build_hm = half_m.clone();
        if let MulMethod::Ntt(ref mut s) = build_hm {
            s.par_workers = active_w;
        }
        let mut inv_lo_cached = ctx.forward_cached_reusable(&build_hm, &inv_lo)?;
        if let (CachedTransform::Ntt(nc), MulMethod::Ntt(orig_s)) = (&mut inv_lo_cached, &half_m) {
            nc.spec.par_workers = orig_s.par_workers;
        }
        let mut recip_lo_cached = ctx.forward_cached_reusable(&build_hm, &recip_lo)?;
        if let (CachedTransform::Ntt(nc), MulMethod::Ntt(orig_s)) = (&mut recip_lo_cached, &half_m)
        {
            nc.spec.par_workers = orig_s.par_workers;
        }
        Ok(BidiDivSlot {
            max_quot_limbs: comp_q_limbs,
            m_lo,
            m_hi,
            conc,
            method: half_m,
            inv_lo_limbs: inv_lo,
            inv_lo_w0,
            inv_lo_cached,
            recip_lo_limbs: recip_lo,
            recip_lo_w0,
            recip_lo_cached,
        })
    };

    let t_bidi = match t_bidi_plan {
        Some((ml, mh, c, hm)) => Some(build_bidi_slot(max_quot_limbs, ml, mh, c, hm)?),
        None => None,
    };
    let q_bidi = match q_bidi_plan {
        Some((ml, mh, c, hm)) => Some(build_bidi_slot(q_max_quot_limbs, ml, mh, c, hm)?),
        None => None,
    };
    let p_bidi = match p_bidi_plan {
        Some((ml, mh, c, hm)) => Some(build_bidi_slot(p_max_quot_limbs, ml, mh, c, hm)?),
        None => None,
    };
    if let Some(rm) = recip_max {
        put_limb_buf(rm);
    }

    let (q_inv_limbs, q_inv_limbs_w0, q_inv_method, q_inv_cached) = if let Some(qm) = q_full_m {
        let q_inv = &inv_bn.limbs[..inv_bn.limbs.len().min(q_max_quot_limbs)];
        let q_inv = shr_limbs_par(q_inv, 0, ctx.sched, active_w);
        let q_w0 = compute_limbs_w0_par(ctx.kernels, ctx.sched, &q_inv, active_w);
        if qm.is_transform_checked() {
            let mut build_qm = qm.clone();
            if let MulMethod::Ntt(ref mut s) = build_qm {
                s.par_workers = active_w;
            }
            let mut qc = ctx.forward_cached_reusable(&build_qm, &q_inv)?;
            if let (CachedTransform::Ntt(nc), MulMethod::Ntt(orig_s)) = (&mut qc, &qm) {
                nc.spec.par_workers = orig_s.par_workers;
            }
            (q_inv, q_w0, Some(qm), Some(qc))
        } else {
            (q_inv, q_w0, Some(qm), None)
        }
    } else {
        (empty_limb_vec(), 0, None, None)
    };

    let (p_inv_limbs, p_inv_limbs_w0, p_inv_method, p_inv_cached) = if let Some(pm) = p_full_m {
        let p_inv = &inv_bn.limbs[..inv_bn.limbs.len().min(p_max_quot_limbs)];
        let p_inv = shr_limbs_par(p_inv, 0, ctx.sched, active_w);
        let p_w0 = compute_limbs_w0_par(ctx.kernels, ctx.sched, &p_inv, active_w);
        if pm.is_transform_checked() {
            let mut build_pm = pm.clone();
            if let MulMethod::Ntt(ref mut s) = build_pm {
                s.par_workers = active_w;
            }
            let mut pc = ctx.forward_cached_reusable(&build_pm, &p_inv)?;
            if let (CachedTransform::Ntt(nc), MulMethod::Ntt(orig_s)) = (&mut pc, &pm) {
                nc.spec.par_workers = orig_s.par_workers;
            }
            (p_inv, p_w0, Some(pm), Some(pc))
        } else {
            (p_inv, p_w0, Some(pm), None)
        }
    } else {
        (empty_limb_vec(), 0, None, None)
    };

    let (inv_method_out, inv_cached_out) = if t_bidi.is_some() {
        (None, None)
    } else {
        let mut build_m = method.clone();
        if let MulMethod::Ntt(ref mut s) = build_m {
            s.par_workers = active_w;
        }
        let mut cached = ctx.forward_cached_reusable(&build_m, &inv_bn.limbs)?;
        if let (CachedTransform::Ntt(nc), MulMethod::Ntt(orig_s)) = (&mut cached, &method) {
            nc.spec.par_workers = orig_s.par_workers;
        }
        (Some(method), Some(cached))
    };

    Ok(PreparedLevelDivisor {
        div_plan: *div_plan,
        factor,
        factor_limbs_w0,
        form: DivForm::SingleProduct,
        max_quot_limbs,
        inv_limbs: inv_bn.into_limbs(),
        inv_limbs_w0,
        inv_method: inv_method_out,
        inv_cached: inv_cached_out,
        t_bidi,
        q_max_quot_limbs,
        q_inv_limbs,
        q_inv_limbs_w0,
        q_inv_method,
        q_inv_cached,
        q_bidi,
        p_max_quot_limbs,
        p_inv_limbs,
        p_inv_limbs_w0,
        p_inv_method,
        p_inv_cached,
        p_bidi,
    })
}

/// Compute the low `l_lo = ceil(q_len / 2)` limbs of `num / factor` via Hensel cached inverse.
#[allow(clippy::too_many_arguments)]
fn bidi_compute_lo(
    ctx: &MulCtx<'_>,
    par_workers: usize,
    point_id: u64,
    num_limbs: &[u64],
    q_len: usize,
    slot: &BidiDivSlot,
) -> Result<LimbVec, MulError> {
    let l_lo = q_len.div_ceil(2);
    let num_low = &num_limbs[..num_limbs.len().min(l_lo)];
    if matches!(slot.method, MulMethod::Fft { .. }) {
        let full_out = num_low.len() + slot.inv_lo_limbs.len() + 2;
        let a_w0 = compute_limbs_w0(ctx.kernels, num_low);
        let exp_w0 = mod61_mul(a_w0, slot.inv_lo_w0);
        let (mut prod, _) = ctx.mul_limbs_with_cached(
            point_id,
            &slot.method,
            num_low,
            &slot.inv_lo_limbs,
            &slot.inv_lo_cached,
            full_out,
            Some(exp_w0),
        )?;
        if prod.len() > l_lo {
            prod.truncate(l_lo);
        }
        Ok(prod)
    } else {
        let mut m_adj = slot.method.clone();
        if let MulMethod::Ntt(ref mut s) = m_adj {
            s.par_workers = par_workers.max(1);
        }
        let (mut prod, _) = ctx.mul_limbs_with_cached(
            point_id,
            &m_adj,
            num_low,
            &slot.inv_lo_limbs,
            &slot.inv_lo_cached,
            l_lo,
            None,
        )?;
        if prod.len() > l_lo {
            prod.truncate(l_lo);
        }
        Ok(prod)
    }
}

/// Compute the high `l_hi = q_len - l_lo` limbs via Barrett cached reciprocal `R_lo`, resolve
/// the `0..=3` rounding offset against exact overlap limb `q_lo[l_lo - 1]`, and stitch `q_limbs`.
#[allow(clippy::too_many_arguments)]
fn bidi_compute_hi_and_stitch(
    ctx: &MulCtx<'_>,
    par_workers: usize,
    point_id: u64,
    num_limbs: &[u64],
    factor_bits: u64,
    q_len: usize,
    slot: &BidiDivSlot,
    q_lo: LimbVec,
) -> Result<LimbVec, MulError> {
    let l_lo = q_len.div_ceil(2);
    let l_hi = q_len - l_lo;
    let ov_exact = if l_lo - 1 < q_lo.len() {
        q_lo[l_lo - 1]
    } else {
        0
    };
    let shift_bits = factor_bits + ((l_lo as u64 - 1) * 64);
    let num_hi = shr_limbs_par(num_limbs, shift_bits, ctx.sched, par_workers.max(1));

    let (prod_hi, base_limb) = if num_hi.is_empty() || slot.recip_lo_limbs.is_empty() {
        (empty_limb_vec(), 0usize)
    } else if matches!(slot.method, MulMethod::Fft { .. }) {
        let full_out = num_hi.len() + slot.recip_lo_limbs.len() + 2;
        let a_w0 = compute_limbs_w0(ctx.kernels, &num_hi);
        let exp_w0 = mod61_mul(a_w0, slot.recip_lo_w0);
        let (p, _) = ctx.mul_limbs_with_cached(
            point_id ^ 0x4000_0000_0000_0000,
            &slot.method,
            &num_hi,
            &slot.recip_lo_limbs,
            &slot.recip_lo_cached,
            full_out,
            Some(exp_w0),
        )?;
        (p, 0usize)
    } else {
        let mut m_adj = slot.method.clone();
        if let MulMethod::Ntt(ref mut s) = m_adj {
            s.par_workers = par_workers.max(1);
        }
        let full_out = num_hi.len() + slot.recip_lo_limbs.len() + 2;
        ctx.mul_limbs_with_cached_hi(
            point_id ^ 0x4000_0000_0000_0000,
            &m_adj,
            &num_hi,
            &slot.recip_lo_limbs,
            &slot.recip_lo_cached,
            full_out,
            slot.m_hi,
        )?
    };

    let rel_hi = slot.m_hi.saturating_sub(base_limb);
    let hi_part: &[u64] = if prod_hi.len() > rel_hi {
        &prod_hi[rel_hi..]
    } else {
        &[]
    };
    let mut est = add_limbs_par(ctx.kernels, &num_hi, hi_part, ctx.sched, par_workers.max(1));
    put_limb_buf(num_hi);
    put_limb_buf(prod_hi);

    let est0 = est.first().copied().unwrap_or(0);
    let delta = ov_exact.wrapping_sub(est0);
    let max_delta = if base_limb > 0 { 4u64 } else { 3u64 };
    if delta > max_delta {
        // Trigger Section 11 mismatch recovery on faulted inputs rather than silently accepting.
        put_limb_buf(est);
        put_limb_buf(q_lo);
        return Ok(empty_limb_vec());
    }
    if delta > 0 {
        if est.is_empty() {
            est.push(delta);
        } else {
            let mut carry = delta;
            for w in &mut est {
                let (s, c) = w.overflowing_add(carry);
                *w = s;
                carry = u64::from(c);
                if carry == 0 {
                    break;
                }
            }
            if carry != 0 {
                est.push(carry);
            }
        }
    }

    let mut q_limbs = take_limb_buf_uninit(q_len);
    unsafe {
        q_limbs.set_len(q_len);
    }
    let lo_copy = q_lo.len().min(l_lo);
    copy_par(ctx.sched, &mut q_limbs[..lo_copy], &q_lo[..lo_copy], par_workers.max(1));
    if lo_copy < l_lo {
        q_limbs[lo_copy..l_lo].fill(0);
    }
    let hi_avail = est.len().saturating_sub(1).min(l_hi);
    if hi_avail > 0 {
        let hi = &mut q_limbs[l_lo..(l_lo + hi_avail)];
        copy_par(ctx.sched, hi, &est[1..(1 + hi_avail)], par_workers.max(1));
    }
    if hi_avail < l_hi {
        q_limbs[(l_lo + hi_avail)..q_len].fill(0);
    }
    put_limb_buf(q_lo);
    put_limb_buf(est);
    trim_limbs(&mut q_limbs);
    Ok(q_limbs)
}

/// Divide `num` exactly by `divisor.factor`, keeping `num.neg` and `num.shift` intact (since
/// `divisor.factor` is odd) and verifying `w0(factor) * w0(quot) == w0(num)` (Section 11).
pub fn divide_bignum_exact(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    par_workers: usize,
    point_id: u64,
    num: &mut BigNum,
    divisor: &PreparedLevelDivisor,
) -> Result<BigNum, MulError> {
    divide_bignum_exact_with_bidi_lo(
        ctx,
        plan,
        shares,
        cal,
        par_workers,
        point_id,
        num,
        divisor,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn divide_bignum_exact_with_bidi_lo(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    par_workers: usize,
    point_id: u64,
    num: &mut BigNum,
    divisor: &PreparedLevelDivisor,
    precomputed_bidi_lo: Option<(&BidiDivSlot, LimbVec)>,
) -> Result<BigNum, MulError> {
    if num.is_zero() || (divisor.factor.limbs.len() == 1 && divisor.factor.limbs[0] == 1) {
        if let Some((_, lo)) = precomputed_bidi_lo {
            put_limb_buf(lo);
        }
        return Ok(num.clone());
    }

    let num_limbs_w0 = num.limbs_w0();
    let q_len = num
        .limbs
        .len()
        .saturating_sub(divisor.factor.limbs.len())
        .saturating_add(1)
        .max(1);

    let (mut q_limbs, cached_q_w0) = if let Some((slot, q_lo)) = precomputed_bidi_lo {
        let q_vec = bidi_compute_hi_and_stitch(
            ctx,
            par_workers,
            point_id,
            &num.limbs,
            divisor.factor.body_bits(),
            q_len,
            slot,
            q_lo,
        )?;
        (q_vec, None)
    } else {
        match divisor.form {
            DivForm::SequentialHensel => (
                div_exact_hensel_seq(ctx.kernels, &num.limbs, &divisor.factor.limbs),
                None,
            ),
            DivForm::SingleProduct => {
                let low_len = num.limbs.len().min(q_len);
                let num_low = &num.limbs[..low_len];
                let inv_len = divisor.inv_limbs.len().min(q_len);
                let inv_low = &divisor.inv_limbs[..inv_len];
                let mul_low_uncached =
                    |m: &MulMethod, rhs_low: &[u64]| -> Result<LimbVec, MulError> {
                        if ctx.fault_hook.is_none() {
                            match m {
                                MulMethod::Basecase => {
                                    let cap = num_low.len() + rhs_low.len() + 1;
                                    let mut prod = crate::limb::take_limb_buf_zeroed(cap);
                                    let plen = mul_limbs_karatsuba_into(
                                        ctx.kernels,
                                        &mut prod,
                                        num_low,
                                        rhs_low,
                                        num_low.len().max(rhs_low.len()).max(4),
                                    );
                                    prod.truncate(plen.min(q_len));
                                    trim_limbs(&mut prod);
                                    return Ok(prod);
                                }
                                MulMethod::Karatsuba { basecase_cutoff } => {
                                    let cap = num_low.len() + rhs_low.len() + 1;
                                    let mut prod = crate::limb::take_limb_buf_zeroed(cap);
                                    let plen = mul_limbs_karatsuba_into(
                                        ctx.kernels,
                                        &mut prod,
                                        num_low,
                                        rhs_low,
                                        *basecase_cutoff,
                                    );
                                    prod.truncate(plen.min(q_len));
                                    trim_limbs(&mut prod);
                                    return Ok(prod);
                                }
                                _ => {}
                            }
                        }
                        let mut a = BigNum::from_limbs(num_low.to_vec(), false, 0, ctx.kernels);
                        let mut b = BigNum::from_limbs(rhs_low.to_vec(), false, 0, ctx.kernels);
                        let mut prod = ctx.mul_whole(point_id, m, &mut a, &mut b)?.into_limbs();
                        if prod.len() > q_len {
                            prod.truncate(q_len);
                        }
                        trim_limbs(&mut prod);
                        Ok(prod)
                    };
                let mul_cached_quot = |m: &MulMethod,
                                       inv_slice: &[u64],
                                       inv_w0: u64,
                                       cached: &CachedTransform|
                 -> Result<(LimbVec, Option<u64>), MulError> {
                    // Section 11: only exact methods (`NTT`, limb) may make part of a product; an
                    // `Fft` cached-inverse product is made whole, checked against `w0`, and sliced.
                    if matches!(m, MulMethod::Fft { .. }) {
                        let full_out = num_low.len() + inv_slice.len() + 2;
                        let a_w0 = compute_limbs_w0(ctx.kernels, num_low);
                        let exp_w0 = mod61_mul(a_w0, inv_w0);
                        let (mut prod, _) = ctx.mul_limbs_with_cached(
                            point_id,
                            m,
                            num_low,
                            inv_slice,
                            cached,
                            full_out,
                            Some(exp_w0),
                        )?;
                        if prod.len() > q_len {
                            prod.truncate(q_len);
                        }
                        trim_limbs(&mut prod);
                        Ok((prod, None))
                    } else {
                        let mut m_adj = m.clone();
                        if let MulMethod::Ntt(ref mut s) = m_adj {
                            s.par_workers = par_workers.max(1);
                        }
                        let (mut prod, w0) = ctx.mul_limbs_with_cached(
                            point_id,
                            &m_adj,
                            num_low,
                            inv_slice,
                            cached,
                            q_len,
                            None,
                        )?;
                        trim_limbs(&mut prod);
                        Ok((prod, Some(w0)))
                    }
                };
                let run_bidi = |slot: &BidiDivSlot| -> Result<(LimbVec, Option<u64>), MulError> {
                    if q_len < 8 {
                        return Ok((
                            div_exact_hensel_seq(ctx.kernels, &num.limbs, &divisor.factor.limbs),
                            None,
                        ));
                    }
                    let q_lo =
                        bidi_compute_lo(ctx, par_workers, point_id, &num.limbs, q_len, slot)?;
                    let q_vec = bidi_compute_hi_and_stitch(
                        ctx,
                        par_workers,
                        point_id,
                        &num.limbs,
                        divisor.factor.body_bits(),
                        q_len,
                        slot,
                        q_lo,
                    )?;
                    Ok((q_vec, None))
                };
                if divisor.p_max_quot_limbs > 0
                    && q_len <= divisor.p_max_quot_limbs
                    && (divisor.p_inv_method.is_some() || divisor.p_bidi.is_some())
                {
                    if let Some(pb) = &divisor.p_bidi {
                        run_bidi(pb)?
                    } else {
                        let pm = divisor.p_inv_method.as_ref().unwrap();
                        if let Some(pc) = &divisor.p_inv_cached {
                            mul_cached_quot(pm, &divisor.p_inv_limbs, divisor.p_inv_limbs_w0, pc)?
                        } else {
                            let p_inv_low =
                                &divisor.p_inv_limbs[..divisor.p_inv_limbs.len().min(q_len)];
                            (mul_low_uncached(pm, p_inv_low)?, None)
                        }
                    }
                } else if divisor.q_max_quot_limbs > 0
                    && q_len <= divisor.q_max_quot_limbs
                    && (divisor.q_inv_method.is_some() || divisor.q_bidi.is_some())
                {
                    if let Some(qb) = &divisor.q_bidi {
                        run_bidi(qb)?
                    } else {
                        let qm = divisor.q_inv_method.as_ref().unwrap();
                        if let Some(qc) = &divisor.q_inv_cached {
                            mul_cached_quot(qm, &divisor.q_inv_limbs, divisor.q_inv_limbs_w0, qc)?
                        } else {
                            let q_inv_low =
                                &divisor.q_inv_limbs[..divisor.q_inv_limbs.len().min(q_len)];
                            (mul_low_uncached(qm, q_inv_low)?, None)
                        }
                    }
                } else if q_len * 2 <= divisor.max_quot_limbs
                    && q_len >= 16
                    && divisor.inv_limbs.len() >= q_len
                {
                    let sub_bits = (q_len as u64) * 64;
                    let sub_m = plan.select_mul_method(
                        sub_bits,
                        sub_bits,
                        false,
                        false,
                        par_workers.max(1),
                        shares,
                        cal,
                    );
                    (mul_low_uncached(&sub_m, inv_low)?, None)
                } else if q_len <= divisor.max_quot_limbs {
                    if let Some(tb) = &divisor.t_bidi {
                        run_bidi(tb)?
                    } else if let (Some(m), Some(cached)) =
                        (&divisor.inv_method, &divisor.inv_cached)
                    {
                        mul_cached_quot(m, &divisor.inv_limbs, divisor.inv_limbs_w0, cached)?
                    } else if let Some(m) = &divisor.inv_method {
                        (mul_low_uncached(m, inv_low)?, None)
                    } else {
                        (
                            div_exact_hensel_seq(ctx.kernels, &num.limbs, &divisor.factor.limbs),
                            None,
                        )
                    }
                } else {
                    (
                        div_exact_hensel_seq(ctx.kernels, &num.limbs, &divisor.factor.limbs),
                        None,
                    )
                }
            }
        }
    };

    let q_lw0 = cached_q_w0
        .unwrap_or_else(|| compute_limbs_w0_par(ctx.kernels, ctx.sched, &q_limbs, par_workers.max(1)));
    if mod61_mul(divisor.factor_limbs_w0, q_lw0) != num_limbs_w0 {
        // Section 11: re-verify `num` at rest before climbing any rung!
        if !num.verify_at_rest(ctx.kernels, ctx.telemetry) {
            ctx.telemetry
                .record_failure(crate::par::current_core_id(), 0, None);
            return Err(MulError::NeedRollback(point_id));
        }
        let fresh_num_lw0 = num.limbs_w0();
        let recomputed_qw0 = compute_limbs_w0(ctx.kernels, &q_limbs);
        if mod61_mul(divisor.factor_limbs_w0, recomputed_qw0) == fresh_num_lw0 {
            ctx.telemetry
                .record_correction(crate::par::current_core_id(), 0, None);
            let neg = num.neg;
            let shift = num.shift;
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut num.limbs));
            return Ok(BigNum::from_limbs_with_w0(q_limbs, neg, shift, recomputed_qw0));
        }

        // Rung 1: attempt single-limb in-place quotient correction via `(w0, w1, w2)` when
        // `divisor.factor` still agrees with its own check word.
        let mut factor_ok = divisor.factor.chk.c0 == divisor.factor.chk.c1
            && compute_limbs_w0(ctx.kernels, &divisor.factor.limbs) == divisor.factor_limbs_w0;
        let rung1 = if factor_ok {
            ctx.ladder.claim_rung(point_id, Rung::Correct)
        } else {
            Rung::MakeAgain
        };
        if factor_ok && rung1 == Rung::Correct {
            let num3 = compute_limbs_all3(ctx.kernels, &num.limbs);
            let fac3 = compute_limbs_all3(ctx.kernels, &divisor.factor.limbs);
            if fac3[0] != 0 && fac3[1] != 0 && fac3[2] != 0 {
                let p1 = PRIME_LOC1 as f64;
                let p2 = PRIME_LOC2 as f64;
                let inv0 = mod_pow_u64(fac3[0], MOD_W0 - 2, MOD_W0);
                let inv1 = mod_pow_u64(fac3[1], PRIME_LOC1 - 2, PRIME_LOC1) as f64;
                let inv2 = mod_pow_u64(fac3[2], PRIME_LOC2 - 2, PRIME_LOC2) as f64;
                let exp3 = [
                    mod61_mul(num3[0], inv0),
                    fma_mul_mod(num3[1] as f64, inv1, p1, 1.0 / p1) as u64,
                    fma_mul_mod(num3[2] as f64, inv2, p2, 1.0 / p2) as u64,
                ];
                if q_limbs.len() < q_len {
                    q_limbs.resize(q_len, 0);
                }
                let act3 = compute_limbs_all3(ctx.kernels, &q_limbs);
                if let CorrectionOutcome::Corrected { limb_index } =
                    try_correct_single_limb(&mut q_limbs, act3, exp3)
                {
                    let page_addr = (&q_limbs[limb_index] as *const u64 as usize) & !4095usize;
                    ctx.telemetry
                        .record_correction(crate::par::current_core_id(), page_addr, None);
                    trim_limbs(&mut q_limbs);
                    let fixed_w0 = compute_limbs_w0(ctx.kernels, &q_limbs);
                    let neg = num.neg;
                    let shift = num.shift;
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut num.limbs));
                    return Ok(BigNum::from_limbs_with_w0(q_limbs, neg, shift, fixed_w0));
                }
            }
        }
        let _ = &mut factor_ok;

        // Rung 2 (Section 11: "where it fails, the factor and its inverse are made again first",
        // once with active kernels and then with reference kernels).
        for retry_step in 0..2u32 {
            let rung = ctx.ladder.claim_rung(point_id, Rung::MakeAgain);
            match rung {
                Rung::Correct | Rung::MakeAgain => {
                    let page = if divisor.factor.limbs.is_empty() {
                        0
                    } else {
                        (divisor.factor.limbs.as_ptr() as usize) & !4095usize
                    };
                    ctx.telemetry
                        .record_retry(crate::par::current_core_id(), page, None);
                    let ref_k_storage = (retry_step > 0).then(Kernels::reference_only);
                    let use_k = ref_k_storage.as_ref().unwrap_or(ctx.kernels);
                    let retry_ctx = MulCtx {
                        kernels: use_k,
                        fft_cache: ctx.fft_cache,
                        ntt_cache: ctx.ntt_cache,
                        sched: ctx.sched,
                        store: ctx.store,
                        ladder: ctx.ladder,
                        telemetry: ctx.telemetry,
                        planner: ctx.planner,
                        fft_err_bound: ctx.fft_err_bound,
                        fault_hook: None,
                    };
                    let dummy_sieve = AtomicU64::new(0);
                    let dp = divisor.div_plan;
                    let fresh_primes =
                        segmented_primes_up_to(dp.block_terms, shares.min_l1_share, &dummy_sieve);
                    let l_prev = if dp.prev_div_level == 0 {
                        0
                    } else {
                        plan.leaf_len.saturating_mul(1u64 << dp.prev_div_level)
                    };
                    let span_m = dp.level - dp.prev_div_level;
                    let fresh_factor = build_level_factor(
                        &retry_ctx,
                        plan,
                        shares,
                        cal,
                        &fresh_primes,
                        dp.block_terms,
                        l_prev,
                        span_m,
                    )?;
                    let fresh_fac_w0 = compute_limbs_w0(use_k, &fresh_factor.limbs);
                    let mut retry_q = if dp.form == DivForm::SingleProduct && q_len >= 4 {
                        let fresh_inv = build_hensel_inverse(
                            &retry_ctx,
                            plan,
                            shares,
                            cal,
                            &fresh_factor,
                            q_len.max(2),
                        )?;
                        let low_n = num.limbs.len().min(q_len);
                        let inv_n = fresh_inv.limbs.len().min(q_len);
                        let mut ba =
                            BigNum::from_limbs(num.limbs[..low_n].to_vec(), false, 0, use_k);
                        let mut bb =
                            BigNum::from_limbs(fresh_inv.limbs[..inv_n].to_vec(), false, 0, use_k);
                        let bits = (q_len as u64) * 64;
                        let m = MulMethod::Ntt(retry_ctx.fallback_ntt_spec(bits * 2 + 64, false));
                        let mut p = retry_ctx.mul_whole(point_id, &m, &mut ba, &mut bb)?.into_limbs();
                        if p.len() > q_len {
                            p.truncate(q_len);
                        }
                        trim_limbs(&mut p);
                        p
                    } else {
                        div_exact_hensel_seq(use_k, &num.limbs, &fresh_factor.limbs)
                    };
                    trim_limbs(&mut retry_q);
                    let retry_w0 = compute_limbs_w0(use_k, &retry_q);
                    if mod61_mul(fresh_fac_w0, retry_w0) == fresh_num_lw0 {
                        let neg = num.neg;
                        let shift = num.shift;
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut num.limbs));
                        return Ok(BigNum::from_limbs_with_w0(retry_q, neg, shift, retry_w0));
                    }
                }
                Rung::GoBack => {
                    ctx.telemetry
                        .record_failure(crate::par::current_core_id(), 0, None);
                    return Err(MulError::NeedRollback(point_id));
                }
                Rung::Stop => {
                    ctx.telemetry
                        .record_failure(crate::par::current_core_id(), 0, None);
                    return Err(MulError::FatalStop(
                        "Quotient check failed across all ladder rungs".to_string(),
                    ));
                }
            }
        }
        return Err(MulError::NeedRollback(point_id));
    }

    let _ = mod61_sub(0, 0);
    let neg = num.neg;
    let shift = num.shift;
    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut num.limbs));
    Ok(BigNum::from_limbs_with_w0(q_limbs, neg, shift, q_lw0))
}

/// Merge two adjacent `BlockTriple`s at `(level, node_idx)` using the plan's chosen merge form
/// (`MergeForm::Separate` vs `MergeForm::Fused`), skipping `P` on the rightmost node!
/// The transform method in which a pair of products `x * b` and `y * b` shares the forward
/// transform of `b` although the two would take different grids by themselves: the method of
/// the larger product, in which both are made with five transforms against three and three,
/// where that is the cheaper way; `None` where it is not, or the method is not a transform.
/// Such a pair was measured at 1.66 to 2.08 products of the larger (the price check, form 2),
/// not the five thirds its transforms count for.
fn shared_method_of_unequal_pair(
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    pw: usize,
    b_bits: u64,
    x_bits: u64,
    y_bits: u64,
) -> Option<MulMethod> {
    let big_bits = x_bits.max(y_bits);
    let small_bits = x_bits.min(y_bits);
    let m = plan.select_mul_method(big_bits, b_bits, false, false, pw, shares, cal);
    if !matches!(m, MulMethod::Ntt(_) | MulMethod::Fft { .. }) {
        return None;
    }
    let m_small = plan.select_mul_method(small_bits, b_bits, false, false, pw, shares, cal);
    let factor = crate::plan::pair_shared_cost_factor(&m, &m_small);
    let big = plan.product_worker_sec(big_bits, b_bits, false, pw, shares, cal);
    let small = plan.product_worker_sec(small_bits, b_bits, false, pw, shares, cal);
    (factor * big < big + small).then_some(m)
}

type DeferredProduct = (u64, BigNum, BigNum);

/// Before `P1 * T2` is made: ask that its buffer have the room for `T = Q2 * T1 + P1 * T2`.
/// The sum is then made where that product lies (`add_bignum_into_par`), in the limbs the node
/// has written last, and no third buffer of the size of `T` is brought in from memory for it.
fn ask_room_for_t(qt1: &BigNum, p1: &BigNum, t2: &BigNum) -> crate::limb::RoomAsked {
    let pt_limbs = p1.limbs.len() + t2.limbs.len();
    crate::limb::RoomAsked::new(pt_limbs, crate::limb::sum_room(qt1, pt_limbs + 2))
}

fn merge_pair(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    level: u32,
    node_idx: u64,
    is_rightmost: bool,
    par_workers: usize,
    left: BlockTriple,
    right: BlockTriple,
) -> Result<BlockTriple, MulError> {
    merge_pair_inner(
        ctx,
        plan,
        shares,
        cal,
        level,
        node_idx,
        is_rightmost,
        par_workers,
        None,
        false,
        None,
        left,
        right,
    )
    .map(|(tr, _)| tr)
}

#[inline]
fn same_transform_footprint(m1: &MulMethod, m2: &MulMethod) -> bool {
    match (m1, m2) {
        (MulMethod::Fft { n_complex: n1, .. }, MulMethod::Fft { n_complex: n2, .. }) => n1 == n2,
        (MulMethod::Ntt(s1), MulMethod::Ntt(s2)) => {
            s1.n == s2.n
                && s1.k_primes == s2.k_primes
                && s1.negacyclic == s2.negacyclic
                && s1.extra_sweeps == s2.extra_sweeps
                && s1.out_of_core == s2.out_of_core
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_pair_inner(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    level: u32,
    node_idx: u64,
    is_rightmost: bool,
    par_workers: usize,
    rem_merges: Option<(&AtomicUsize, usize)>,
    defer_p: bool,
    ext_lp: Option<&BigNum>,
    mut left: BlockTriple,
    mut right: BlockTriple,
) -> Result<(BlockTriple, Option<DeferredProduct>), MulError> {
    let base_pid = 0x1000_0000u64 | ((level as u64) << 40) | (node_idx << 4);
    let child_factor_lv = left.factor_removed_level.min(right.factor_removed_level);
    let pw = par_workers.max(1);
    let cur_pw = |base_pw: usize| -> usize {
        if let Some((rem_ctr, conc_cap)) = rem_merges {
            let live = rem_ctr.load(Ordering::Acquire).min(conc_cap).max(1);
            (shares.active_workers.max(1) / live).max(base_pw)
        } else {
            base_pw
        }
    };

    if pw == 1
        && ctx.fault_hook.is_none()
        && plan.overrides.force_merge_form.is_none()
        && plan.overrides.split_override == SplitFormOverride::Auto
        && left.t.shift == 0
        && right.t.shift == 0
        && left.p.shift == 0
        && right.p.shift == 0
        && !left.q.is_zero()
        && !right.q.is_zero()
        && !left.p.is_zero()
        && (is_rightmost || !right.p.is_zero())
    {
        let fft_allocation = (shares.min_l2_share / 8)
            .max(16 * 1024)
            .min((plan.ram_transform_allocation / 3).max(16 * 1024));
        let row_stream_cap = if cal.mul_base_rows_max < (cal.basecase_max_limbs as u64) {
            cal.mul_base_rows_max as usize
        } else {
            0
        };
        let quick_small_or_fft_method =
            |a: &BigNum, b: &BigNum, fft_opt: Option<(usize, u32)>| -> Option<MulMethod> {
                let min_l = a.limbs.len().min(b.limbs.len());
                let max_l = a.limbs.len().max(b.limbs.len());
                if max_l <= cal.basecase_max_limbs
                    || min_l <= row_stream_cap
                    || (min_l <= cal.basecase_max_limbs && max_l <= cal.basecase_max_limbs * 2)
                {
                    Some(MulMethod::Basecase)
                } else if max_l <= cal.karatsuba_max_limbs {
                    Some(MulMethod::Karatsuba {
                        basecase_cutoff: cal.basecase_max_limbs,
                    })
                } else {
                    fft_opt.map(|(n_complex, coeff_bits)| MulMethod::Fft {
                        n_complex,
                        coeff_bits,
                    })
                }
            };
        if left.t.limbs.len() <= cal.karatsuba_max_limbs
            || right.t.limbs.len() <= cal.karatsuba_max_limbs
        {
            let qt_fft = crate::fft::choose_fft_params(
                right.q.body_bits() + left.t.body_bits() + 64,
                false,
                fft_allocation,
            );
            let qq_fft = crate::fft::choose_fft_params(
                left.q.body_bits() + right.q.body_bits() + 64,
                false,
                fft_allocation,
            );
            let pt_fft = crate::fft::choose_fft_params(
                left.p.body_bits() + right.t.body_bits() + 64,
                false,
                fft_allocation,
            );
            if let (Some(qt_m), Some(qq_m), Some(pt_m)) = (
                quick_small_or_fft_method(&right.q, &left.t, qt_fft),
                quick_small_or_fft_method(&left.q, &right.q, qq_fft),
                quick_small_or_fft_method(&left.p, &right.t, pt_fft),
            ) && !matches!(qt_m, MulMethod::Fft { .. })
                && !matches!(pt_m, MulMethod::Fft { .. })
            {
                let qt_bn = ctx.mul_whole(base_pid, &qt_m, &mut right.q, &mut left.t)?;
                let q_bn = ctx.mul_whole(base_pid + 1, &qq_m, &mut left.q, &mut right.q)?;
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                let pt_bn = ctx.mul_whole(base_pid + 2, &pt_m, &mut left.p, &mut right.t)?;
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.t.limbs));
                let p_bn = if is_rightmost {
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                    BigNum::zero()
                } else {
                    let pp_fft = crate::fft::choose_fft_params(
                        left.p.body_bits() + right.p.body_bits() + 64,
                        false,
                        fft_allocation,
                    );
                    let pp_m = quick_small_or_fft_method(&left.p, &right.p, pp_fft)
                        .unwrap_or_else(|| {
                            plan.select_mul_method(
                                left.p.body_bits(),
                                right.p.body_bits(),
                                false,
                                false,
                                1,
                                shares,
                                cal,
                            )
                        });
                    ctx.mul_whole(base_pid + 3, &pp_m, &mut left.p, &mut right.p)?
                };
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                let t_bn = crate::limb::add_bignum(ctx.kernels, &qt_bn, &pt_bn);
                crate::limb::put_limb_buf(qt_bn.into_limbs());
                crate::limb::put_limb_buf(pt_bn.into_limbs());
                return Ok((
                    BlockTriple {
                        p: p_bn,
                        q: q_bn,
                        t: t_bn,
                        factor_removed_level: child_factor_lv,
                    },
                    None,
                ));
            }
        }
        let fused_bits =
            (right.q.total_bits() + left.t.body_bits()).max(left.p.body_bits() + right.t.body_bits());
        let unshifted_bits = (right.q.body_bits() + left.t.body_bits())
            .max(left.p.body_bits() + right.t.body_bits());
        let nf_opt =
            crate::fft::choose_fft_params(fused_bits + 64, true, fft_allocation);
        let ns_opt =
            crate::fft::choose_fft_params(unshifted_bits + 64, false, fft_allocation);
        let p_out_bits = ((left.p.limbs.len() + right.p.limbs.len()) as u64) * 64;
        let np_opt = (!is_rightmost
            && left.p.limbs.len().min(right.p.limbs.len()) >= 24)
            .then(|| crate::fft::choose_fft_params(p_out_bits + 64, false, fft_allocation))
            .flatten();
        let pt_max_b = right.t.body_bits().max(right.p.body_bits()) + left.p.body_bits();
        let n_pt_opt = (!is_rightmost)
            .then(|| crate::fft::choose_fft_params(pt_max_b + 64, false, fft_allocation))
            .flatten();
        if let Some((nf, cbf)) = nf_opt
            && ns_opt.is_some_and(|(ns, _)| nf == ns)
            && (is_rightmost || n_pt_opt.is_none_or(|(n_pt, _)| n_pt >= nf))
        {
            let f_cap_bits = (2 * (nf as u64)) * (cbf as u64);
            let q_out_bits =
                ((left.q.limbs.len() + right.q.limbs.len()) as u64) * 64 + right.q.shift + 64;
            let q_odd_bits = left.q.body_bits() + right.q.body_bits();
            let nq_opt =
                crate::fft::choose_fft_params(q_odd_bits + 64, false, fft_allocation);
            let fuse_q = q_out_bits <= f_cap_bits
                && left.q.limbs.len().max(right.q.limbs.len()) > cal.basecase_max_limbs
                && left.q.limbs.len().min(right.q.limbs.len())
                    >= (cal.basecase_max_limbs / 2).max(16)
                && nq_opt.is_some_and(|(nq, _)| nf <= nq);
            let fuse_p = !is_rightmost
                && p_out_bits <= f_cap_bits
                && left.p.limbs.len().max(right.p.limbs.len()) > cal.basecase_max_limbs
                && np_opt.is_some_and(|(np, _)| nf <= np);
            let fm = MulMethod::Fft {
                n_complex: nf,
                coeff_bits: cbf,
            };
            if let Some((t_bn, q_opt, p_opt)) = ctx.try_ntt_fused_merge_triple(
                &fm,
                1,
                plan.ram_transform_allocation,
                &left.p,
                &left.q,
                &left.t,
                &right.p,
                &right.q,
                &right.t,
                fuse_q,
                fuse_p,
            ) {
                let q_bn = match q_opt {
                    Some(qb) => qb,
                    None => {
                        let qm = quick_small_or_fft_method(&left.q, &right.q, nq_opt)
                            .unwrap_or_else(|| {
                                plan.select_mul_method(
                                    left.q.body_bits(),
                                    right.q.body_bits(),
                                    false,
                                    false,
                                    1,
                                    shares,
                                    cal,
                                )
                            });
                        ctx.mul_whole(base_pid + 1, &qm, &mut left.q, &mut right.q)?
                    }
                };
                let p_bn = if is_rightmost {
                    BigNum::zero()
                } else {
                    match p_opt {
                        Some(pb) => pb,
                        None => {
                            let pm = quick_small_or_fft_method(&left.p, &right.p, np_opt)
                                .unwrap_or_else(|| {
                                    plan.select_mul_method(
                                        left.p.body_bits(),
                                        right.p.body_bits(),
                                        false,
                                        false,
                                        1,
                                        shares,
                                        cal,
                                    )
                                });
                            ctx.mul_whole(base_pid + 3, &pm, &mut left.p, &mut right.p)?
                        }
                    }
                };
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.t.limbs));
                return Ok((
                    BlockTriple {
                        p: p_bn,
                        q: q_bn,
                        t: t_bn,
                        factor_removed_level: child_factor_lv,
                    },
                    None,
                ));
            }
        } else if ns_opt.is_some() && !is_rightmost {
            let qt_max_b = left.t.body_bits().max(left.q.body_bits()) + right.q.body_bits();
            let pt_max_b = right.t.body_bits().max(right.p.body_bits()) + left.p.body_bits();
            if let (Some((n_qt, cb_qt)), Some((n_pt, cb_pt))) = (
                crate::fft::choose_fft_params(qt_max_b + 64, false, fft_allocation),
                crate::fft::choose_fft_params(pt_max_b + 64, false, fft_allocation),
            ) {
                let m_qt = MulMethod::Fft {
                    n_complex: n_qt,
                    coeff_bits: cb_qt,
                };
                let m_pt = MulMethod::Fft {
                    n_complex: n_pt,
                    coeff_bits: cb_pt,
                };
                if let Some((qt_bn, q_bn)) = ctx.try_mul_pair_shared_b(
                    &m_qt,
                    1,
                    plan.ram_transform_allocation,
                    &left.t,
                    &left.q,
                    &right.q,
                ) {
                    let room_for_t = ask_room_for_t(&qt_bn, &left.p, &right.t);
                    if np_opt.is_some_and(|(np, _)| n_pt <= np) {
                        let pt_and_p = ctx.try_mul_pair_shared_b(
                            &m_pt,
                            1,
                            plan.ram_transform_allocation,
                            &right.t,
                            &right.p,
                            &left.p,
                        );
                        drop(room_for_t);
                        if let Some((pt_bn, p_bn)) = pt_and_p {
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.t.limbs));
                            let t_bn =
                                add_bignum_into_par(ctx.kernels, &qt_bn, pt_bn, ctx.sched, 1);
                            crate::limb::put_limb_buf(qt_bn.into_limbs());
                            return Ok((
                                BlockTriple {
                                    p: p_bn,
                                    q: q_bn,
                                    t: t_bn,
                                    factor_removed_level: child_factor_lv,
                                },
                                None,
                            ));
                        }
                    } else {
                        let pt_m = quick_small_or_fft_method(&left.p, &right.t, Some((n_pt, cb_pt)))
                            .unwrap_or(m_pt);
                        let pt_bn =
                            ctx.mul_whole(base_pid + 2, &pt_m, &mut left.p, &mut right.t)?;
                        let pm = quick_small_or_fft_method(&left.p, &right.p, np_opt)
                            .unwrap_or_else(|| {
                                plan.select_mul_method(
                                    left.p.body_bits(),
                                    right.p.body_bits(),
                                    false,
                                    false,
                                    1,
                                    shares,
                                    cal,
                                )
                            });
                        drop(room_for_t);
                        let p_bn =
                            ctx.mul_whole(base_pid + 3, &pm, &mut left.p, &mut right.p)?;
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.t.limbs));
                        let t_bn = add_bignum_into_par(ctx.kernels, &qt_bn, pt_bn, ctx.sched, 1);
                        crate::limb::put_limb_buf(qt_bn.into_limbs());
                        return Ok((
                            BlockTriple {
                                p: p_bn,
                                q: q_bn,
                                t: t_bn,
                                factor_removed_level: child_factor_lv,
                            },
                            None,
                        ));
                    }
                }
            }
        }
    }

    let p1_body_bits = ext_lp.map_or_else(|| left.p.body_bits(), BigNum::body_bits);
    // A merge whose two P were lent out for a stolen `P1 * P2` takes the separate form, the only
    // one that reads the lent `P1`: the lending was decided on that form, with the sizes of both
    // P. Here the right P is gone (it counts 0 bits), and a second choice made without it could
    // fall on the fused form, which would then multiply by the empty `P1` left in the node and
    // give a `T` without its `P1 * T2`, every check word in order.
    let form = if ext_lp.is_some() {
        MergeForm::Separate
    } else {
        plan.select_merge_form_node(
            left.q.body_bits(),
            right.q.body_bits(),
            right.q.shift,
            left.t.body_bits(),
            p1_body_bits,
            right.t.body_bits(),
            right.p.body_bits(),
            is_rightmost,
            pw,
            shares,
            cal,
        )
    };

    let conc_div = rem_merges.map_or(1u64, |(_, c)| c.max(1) as u64);
    let base_node_tf_allocation = if plan.out_of_core {
        (plan.ram_transform_allocation / 4).saturating_mul(3) / conc_div
    } else {
        plan.ram_transform_allocation
    };
    let node_tf_allocation = if plan.out_of_core
        && rem_merges.is_none()
        && shares.total_ram >= 768 * 1024 * 1024
    {
        let (live_now, _, cap_live) = crate::arena::active_arenas_live_and_cap();
        let eff_cap = if cap_live > 0 && cap_live < (usize::MAX as u64) {
            cap_live
        } else {
            shares.usable_ram()
        };
        let fixed_oh = ((shares.active_workers.max(1) as u64) * 6 * 1024 * 1024)
            .clamp(48 * 1024 * 1024, 128 * 1024 * 1024)
            .min(eff_cap / 3);
        let live_pair_b = ((left.p.limbs.len()
            + left.q.limbs.len()
            + left.t.limbs.len()
            + right.p.limbs.len()
            + right.q.limbs.len()
            + right.t.limbs.len()) as u64)
            .saturating_mul(8);
        let est_out_b = live_pair_b.saturating_mul(5) / 4;
        eff_cap
            .saturating_sub(live_now.saturating_add(fixed_oh).saturating_add(est_out_b))
            .min(base_node_tf_allocation)
    } else {
        base_node_tf_allocation
    };
    // The fused form, its method, and its allocation for transforms, unless that has no room for
    // them: then the products are made one after the other, whatever the time.
    let fused = (form == MergeForm::Fused).then(|| {
        let full_q2_bits = right.q.total_bits();
        let t1_bits = left.t.total_bits();
        let p1_bits = left.p.total_bits();
        let t2_bits = right.t.total_bits();
        let fused_bits = (full_q2_bits + t1_bits).max(p1_bits + t2_bits);
        let max_op_bits = full_q2_bits.max(t1_bits).max(p1_bits).max(t2_bits);
        let other_op_bits = fused_bits.saturating_sub(max_op_bits);
        let fused_method = plan.select_mul_method(
            max_op_bits,
            other_op_bits,
            true,
            false,
            pw,
            shares,
            cal,
        );
        let is_root_node = is_rightmost
            && ((left.t.limbs.len() + right.t.limbs.len()) as u64).saturating_mul(64)
                >= plan.target_frac_bits;
        let live_root_bytes = ((left.p.limbs.len()
            + left.q.limbs.len()
            + left.t.limbs.len()
            + right.p.limbs.len()
            + right.q.limbs.len()
            + right.t.limbs.len()) as u64)
            .saturating_mul(8);
        let merge_tf_allocation = if is_root_node && !plan.out_of_core {
            shares
                .usable_ram()
                .saturating_sub(live_root_bytes)
                .max(plan.ram_transform_allocation)
        } else if plan.out_of_core
            && rem_merges.is_none()
            && shares.total_ram >= 768 * 1024 * 1024
        {
            let (live_now, _, cap_live) = crate::arena::active_arenas_live_and_cap();
            let eff_cap = if cap_live > 0 && cap_live < (usize::MAX as u64) {
                cap_live
            } else {
                shares.usable_ram()
            };
            let fixed_oh = ((shares.active_workers.max(1) as u64) * 6 * 1024 * 1024)
                .clamp(48 * 1024 * 1024, 128 * 1024 * 1024)
                .min(eff_cap / 3);
            let est_out_b = live_root_bytes.saturating_mul(5) / 4;
            eff_cap
                .saturating_sub(live_now.saturating_add(fixed_oh).saturating_add(est_out_b))
        } else {
            node_tf_allocation
        };
        (fused_method, merge_tf_allocation)
    });
    match fused.filter(|(method, tf_allocation)| fused_merge_fits(ctx, method, *tf_allocation)) {
        None => {
            // Separate form (Section 4): `Q2` stays without its zero bits!
            if is_rightmost && !right.p.limbs.is_empty() {
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                right.p = BigNum::zero();
            }
            let can_cache_in_ram = |sm: &MulMethod| -> bool {
                match sm {
                    MulMethod::Ntt(s) if !s.out_of_core => {
                        let gb = (s.k_primes as u64)
                            .saturating_mul(s.rows as u64)
                            .saturating_mul(s.outer_row_bytes() as u64);
                        let work1 = gb / (s.k_primes.max(1) as u64);
                        gb.saturating_mul(2).saturating_add(work1) <= node_tf_allocation
                    }
                    _ => true,
                }
            };
            let qt_method = plan.select_mul_method(
                right.q.body_bits(),
                left.t.body_bits(),
                false,
                false,
                pw,
                shares,
                cal,
            );
            let qq_method = plan.select_mul_method(
                left.q.body_bits(),
                right.q.body_bits(),
                false,
                false,
                pw,
                shares,
                cal,
            );

            let shared_q_method = if same_transform_footprint(&qt_method, &qq_method) {
                let m = if qt_method == qq_method {
                    qt_method.clone()
                } else {
                    plan.select_mul_method(
                        left.t.body_bits().max(left.q.body_bits()),
                        right.q.body_bits(),
                        false,
                        false,
                        pw,
                        shares,
                        cal,
                    )
                };
                if same_transform_footprint(&m, &qt_method) {
                    Some(m)
                } else {
                    None
                }
            } else {
                shared_method_of_unequal_pair(
                    plan,
                    shares,
                    cal,
                    pw,
                    right.q.body_bits(),
                    left.t.body_bits(),
                    left.q.body_bits(),
                )
            };

            let pack_pair_for_l3 = |sm: &MulMethod| -> MulMethod {
                if let MulMethod::Ntt(mut s) = *sm {
                    let est_conc = shares.active_workers.div_ceil(pw.max(1)).max(1);
                    let my_l3_cap = ctx.ntt_cache.l3_prime_cap_bytes() / est_conc;
                    let up_rb = if s.cols >= 512 {
                        s.cols * 8 + 512
                    } else {
                        s.cols * 8
                    };
                    let pair_unpacked = (3usize.saturating_mul(s.k_primes))
                        .saturating_mul(s.rows)
                        .saturating_mul(up_rb);
                    if !s.packed
                        && !s.out_of_core
                        && s.extra_sweeps == 0
                        && s.rows >= 32
                        && s.cols >= 256
                        && s.cols.is_multiple_of(256)
                        && s.tile_cols.is_multiple_of(8)
                        && pair_unpacked > my_l3_cap
                    {
                        s.packed = true;
                        return MulMethod::Ntt(s);
                    }
                }
                sm.clone()
            };

            let (q, qt1) = if let Some(ref sm_raw) = shared_q_method {
                let sm_packed = pack_pair_for_l3(sm_raw);
                let sm = &sm_packed;
                if plan.overrides.split_override == crate::plan::SplitFormOverride::Auto
                    && let Some((qt_bn, q_bn)) = ctx.try_mul_pair_shared_b(
                        sm,
                        pw,
                        node_tf_allocation,
                        &left.t,
                        &left.q,
                        &right.q,
                    )
                {
                    (q_bn, qt_bn)
                } else if !right.q.is_zero()
                    && !left.t.is_zero()
                    && !left.q.is_zero()
                    && can_cache_in_ram(sm)
                {
                    let mut fq2 = ctx.forward_cached_reusable(sm, &right.q.limbs)?;
                    let q2_lw0 = right.q.limbs_w0();
                    let t1_lw0 = left.t.limbs_w0();
                    let exp_qt_lw0 = mod61_mul(q2_lw0, t1_lw0);
                    let qt_res = ctx.mul_limbs_with_cached(
                        base_pid,
                        sm,
                        &left.t.limbs,
                        &right.q.limbs,
                        &fq2,
                        left.t.limbs.len() + right.q.limbs.len() + 2,
                        Some(exp_qt_lw0),
                    );
                    if qt_res.is_ok() {
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                    }
                    let q1_lw0 = left.q.limbs_w0();
                    let exp_qq_lw0 = mod61_mul(q1_lw0, q2_lw0);
                    let qq_res = ctx.mul_limbs_with_cached(
                        base_pid + 1,
                        sm,
                        &left.q.limbs,
                        &right.q.limbs,
                        &fq2,
                        left.q.limbs.len() + right.q.limbs.len() + 2,
                        Some(exp_qq_lw0),
                    );
                    fq2.release_store(ctx.store);
                    let (qt_limbs, qt_lw0) = qt_res?;
                    let (qq_limbs, qq_lw0) = qq_res?;
                    let qt_bn = BigNum::from_limbs_with_w0(
                        qt_limbs,
                        left.t.neg,
                        right.q.shift + left.t.shift,
                        qt_lw0,
                    );
                    let q_bn = BigNum::from_limbs_with_w0(
                        qq_limbs,
                        false,
                        left.q.shift + right.q.shift,
                        qq_lw0,
                    );
                    (q_bn, qt_bn)
                } else {
                    let qt_bn = ctx.mul_whole(base_pid, &qt_method, &mut right.q, &mut left.t)?;
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                    let q_bn = ctx.mul_whole(base_pid + 1, &qq_method, &mut left.q, &mut right.q)?;
                    (q_bn, qt_bn)
                }
            } else {
                let qt_bn = ctx.mul_whole(base_pid, &qt_method, &mut right.q, &mut left.t)?;
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                let q_bn = ctx.mul_whole(base_pid + 1, &qq_method, &mut left.q, &mut right.q)?;
                (q_bn, qt_bn)
            };
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));

            let pw2 = cur_pw(pw);
            let pt_method = plan.select_mul_method(
                p1_body_bits,
                right.t.body_bits(),
                false,
                false,
                pw2,
                shares,
                cal,
            );
            let mut deferred_p: Option<DeferredProduct> = None;
            let room_for_t = ask_room_for_t(&qt1, ext_lp.unwrap_or(&left.p), &right.t);
            let (pt2, p) = if let Some(lp_ref) = ext_lp {
                let pt2 = ctx.mul_whole_immut(base_pid + 2, &pt_method, lp_ref, &right.t)?;
                (pt2, BigNum::zero())
            } else if is_rightmost {
                let pt2 = ctx.mul_whole(base_pid + 2, &pt_method, &mut left.p, &mut right.t)?;
                (pt2, BigNum::zero())
            } else {
                let pp_method = plan.select_mul_method(
                    left.p.body_bits(),
                    right.p.body_bits(),
                    false,
                    false,
                    pw2,
                    shares,
                    cal,
                );
                let shared_p_method = if same_transform_footprint(&pt_method, &pp_method) {
                    let m = if pt_method == pp_method {
                        pt_method.clone()
                    } else {
                        plan.select_mul_method(
                            right.t.body_bits().max(right.p.body_bits()),
                            left.p.body_bits(),
                            false,
                            false,
                            pw2,
                            shares,
                            cal,
                        )
                    };
                    if same_transform_footprint(&m, &pt_method) {
                        Some(m)
                    } else {
                        None
                    }
                } else {
                    shared_method_of_unequal_pair(
                        plan,
                        shares,
                        cal,
                        pw2,
                        left.p.body_bits(),
                        right.t.body_bits(),
                        right.p.body_bits(),
                    )
                };
                if let Some(ref sm_raw) = shared_p_method {
                    let sm_packed = pack_pair_for_l3(sm_raw);
                    let sm = &sm_packed;
                    if plan.overrides.split_override == crate::plan::SplitFormOverride::Auto
                        && let Some((pt_bn, p_bn)) = ctx.try_mul_pair_shared_b(
                            sm,
                            pw2,
                            node_tf_allocation,
                            &right.t,
                            &right.p,
                            &left.p,
                        )
                    {
                        (pt_bn, p_bn)
                    } else if !left.p.is_zero()
                        && !right.t.is_zero()
                        && !right.p.is_zero()
                        && can_cache_in_ram(sm)
                    {
                        let mut fp1 = ctx.forward_cached_reusable(sm, &left.p.limbs)?;
                        let p1_lw0 = left.p.limbs_w0();
                        let t2_lw0 = right.t.limbs_w0();
                        let exp_pt_lw0 = mod61_mul(p1_lw0, t2_lw0);
                        let pt_res = ctx.mul_limbs_with_cached(
                            base_pid + 2,
                            sm,
                            &right.t.limbs,
                            &left.p.limbs,
                            &fp1,
                            right.t.limbs.len() + left.p.limbs.len() + 2,
                            Some(exp_pt_lw0),
                        );
                        let p2_lw0 = right.p.limbs_w0();
                        let exp_pp_lw0 = mod61_mul(p1_lw0, p2_lw0);
                        let pp_res = ctx.mul_limbs_with_cached(
                            base_pid + 3,
                            sm,
                            &right.p.limbs,
                            &left.p.limbs,
                            &fp1,
                            right.p.limbs.len() + left.p.limbs.len() + 2,
                            Some(exp_pp_lw0),
                        );
                        fp1.release_store(ctx.store);
                        let (pt_limbs, pt_lw0) = pt_res?;
                        let (pp_limbs, pp_lw0) = pp_res?;
                        let pt_bn = BigNum::from_limbs_with_w0(
                            pt_limbs,
                            left.p.neg ^ right.t.neg,
                            left.p.shift + right.t.shift,
                            pt_lw0,
                        );
                        let p_bn = BigNum::from_limbs_with_w0(
                            pp_limbs,
                            left.p.neg ^ right.p.neg,
                            left.p.shift + right.p.shift,
                            pp_lw0,
                        );
                        (pt_bn, p_bn)
                    } else if defer_p {
                        let pt_bn =
                            ctx.mul_whole(base_pid + 2, &pt_method, &mut left.p, &mut right.t)?;
                        deferred_p = Some((
                            base_pid + 3,
                            std::mem::replace(&mut left.p, BigNum::zero()),
                            std::mem::replace(&mut right.p, BigNum::zero()),
                        ));
                        (pt_bn, BigNum::zero())
                    } else {
                        let pt_bn =
                            ctx.mul_whole(base_pid + 2, &pt_method, &mut left.p, &mut right.t)?;
                        let pw3 = cur_pw(pw2);
                        let pp_m_eff = if pw3 > pw2 {
                            plan.select_mul_method(
                                left.p.body_bits(),
                                right.p.body_bits(),
                                false,
                                false,
                                pw3,
                                shares,
                                cal,
                            )
                        } else {
                            pp_method
                        };
                        let p_bn =
                            ctx.mul_whole(base_pid + 3, &pp_m_eff, &mut left.p, &mut right.p)?;
                        (pt_bn, p_bn)
                    }
                } else if defer_p {
                    let pt_bn =
                        ctx.mul_whole(base_pid + 2, &pt_method, &mut left.p, &mut right.t)?;
                    deferred_p = Some((
                        base_pid + 3,
                        std::mem::replace(&mut left.p, BigNum::zero()),
                        std::mem::replace(&mut right.p, BigNum::zero()),
                    ));
                    (pt_bn, BigNum::zero())
                } else {
                    let pt_bn =
                        ctx.mul_whole(base_pid + 2, &pt_method, &mut left.p, &mut right.t)?;
                    let pw3 = cur_pw(pw2);
                    let pp_m_eff = if pw3 > pw2 {
                        plan.select_mul_method(
                            left.p.body_bits(),
                            right.p.body_bits(),
                            false,
                            false,
                            pw3,
                            shares,
                            cal,
                        )
                    } else {
                        pp_method
                    };
                    let p_bn =
                        ctx.mul_whole(base_pid + 3, &pp_m_eff, &mut left.p, &mut right.p)?;
                    (pt_bn, p_bn)
                }
            };
            drop(room_for_t);
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.t.limbs));
            let t = add_bignum_into_par(ctx.kernels, &qt1, pt2, ctx.sched, cur_pw(pw2));
            crate::limb::put_limb_buf(qt1.into_limbs());

            Ok((
                BlockTriple {
                    p,
                    q,
                    t,
                    factor_removed_level: child_factor_lv,
                },
                deferred_p,
            ))
        }
        Some((fused_method, merge_tf_allocation)) => {
            // Fused 7-transform merge: `T = Q2_full * T1 + P1 * T2` shares `fwd(Q2_full)`!

            // Decide upfront whether `fp1` pays to reuse for `P = P1 * P2` (2 transforms at
            // `fused_method` vs 3 transforms at `pp_method`) so `fused_linear_pair` only caches
            // `fp1`'s row pass when reused and releases it immediately otherwise!
            let qq_method = plan.select_mul_method(
                left.q.body_bits(),
                right.q.body_bits(),
                false,
                false,
                pw,
                shares,
                cal,
            );
            let can_reuse_fq2 = match (&fused_method, &qq_method) {
                (
                    MulMethod::Fft {
                        n_complex: nf,
                        coeff_bits: cbf,
                    },
                    MulMethod::Fft { n_complex: nq, .. },
                ) => {
                    let q_out_bits = ((left.q.limbs.len() + right.q.limbs.len()) as u64) * 64
                        + right.q.shift
                        + 64;
                    let f_cap_bits = (2 * (*nf as u64)) * (*cbf as u64);
                    !left.q.is_zero()
                        && !right.q.is_zero()
                        && q_out_bits <= f_cap_bits
                        && *nf <= *nq
                }
                (MulMethod::Ntt(sf), MulMethod::Ntt(sq)) => {
                    let q_out_bits = ((left.q.limbs.len() + right.q.limbs.len()) as u64) * 64
                        + right.q.shift
                        + 64;
                    let sf_cap_bits = (sf.n as u64) * (sf.coeff_bits as u64);
                    !left.q.is_zero()
                        && !right.q.is_zero()
                        && !sf.negacyclic
                        && !sf.wrap_cyclic
                        && q_out_bits <= sf_cap_bits
                        && 2 * sf.n * sf.k_primes <= 3 * sq.n * sq.k_primes
                }
                _ => false,
            };
            let pp_method_opt = if is_rightmost {
                None
            } else {
                Some(plan.select_mul_method(
                    left.p.body_bits(),
                    right.p.body_bits(),
                    false,
                    false,
                    pw,
                    shares,
                    cal,
                ))
            };
            let can_reuse_fp1 = match (&fused_method, &pp_method_opt) {
                (
                    MulMethod::Fft {
                        n_complex: nf,
                        coeff_bits: cbf,
                    },
                    Some(MulMethod::Fft { n_complex: np, .. }),
                ) => {
                    let p_out_bits = ((left.p.limbs.len() + right.p.limbs.len()) as u64) * 64;
                    let f_cap_bits = (2 * (*nf as u64)) * (*cbf as u64);
                    !left.p.is_zero()
                        && !right.p.is_zero()
                        && left.p.shift == 0
                        && right.p.shift == 0
                        && p_out_bits <= f_cap_bits
                        && *nf <= *np
                }
                (MulMethod::Ntt(sf), Some(MulMethod::Ntt(sp))) => {
                    let p_out_bits = ((left.p.limbs.len() + right.p.limbs.len()) as u64) * 64;
                    let sf_cap_bits = (sf.n as u64) * (sf.coeff_bits as u64);
                    let sf_grid = (sf.k_primes as u64)
                        .saturating_mul(sf.rows as u64)
                        .saturating_mul(sf.outer_row_bytes() as u64);
                    let sp_grid = (sp.k_primes as u64)
                        .saturating_mul(sp.rows as u64)
                        .saturating_mul(sp.outer_row_bytes() as u64);
                    let conc_m = (shares.active_workers / pw.max(1)).max(1) as u64;
                    let sf_l3 = shares.effective_l3_bytes(conc_m, sf.rows) * 7 / 8;
                    let sp_l3 = shares.effective_l3_bytes(conc_m, sp.rows) * 7 / 8;
                    let sf_pbp = (sf.rows * sf.cols * 16) as u64;
                    let sp_pbp = (sp.rows * sp.cols * 16) as u64;
                    let sf_spills_while_sp_fits =
                        (sf_grid * 3 > sf_l3 && sp_grid * 3 <= sp_l3)
                            || (sf_pbp > sf_l3 && sp_pbp <= sp_l3);
                    !left.p.is_zero()
                        && !right.p.is_zero()
                        && left.p.shift == 0
                        && right.p.shift == 0
                        && !sf.negacyclic
                        && !sf.wrap_cyclic
                        && p_out_bits <= sf_cap_bits
                        && !sf_spills_while_sp_fits
                        && 2 * sf.n * sf.k_primes <= 3 * sp.n * sp.k_primes
                }
                _ => false,
            };

            if !matches!(fused_method, MulMethod::Ntt(s) if s.out_of_core)
                && ctx.fault_hook.is_none()
            {
                let fuse_p = !is_rightmost && can_reuse_fp1;
                let mut fused_res = ctx.try_ntt_fused_merge_triple(
                    &fused_method,
                    pw,
                    merge_tf_allocation,
                    &left.p,
                    &left.q,
                    &left.t,
                    &right.p,
                    &right.q,
                    &right.t,
                    can_reuse_fq2,
                    fuse_p,
                );
                if fused_res.is_none() && can_reuse_fq2 && fuse_p {
                    fused_res = ctx.try_ntt_fused_merge_triple(
                        &fused_method,
                        pw,
                        merge_tf_allocation,
                        &left.p,
                        &left.q,
                        &left.t,
                        &right.p,
                        &right.q,
                        &right.t,
                        true,
                        false,
                    );
                }
                if fused_res.is_none() && (can_reuse_fq2 || fuse_p) {
                    fused_res = ctx.try_ntt_fused_merge_triple(
                        &fused_method,
                        pw,
                        merge_tf_allocation,
                        &left.p,
                        &left.q,
                        &left.t,
                        &right.p,
                        &right.q,
                        &right.t,
                        false,
                        false,
                    );
                }
                if let Some((t_bn, q_opt, p_opt)) = fused_res {
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.t.limbs));
                    if is_rightmost {
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                    }
                    let q = match q_opt {
                        Some(qb) => {
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                            qb
                        }
                        None => {
                            let pw_q = cur_pw(pw);
                            let qm_eff = if pw_q > pw {
                                plan.select_mul_method(
                                    left.q.body_bits(),
                                    right.q.body_bits(),
                                    false,
                                    false,
                                    pw_q,
                                    shares,
                                    cal,
                                )
                            } else {
                                qq_method
                            };
                            let qb = ctx.mul_whole(base_pid + 1, &qm_eff, &mut left.q, &mut right.q)?;
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                            qb
                        }
                    };
                    let mut deferred_p: Option<DeferredProduct> = None;
                    let p = if is_rightmost {
                        BigNum::zero()
                    } else {
                        match p_opt {
                            Some(pb) => {
                                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                                pb
                            }
                            None if defer_p => {
                                deferred_p = Some((
                                    base_pid + 3,
                                    std::mem::replace(&mut left.p, BigNum::zero()),
                                    std::mem::replace(&mut right.p, BigNum::zero()),
                                ));
                                BigNum::zero()
                            }
                            None => {
                                let pw_p = cur_pw(pw);
                                let pp_method = if pw_p > pw {
                                    plan.select_mul_method(
                                        left.p.body_bits(),
                                        right.p.body_bits(),
                                        false,
                                        false,
                                        pw_p,
                                        shares,
                                        cal,
                                    )
                                } else {
                                    pp_method_opt.unwrap()
                                };
                                let pb = ctx.mul_whole(base_pid + 3, &pp_method, &mut left.p, &mut right.p)?;
                                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                                pb
                            }
                        }
                    };
                    return Ok((
                        BlockTriple {
                            p,
                            q,
                            t: t_bn,
                            factor_removed_level: child_factor_lv,
                        },
                        deferred_p,
                    ));
                }
            }

            let (t, maybe_fq2, held_fp1) = ctx.fused_linear_pair(
                base_pid,
                &fused_method,
                pw,
                &mut right.q,
                &mut left.t,
                &mut left.p,
                &mut right.t,
                can_reuse_fq2,
                can_reuse_fp1,
            )?;

            let q = if let Some((mut fq2, q2_full_limbs)) = maybe_fq2 {
                // `Q1_odd * Q2_full` has `(Q1_odd * Q2_odd) * 2^{right.q.shift}`, costing only 2
                // transforms (`fwd(Q1_odd)` + `inv`), then `strip_zero_bits_par` restores odd `Q`!
                let q1_lw0 = left.q.limbs_w0();
                let q2_lw0 = right.q.w0();
                let exp_lw0 = mod61_mul(q1_lw0, q2_lw0);
                let qq_res = ctx.mul_limbs_with_cached(
                    base_pid + 1,
                    &fused_method,
                    &left.q.limbs,
                    &q2_full_limbs,
                    &fq2,
                    left.q.limbs.len() + q2_full_limbs.len() + 2,
                    Some(exp_lw0),
                );
                fq2.release_store(ctx.store);
                crate::limb::put_limb_buf(q2_full_limbs);
                let (qq_limbs, qq_lw0) = qq_res?;
                let mut q_bn = BigNum::from_limbs_with_w0(qq_limbs, false, left.q.shift, qq_lw0);
                q_bn.strip_zero_bits_par(ctx.sched, pw);
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                q_bn
            } else {
                let qb = ctx.mul_whole(base_pid + 1, &qq_method, &mut left.q, &mut right.q)?;
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.q.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.q.limbs));
                qb
            };

            let mut deferred_p: Option<DeferredProduct> = None;
            let p = if is_rightmost {
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                BigNum::zero()
            } else if let Some(mut fp1) = held_fp1 {
                let p1_lw0 = left.p.limbs_w0();
                let p2_lw0 = right.p.limbs_w0();
                let exp_p_lw0 = mod61_mul(p2_lw0, p1_lw0);
                let pp_res = ctx.mul_limbs_with_cached(
                    base_pid + 3,
                    &fused_method,
                    &right.p.limbs,
                    &left.p.limbs,
                    &fp1,
                    left.p.limbs.len() + right.p.limbs.len() + 2,
                    Some(exp_p_lw0),
                );
                fp1.release_store(ctx.store);
                let (pp_limbs, pp_lw0) = pp_res?;
                let pb = BigNum::from_limbs_with_w0(pp_limbs, left.p.neg ^ right.p.neg, 0, pp_lw0);
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                pb
            } else if defer_p {
                deferred_p = Some((
                    base_pid + 3,
                    std::mem::replace(&mut left.p, BigNum::zero()),
                    std::mem::replace(&mut right.p, BigNum::zero()),
                ));
                BigNum::zero()
            } else {
                let pp_method = pp_method_opt.unwrap();
                let pb = ctx.mul_whole(base_pid + 3, &pp_method, &mut left.p, &mut right.p)?;
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.p.limbs));
                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.p.limbs));
                pb
            };
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut left.t.limbs));
            crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut right.t.limbs));

            Ok((
                BlockTriple {
                    p,
                    q,
                    t,
                    factor_removed_level: child_factor_lv,
                },
                deferred_p,
            ))
        }
    }
}

#[inline]
fn active_series_terms(plan: &Plan) -> u64 {
    let full = plan.leaf_len.saturating_mul(1u64 << plan.tree_height);
    if plan.term_count == 0 || plan.leaf_len == 0 {
        return full;
    }
    plan.term_count
        .div_ceil(plan.leaf_len)
        .max(1)
        .saturating_mul(plan.leaf_len)
        .min(full)
}

#[inline]
fn active_nodes_at(plan: &Plan, lv: u32) -> usize {
    let blk = plan.leaf_len.saturating_mul(1u64 << lv).max(1);
    (active_series_terms(plan).div_ceil(blk) as usize).max(1)
}

#[inline]
fn is_full_block(plan: &Plan, lv: u32, node_idx: u64) -> bool {
    let blk = plan.leaf_len.saturating_mul(1u64 << lv);
    node_idx.saturating_add(1).saturating_mul(blk) <= active_series_terms(plan)
}

/// The divisor of a level inside the subtrees, made for the first one that needs it.
struct LazyMidDiv<'a> {
    plan: DivLevelPlan,
    built: Option<(PreparedLevelDivisor, usize, usize, usize)>,
    /// The factor and its inverse in the store, once `built` has had to make room.
    parked: Option<(crate::mul::ParkedBigNum<'a>, crate::mul::ParkedBigNum<'a>)>,
}

impl<'a> LazyMidDiv<'a> {
    fn new(plan: DivLevelPlan) -> Self {
        Self { plan, built: None, parked: None }
    }

    /// Whether the divisor makes room for the merges above it in every subtree that ends at
    /// `sub_root_lv`, so that it serves one subtree at a time.
    fn makes_room(&self, plan: &Plan, shares: &Shares, sub_root_lv: u32) -> bool {
        if !plan.out_of_core || self.plan.level >= sub_root_lv {
            return false;
        }
        let usable_cap = shares.usable_ram();
        let per_w_oh = if usable_cap < 512 * 1024 * 1024 {
            8 * 1024 * 1024
        } else {
            6 * 1024 * 1024
        };
        let fixed_oh = ((shares.active_workers.max(1) as u64) * per_w_oh)
            .clamp(48 * 1024 * 1024, 128 * 1024 * 1024)
            .min(usable_cap / 3);
        mid_div_should_drop(
            self.plan.block_terms,
            self.plan.level,
            sub_root_lv,
            plan.leaf_len.saturating_mul(1u64 << sub_root_lv),
            usable_cap,
            usable_cap.saturating_sub(fixed_oh),
        )
    }

    /// Frees the memory of the divisor. The factor and its inverse stay in the store: they take
    /// longer to make than to read, and the next subtree divides by the same factor.
    fn make_room(&mut self, ctx: &MulCtx<'a>, max_workers: usize) -> Result<(), MulError> {
        let Some((mut d, _, _, _)) = self.built.take() else {
            return Ok(());
        };
        d.release_store(ctx.store);
        if ctx.store.is_some()
            && self.parked.as_ref().is_none_or(|(_, inv)| inv.limb_len < d.inv_limbs.len())
        {
            self.parked = None;
            let pid = 0x2000_0000u64 | ((self.plan.level as u64) << 40);
            let inv = BigNum::from_limbs_with_w0(d.inv_limbs, false, 0, d.inv_limbs_w0);
            self.parked = Some((
                crate::mul::ParkedBigNum::park_bignum_sync(ctx, pid, d.factor, max_workers)?,
                crate::mul::ParkedBigNum::park_bignum_sync(ctx, pid + 1, inv, max_workers)?,
            ));
        }
        Ok(())
    }
}

/// What a block computed in memory leaves for the workers' scratch and the tables, of `cap`.
fn block_fixed_bytes(workers: usize, cap: u64) -> u64 {
    let per_worker: u64 = if cap < 512 * 1024 * 1024 { 8 } else { 6 };
    ((workers.max(1) as u64) * per_worker * 1024 * 1024)
        .clamp(48 * 1024 * 1024, 128 * 1024 * 1024)
        .min(cap / 3)
}

/// Memory for one factor's transform in a product by `m`, zero where it is not kept in memory.
fn ram_transform_bytes(m: &MulMethod) -> u64 {
    match m {
        MulMethod::Ntt(s) if !s.out_of_core => (s.k_primes as u64)
            .saturating_mul(s.rows as u64)
            .saturating_mul(s.outer_row_bytes() as u64),
        _ => 0,
    }
}

/// Whether `tf_allocation` has room for the transforms of a fused merge by `method`: for those of
/// its results, where it goes through the operands prime by prime, or else for those of all four
/// operands at once.
fn fused_merge_fits(ctx: &MulCtx<'_>, method: &MulMethod, tf_allocation: u64) -> bool {
    let MulMethod::Ntt(spec) = method else {
        return true;
    };
    spec.out_of_core
        || ram_transform_bytes(method).saturating_mul(4) <= tf_allocation
        || (ctx.fault_hook.is_none()
            && crate::ntt::ntt_fused_merge_eligible(
                spec,
                tf_allocation,
                ctx.ntt_cache.l3_prime_cap_bytes(),
                ctx.sched.num_workers(),
                1,
            ))
}

/// Bits of `T` for each term of a node, with the common factors up to `divided_at` taken out.
fn t_bits_per_term(plan: &Plan, divided_at: u32) -> f64 {
    let tree_terms = plan.leaf_len.saturating_mul(1u64 << plan.tree_height).max(2);
    53.3 + 3.0 * ((tree_terms as f64).log2() - divided_at as f64)
}

/// Bits of `P`, `Q`, and `T` together for each term of a node: `P` has 47 fewer than `T`, and `Q`,
/// which is kept without its zero bits, 18 fewer.
fn node_bits_per_term(plan: &Plan, divided_at: u32) -> f64 {
    3.0 * t_bits_per_term(plan, divided_at) - 65.0
}

/// Least memory in which the `nodes` nodes of a level in a block can be divided by the level's
/// factor: the numbers of them all, the factor, its inverse, a quotient, and the transforms of
/// the inverse and of the number that is divided; and an eighth more, for the divisors of the
/// levels below and for what the arenas cannot join.
fn division_in_block_bytes(
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    div_plan: &DivLevelPlan,
    nodes: u64,
) -> u64 {
    let terms = div_plan.block_terms as f64;
    let node_bits = terms * node_bits_per_term(plan, div_plan.prev_div_level);
    // (the inverse is made for numbers a twenty-fifth larger than those it is first used on)
    let quot_bits = (terms * t_bits_per_term(plan, div_plan.level) * 1.04) as u64 + 512;
    let method = plan.select_mul_method_amortized(
        quot_bits,
        quot_bits,
        false,
        false,
        shares.active_workers.max(1),
        shares,
        cal,
        1u64 << plan.tree_height.saturating_sub(div_plan.level),
    );
    let bytes = (nodes.saturating_mul(node_bits as u64) / 8)
        .saturating_add(div_plan.est_factor_bits / 8)
        .saturating_add(quot_bits / 4)
        .saturating_add(ram_transform_bytes(&method).saturating_mul(2));
    bytes.saturating_add(bytes / 8)
}

#[inline]
fn mid_div_bpt_bound(usable_cap: u64) -> u64 {
    if usable_cap < 768 * 1024 * 1024 {
        115
    } else {
        86
    }
}

#[inline]
fn mid_div_should_drop(
    mid_div_terms: u64,
    lv: u32,
    sub_root_lv: u32,
    sub_terms: u64,
    usable_cap: u64,
    sub_allocation: u64,
) -> bool {
    let md_mult = if usable_cap < 768 * 1024 * 1024 { 450 } else { 220 };
    let bpt_bound = mid_div_bpt_bound(usable_cap);
    mid_div_terms.saturating_mul(md_mult) > usable_cap
        || (usable_cap < 512 * 1024 * 1024 && lv >= sub_root_lv.saturating_sub(2))
        || sub_terms
            .saturating_mul(bpt_bound)
            .saturating_add(mid_div_terms.saturating_mul(145))
            > sub_allocation
}

/// Evaluate a single self-contained subtree rooted at `(sub_root_lv, sub_idx)` completely in RAM
/// from `frontier_level` up to `sub_root_lv`, sharing prebuilt `sub_divs` and lazily-initialized
/// `mid_divs` across sibling subtrees so peak RAM stays bounded to one subtree and out-of-core
/// runs avoid parking/unparking intermediate levels `frontier_level..sub_root_lv`. The frontier
/// subtrees of the block are computed as `subtrees` says, which the blocks of a series share.
#[allow(clippy::too_many_arguments)]
fn eval_in_ram_subtree_block<'a>(
    ctx: &MulCtx<'a>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    primes: &[u64],
    sub_divs_slice: &[(u32, PreparedLevelDivisor)],
    mid_divs: &mut [LazyMidDiv<'a>],
    h: u32,
    frontier_level: u32,
    sub_root_lv: u32,
    sub_idx: usize,
    _total_subtrees: usize,
    roomy_run: bool,
    subtrees: &mut SubtreesAtOnce,
) -> Result<Option<BlockTriple>, MulError> {
    let active_w = shares.active_workers.max(1);
    let conc_cands = crate::tier::even_splits(active_w);
    let local_fr_cap = 1usize << (sub_root_lv - frontier_level);
    let base_fr_idx = sub_idx * local_fr_cap;
    let global_active_fr = active_nodes_at(plan, frontier_level);
    if base_fr_idx >= global_active_fr {
        return Ok(None);
    }

    // When an OOC in-RAM subtree (e.g. a 5B half of a 10B run) has a frontier larger than
    // `fr_cap_num`, evaluate it via 4 internal quarters at `sub_root_lv - 2` (matching
    // `use_in_ram_quarters`) so peak frontier memory drops by 4x!
    let mut start_lv = frontier_level;
    let mut cur_nodes: Vec<Option<BlockTriple>>;
    let do_internal_quarters = if plan.out_of_core && sub_root_lv >= frontier_level + 4 {
        let usable_cap = shares.usable_ram();
        if usable_cap < 768 * 1024 * 1024 {
            false
        } else {
            let total_tree_terms = plan.leaf_len.saturating_mul(1u64 << h).max(2);
            let log2_total_terms = (total_tree_terms as f64).log2();
            let fr_prev_d = plan
                .dividing_levels
                .iter()
                .filter(|d| d.level <= frontier_level)
                .map(|d| d.level)
                .max()
                .unwrap_or(0);
            let fr_bpt = if fr_prev_d == 0 {
                53.3 + 3.0 * log2_total_terms
            } else {
                (53.3 + 3.0 * log2_total_terms - 3.0 * (fr_prev_d as f64)).max(12.0)
            };
            let sub_terms = plan.leaf_len.saturating_mul(1u64 << sub_root_lv);
            let sub_fr_bytes = (((sub_terms as f64) * fr_bpt * 2.75 / 8.0) as u64).max(1024);
            let fr_cap_num = if usable_cap >= 4 * 1024 * 1024 * 1024 {
                usable_cap / 2
            } else {
                usable_cap.saturating_mul(3) / 8
            };
            sub_fr_bytes > fr_cap_num
        }
    } else {
        false
    };

    if do_internal_quarters {
        let q_lv = sub_root_lv - 2;
        let q3 = eval_in_ram_subtree_block(
            ctx,
            plan,
            shares,
            cal,
            primes,
            sub_divs_slice,
            mid_divs,
            h,
            frontier_level,
            q_lv,
            sub_idx * 4 + 3,
            _total_subtrees.saturating_mul(4),
            roomy_run,
            subtrees,
        )?;
        let q2 = eval_in_ram_subtree_block(
            ctx,
            plan,
            shares,
            cal,
            primes,
            sub_divs_slice,
            mid_divs,
            h,
            frontier_level,
            q_lv,
            sub_idx * 4 + 2,
            _total_subtrees.saturating_mul(4),
            roomy_run,
            subtrees,
        )?;
        let q1 = eval_in_ram_subtree_block(
            ctx,
            plan,
            shares,
            cal,
            primes,
            sub_divs_slice,
            mid_divs,
            h,
            frontier_level,
            q_lv,
            sub_idx * 4 + 1,
            _total_subtrees.saturating_mul(4),
            roomy_run,
            subtrees,
        )?;
        let q0 = eval_in_ram_subtree_block(
            ctx,
            plan,
            shares,
            cal,
            primes,
            sub_divs_slice,
            mid_divs,
            h,
            frontier_level,
            q_lv,
            sub_idx * 4,
            _total_subtrees.saturating_mul(4),
            roomy_run,
            subtrees,
        )?;
        for md in mid_divs.iter_mut().filter(|m| m.plan.level <= q_lv) {
            if md.makes_room(plan, shares, sub_root_lv) {
                md.make_room(ctx, active_w)?;
            }
        }
        let mut qs = vec![q0, q1, q2, q3];
        while qs.len() > 1 && qs.last().is_some_and(Option::is_none) {
            qs.pop();
        }
        cur_nodes = qs;
        start_lv = q_lv;
    } else {
        let local_fr_nodes = global_active_fr.saturating_sub(base_fr_idx).min(local_fr_cap);

        cur_nodes = (0..local_fr_nodes).map(|_| None).collect();
        let err_slot: Mutex<Option<MulError>> = Mutex::new(None);
        let has_fr_err = AtomicBool::new(false);
        let cur_ptr = cur_nodes.as_mut_ptr() as usize;

        let eval_step = |step: usize| {
            if has_fr_err.load(Ordering::Relaxed) {
                return;
            }
            let lo = local_fr_nodes - 1 - step;
            let global_idx = (base_fr_idx + lo) as u64;
            let is_rightmost = global_idx + 1 == (global_active_fr as u64);
            let tail_split_depth = if frontier_level >= 4 && lo < active_w.saturating_mul(2) {
                if lo < active_w { 3 } else { 2 }
            } else {
                0
            };
            let sub_res = if tail_split_depth > 0 {
                eval_tail_subtree_split(
                    ctx,
                    plan,
                    shares,
                    cal,
                    sub_divs_slice,
                    frontier_level,
                    global_idx,
                    is_rightmost,
                    tail_split_depth,
                )
            } else {
                eval_sequential_subtree(
                    ctx,
                    plan,
                    shares,
                    cal,
                    sub_divs_slice,
                    frontier_level,
                    global_idx,
                    is_rightmost,
                )
            };
            match sub_res {
                Ok(tr) => unsafe {
                    *(cur_ptr as *mut Option<BlockTriple>).add(lo) = Some(tr);
                },
                Err(e) => {
                    has_fr_err.store(true, Ordering::Relaxed);
                    let mut g = err_slot.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            }
        };
        if matches!(*subtrees, SubtreesAtOnce::All) {
            ctx.sched.par_for(local_fr_nodes, 1, eval_step);
        } else {
            // The memory has cut short what the plan sets aside for the buffers and tables of the
            // workers, and the subtrees of a block are computed like those that a series parks
            // one by one: a worker keeps no buffers from one product to the next, the tables stay
            // until the subtrees are done and go then, and no more subtrees run at once than the
            // room under the cap holds beside the tables and the finished ones. Two subtrees of
            // the first block that has two whole ones tell what that takes: they run alone, one
            // after the other, where the first makes the tables. They are the last two, whose
            // parts share the workers, so that none of the others holds more. What the stages
            // before them left goes first: the workers would give it back meanwhile. (The
            // subtree at the end of the series may be a part of one only: a block of it and one
            // more, or of one subtree, is computed one subtree after the other and tells nothing.)
            let n = local_fr_nodes;
            let compute = || {
                let (room, rest, tables, left, most) = match *subtrees {
                    SubtreesAtOnce::AsRoomAllows { tables, left, most } => {
                        (crate::arena::room_under_cap(), n, tables, left, most)
                    }
                    _ if n < 2 || base_fr_idx + 2 == global_active_fr => {
                        return (0..n).for_each(&eval_step);
                    }
                    _ => {
                        ctx.clear_ooc_transient_caches();
                        let room = crate::arena::room_under_cap();
                        eval_step(n - 1);
                        let numbers = crate::arena::active_numbers_live_bytes;
                        let before = numbers();
                        let ((), most) = crate::arena::most_held_by(|| eval_step(n - 2));
                        let left = numbers().saturating_sub(before);
                        let tables = room.saturating_sub(crate::arena::room_under_cap() + 2 * left);
                        *subtrees = SubtreesAtOnce::AsRoomAllows { tables, left, most };
                        (room, n - 2, tables, left, most)
                    }
                };
                let room = room.saturating_sub(tables + n as u64 * left);
                let at_once = subtrees_at_once(room, most, active_w);
                ctx.sched.par_for_max(rest, 1, at_once, &eval_step);
            };
            crate::arena::keeping_no_buffers(|| ctx.ntt_cache.keeping_all_tables(compute));
            ctx.clear_ooc_transient_caches();
        }
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
    }

    for lv in (start_lv + 1)..=sub_root_lv {
        let local_nodes_cap = 1usize << (sub_root_lv - lv);
        let global_active_lv = active_nodes_at(plan, lv);
        let global_base = sub_idx * local_nodes_cap;
        let local_nodes = global_active_lv.saturating_sub(global_base).min(local_nodes_cap);
        let prev_len = cur_nodes.len();
        let mid_slot = (cur_nodes.len() / 2) & !1usize;
        let slot_stats = |idx: usize| -> Option<(u64, u64, u64, u64)> {
            cur_nodes[idx]
                .as_ref()
                .map(|tr| (tr.q.body_bits(), tr.q.shift, tr.t.body_bits(), tr.p.body_bits()))
        };
        let sample_bits = (mid_slot..cur_nodes.len())
            .chain(0..mid_slot)
            .find_map(slot_stats)
            .map(|(qb, _, tb, _)| tb.max(qb))
            .unwrap_or(64);
        let node_sizes = {
            let mut it = (mid_slot..cur_nodes.len())
                .chain(0..mid_slot)
                .filter_map(slot_stats);
            match (it.next(), it.next()) {
                (Some((q1, _, t1, p1)), Some((q2, sh, t2, p2))) => {
                    Some((q1, q2, sh, t1, p1, t2, p2))
                }
                _ => None,
            }
        };
        let cand_pw = if local_nodes >= active_w {
            1
        } else {
            (active_w / local_nodes.max(1)).max(1)
        };
        let rep_mul_args = |pw_q: usize| -> (u64, u64, bool) {
            if let Some((q1, q2, sh, t1, p1, t2, p2)) = node_sizes {
                match plan.select_merge_form_node(
                    q1, q2, sh, t1, p1, t2, p2, false, pw_q, shares, cal,
                ) {
                    crate::plan::MergeForm::Separate => (q2.max(p1), t1.max(t2), false),
                    crate::plan::MergeForm::Fused => {
                        let q2_full = q2.saturating_add(sh);
                        let fused_bits = (q2_full + t1).max(p1 + t2);
                        let hi = q2_full.max(t1).max(p1).max(t2);
                        (hi, fused_bits.saturating_sub(hi), true)
                    }
                }
            } else {
                (sample_bits, sample_bits, true)
            }
        };
        let (rep_a0, rep_b0, rep_f0) = rep_mul_args(cand_pw);
        let sample_m = plan.select_mul_method(
            rep_a0, rep_b0, rep_f0, false, cand_pw, shares, cal,
        );
        let conc_merges = if !matches!(sample_m, MulMethod::Ntt(s) if s.out_of_core) {
            if let MulMethod::Ntt(s) = sample_m {
                let grid_1 = (s.k_primes as u64)
                    .saturating_mul(s.rows as u64)
                    .saturating_mul(s.outer_row_bytes() as u64)
                    .max(1);
                let grid_4 = grid_1.saturating_mul(4);
                let max_ram_conc = (plan.ram_transform_allocation / grid_4) as usize;
                if s.rows == 1 {
                    local_nodes.min(active_w).min(max_ram_conc.max(1)).max(1)
                } else {
                    let mut by_rows_and_room: Option<usize> = None;
                    let mut by_rows: Option<(usize, bool)> = None;
                    let mut by_rows_four_each: Option<usize> = None;
                    let mut by_room: Option<usize> = None;
                    for &c in &conc_cands {
                        if c < 1
                            || c > local_nodes
                            || c > active_w
                            || (c > 1
                                && local_nodes < c.saturating_mul(2)
                                && !local_nodes.is_multiple_of(c))
                        {
                            continue;
                        }
                        let pw_c = (active_w / c).max(1);
                        let sc = if pw_c == cand_pw {
                            s
                        } else {
                            let (ra, rb, rf) = rep_mul_args(pw_c);
                            if let MulMethod::Ntt(sf) = plan.select_mul_method(
                                ra, rb, rf, false, pw_c, shares, cal,
                            ) {
                                sf
                            } else {
                                continue;
                            }
                        };
                        if sc.out_of_core {
                            continue;
                        }
                        let rows_ok = pw_c <= sc.rows.max(1);
                        let grid_c = (sc.k_primes as u64)
                            .saturating_mul(sc.rows as u64)
                            .saturating_mul(sc.outer_row_bytes() as u64)
                            .max(1);
                        let room = if c > 1 {
                            if roomy_run {
                                plan.ram_transform_allocation / 2
                            } else if !plan.out_of_core && h - lv >= 3 {
                                (plan.ram_transform_allocation / 8).saturating_mul(5)
                            } else if !plan.out_of_core
                                || (shares.total_ram >= 800 * 1024 * 1024
                                    && h.saturating_sub(lv) >= 2)
                            {
                                (plan.ram_transform_allocation / 8).saturating_mul(3)
                            } else {
                                plan.ram_transform_allocation / 4
                            }
                        } else {
                            plan.ram_transform_allocation
                        };
                        if (c as u64).saturating_mul(grid_c.saturating_mul(4)) > room {
                            continue;
                        }
                        let has_room = crate::plan::nodes_at_once_fit(c, &sc, shares);
                        if rows_ok {
                            if by_rows.is_none() {
                                let grids = 3u64
                                    .saturating_mul(sc.k_primes as u64)
                                    .saturating_mul(sc.n as u64)
                                    .saturating_mul(8);
                                let within =
                                    shares.fits_l3_domains(c as u64, grids, sc.rows, 1, 1);
                                by_rows = Some((c, within));
                            }
                            if c <= (active_w / 4).max(1) {
                                by_rows_four_each = Some(c);
                            }
                            if has_room {
                                by_rows_and_room = Some(c);
                            }
                        }
                        if has_room {
                            by_room = Some(c);
                        }
                    }
                    let by_rows_alone = match by_rows {
                        Some((c, true)) => Some(c),
                        Some((c, false)) => by_rows_four_each.or(Some(c)),
                        None => None,
                    };
                    by_rows_and_room.or(by_rows_alone).or(by_room).unwrap_or(1)
                }
            } else {
                local_nodes.min(active_w).max(1)
            }
        } else if local_nodes >= 2 && !matches!(sample_m, MulMethod::Ntt(_)) {
            local_nodes.min(active_w).max(1)
        } else {
            1
        };

        let prod_workers = (active_w / conc_merges.max(1)).max(1);
        let mut next_nodes: Vec<Option<BlockTriple>> = (0..local_nodes).map(|_| None).collect();
        if conc_merges >= 2 {
            // When the entire local wave runs simultaneously and includes the global rightmost
            // node (which skips `P1 * P2` and may have fewer terms), share `active_w` in
            // proportion to each merge's estimated product work so sibling nodes finish together.
            let local_pws: Vec<usize> =
                if local_nodes == conc_merges && global_base + local_nodes == global_active_lv {
                    let mut sizes = vec![1u64; local_nodes];
                    let mut caps = vec![1usize; local_nodes];
                    for loc_i in 0..local_nodes {
                        if 2 * loc_i + 1 < prev_len
                            && let (Some(l), Some(r)) =
                                (&cur_nodes[2 * loc_i], &cur_nodes[2 * loc_i + 1])
                        {
                            let is_rm = (global_base + loc_i + 1) == global_active_lv;
                            let qt_b1 = r.q.body_bits();
                            let qt_b2 = l.t.body_bits().max(l.q.body_bits());
                            let w_q = (5.0 / 3.0)
                                * plan.product_worker_sec(
                                    qt_b1, qt_b2, false, prod_workers, shares, cal,
                                );
                            let w_pt = plan.product_worker_sec(
                                l.p.body_bits(),
                                r.t.body_bits(),
                                false,
                                prod_workers,
                                shares,
                                cal,
                            );
                            let w_pp = if !is_rm {
                                plan.product_worker_sec(
                                    l.p.body_bits(),
                                    r.p.body_bits(),
                                    false,
                                    prod_workers,
                                    shares,
                                    cal,
                                )
                            } else {
                                0.0
                            };
                            sizes[loc_i] = ((w_q + w_pt + w_pp) * 1.0e9) as u64 + 1;
                            caps[loc_i] = match plan.select_mul_method(
                                qt_b1, qt_b2, false, false, active_w, shares, cal,
                            ) {
                                MulMethod::Ntt(s) if s.rows > 1 => s.rows.min(active_w),
                                _ => active_w,
                            };
                        }
                    }
                    let mut pw_vec = vec![1usize; local_nodes];
                    let mut rem_w = active_w.saturating_sub(local_nodes);
                    while rem_w > 0 {
                        let mut best: Option<usize> = None;
                        for i in 0..local_nodes {
                            if pw_vec[i] >= caps[i].max(1) {
                                continue;
                            }
                            if best.is_none_or(|b| {
                                (sizes[i] as u128) * (pw_vec[b] as u128)
                                    > (sizes[b] as u128) * (pw_vec[i] as u128)
                            }) {
                                best = Some(i);
                            }
                        }
                        let Some(b) = best else { break };
                        pw_vec[b] += 1;
                        rem_w -= 1;
                    }
                    pw_vec
                } else {
                    Vec::new()
                };
            let local_pws_ref: &[usize] = &local_pws;
            let prev_ptr = cur_nodes.as_mut_ptr() as usize;
            let next_ptr = next_nodes.as_mut_ptr() as usize;
            let lv_err: Mutex<Option<MulError>> = Mutex::new(None);
            let has_lv_err = AtomicBool::new(false);
            let real_merges = (0..local_nodes).filter(|&i| 2 * i + 1 < prev_len).count();
            let rem_merges_ctr = AtomicUsize::new(real_merges);
            ctx.sched.par_for_max(local_nodes, 1, conc_merges, |step| {
                let loc_i = local_nodes - 1 - step;
                if 2 * loc_i + 1 >= prev_len {
                    if !has_lv_err.load(Ordering::Relaxed) {
                        unsafe {
                            let pp = prev_ptr as *mut Option<BlockTriple>;
                            let left = (*pp.add(2 * loc_i)).take().expect("left child present");
                            *(next_ptr as *mut Option<BlockTriple>).add(loc_i) = Some(left);
                        }
                    }
                    return;
                }
                if has_lv_err.load(Ordering::Relaxed) {
                    rem_merges_ctr.fetch_sub(1, Ordering::AcqRel);
                    return;
                }
                let (left, right) = unsafe {
                    let pp = prev_ptr as *mut Option<BlockTriple>;
                    (
                        (*pp.add(2 * loc_i)).take().expect("left child present"),
                        (*pp.add(2 * loc_i + 1)).take().expect("right child present"),
                    )
                };
                let global_idx = (global_base + loc_i) as u64;
                let is_rightmost = global_idx + 1 == (global_active_lv as u64);
                let node_pw = local_pws_ref.get(loc_i).copied().unwrap_or(prod_workers).max(1);
                let merge_out = merge_pair_inner(
                    ctx,
                    plan,
                    shares,
                    cal,
                    lv,
                    global_idx,
                    is_rightmost,
                    node_pw,
                    Some((&rem_merges_ctr, conc_merges)),
                    false,
                    None,
                    left,
                    right,
                );
                rem_merges_ctr.fetch_sub(1, Ordering::AcqRel);
                match merge_out {
                    Ok((tr, _)) => unsafe {
                        *(next_ptr as *mut Option<BlockTriple>).add(loc_i) = Some(tr);
                    },
                    Err(e) => {
                        has_lv_err.store(true, Ordering::Relaxed);
                        let mut g = lv_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            });
            if let Some(e) = lv_err.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            for loc_i in 0..local_nodes {
                let left = cur_nodes[2 * loc_i].take().expect("left child present");
                if 2 * loc_i + 1 >= prev_len {
                    next_nodes[loc_i] = Some(left);
                    continue;
                }
                let right = cur_nodes[2 * loc_i + 1].take().expect("right child present");
                let global_idx = (global_base + loc_i) as u64;
                let is_rightmost = global_idx + 1 == (global_active_lv as u64);
                let (tr, _) = merge_pair_inner(
                    ctx,
                    plan,
                    shares,
                    cal,
                    lv,
                    global_idx,
                    is_rightmost,
                    active_w,
                    None,
                    false,
                    None,
                    left,
                    right,
                )?;
                next_nodes[loc_i] = Some(tr);
            }
        }
        cur_nodes = next_nodes;

        if let Some(md) = mid_divs.iter_mut().find(|m| m.plan.level == lv) {
            let local_full = (0..local_nodes)
                .filter(|&i| is_full_block(plan, lv, (global_base + i) as u64))
                .count();
            let one_subtree_only = md.makes_room(plan, shares, sub_root_lv);
            if local_full > 0 {
                if md.built.is_none() {
                    let div_plan = md.plan;
                    let obs_max_num = cur_nodes[..local_full]
                        .iter()
                        .flatten()
                        .map(|tr| tr.t.limbs.len().max(tr.q.limbs.len()).max(tr.p.limbs.len()))
                        .max()
                        .unwrap_or(0);
                    let obs_max_q = cur_nodes[..local_full]
                        .iter()
                        .flatten()
                        .map(|tr| tr.q.limbs.len())
                        .max()
                        .unwrap_or(0);
                    let obs_max_p = cur_nodes[..local_full]
                        .iter()
                        .flatten()
                        .map(|tr| tr.p.limbs.len())
                        .max()
                        .unwrap_or(0);
                    // Subtree evaluation runs right-to-left (rightmost active subtree first), so
                    // when this subtree contains the global rightmost active block it already has
                    // the largest `k` indices and maximum operand sizes; avoid +4% over-padding
                    // that can bump every quarter's divisor across an NTT size step. A divisor
                    // for this subtree only needs none either.
                    let exact =
                        one_subtree_only || global_base + local_nodes == global_active_lv;
                    let max_num_limbs =
                        obs_max_num + if exact { 16 } else { obs_max_num / 25 + 8 };
                    let max_q_limbs = obs_max_q + if exact { 16 } else { obs_max_q / 25 + 8 };
                    let max_p_limbs = if obs_max_p == 0 {
                        max_q_limbs
                    } else {
                        obs_max_p + if exact { 16 } else { obs_max_p / 25 + 8 }
                    };
                    let est_q_bits = (max_num_limbs as u64)
                        .saturating_mul(64)
                        .saturating_sub(div_plan.est_factor_bits)
                        .max(64);
                    let est_qq_bits = (max_q_limbs as u64)
                        .saturating_mul(64)
                        .saturating_sub(div_plan.est_factor_bits)
                        .max(64);
                    let est_pp_bits = (max_p_limbs as u64)
                        .saturating_mul(64)
                        .saturating_sub(div_plan.est_factor_bits)
                        .max(64);
                    let global_full_lv = (active_series_terms(plan)
                        / plan.leaf_len.saturating_mul(1u64 << lv).max(1))
                    .max(1);
                    let div_reuse = if div_plan.form == DivForm::SingleProduct {
                        global_full_lv
                    } else {
                        1
                    };
                    let choose_sub_div_conc = |comp_bits: u64| -> usize {
                        choose_div_conc_for_bits(
                            plan,
                            shares,
                            cal,
                            div_plan.form,
                            comp_bits,
                            local_nodes_cap,
                            div_reuse,
                            active_w,
                            &conc_cands,
                            roomy_run,
                        )
                    };
                    let conc_t = choose_sub_div_conc(est_q_bits);
                    let pw_t = (active_w / conc_t.max(1)).max(1);
                    let conc_q = choose_sub_div_conc(est_qq_bits);
                    let pw_q = (active_w / conc_q.max(1)).max(1);
                    let conc_p = choose_sub_div_conc(est_pp_bits);
                    let pw_p = (active_w / conc_p.max(1)).max(1);
                    let known = match &md.parked {
                        Some((factor, inv)) => {
                            let pid = 0x2000_0000u64 | ((lv as u64) << 40);
                            Some((
                                factor.copy_to_ram(ctx, pid, active_w)?,
                                inv.copy_to_ram(ctx, pid + 1, active_w)?,
                            ))
                        }
                        None => None,
                    };
                    let divisor = prepare_level_divisor_ext(
                        ctx,
                        plan,
                        shares,
                        cal,
                        primes,
                        &div_plan,
                        known,
                        max_num_limbs,
                        max_q_limbs,
                        max_p_limbs,
                        pw_t,
                        pw_q,
                        pw_p,
                        local_nodes_cap,
                        roomy_run,
                    )?;
                    let eff_t = divisor.t_bidi.as_ref().map_or(conc_t, |b| b.conc);
                    let q_has_own = divisor.q_inv_method.is_some() || divisor.q_bidi.is_some();
                    let eff_q = if let Some(qb) = &divisor.q_bidi {
                        qb.conc
                    } else if divisor.q_inv_method.is_some() {
                        conc_q
                    } else {
                        eff_t
                    };
                    let p_has_own = divisor.p_inv_method.is_some() || divisor.p_bidi.is_some();
                    let p_reuses_q = !p_has_own
                        && q_has_own
                        && divisor.p_max_quot_limbs > 0
                        && divisor.p_max_quot_limbs <= divisor.q_max_quot_limbs;
                    let eff_p = if let Some(pb) = &divisor.p_bidi {
                        pb.conc
                    } else if divisor.p_inv_method.is_some() {
                        conc_p
                    } else if p_reuses_q {
                        eff_q
                    } else {
                        eff_t
                    };
                    md.built = Some((divisor, eff_t, eff_q, eff_p));
                }
                let (divisor, conc_t, conc_q, conc_p) = md.built.as_ref().unwrap();
                let pw_t = (active_w / (*conc_t).max(1)).max(1);
                let pw_q = (active_w / (*conc_q).max(1)).max(1);
                let pw_p = (active_w / (*conc_p).max(1)).max(1);
                let cur_div_ptr = cur_nodes.as_mut_ptr() as usize;
                let div_err: Mutex<Option<MulError>> = Mutex::new(None);
                let has_div_err = AtomicBool::new(false);

                let run_div_phase = |conc: usize,
                                     base_pw: usize,
                                     f: &(dyn Fn(usize, &mut BlockTriple, u64, bool, usize) -> Result<(), MulError> + Sync)| {
                    let eff_c = conc.min(local_full);
                    let rem_ctr = AtomicUsize::new(local_full);
                    let one = |loc_i: usize| {
                        if has_div_err.load(Ordering::Relaxed) {
                            rem_ctr.fetch_sub(1, Ordering::AcqRel);
                            return;
                        }
                        let live = rem_ctr.load(Ordering::Acquire).min(eff_c.max(1)).max(1);
                        let dyn_pw = if eff_c >= 2 {
                            (active_w / live).max(base_pw)
                        } else {
                            base_pw
                        };
                        let slot =
                            unsafe { &mut *(cur_div_ptr as *mut Option<BlockTriple>).add(loc_i) };
                        if let Some(tr) = slot {
                            let global_idx = (global_base + loc_i) as u64;
                            let is_rm = global_idx + 1 == (global_active_lv as u64);
                            if let Err(e) = f(loc_i, tr, global_idx, is_rm, dyn_pw) {
                                has_div_err.store(true, Ordering::Relaxed);
                                let mut g = div_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                            }
                        }
                        rem_ctr.fetch_sub(1, Ordering::AcqRel);
                    };
                    if eff_c >= 2 {
                        ctx.sched.par_for_max(local_full, 1, eff_c, |step| {
                            one(local_full - 1 - step);
                        });
                    } else {
                        for loc_i in 0..local_full {
                            one(loc_i);
                            if has_div_err.load(Ordering::Relaxed) {
                                break;
                            }
                        }
                    }
                };
                // Determine whether a component's `BidiDivSlot` is a 2D NTT; if so, run all nodes'
                // `lo` phase against `inv_lo_cached` first and all `hi` phases against
                // `recip_lo_cached` second so each cached transform stays pinned in shared L3!
                let run_comp_two_phase_or_direct = |conc: usize,
                                                    base_pw: usize,
                                                    pid_off: u64,
                                                    bidi_opt: Option<&BidiDivSlot>,
                                                    min_q_for_slot: usize,
                                                    comp_kind: u8| {
                    let is_2d_bidi = bidi_opt.is_some_and(|b| {
                        matches!(b.method, MulMethod::Ntt(s) if s.rows > 1)
                    });
                    if is_2d_bidi {
                        let slot = bidi_opt.unwrap();
                        let mut lo_bufs: Vec<Option<LimbVec>> = (0..local_full).map(|_| None).collect();
                        let lo_ptr = lo_bufs.as_mut_ptr() as usize;
                        let fac_len = divisor.factor.limbs.len();
                        run_div_phase(conc, base_pw, &|loc_i, tr, gidx, is_rm, dp| {
                            if comp_kind == 2 && is_rm {
                                return Ok(());
                            }
                            let num = match comp_kind {
                                0 => &tr.t,
                                1 => &tr.q,
                                _ => &tr.p,
                            };
                            if num.is_zero() {
                                return Ok(());
                            }
                            let q_len = num.limbs.len().saturating_sub(fac_len).saturating_add(1).max(1);
                            if q_len >= 8 && q_len > min_q_for_slot && q_len <= slot.max_quot_limbs {
                                let pid = (0x2000_0000u64 | ((lv as u64) << 40) | (gidx << 2)) + pid_off;
                                let q_lo = bidi_compute_lo(ctx, dp, pid, &num.limbs, q_len, slot)?;
                                unsafe {
                                    *(lo_ptr as *mut Option<LimbVec>).add(loc_i) = Some(q_lo);
                                }
                            }
                            Ok(())
                        });
                        if !has_div_err.load(Ordering::Relaxed) {
                            run_div_phase(conc, base_pw, &|loc_i, tr, gidx, is_rm, dp| {
                                let pid = (0x2000_0000u64 | ((lv as u64) << 40) | (gidx << 2)) + pid_off;
                                if comp_kind == 2 && is_rm {
                                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut tr.p.limbs));
                                    tr.p = BigNum::zero();
                                    tr.factor_removed_level = lv;
                                    return Ok(());
                                }
                                let pre_lo = unsafe {
                                    (*(lo_ptr as *mut Option<LimbVec>).add(loc_i)).take()
                                };
                                let pre_arg = pre_lo.map(|v| (slot, v));
                                match comp_kind {
                                    0 => {
                                        tr.t = divide_bignum_exact_with_bidi_lo(
                                            ctx, plan, shares, cal, dp, pid, &mut tr.t, divisor, pre_arg,
                                        )?;
                                    }
                                    1 => {
                                        tr.q = divide_bignum_exact_with_bidi_lo(
                                            ctx, plan, shares, cal, dp, pid, &mut tr.q, divisor, pre_arg,
                                        )?;
                                    }
                                    _ => {
                                        tr.p = divide_bignum_exact_with_bidi_lo(
                                            ctx, plan, shares, cal, dp, pid, &mut tr.p, divisor, pre_arg,
                                        )?;
                                        tr.factor_removed_level = lv;
                                    }
                                }
                                Ok(())
                            });
                        }
                        for opt in lo_bufs {
                            if let Some(v) = opt {
                                put_limb_buf(v);
                            }
                        }
                    } else {
                        run_div_phase(conc, base_pw, &|_, tr, gidx, is_rm, dp| {
                            let pid = (0x2000_0000u64 | ((lv as u64) << 40) | (gidx << 2)) + pid_off;
                            match comp_kind {
                                0 => {
                                    tr.t = divide_bignum_exact(
                                        ctx, plan, shares, cal, dp, pid, &mut tr.t, divisor,
                                    )?;
                                }
                                1 => {
                                    tr.q = divide_bignum_exact(
                                        ctx, plan, shares, cal, dp, pid, &mut tr.q, divisor,
                                    )?;
                                }
                                _ => {
                                    if is_rm {
                                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut tr.p.limbs));
                                        tr.p = BigNum::zero();
                                    } else {
                                        tr.p = divide_bignum_exact(
                                            ctx, plan, shares, cal, dp, pid, &mut tr.p, divisor,
                                        )?;
                                    }
                                    tr.factor_removed_level = lv;
                                }
                            }
                            Ok(())
                        });
                    }
                };
                let t_min_q = if divisor.q_inv_method.is_some() || divisor.q_bidi.is_some() {
                    divisor.q_max_quot_limbs
                } else if divisor.p_inv_method.is_some() || divisor.p_bidi.is_some() {
                    divisor.p_max_quot_limbs
                } else {
                    0
                };
                let q_min_q = if divisor.p_inv_method.is_some() || divisor.p_bidi.is_some() {
                    divisor.p_max_quot_limbs
                } else {
                    0
                };
                run_comp_two_phase_or_direct(*conc_t, pw_t, 1, divisor.t_bidi.as_ref(), t_min_q, 0);
                if !has_div_err.load(Ordering::Relaxed) {
                    run_comp_two_phase_or_direct(*conc_q, pw_q, 0, divisor.q_bidi.as_ref(), q_min_q, 1);
                }
                if !has_div_err.load(Ordering::Relaxed) {
                    run_comp_two_phase_or_direct(*conc_p, pw_p, 2, divisor.p_bidi.as_ref(), 0, 2);
                }
                if let Some(e) = div_err.into_inner().unwrap() {
                    return Err(e);
                }
            }
            if one_subtree_only {
                md.make_room(ctx, active_w)?;
            }
        }
    }

    Ok(Some(cur_nodes[0].take().expect("subtree root present")))
}

/// What a worker holds at once while it computes a subtree alone, in multiples of the size of the
/// subtree's `T`: the numbers of its last merges and the transforms of their products.
const SUBTREE_PEAK_OVER_T: u64 = 9;
/// Room for at least two finished subtrees on their way to the store, in the same measure.
const SUBTREES_PARKING_OVER_T: u64 = 8;

/// Size of `T` of a subtree that ends at `level`, with no common factor divided out.
fn subtree_t_bytes(plan: &Plan, level: u32) -> u64 {
    let terms = plan.leaf_len.saturating_mul(1u64 << level);
    ((terms as f64) * t_bits_per_term(plan, 0) / 8.0) as u64
}

/// Memory for the subtrees that the workers compute at the same time: what the arenas may commit
/// less the tables, the buffers in use, and the divisors that the subtrees share.
fn subtrees_room(shares: &Shares) -> u64 {
    let usable = shares.usable_ram();
    usable - (32 * 1024 * 1024).min(usable / 4)
}

/// How many subtrees the workers compute at the same time where one that was computed alone held
/// `held` bytes at most and `room` bytes are left for them: no limit where every worker has its
/// share, and one subtree at the least. A share is an eighth more than that one held, for what
/// every worker has of its own beside its subtree and what the pages of the blocks leave unused.
fn subtrees_at_once(room: u64, held: u64, workers: usize) -> usize {
    match room / (held + held / 8).max(1) {
        fit if fit < workers as u64 => fit.max(1) as usize,
        _ => usize::MAX,
    }
}

/// How many subtrees of a block the workers compute at the same time (`eval_in_ram_subtree_block`).
enum SubtreesAtOnce {
    /// One for every worker.
    All,
    /// As the room under the cap allows, which two of them have yet to tell.
    ToMeasure,
    /// As the room under the cap allows beside what the subtrees of a block share (`tables`) and
    /// the numbers that each of them leaves when it is done (`left`), where one holds `most`
    /// meanwhile beyond what it began with; all in bytes.
    AsRoomAllows { tables: u64, left: u64, most: u64 },
}

/// Level whose nodes the workers compute alone, a subtree each (Section 10): below the depth where
/// the tree has `max_steal_nodes` nodes, a subtree runs sequentially on one worker and work
/// stealing balances the pool. The subtrees are smaller than that
///
/// - in memory, where the next merge level outgrows 1D L2 (`rows > 1`), so that 16 sequential
///   worker subtrees never thrash shared L3 with concurrent 3-sweep 2D grids;
/// - out of core, where those that run at the same time would not fit the memory together.
pub fn steal_frontier_level(
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    max_steal_nodes: u64,
) -> u32 {
    let h = plan.tree_height;
    let workers = shares.active_workers.max(1) as u64;
    let mut frontier_level = 0u32;
    while frontier_level < h && (1u64 << (h - frontier_level)) > max_steal_nodes {
        if plan.out_of_core
            && subtree_t_bytes(plan, frontier_level + 1)
                .saturating_mul(workers * SUBTREE_PEAK_OVER_T + SUBTREES_PARKING_OVER_T)
                > subtrees_room(shares)
        {
            break;
        }
        if (!plan.out_of_core || shares.total_ram >= 768 * 1024 * 1024)
            && plan.overrides.force_series_shape.is_none()
            && (1u64 << (h - frontier_level)) <= 32_768
        {
            let cand_lv = frontier_level + 1;
            let prev_d = plan
                .dividing_levels
                .iter()
                .filter(|d| d.level < cand_lv)
                .map(|d| d.level)
                .max()
                .unwrap_or(0);
            let est_bpt = if prev_d == 0 {
                55.0 + 3.0 * (plan.term_count.max(2) as f64).log2()
            } else {
                66.5 + 3.0 * ((h - prev_d) as f64)
            };
            let child_terms = plan.leaf_len.saturating_mul(1u64 << frontier_level);
            let est_child_bits = ((child_terms as f64) * est_bpt) as u64 + 128;
            let cand_m =
                plan.select_mul_method(est_child_bits, est_child_bits, true, false, 1, shares, cal);
            if let MulMethod::Ntt(s) = cand_m {
                let grid_4 = (s.k_primes as u64)
                    .saturating_mul(s.rows as u64)
                    .saturating_mul(s.outer_row_bytes() as u64)
                    .saturating_mul(4);
                let num_ch = (s.coeff_bits as u64).div_ceil(48).max(1);
                let ws_1d = ((s.k_primes as u64) + num_ch + 4)
                    .saturating_mul(s.n as u64)
                    .saturating_mul(8);
                let total_eff_l3 = shares.effective_l3_bytes(1, 1);
                if s.rows > 1
                    || !shares.fits_l3_domains(workers, ws_1d, 1, 7, 8)
                    || grid_4.saturating_mul(workers)
                        > plan.ram_transform_allocation.min(total_eff_l3.saturating_mul(2))
                {
                    break;
                }
            }
        }
        frontier_level += 1;
    }
    frontier_level
}

/// Run the full reduced binary-splitting series stage (Section 4), returning root `(Q, T)`.
#[allow(clippy::too_many_arguments)]
pub fn run_series<'a>(
    ctx: &MulCtx<'a>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    sieve_ops_counter: &AtomicU64,
    resume: Option<&SeriesResumeState<'a>>,
    ckpt_sink: Option<&dyn SeriesCheckpointSink>,
) -> Result<(crate::mul::MaybeParked<'a>, crate::mul::MaybeParked<'a>), MulError> {
    let h = plan.tree_height;
    if h == 0 {
        if let Some(saved) = resume.and_then(|st| st.take(0, 0)) {
            return Ok((saved.q, saved.t));
        }
        let tr = compute_leaf_plain(ctx, 0, plan.leaf_len, false, cal.basecase_max_limbs);
        return Ok((
            crate::mul::MaybeParked::Ram(tr.q),
            crate::mul::MaybeParked::Ram(tr.t),
        ));
    }

    // Segmented sieve up to maximum dividing block length `L_max` once upfront!
    let max_div_terms = plan
        .dividing_levels
        .iter()
        .map(|d| d.block_terms)
        .max()
        .unwrap_or(0);
    let primes = if max_div_terms >= 3 {
        segmented_primes_up_to(max_div_terms, shares.min_l1_share, sieve_ops_counter)
    } else {
        crate::limb::empty_limb_vec()
    };

    // Determine subtree steal frontier `sub_level`.
    let max_steal_nodes = ctx.sched.subtree_steal_max_nodes() as u64;
    let mut frontier_level = steal_frontier_level(plan, shares, cal, max_steal_nodes);
    // If resuming from a checkpoint with nodes below `frontier_level`, clamp `frontier_level` so
    // every saved node is picked up directly.
    if let Some(min_res_lv) = resume.and_then(|st| st.lowest_level()) {
        frontier_level = frontier_level.min(min_res_lv);
    }

    // Prebuild any dividing-level factors & cached inverses at or below `frontier_level` once so
    // all worker subtrees share them read-only without breadth-first DRAM materialization!
    let total_tree_terms = plan.leaf_len.saturating_mul(1u64 << h).max(2);
    let log2_total_terms = (total_tree_terms as f64).log2();
    let mut sub_divs: Vec<(u32, PreparedLevelDivisor)> = Vec::new();
    for div_plan in plan
        .dividing_levels
        .iter()
        .filter(|d| d.level <= frontier_level)
    {
        let l_cur = div_plan.block_terms.max(2);
        let unred_t_bits = ((l_cur as f64) * (53.30 + 3.0 * log2_total_terms)
            + 31.0
            + log2_total_terms
            + (l_cur as f64).log2())
        .ceil() as u64
            + 128;
        let unred_q_bits =
            ((l_cur as f64) * (38.5 + 3.0 * log2_total_terms)).ceil() as u64 + 128;
        let unred_p_bits =
            ((l_cur as f64) * (6.80 + 3.0 * log2_total_terms)).ceil() as u64 + 128;
        let mut shed_bits_before = 0u64;
        for (prev_lv, prev_div) in &sub_divs {
            let mult = 1u64 << (div_plan.level - *prev_lv);
            shed_bits_before = shed_bits_before.saturating_add(
                mult.saturating_mul(prev_div.factor.body_bits().saturating_sub(1)),
            );
        }
        let est_max_num_limbs =
            (unred_t_bits.saturating_sub(shed_bits_before).div_ceil(64) as usize) + 4;
        let est_max_q_limbs =
            (unred_q_bits.saturating_sub(shed_bits_before).div_ceil(64) as usize) + 4;
        let est_max_p_limbs =
            (unred_p_bits.saturating_sub(shed_bits_before).div_ceil(64) as usize) + 4;
        let divisor = prepare_level_divisor(
            ctx,
            plan,
            shares,
            cal,
            &primes,
            div_plan,
            est_max_num_limbs,
            est_max_q_limbs,
            est_max_p_limbs,
            1,
        )?;
        sub_divs.push((div_plan.level, divisor));
    }

    // Step 1: Evaluate all subtrees up to `completed_lv` (`frontier_level` normally, or a higher
    // subtree root in OOC / tight in-RAM runs so peak `Numbers` stays bounded to one subtree and
    // out-of-core runs avoid parking/unparking intermediate levels `frontier_level..sub_root_lv`).
    let active_w = shares.active_workers.max(1);
    let frontier_nodes = (1usize) << (h - frontier_level);
    let roomy_run = plan.roomy_run();

    // Populate any frontier nodes covered by `resume` (either exact level or covered by an ancestor
    // already in `resume`!).
    let is_covered_by_ancestor = |lv: u32, idx: u64| -> bool {
        let Some(st) = resume else {
            return false;
        };
        let mut c_lv = lv;
        let mut c_idx = idx;
        while c_lv <= h {
            if st.has(c_lv, c_idx) {
                return true;
            }
            c_lv += 1;
            c_idx >>= 1;
        }
        false
    };

    let fr_prev_d = plan
        .dividing_levels
        .iter()
        .filter(|d| d.level <= frontier_level)
        .map(|d| d.level)
        .max()
        .unwrap_or(0);
    let fr_bpt = if fr_prev_d == 0 {
        53.3 + 3.0 * log2_total_terms
    } else {
        (53.3 + 3.0 * log2_total_terms - 3.0 * (fr_prev_d as f64)).max(12.0)
    };
    let est_frontier_bytes =
        (((total_tree_terms as f64) * fr_bpt * 2.75 / 8.0) as u64).max(1024);

    let ooc_sub_root_lv: Option<u32> = if plan.out_of_core
        && ctx.store.is_some()
        && resume.is_none()
        && ctx.fault_hook.is_none()
        && h >= frontier_level + 2
    {
        let mut chosen: Option<u32> = None;
        for cand_lv in ((frontier_level + 1)..=(h - 1)).rev() {
            let n_sub = 1usize << (h - cand_lv);
            let fr_per_sub = 1usize << (cand_lv - frontier_level);
            if n_sub < 2 || fr_per_sub < active_w.min(frontier_nodes / 2).max(2) {
                continue;
            }
            let usable_cap = shares.usable_ram();
            // Reserve fixed per-worker scratch + twiddle headroom (matching
            // `compute_staggered_safe_cap`) so tight RAM caps like 400 MiB on 16 threads never
            // pick an oversized in-RAM subtree!
            let per_w_oh = if usable_cap < 512 * 1024 * 1024 {
                8 * 1024 * 1024
            } else {
                6 * 1024 * 1024
            };
            let fixed_oh = ((active_w.max(1) as u64) * per_w_oh)
                .clamp(48 * 1024 * 1024, 128 * 1024 * 1024)
                .min(usable_cap / 3);
            let sub_allocation = usable_cap.saturating_sub(fixed_oh);
            // Peak 1 (frontier): live numbers at `frontier_level` before mid-tree divisions
            // must leave generous headroom inside `sub_allocation` (where transforms are still
            // small). Subtrees with `cand_lv >= frontier_level + 4` use internal quartering inside
            // `eval_in_ram_subtree_block`, cutting simultaneous frontier memory by 4x.
            let sub_fr_bytes = est_frontier_bytes / (n_sub as u64);
            let eff_fr_bytes = if usable_cap >= 768 * 1024 * 1024 && cand_lv >= frontier_level + 4 {
                sub_fr_bytes / 4
            } else {
                sub_fr_bytes
            };
            let fr_cap_num = if usable_cap < 768 * 1024 * 1024 {
                sub_allocation / 4
            } else {
                usable_cap.saturating_mul(3) / 8
            };
            if eff_fr_bytes > fr_cap_num {
                continue;
            }
            // Empirical in-RAM subtree peak (`~76-82 B` per binary-splitting term measured across
            // 250M-5B digits; keep conservative `115 B/term` below 768 MiB and `86 B/term` above),
            // plus `~145 B/term` for any `SingleProduct` `mid_divs` cached inverse grids inside
            // `(frontier_level..cand_lv)` that stay pinned in `TransformsAlloc` (not dropped by
            // `drop_md` before the top merge).
            let sub_terms = plan.leaf_len.saturating_mul(1u64 << cand_lv);
            let cand_prev_d = plan
                .dividing_levels
                .iter()
                .filter(|d| d.level < cand_lv)
                .map(|d| d.level)
                .max()
                .unwrap_or(0);
            let mid_div_terms = if cand_prev_d > frontier_level {
                plan.leaf_len.saturating_mul(1u64 << cand_prev_d)
            } else {
                0
            };
            let bpt_bound: u64 = mid_div_bpt_bound(usable_cap);
            let md_dropped = mid_div_terms == 0
                || mid_div_should_drop(
                    mid_div_terms,
                    cand_prev_d,
                    cand_lv,
                    sub_terms,
                    usable_cap,
                    sub_allocation,
                );
            let pinned_md_bytes = if md_dropped {
                0
            } else {
                mid_div_terms.saturating_mul(145)
            };
            if sub_terms
                .saturating_mul(bpt_bound)
                .saturating_add(pinned_md_bytes)
                > sub_allocation
            {
                continue;
            }
            // The last division inside the subtree: nothing of it is parked.
            if plan
                .dividing_levels
                .iter()
                .filter(|d| d.level > frontier_level && d.level == cand_prev_d)
                .any(|d| {
                    let nodes = 1u64 << (cand_lv - d.level);
                    division_in_block_bytes(plan, shares, cal, d, nodes) > sub_allocation
                })
            {
                continue;
            }
            // Peak 2 (top of subtree): compute post-division bits/term at `cand_lv - 1` so we
            // don't overestimate the subtree's top merge by 2.3x with pre-division `fr_bpt`!
            let cand_bpt = if cand_prev_d == 0 || usable_cap < 768 * 1024 * 1024 {
                fr_bpt
            } else {
                (53.3 + 3.0 * log2_total_terms - 3.0 * (cand_prev_d as f64)).max(48.0)
            };
            let top_num_bytes =
                (((sub_terms as f64) * cand_bpt * 2.65 / 8.0) as u64).max(1024);
            let child_terms = plan.leaf_len.saturating_mul(1u64 << (cand_lv - 1));
            let est_child_bits = ((child_terms as f64) * cand_bpt) as u64 + 128;
            let top_m = plan.select_mul_method(
                est_child_bits,
                est_child_bits,
                usable_cap < 768 * 1024 * 1024,
                false,
                active_w,
                shares,
                cal,
            );
            if let MulMethod::Ntt(s) = top_m {
                if s.out_of_core {
                    continue;
                }
                let top_grid = (s.k_primes as u64)
                    .saturating_mul(s.rows as u64)
                    .saturating_mul(s.outer_row_bytes() as u64);
                let node_tf_allocation = (plan.ram_transform_allocation / 4).saturating_mul(3);
                if usable_cap < 768 * 1024 * 1024 {
                    let mid_div_mult: u64 =
                        if cand_prev_d > frontier_level && !md_dropped && cand_lv - cand_prev_d <= 2
                        {
                            5
                        } else if cand_prev_d > frontier_level && !md_dropped {
                            4
                        } else {
                            3
                        };
                    if top_num_bytes
                        .saturating_mul(2)
                        .saturating_add(top_grid.saturating_mul(mid_div_mult))
                        > sub_allocation.min((usable_cap / 8).saturating_mul(7))
                    {
                        continue;
                    }
                } else {
                    // Match `merge_pair_inner`: uses 3 grids only when `3 * top_grid <= node_tf_allocation`,
                    // else 2 grids + 1 plane (`try_mul_pair_shared_b`), else staggered single product.
                    let top_plane = top_grid / (s.k_primes.max(1) as u64);
                    let merge_tf = if top_grid.saturating_mul(3) <= node_tf_allocation {
                        top_grid.saturating_mul(3)
                    } else if top_grid.saturating_mul(2).saturating_add(top_plane)
                        <= node_tf_allocation
                    {
                        top_grid.saturating_mul(2).saturating_add(top_plane)
                    } else if top_grid.saturating_add(top_plane.saturating_mul(2))
                        <= node_tf_allocation
                    {
                        top_grid.saturating_add(top_plane.saturating_mul(2))
                    } else {
                        continue;
                    };
                    let md_tf = if cand_prev_d > frontier_level && !md_dropped {
                        if cand_lv - cand_prev_d <= 2 {
                            top_grid.saturating_mul(2)
                        } else if usable_cap >= 4 * 1024 * 1024 * 1024 {
                            top_grid >> (cand_lv - cand_prev_d - 2).min(10)
                        } else {
                            top_grid
                        }
                    } else {
                        0
                    };
                    let live_num = if usable_cap >= 4 * 1024 * 1024 * 1024 {
                        top_num_bytes.saturating_mul(15) / 10
                    } else {
                        top_num_bytes.saturating_mul(17) / 10
                    };
                    if live_num.saturating_add(merge_tf).saturating_add(md_tf) > sub_allocation {
                        continue;
                    }
                }
            }
            chosen = Some(cand_lv);
            break;
        }
        chosen
    } else {
        None
    };

    let use_in_ram_quarters = !plan.out_of_core
        && resume.is_none()
        && ctx.fault_hook.is_none()
        && h >= frontier_level + 4
        && est_frontier_bytes.saturating_mul(5) / 4 > plan.ram_numbers_allocation
        && !plan.dividing_levels.iter().any(|d| d.level == h - 1);

    let mut cur_nodes: Vec<Option<BlockTriple>>;
    let mut cur_parked: Vec<Option<ParkedTriple<'_>>>;
    let mut planned_work_since_ckpt = 0.0f64;
    // A resumed run offers no checkpoint while a saved node still waits for the level that takes
    // it: one written then would not hold that node, and the record that the run resumed from
    // still does.
    let ckpt_due = || ckpt_sink.filter(|_| resume.is_none_or(|st| !st.any_waiting()));
    let completed_lv: u32;
    let mut defer_sub_root_div = false;

    if let Some(sub_root_lv) = ooc_sub_root_lv {
        let st = ctx.store.unwrap();
        let n_sub = active_nodes_at(plan, sub_root_lv);
        cur_nodes = (0..n_sub).map(|_| None).collect();
        cur_parked = (0..n_sub).map(|_| None).collect();
        let usable_cap = shares.usable_ram();
        let per_worker_reserve = shares
            .min_l2_share
            .max(plan.ram_scratch_per_worker)
            .saturating_mul(12);
        let worker_reserve = (active_w.max(1) as u64)
            .saturating_mul(per_worker_reserve)
            .max(shares.effective_l3_bytes(1, active_w) / 2);
        let fixed_oh = worker_reserve.min(usable_cap / 3);
        // Where the memory cuts that reserve short, the buffers and tables that the workers keep
        // have no room of their own beside the subtrees of a block.
        let mut subtrees = if usable_cap / 3 < worker_reserve {
            SubtreesAtOnce::ToMeasure
        } else {
            SubtreesAtOnce::All
        };
        let sub_allocation = usable_cap.saturating_sub(fixed_oh);
        let sub_terms = plan.leaf_len.saturating_mul(1u64 << sub_root_lv);
        defer_sub_root_div = sub_terms.saturating_mul(360) > sub_allocation
            && plan.dividing_levels.iter().any(|d| d.level == sub_root_lv);
        let mut mid_divs: Vec<LazyMidDiv<'a>> = plan
            .dividing_levels
            .iter()
            .filter(|d| {
                d.level > frontier_level
                    && if defer_sub_root_div {
                        d.level < sub_root_lv
                    } else {
                        d.level <= sub_root_lv
                    }
            })
            .map(|&d| LazyMidDiv::new(d))
            .collect();
        let mut inflight_write: Option<
            crate::store::LoaderScopedHandle<'_, Result<(), crate::store::StoreError>>,
        > = None;
        let mut sub_err: Option<MulError> = None;

        for sub_idx in (0..n_sub).rev() {
            // The subtrees that tell what one holds run while nothing else frees memory.
            if matches!(subtrees, SubtreesAtOnce::ToMeasure)
                && inflight_write.take().is_some_and(|wh| wh.wait().is_err())
            {
                sub_err = Some(MulError::NeedRollback(
                    0x1700_0000u64 | ((sub_root_lv as u64) << 40),
                ));
                break;
            }
            let tr = match eval_in_ram_subtree_block(
                ctx,
                plan,
                shares,
                cal,
                &primes,
                &sub_divs,
                &mut mid_divs,
                h,
                frontier_level,
                sub_root_lv,
                sub_idx,
                n_sub,
                roomy_run,
                &mut subtrees,
            ) {
                Ok(Some(t)) => t,
                Ok(None) => continue,
                Err(e) => {
                    sub_err = Some(e);
                    break;
                }
            };
            if let Some(wh) = inflight_write.take() {
                if wh.wait().is_err() {
                    sub_err = Some(MulError::NeedRollback(
                        0x1700_0000u64 | ((sub_root_lv as u64) << 40),
                    ));
                    break;
                }
            }
            let tr_bytes =
                ((tr.p.limbs.len() + tr.q.limbs.len() + tr.t.limbs.len()) as u64).saturating_mul(8);
            let keep_sub0_cap = if usable_cap < 768 * 1024 * 1024 {
                0
            } else if usable_cap >= 2560 * 1024 * 1024 {
                usable_cap / 5
            } else if n_sub == 2 {
                plan.ram_numbers_allocation / 3
            } else {
                plan.ram_numbers_allocation / 6
            };
            if sub_idx == 0 && tr_bytes <= keep_sub0_cap {
                cur_nodes[0] = Some(tr);
            } else {
                let pid =
                    0x1700_0000u64 | ((sub_root_lv as u64) << 40) | ((sub_idx as u64) << 2);
                let stream_thresh = (plan.ram_numbers_allocation / 16).min(16 * 1024 * 1024);
                if tr_bytes > stream_thresh {
                    // Stream large subtree triples directly to Store (`<= 8 MiB` RAM) so we never
                    // double-buffer `tr` or pin hundreds of MiB inside `inflight_write` during the
                    // next `eval_in_ram_subtree_block`!
                    match park_block_triple_streaming(ctx, pid, tr, active_w) {
                        Ok(pt) => {
                            cur_parked[sub_idx] = Some(pt);
                        }
                        Err(e) => {
                            sub_err = Some(e);
                            break;
                        }
                    }
                } else {
                    match prepare_park_triple(ctx, pid, tr, active_w) {
                        Ok((pt, wjobs)) => {
                            cur_parked[sub_idx] = Some(pt);
                            if !wjobs.is_empty() {
                                inflight_write = Some(st.submit_loader_scoped(move || {
                                    for wj in wjobs {
                                        wj.execute(st)?;
                                    }
                                    Ok::<_, crate::store::StoreError>(())
                                }));
                            }
                        }
                        Err(e) => {
                            sub_err = Some(e);
                            break;
                        }
                    }
                }
            }
        }
        if let Some(wh) = inflight_write.take() {
            if wh.wait().is_err() && sub_err.is_none() {
                sub_err = Some(MulError::NeedRollback(
                    0x1700_0000u64 | ((sub_root_lv as u64) << 40),
                ));
            }
        }
        for md in &mut mid_divs {
            if let Some((ref mut d, _, _, _)) = md.built {
                d.release_store(ctx.store);
            }
        }
        for (_, mut d) in sub_divs {
            d.release_store(ctx.store);
        }
        ctx.clear_ooc_transient_caches();
        if let Some(e) = sub_err {
            return Err(e);
        }
        completed_lv = sub_root_lv;
    } else if use_in_ram_quarters {
        let sub_root_lv = h - 2;
        let mut mid_divs: Vec<LazyMidDiv<'a>> = plan
            .dividing_levels
            .iter()
            .filter(|d| d.level > frontier_level && d.level <= sub_root_lv)
            .map(|&d| LazyMidDiv::new(d))
            .collect();
        let eval_q = |q_idx: usize, mds: &mut [LazyMidDiv<'a>]| -> Result<Option<BlockTriple>, MulError> {
            eval_in_ram_subtree_block(
                ctx,
                plan,
                shares,
                cal,
                &primes,
                &sub_divs,
                mds,
                h,
                frontier_level,
                sub_root_lv,
                q_idx,
                4,
                roomy_run,
                &mut SubtreesAtOnce::All,
            )
        };
        let q_res: Result<Vec<Option<BlockTriple>>, MulError> = (|| {
            let q3 = eval_q(3, &mut mid_divs)?;
            let q2 = eval_q(2, &mut mid_divs)?;
            let q1 = eval_q(1, &mut mid_divs)?;
            let q0 = eval_q(0, &mut mid_divs)?.expect("quarter 0 present");
            let mut qs = vec![Some(q0), q1, q2, q3];
            while qs.len() > 1 && qs.last().is_some_and(Option::is_none) {
                qs.pop();
            }
            Ok(qs)
        })();
        for md in &mut mid_divs {
            if let Some((ref mut d, _, _, _)) = md.built {
                d.release_store(ctx.store);
            }
        }
        for (_, mut d) in sub_divs {
            d.release_store(ctx.store);
        }
        ctx.sched.on_each_worker(|| {
            crate::fft::clear_tls_fwd_pool();
            crate::ntt::clear_tls_1d_fused();
        });
        let qs = q_res?;
        cur_parked = (0..qs.len()).map(|_| None).collect();
        cur_nodes = qs;
        completed_lv = sub_root_lv;
    } else {
        let active_fr = active_nodes_at(plan, frontier_level);
        cur_nodes = (0..active_fr).map(|_| None).collect();
        cur_parked = (0..active_fr).map(|_| None).collect();
        // A resumed run takes the frontier nodes that its checkpoint saved as they were loaded.
        if let Some(st) = resume {
            for lo in 0..active_fr {
                if let Some(saved) = st.take(frontier_level, lo as u64) {
                    match saved.into_ram() {
                        Ok(tr) => cur_nodes[lo] = Some(tr),
                        Err(pt) => cur_parked[lo] = Some(pt),
                    }
                }
            }
        }
        let err_slot: Mutex<Option<MulError>> = Mutex::new(None);
        let has_fr_err = AtomicBool::new(false);
        let cur_ptr = cur_nodes.as_mut_ptr() as usize;
        let sub_divs_slice = sub_divs.as_slice();
        let eval_frontier_step = |step: usize| {
            let lo = active_fr - 1 - step;
            let idx = lo as u64;
            if is_covered_by_ancestor(frontier_level, idx) {
                return;
            }
            if has_fr_err.load(Ordering::Relaxed) {
                return;
            }
            let is_rightmost = idx + 1 == (active_fr as u64);
            let tail_split_depth = if frontier_level >= 4
                && lo < active_w.saturating_mul(2)
                && resume.is_none()
                && ctx.fault_hook.is_none()
            {
                if lo < active_w { 3 } else { 2 }
            } else {
                0
            };
            let sub_res = if tail_split_depth > 0 {
                eval_tail_subtree_split(
                    ctx,
                    plan,
                    shares,
                    cal,
                    sub_divs_slice,
                    frontier_level,
                    idx,
                    is_rightmost,
                    tail_split_depth,
                )
            } else {
                eval_sequential_subtree(
                    ctx,
                    plan,
                    shares,
                    cal,
                    sub_divs_slice,
                    frontier_level,
                    idx,
                    is_rightmost,
                )
            };
            match sub_res {
                Ok(tr) => unsafe {
                    *(cur_ptr as *mut Option<BlockTriple>).add(lo) = Some(tr);
                },
                Err(e) => {
                    has_fr_err.store(true, Ordering::Relaxed);
                    let mut g = err_slot.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            }
        };

        if plan.out_of_core
            && let Some(st) = ctx.store
            && active_fr > 2
        {
            // Every worker packs the subtree it has finished, and the loader moves it to the store
            // while the worker goes on with the next one: but first the worker waits for room
            // where the memory beside the subtrees being computed is full of packed ones.
            let computed_bytes = subtree_t_bytes(plan, frontier_level)
                .saturating_mul(active_w as u64 * SUBTREE_PEAK_OVER_T);
            let parking_room = subtrees_room(shares)
                .saturating_sub(computed_bytes)
                .min(shares.usable_ram() / 4);
            let parking = crate::store::LoaderBacklog::new(st, parking_room);
            let parked_ptr = cur_parked.as_mut_ptr() as usize;
            let park_err: Mutex<Option<MulError>> = Mutex::new(None);
            let park = |step: usize| {
                let lo = active_fr - 1 - step;
                if lo < 2 || has_fr_err.load(Ordering::Relaxed) {
                    return;
                }
                let Some(tr) = (unsafe { (*(cur_ptr as *mut Option<BlockTriple>).add(lo)).take() })
                else {
                    return;
                };
                let pid =
                    0x1700_0000u64 | ((frontier_level as u64) << 40) | ((lo as u64) << 2);
                match prepare_park_triple(ctx, pid, tr, 1) {
                    Ok((pt, jobs)) => {
                        unsafe {
                            *(parked_ptr as *mut Option<ParkedTriple<'_>>).add(lo) = Some(pt);
                        }
                        let bytes = jobs.iter().map(crate::mul::PreparedWriteJob::held_bytes).sum();
                        parking.submit(bytes, move || {
                            jobs.into_iter().try_for_each(|job| job.execute(st))
                        });
                    }
                    Err(e) => {
                        has_fr_err.store(true, Ordering::Relaxed);
                        park_err.lock().unwrap().get_or_insert(e);
                    }
                }
            };
            // What a worker holds at once is more or less than the plan took for it
            // (`SUBTREE_PEAK_OVER_T`): the transforms of its products grow in steps, and the
            // numbers evenly. So two subtrees are computed alone first, one after the other. The
            // first makes the tables and the divisors' transforms that all the subtrees share,
            // and the second shows what one holds at most; then as many are computed at once as
            // the room that is left holds beside the packed ones. (The subtree at the end of the
            // series may be a part of one only, so these two are the next ones. Fewer than four
            // subtrees are computed one after the other, and a resumed run has all of its
            // subtrees from its checkpoint.) Meanwhile the tables stay, and a worker keeps no
            // buffers from one product to the next: it would hold them through all of the next.
            let steps: Vec<usize> = (0..active_fr)
                .filter(|&step| {
                    !is_covered_by_ancestor(frontier_level, (active_fr - 1 - step) as u64)
                })
                .collect();
            let eval_and_park = |step: usize| {
                eval_frontier_step(step);
                park(step);
            };
            let compute = || {
                if steps.len() < 4 {
                    return steps.iter().for_each(|&step| eval_and_park(step));
                }
                eval_frontier_step(steps[1]);
                let room = crate::arena::room_under_cap().saturating_sub(parking_room);
                let ((), held) = crate::arena::most_held_by(|| eval_frontier_step(steps[2]));
                park(steps[1]);
                park(steps[2]);
                let at_once = subtrees_at_once(room, held, active_w);
                let rest = [&steps[..1], &steps[3..]].concat();
                ctx.sched.par_for_max(rest.len(), 1, at_once, |i| eval_and_park(rest[i]));
            };
            crate::arena::keeping_no_buffers(|| ctx.ntt_cache.keeping_all_tables(compute));
            let mut io_err = park_err.into_inner().unwrap();
            if parking.finish().is_err() && io_err.is_none() {
                io_err = Some(MulError::NeedRollback(
                    0x1700_0000u64 | ((frontier_level as u64) << 40),
                ));
            }
            if let Some(e) = io_err {
                for (_, mut d) in sub_divs {
                    d.release_store(ctx.store);
                }
                return Err(e);
            }
            // The tables that stayed go with the subtrees: the merges that follow have room for
            // them up to their limit only.
            ctx.clear_ooc_transient_caches();
        } else {
            ctx.sched.par_for(active_fr, 1, eval_frontier_step);
        }
        for (_, mut d) in sub_divs {
            d.release_store(ctx.store);
        }
        ctx.sched.on_each_worker(|| {
            crate::fft::clear_tls_fwd_pool();
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        completed_lv = frontier_level;
    }
    let planned_series_sec =
        (plan.planned_total_sec - plan.planned_finish_sec - plan.planned_convert_sec).max(0.0);
    let frontier_planned_sec = planned_series_sec
        * 0.5
        * ((completed_lv as f64 + 1.0) / ((h as f64) + 1.0).max(1.0));
    // A frontier whose nodes came from a checkpoint was not computed by this run.
    if resume.is_none_or(|st| st.is_empty()) {
        planned_work_since_ckpt += frontier_planned_sec;
    }
    if completed_lv >= 1 {
        if let Some(sink) = ckpt_due() {
            if plan.checkpoint_mult <= 0.0
                || planned_work_since_ckpt >= plan.checkpoint_mult * plan.est_checkpoint_write_sec
            {
                let mut live_refs = Vec::with_capacity(cur_nodes.len());
                for (n_idx, slot) in cur_nodes.iter().enumerate() {
                    if let Some(tr) = slot {
                        live_refs.push(SeriesCkptNode {
                            level: completed_lv,
                            index: n_idx as u64,
                            factor_removed_level: tr.factor_removed_level,
                            p: SeriesCkptVal::Ram(&tr.p),
                            q: SeriesCkptVal::Ram(&tr.q),
                            t: SeriesCkptVal::Ram(&tr.t),
                        });
                    }
                }
                for (n_idx, slot) in cur_parked.iter().enumerate() {
                    if let Some(pt) = slot {
                        live_refs.push(pt.as_ckpt_node(completed_lv, n_idx as u64));
                    }
                }
                if sink.maybe_checkpoint_series(
                    completed_lv,
                    &live_refs,
                    planned_work_since_ckpt,
                )? {
                    planned_work_since_ckpt = 0.0;
                }
            }
        }
    }

    // Step 2: Sweep upward level by level from `completed_lv + 1 ..= h` (starting at
    // `completed_lv` only to run a deferred store-to-store division at `sub_root_lv`!).
    // The counts of nodes at once that are tried: those that share the workers out evenly and,
    // level by level, go into the level's nodes.
    let conc_cands = crate::tier::even_splits(active_w);
    let start_lv = if defer_sub_root_div {
        completed_lv
    } else {
        completed_lv + 1
    };
    for lv in start_lv..=h {
        if !plan.out_of_core && !roomy_run && (lv == 15 || lv == 18 || lv == 21) {
            if lv == 15 {
                ctx.sched.on_each_worker(|| {
                    crate::ntt::clear_tls_1d_fused();
                });
            }
            crate::arena::trim_active_arenas_above(
                ((shares.total_ram / 32).saturating_mul(31)) as usize,
            );
        }
        let nodes_at_lv = active_nodes_at(plan, lv);
        if !(defer_sub_root_div && lv == completed_lv) {
        let prev_len = cur_nodes.len();
        let mid_slot = (cur_nodes.len() / 2) & !1usize;
        let slot_stats = |idx: usize| -> Option<(u64, u64, u64, u64)> {
            if let Some(ref tr) = cur_nodes[idx] {
                Some((
                    tr.q.body_bits(),
                    tr.q.shift,
                    tr.t.body_bits(),
                    tr.p.body_bits(),
                ))
            } else {
                cur_parked[idx].as_ref().map(ParkedTriple::stats)
            }
        };
        let sample_bits = (mid_slot..cur_nodes.len())
            .chain(0..mid_slot)
            .find_map(slot_stats)
            .map(|(qb, _, tb, _)| tb.max(qb))
            .unwrap_or(64);
        // The sizes a representative merge near the middle of the level works on, to price a node.
        let node_sizes = {
            let mut it = (mid_slot..cur_nodes.len())
                .chain(0..mid_slot)
                .filter_map(slot_stats);
            match (it.next(), it.next()) {
                (Some((q1, _, t1, p1)), Some((q2, sh, t2, p2))) => {
                    Some((q1, q2, sh, t1, p1, t2, p2))
                }
                _ => None,
            }
        };
        let cand_pw = if nodes_at_lv >= active_w {
            1
        } else {
            (active_w / nodes_at_lv.max(1)).max(1)
        };
        let rep_mul_args = |pw_q: usize| -> (u64, u64, bool) {
            if let Some((q1, q2, sh, t1, p1, t2, p2)) = node_sizes {
                match plan.select_merge_form_node(
                    q1, q2, sh, t1, p1, t2, p2, false, pw_q, shares, cal,
                ) {
                    crate::plan::MergeForm::Separate => (q2.max(p1), t1.max(t2), false),
                    crate::plan::MergeForm::Fused => {
                        let q2_full = q2.saturating_add(sh);
                        let fused_bits = (q2_full + t1).max(p1 + t2);
                        let hi = q2_full.max(t1).max(p1).max(t2);
                        (hi, fused_bits.saturating_sub(hi), true)
                    }
                }
            } else {
                (sample_bits, sample_bits, true)
            }
        };
        let (rep_a0, rep_b0, rep_f0) = rep_mul_args(cand_pw);
        let sample_m = plan.select_mul_method(
            rep_a0,
            rep_b0,
            rep_f0,
            false,
            cand_pw,
            shares,
            cal,
        );
        let est_child_triple_bytes = (0..prev_len)
            .filter_map(|i| {
                if let Some(ref tr) = cur_nodes[i] {
                    Some(((tr.p.limbs.len() + tr.q.limbs.len() + tr.t.limbs.len()) as u64) * 8)
                } else {
                    cur_parked[i].as_ref().map(ParkedTriple::total_bytes)
                }
            })
            .max()
            .unwrap_or((sample_bits / 8).saturating_mul(3));
        let use_parked_merge = plan.out_of_core
            && ctx.store.is_some()
            && (est_child_triple_bytes.saturating_mul(6) > plan.ram_numbers_allocation * 3 / 4
                || matches!(sample_m, MulMethod::Ntt(s) if s.out_of_core));
        let need_ooc_merge = plan.out_of_core
            && ctx.store.is_some()
            && nodes_at_lv >= 2
            && (cur_parked.iter().any(Option::is_some)
                || crate::arena::active_numbers_live_bytes().saturating_mul(2)
                    > plan.ram_numbers_allocation);
        let conc_merges = if use_parked_merge || need_ooc_merge {
            1
        } else if !matches!(sample_m, MulMethod::Ntt(s) if s.out_of_core) {
            if let MulMethod::Ntt(s) = sample_m {
                let grid_1 = (s.k_primes as u64)
                    .saturating_mul(s.rows as u64)
                    .saturating_mul(s.outer_row_bytes() as u64)
                    .max(1);
                let grid_4 = grid_1.saturating_mul(4);
                let max_ram_conc = (plan.ram_transform_allocation / grid_4) as usize;
                if s.rows == 1 {
                    nodes_at_lv.min(active_w).min(max_ram_conc.max(1)).max(1)
                } else {
                    // Fewer nodes at once leave a product more workers and the cache less
                    // crowded, more at once lose less between a product's workers: the count
                    // is the largest that the node's grids and the memory allow. A product
                    // should take no more workers than its grid has rows. With many workers and
                    // grids of few rows the counts that keep to that may have no room in the
                    // cache. The fewest nodes at once that keep to it are then run where their
                    // grids still lie within the caches they run on, crowded but not beyond
                    // them. Where even those do not, the nodes are larger than the cache in
                    // effect and take its rule: four workers each, as many at once as that
                    // gives. And near the top of the tree no count may keep to the rows at
                    // all: the cache alone then decides, the largest count with room, which
                    // also leaves a product the fewest workers. One node at once with every
                    // worker is the choice only where it is the best by these rules, not
                    // where nothing passed.
                    let mut by_rows_and_room: Option<usize> = None;
                    let mut by_rows: Option<(usize, bool)> = None;
                    let mut by_rows_four_each: Option<usize> = None;
                    let mut by_room: Option<usize> = None;
                    for &c in &conc_cands {
                        // (a count that does not go into the level's nodes would leave its last
                        // merges fewer than the count, each with a share of the workers only;
                        // allow non-divisible counts when at least 2 waves amortize any tail)
                        if c < 1
                            || c > nodes_at_lv
                            || c > active_w
                            || (c > 1
                                && nodes_at_lv < c.saturating_mul(2)
                                && !nodes_at_lv.is_multiple_of(c))
                        {
                            continue;
                        }
                        let pw_c = (active_w / c).max(1);
                        let sc = if pw_c == cand_pw {
                            s
                        } else {
                            let (ra, rb, rf) = rep_mul_args(pw_c);
                            if let MulMethod::Ntt(sf) = plan.select_mul_method(
                                ra,
                                rb,
                                rf,
                                false,
                                pw_c,
                                shares,
                                cal,
                            ) {
                                sf
                            } else {
                                continue;
                            }
                        };
                        if sc.out_of_core {
                            continue;
                        }
                        let rows_ok = pw_c <= sc.rows.max(1);
                        let grid_c = (sc.k_primes as u64)
                            .saturating_mul(sc.rows as u64)
                            .saturating_mul(sc.outer_row_bytes() as u64)
                            .max(1);
                        // Several nodes at once hold their grids at once: only where that is at
                        // most half the room for transforms, and in a run that may need all the
                        // memory there is, a sixteenth of it (what a run holds near its end is
                        // more than what is live, by the space freed blocks leave in pieces, and
                        // two large nodes at once were measured to add 5 GB to it at 5e9 digits).
                        let room = if c > 1 {
                            if roomy_run {
                                plan.ram_transform_allocation / 2
                            } else if !plan.out_of_core && h - lv >= 3 {
                                (plan.ram_transform_allocation / 8).saturating_mul(5)
                            } else if !plan.out_of_core
                                || (shares.total_ram >= 800 * 1024 * 1024
                                    && h.saturating_sub(lv) >= 2)
                            {
                                (plan.ram_transform_allocation / 8).saturating_mul(3)
                            } else {
                                plan.ram_transform_allocation / 4
                            }
                        } else {
                            plan.ram_transform_allocation
                        };
                        if (c as u64).saturating_mul(grid_c.saturating_mul(4)) > room {
                            continue;
                        }
                        // By the room the node's transforms take in the last-level cache
                        // (`nodes_at_once_fit`): the largest count that fits is taken.
                        let has_room = crate::plan::nodes_at_once_fit(c, &sc, shares);
                        if rows_ok {
                            if by_rows.is_none() {
                                let grids = 3u64
                                    .saturating_mul(sc.k_primes as u64)
                                    .saturating_mul(sc.n as u64)
                                    .saturating_mul(8);
                                let within =
                                    shares.fits_l3_domains(c as u64, grids, sc.rows, 1, 1);
                                by_rows = Some((c, within));
                            }
                            if c <= (active_w / 4).max(1) {
                                by_rows_four_each = Some(c);
                            }
                            if has_room {
                                by_rows_and_room = Some(c);
                            }
                        }
                        if has_room {
                            by_room = Some(c);
                        }
                    }
                    let by_rows_alone = match by_rows {
                        Some((c, true)) => Some(c),
                        Some((c, false)) => by_rows_four_each.or(Some(c)),
                        None => None,
                    };
                    by_rows_and_room.or(by_rows_alone).or(by_room).unwrap_or(1)
                }
            } else {
                nodes_at_lv.min(active_w).max(1)
            }
        } else if nodes_at_lv >= 2 && !matches!(sample_m, MulMethod::Ntt(_)) {
            nodes_at_lv.min(active_w).max(1)
        } else {
            1
        };
        let par_merges = conc_merges >= 2;
        let prod_workers = if par_merges {
            (active_w / conc_merges).max(1)
        } else {
            active_w
        };
        let est_node_wall_sec = if let Some((q1, q2, sh, t1, p1, t2, p2)) = node_sizes {
            plan.merge_node_worker_sec(
                q1,
                q2,
                sh,
                t1,
                p1,
                t2,
                p2,
                false,
                prod_workers,
                shares,
                cal,
            ) / (active_w as f64)
        } else {
            plan.product_worker_sec(sample_bits, sample_bits, false, prod_workers, shares, cal)
                * 3.0
                / (active_w as f64)
        };

        let mut next_nodes: Vec<Option<BlockTriple>> = (0..nodes_at_lv).map(|_| None).collect();
        let mut next_parked: Vec<Option<ParkedTriple<'_>>> =
            (0..nodes_at_lv).map(|_| None).collect();

        // A resumed run takes the nodes of this level that its checkpoint saved before the level's
        // merges, each as it was loaded: a node in the store stays there until a level goes on
        // from it, so the saved nodes are never all in memory at once in an out-of-core run.
        if let Some(st) = resume {
            for n_idx in 0..nodes_at_lv {
                let Some(saved) = st.take(lv, n_idx as u64) else {
                    continue;
                };
                if use_parked_merge {
                    let pid = 0x1860_0000u64 | ((lv as u64) << 40) | ((n_idx as u64) << 2);
                    next_parked[n_idx] = Some(saved.all_parked(ctx, pid, prod_workers)?);
                } else {
                    match saved.into_ram() {
                        Ok(tr) => next_nodes[n_idx] = Some(tr),
                        Err(pt) => next_parked[n_idx] = Some(pt),
                    }
                }
            }
        }

        if par_merges {
            unpark_all_triples(ctx, lv, &mut cur_nodes, &mut cur_parked, active_w)?;
            // When all nodes at this level run in one simultaneous wave (`nodes_at_lv == conc_merges`),
            // the rightmost node has smaller `Q2, T2` (after dividing levels) and skips `P1 * P2`,
            // so equal worker shares leave its threads idle behind the heavier sibling(s). Share
            // `active_w` in proportion to each node's non-deferred product work so they finish together.
            let node_pws: Vec<usize> =
                if nodes_at_lv == conc_merges && resume.is_none() && ctx.fault_hook.is_none() {
                    let mut sizes = vec![1u64; nodes_at_lv];
                    let mut caps = vec![1usize; nodes_at_lv];
                    for n_idx in 0..nodes_at_lv {
                        if is_covered_by_ancestor(lv, n_idx as u64) {
                            continue;
                        }
                        if 2 * n_idx + 1 < prev_len
                            && let (Some(l), Some(r)) =
                                (&cur_nodes[2 * n_idx], &cur_nodes[2 * n_idx + 1])
                        {
                            let is_rm = n_idx + 1 == nodes_at_lv;
                            let def_p = !is_rm
                                && 2 * conc_merges <= active_w
                                && sample_bits >= 5_000_000;
                            let qt_b1 = r.q.body_bits();
                            let qt_b2 = l.t.body_bits().max(l.q.body_bits());
                            let w_q = (5.0 / 3.0)
                                * plan.product_worker_sec(
                                    qt_b1,
                                    qt_b2,
                                    false,
                                    prod_workers,
                                    shares,
                                    cal,
                                );
                            let w_pt = plan.product_worker_sec(
                                l.p.body_bits(),
                                r.t.body_bits(),
                                false,
                                prod_workers,
                                shares,
                                cal,
                            );
                            let w_pp = if !is_rm && !def_p {
                                plan.product_worker_sec(
                                    l.p.body_bits(),
                                    r.p.body_bits(),
                                    false,
                                    prod_workers,
                                    shares,
                                    cal,
                                )
                            } else {
                                0.0
                            };
                            sizes[n_idx] = ((w_q + w_pt + w_pp) * 1.0e9) as u64 + 1;
                            caps[n_idx] = match plan.select_mul_method(
                                qt_b1,
                                qt_b2,
                                false,
                                false,
                                active_w,
                                shares,
                                cal,
                            ) {
                                MulMethod::Ntt(s) if s.rows > 1 => s.rows.min(active_w),
                                _ => active_w,
                            };
                        }
                    }
                    let mut pw_vec = vec![1usize; nodes_at_lv];
                    let mut rem_w = active_w.saturating_sub(nodes_at_lv);
                    while rem_w > 0 {
                        let mut best: Option<usize> = None;
                        for i in 0..nodes_at_lv {
                            if pw_vec[i] >= caps[i].max(1) {
                                continue;
                            }
                            if best.is_none_or(|b| {
                                (sizes[i] as u128) * (pw_vec[b] as u128)
                                    > (sizes[b] as u128) * (pw_vec[i] as u128)
                            }) {
                                best = Some(i);
                            }
                        }
                        let Some(b) = best else { break };
                        pw_vec[b] += 1;
                        rem_w -= 1;
                    }
                    pw_vec
                } else {
                    Vec::new()
                };
            let node_pws_ref: &[usize] = &node_pws;
            let lpt_order = resume.is_none()
                && ctx.fault_hook.is_none()
                && crate::arena::active_numbers_live_bytes().saturating_mul(2)
                    <= plan.ram_numbers_allocation;

            struct StealablePSlot {
                n_idx: usize,
                pid: u64,
                lp: std::cell::UnsafeCell<BigNum>,
                rp: std::cell::UnsafeCell<BigNum>,
                claimed: AtomicBool,
                refs: AtomicUsize,
                out: std::cell::UnsafeCell<Option<BigNum>>,
            }
            // SAFETY: `lp` and `rp` are initialized before `par_for_max` and accessed exclusively
            // as shared `&BigNum` until `refs` drops to 0 (`AcqRel`); `out` is written at most once
            // by the `claimed` CAS winner and read on the main thread after `par_for_max` joins.
            unsafe impl Sync for StealablePSlot {}

            let mut steal_slots: Vec<StealablePSlot> = Vec::new();
            let mut steal_idx_for_node: Vec<Option<usize>> = vec![None; nodes_at_lv];
            if 2 * conc_merges <= active_w
                && sample_bits >= 5_000_000
                && resume.is_none()
                && ctx.fault_hook.is_none()
            {
                let wave_start = nodes_at_lv.saturating_sub(conc_merges);
                for step in wave_start..nodes_at_lv {
                    let n_idx = if lpt_order {
                        step
                    } else {
                        nodes_at_lv - 1 - step
                    };
                    if n_idx + 1 >= nodes_at_lv || is_covered_by_ancestor(lv, n_idx as u64) {
                        continue;
                    }
                    let node_pw = node_pws_ref.get(n_idx).copied().unwrap_or(prod_workers).max(1);
                    let can_pre_steal = if let (Some(l), Some(r)) =
                        (&cur_nodes[2 * n_idx], &cur_nodes[2 * n_idx + 1])
                    {
                        let form = plan.select_merge_form_node(
                            l.q.body_bits(),
                            r.q.body_bits(),
                            r.q.shift,
                            l.t.body_bits(),
                            l.p.body_bits(),
                            r.t.body_bits(),
                            r.p.body_bits(),
                            false,
                            node_pw,
                            shares,
                            cal,
                        );
                        if matches!(form, MergeForm::Separate) {
                            let pt_m = plan.select_mul_method(
                                l.p.body_bits(),
                                r.t.body_bits(),
                                false,
                                false,
                                node_pw,
                                shares,
                                cal,
                            );
                            let pp_m = plan.select_mul_method(
                                l.p.body_bits(),
                                r.p.body_bits(),
                                false,
                                false,
                                node_pw,
                                shares,
                                cal,
                            );
                            !same_transform_footprint(&pt_m, &pp_m)
                                && shared_method_of_unequal_pair(
                                    plan,
                                    shares,
                                    cal,
                                    node_pw,
                                    l.p.body_bits(),
                                    r.t.body_bits(),
                                    r.p.body_bits(),
                                )
                                .is_none()
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if can_pre_steal {
                        let l = cur_nodes[2 * n_idx].as_mut().unwrap();
                        let lp = std::mem::replace(&mut l.p, BigNum::zero());
                        let r = cur_nodes[2 * n_idx + 1].as_mut().unwrap();
                        let rp = std::mem::replace(&mut r.p, BigNum::zero());
                        let _ = lp.w0();
                        let _ = rp.w0();
                        let base_pid =
                            0x1000_0000u64 | ((lv as u64) << 40) | ((n_idx as u64) << 4);
                        let si = steal_slots.len();
                        steal_slots.push(StealablePSlot {
                            n_idx,
                            pid: base_pid + 3,
                            lp: std::cell::UnsafeCell::new(lp),
                            rp: std::cell::UnsafeCell::new(rp),
                            claimed: AtomicBool::new(false),
                            refs: AtomicUsize::new(2),
                            out: std::cell::UnsafeCell::new(None),
                        });
                        steal_idx_for_node[n_idx] = Some(si);
                    }
                }
            }
            let release_steal_ref = |slot: &StealablePSlot| {
                if slot.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
                    unsafe {
                        let lp = &mut *slot.lp.get();
                        let rp = &mut *slot.rp.get();
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut lp.limbs));
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut rp.limbs));
                    }
                }
            };

            let mut deferred_ps: Vec<Option<(usize, DeferredProduct)>> =
                (0..nodes_at_lv).map(|_| None).collect();
            let def_ptr = deferred_ps.as_mut_ptr() as usize;
            let next_ptr = next_nodes.as_mut_ptr() as usize;
            let prev_ptr = cur_nodes.as_mut_ptr() as usize;
            let lv_err: Mutex<Option<MulError>> = Mutex::new(None);
            let has_lv_err = AtomicBool::new(false);
            let live_merge_total = (0..nodes_at_lv)
                .filter(|&i| {
                    2 * i + 1 < prev_len
                        && !resume.is_some_and(|st| st.has(lv, i as u64))
                        && !is_covered_by_ancestor(lv, i as u64)
                })
                .count();
            let rem_merges_ctr = AtomicUsize::new(live_merge_total);
            ctx.sched.par_for_max(nodes_at_lv, 1, conc_merges, |step| {
                let n_idx = if lpt_order {
                    step
                } else {
                    nodes_at_lv - 1 - step
                };
                let idx_u64 = n_idx as u64;
                if is_covered_by_ancestor(lv, idx_u64) {
                    return;
                }
                if 2 * n_idx + 1 >= prev_len {
                    if !has_lv_err.load(Ordering::Relaxed) {
                        unsafe {
                            let pp = prev_ptr as *mut Option<BlockTriple>;
                            let left = (*pp.add(2 * n_idx)).take().expect("left child present");
                            *(next_ptr as *mut Option<BlockTriple>).add(n_idx) = Some(left);
                        }
                    }
                    return;
                }
                if has_lv_err.load(Ordering::Relaxed) {
                    if let Some(si) = steal_idx_for_node[n_idx] {
                        release_steal_ref(&steal_slots[si]);
                    }
                    rem_merges_ctr.fetch_sub(1, Ordering::AcqRel);
                    return;
                }
                let (left, right) = unsafe {
                    let pp = prev_ptr as *mut Option<BlockTriple>;
                    (
                        (*pp.add(2 * n_idx)).take().expect("left child present"),
                        (*pp.add(2 * n_idx + 1))
                            .take()
                            .expect("right child present"),
                    )
                };
                let is_rightmost = n_idx + 1 == nodes_at_lv;
                let steal_si = steal_idx_for_node[n_idx];
                let ext_lp = steal_si.map(|si| unsafe { &*steal_slots[si].lp.get() });
                // P1 * P2 of the level's last merges is put off only where a merge has two workers
                // or more: with a worker a merge, the products put off would run a worker each
                // again and nothing would be gained.
                let defer_p = steal_si.is_none()
                    && !is_rightmost
                    && 2 * conc_merges <= active_w
                    && sample_bits >= 5_000_000
                    && step + conc_merges >= nodes_at_lv
                    && resume.is_none()
                    && ctx.fault_hook.is_none();
                let node_pw = node_pws_ref.get(n_idx).copied().unwrap_or(prod_workers);
                let merge_out = merge_pair_inner(
                    ctx,
                    plan,
                    shares,
                    cal,
                    lv,
                    idx_u64,
                    is_rightmost,
                    node_pw,
                    Some((&rem_merges_ctr, conc_merges)),
                    defer_p,
                    ext_lp,
                    left,
                    right,
                );
                if let Some(si) = steal_si {
                    release_steal_ref(&steal_slots[si]);
                }
                rem_merges_ctr.fetch_sub(1, Ordering::AcqRel);
                match merge_out {
                    Ok((tr, def_opt)) => unsafe {
                        *(next_ptr as *mut Option<BlockTriple>).add(n_idx) = Some(tr);
                        if let Some(dp) = def_opt {
                            *(def_ptr as *mut Option<(usize, DeferredProduct)>).add(n_idx) =
                                Some((n_idx, dp));
                        }
                    },
                    Err(e) => {
                        has_lv_err.store(true, Ordering::Relaxed);
                        let mut g = lv_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        return;
                    }
                }
                for slot in &steal_slots {
                    if has_lv_err.load(Ordering::Relaxed) {
                        break;
                    }
                    if !slot.claimed.load(Ordering::Relaxed)
                        && slot
                            .claimed
                            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                            .is_ok()
                    {
                        let rem_m = rem_merges_ctr.load(Ordering::Acquire);
                        let steal_pw = if rem_m == 0 {
                            active_w
                        } else {
                            (active_w / (rem_m + 1).min(conc_merges).max(1)).max(node_pw)
                        };
                        let (lp_ref, rp_ref) = unsafe { (&*slot.lp.get(), &*slot.rp.get()) };
                        let pp_m = plan.select_mul_method(
                            lp_ref.body_bits(),
                            rp_ref.body_bits(),
                            false,
                            false,
                            steal_pw,
                            shares,
                            cal,
                        );
                        let res = ctx.mul_whole_immut(slot.pid, &pp_m, lp_ref, rp_ref);
                        release_steal_ref(slot);
                        match res {
                            Ok(p_bn) => unsafe {
                                *slot.out.get() = Some(p_bn);
                            },
                            Err(e) => {
                                has_lv_err.store(true, Ordering::Relaxed);
                                let mut g = lv_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                        }
                    }
                }
            });
            if let Some(e) = lv_err.into_inner().unwrap() {
                for slot in &steal_slots {
                    if !slot.claimed.load(Ordering::Acquire) {
                        release_steal_ref(slot);
                    }
                    if let Some(p_bn) = unsafe { (*slot.out.get()).take() } {
                        crate::limb::put_limb_buf(p_bn.into_limbs());
                    }
                }
                return Err(e);
            }
            let mut defs: Vec<(usize, DeferredProduct)> =
                deferred_ps.into_iter().flatten().collect();
            for slot in steal_slots {
                if slot.claimed.load(Ordering::Acquire) {
                    if let Some(p_bn) = unsafe { (*slot.out.get()).take() }
                        && let Some(ref mut tr) = next_nodes[slot.n_idx]
                    {
                        tr.p = p_bn;
                    }
                } else {
                    debug_assert_eq!(slot.refs.load(Ordering::Acquire), 1);
                    let lp = slot.lp.into_inner();
                    let rp = slot.rp.into_inner();
                    defs.push((slot.n_idx, (slot.pid, lp, rp)));
                }
            }
            let mut def_off = 0usize;
            while def_off < defs.len() {
                let rem = defs.len() - def_off;
                // as many at once as are left and as the merges ran, by an even share of the workers
                let batch = if rem == 1 {
                    1usize
                } else if rem <= conc_merges && active_w >= rem.saturating_mul(2) {
                    rem
                } else {
                    conc_cands
                        .iter()
                        .rev()
                        .copied()
                        .find(|&c| c <= rem && c <= conc_merges)
                        .unwrap_or(1)
                };
                let batch_pw = (active_w / batch).max(1);
                if batch == 1 {
                    let (n_idx, (pid, ref mut lp, ref mut rp)) = defs[def_off];
                    let pp_m = plan.select_mul_method(
                        lp.body_bits(),
                        rp.body_bits(),
                        false,
                        false,
                        batch_pw,
                        shares,
                        cal,
                    );
                    let p_bn = ctx.mul_whole(pid, &pp_m, lp, rp)?;
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut lp.limbs));
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut rp.limbs));
                    if let Some(ref mut tr) = next_nodes[n_idx] {
                        tr.p = p_bn;
                    }
                } else {
                    let slice_ptr = unsafe { defs.as_mut_ptr().add(def_off) } as usize;
                    let def_err: Mutex<Option<MulError>> = Mutex::new(None);
                    let has_def_err = AtomicBool::new(false);
                    ctx.sched.par_for_max(batch, 1, batch, |bi| {
                        if has_def_err.load(Ordering::Relaxed) {
                            return;
                        }
                        let bi_pw = (active_w / batch + usize::from(bi < (active_w % batch))).max(1);
                        let (n_idx, (pid, lp, rp)) = unsafe {
                            &mut *(slice_ptr as *mut (usize, DeferredProduct)).add(bi)
                        };
                        let pp_m = plan.select_mul_method(
                            lp.body_bits(),
                            rp.body_bits(),
                            false,
                            false,
                            bi_pw,
                            shares,
                            cal,
                        );
                        match ctx.mul_whole(*pid, &pp_m, lp, rp) {
                            Ok(p_bn) => {
                                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut lp.limbs));
                                crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut rp.limbs));
                                unsafe {
                                    if let Some(ref mut tr) =
                                        *(next_ptr as *mut Option<BlockTriple>).add(*n_idx)
                                    {
                                        tr.p = p_bn;
                                    }
                                }
                            }
                            Err(e) => {
                                has_def_err.store(true, Ordering::Relaxed);
                                let mut g = def_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                            }
                        }
                    });
                    if let Some(e) = def_err.into_inner().unwrap() {
                        return Err(e);
                    }
                }
                def_off += batch;
            }
            planned_work_since_ckpt += est_node_wall_sec * (nodes_at_lv as f64);
        } else if use_parked_merge {
            // Section 6 & 10: stream large merges directly store-to-store so peak RAM stays
            // strictly bounded (`over_cap == 0, system == 0`) even at root (`nodes_at_lv == 1`).
            let usable_cap_pm = shares.usable_ram();
            for i in 0..cur_nodes.len() {
                if let Some(tr) = cur_nodes[i].take() {
                    let tr_b =
                        ((tr.p.limbs.len() + tr.q.limbs.len() + tr.t.limbs.len()) as u64)
                            .saturating_mul(8);
                    if i == 0
                        && nodes_at_lv >= 2
                        && usable_cap_pm >= 2560 * 1024 * 1024
                        && tr_b <= usable_cap_pm / 5
                    {
                        cur_parked[0] = Some(ParkedTriple {
                            p: crate::mul::MaybeParked::Ram(tr.p),
                            q: crate::mul::MaybeParked::Ram(tr.q),
                            t: crate::mul::MaybeParked::Ram(tr.t),
                            factor_removed_level: tr.factor_removed_level,
                        });
                    } else {
                        let pid = 0x1850_0000u64 | ((lv as u64) << 40) | ((i as u64) << 2);
                        cur_parked[i] = Some(park_block_triple_streaming(ctx, pid, tr, prod_workers)?);
                    }
                }
            }

            for n_idx in 0..nodes_at_lv {
                let idx_u64 = n_idx as u64;
                if is_covered_by_ancestor(lv, idx_u64) {
                    continue;
                }
                if 2 * n_idx + 1 >= prev_len {
                    if let Some(pt) = cur_parked[2 * n_idx].take() {
                        next_parked[n_idx] = Some(pt);
                    }
                    continue;
                }
                let left = cur_parked[2 * n_idx]
                    .take()
                    .expect("left parked child present");
                let right = cur_parked[2 * n_idx + 1]
                    .take()
                    .expect("right parked child present");
                let merged_pt = merge_pair_parked(
                    ctx,
                    plan,
                    shares,
                    cal,
                    lv,
                    idx_u64,
                    n_idx + 1 == nodes_at_lv,
                    prod_workers,
                    left,
                    right,
                )?;
                next_parked[n_idx] = Some(merged_pt);
                planned_work_since_ckpt += est_node_wall_sec;
                if n_idx + 1 < nodes_at_lv
                    && let Some(sink) = ckpt_due()
                    && plan.checkpoint_mult > 0.0
                    && planned_work_since_ckpt
                        >= plan.checkpoint_mult * plan.est_checkpoint_write_sec
                {
                    let mut live_refs: Vec<SeriesCkptNode<'_>> =
                        Vec::with_capacity(next_parked.len() + cur_parked.len());
                    for (i, slot) in next_parked.iter().enumerate() {
                        if let Some(pt) = slot {
                            live_refs.push(pt.as_ckpt_node(lv, i as u64));
                        }
                    }
                    for (i, slot) in cur_parked.iter().enumerate() {
                        if let Some(pt) = slot {
                            live_refs.push(pt.as_ckpt_node(lv - 1, i as u64));
                        }
                    }
                    if sink.maybe_checkpoint_series(lv - 1, &live_refs, planned_work_since_ckpt)? {
                        planned_work_since_ckpt = 0.0;
                    }
                }
            }
        } else if need_ooc_merge {
            // Section 6 & 10: keep inactive `BlockTriple`s parked in `Store` and move them on
            // `supi-loader` (writing the previous parent and prefetching the next child pair)
            // while workers compute `merge_pair` on the active pair!
            let st = ctx.store.unwrap();
            let mut active_indices: Vec<usize> = Vec::with_capacity(nodes_at_lv);
            for n_idx in 0..nodes_at_lv {
                let idx_u64 = n_idx as u64;
                if is_covered_by_ancestor(lv, idx_u64) {
                    continue;
                }
                if 2 * n_idx + 1 >= prev_len {
                    if let Some(tr) = cur_nodes[2 * n_idx].take() {
                        next_nodes[n_idx] = Some(tr);
                    } else if let Some(pt) = cur_parked[2 * n_idx].take() {
                        next_parked[n_idx] = Some(pt);
                    }
                    continue;
                }
                active_indices.push(n_idx);
            }

            if active_indices.len() == 1 {
                let n_idx = active_indices[0];
                let pid_base = 0x1800_0000u64 | ((lv as u64) << 40) | ((n_idx as u64) << 2);
                let left = take_or_unpark_triple(
                    ctx,
                    pid_base,
                    2 * n_idx,
                    &mut cur_nodes,
                    &mut cur_parked,
                    prod_workers,
                )?;
                let right = take_or_unpark_triple(
                    ctx,
                    pid_base + 1,
                    2 * n_idx + 1,
                    &mut cur_nodes,
                    &mut cur_parked,
                    prod_workers,
                )?;
                next_nodes[n_idx] = Some(merge_pair(
                    ctx,
                    plan,
                    shares,
                    cal,
                    lv,
                    n_idx as u64,
                    n_idx + 1 == nodes_at_lv,
                    prod_workers,
                    left,
                    right,
                )?);
                planned_work_since_ckpt += est_node_wall_sec;
            } else if active_indices.len() >= 2 {
                // Stream-park inactive `cur_nodes` upfront (bounded <= 8 MiB staging each) so
                // transitioning from in-RAM levels never stacks full-size `AlignedSlotBuf`s in RAM.
                for &m in &active_indices[1..] {
                    let pid_m = 0x1800_0000u64 | ((lv as u64) << 40) | ((m as u64) << 2);
                    for child_i in [2 * m, 2 * m + 1] {
                        if let Some(tr) = cur_nodes[child_i].take() {
                            cur_parked[child_i] = Some(park_block_triple_streaming(
                                ctx,
                                pid_m,
                                tr,
                                prod_workers,
                            )?);
                        }
                    }
                }
                let keep_first_two_in_ram = est_child_triple_bytes.saturating_mul(12)
                    <= plan.ram_numbers_allocation * 3 / 4;
                let m0 = active_indices[0];
                let pid0 = 0x1800_0000u64 | ((lv as u64) << 40) | ((m0 as u64) << 2);
                let mut cur_left_opt = Some(take_or_unpark_triple(
                    ctx,
                    pid0,
                    2 * m0,
                    &mut cur_nodes,
                    &mut cur_parked,
                    prod_workers,
                )?);
                let mut cur_right_opt = Some(take_or_unpark_triple(
                    ctx,
                    pid0 + 1,
                    2 * m0 + 1,
                    &mut cur_nodes,
                    &mut cur_parked,
                    prod_workers,
                )?);

                let mut pending_writes: Vec<crate::mul::PreparedWriteJob> = Vec::new();

                for (step_i, &n_idx) in active_indices.iter().enumerate() {
                    let has_next = step_i + 1 < active_indices.len();
                    let next_reads = if has_next {
                        let m_next = active_indices[step_i + 1];
                        let pid_n = 0x1800_0000u64 | ((lv as u64) << 40) | ((m_next as u64) << 2);
                        let rl = match cur_parked[2 * m_next].as_ref() {
                            Some(pt) => Some(pt.prepare_read_triple(pid_n)?),
                            None => None,
                        };
                        let rr = match cur_parked[2 * m_next + 1].as_ref() {
                            Some(pt) => Some(pt.prepare_read_triple(pid_n + 1)?),
                            None => None,
                        };
                        Some((rl, rr))
                    } else {
                        None
                    };
                    let writes_now = std::mem::take(&mut pending_writes);
                    let loader_h = (!writes_now.is_empty() || next_reads.is_some()).then(|| {
                        st.submit_loader_scoped(move || {
                            for wj in writes_now {
                                wj.execute(st)?;
                            }
                            if let Some((mut rl_opt, mut rr_opt)) = next_reads {
                                if let Some(ref mut arr) = rl_opt {
                                    for s in arr.iter_mut().flatten() {
                                        s.execute_read(st, ctx.telemetry)?;
                                    }
                                }
                                if let Some(ref mut arr) = rr_opt {
                                    for s in arr.iter_mut().flatten() {
                                        s.execute_read(st, ctx.telemetry)?;
                                    }
                                }
                                Ok::<_, crate::store::StoreError>(Some((rl_opt, rr_opt)))
                            } else {
                                Ok(None)
                            }
                        })
                    });

                    let merge_res = merge_pair(
                        ctx,
                        plan,
                        shares,
                        cal,
                        lv,
                        n_idx as u64,
                        n_idx + 1 == nodes_at_lv,
                        prod_workers,
                        cur_left_opt.take().unwrap(),
                        cur_right_opt.take().unwrap(),
                    );

                    let pid_io = 0x1800_0000u64 | ((lv as u64) << 40) | ((n_idx as u64) << 2);
                    let prefetched = if let Some(h) = loader_h {
                        match h.wait() {
                            Ok(v) => v,
                            Err(_) => return Err(MulError::NeedRollback(pid_io)),
                        }
                    } else {
                        None
                    };
                    let merged = merge_res?;

                    if has_next {
                        let m_next = active_indices[step_i + 1];
                        let pid_n = 0x1800_0000u64 | ((lv as u64) << 40) | ((m_next as u64) << 2);
                        let (rl_opt, rr_opt) = prefetched.unwrap_or((None, None));
                        cur_left_opt = Some(if let Some(pt) = cur_parked[2 * m_next].take() {
                            pt.finish_unpark_triple(
                                ctx,
                                rl_opt.unwrap(),
                                pid_n,
                                prod_workers,
                            )?
                        } else {
                            cur_nodes[2 * m_next].take().expect("left child present")
                        });
                        cur_right_opt = Some(if let Some(pt) = cur_parked[2 * m_next + 1].take() {
                            pt.finish_unpark_triple(
                                ctx,
                                rr_opt.unwrap(),
                                pid_n + 1,
                                prod_workers,
                            )?
                        } else {
                            cur_nodes[2 * m_next + 1]
                                .take()
                                .expect("right child present")
                        });
                    }

                    // Keep `(0, 1)` in RAM only when they stay comfortably within `ram_numbers_allocation`;
                    // otherwise park all outputs so peak RAM never stacks across levels!
                    if !keep_first_two_in_ram || n_idx >= 2 {
                        let (pt, mut wjobs) =
                            prepare_park_triple(ctx, pid_io + 2, merged, prod_workers)?;
                        next_parked[n_idx] = Some(pt);
                        pending_writes.append(&mut wjobs);
                    } else {
                        next_nodes[n_idx] = Some(merged);
                    }
                    planned_work_since_ckpt += est_node_wall_sec;
                    if has_next
                        && let Some(sink) = ckpt_due()
                        && plan.checkpoint_mult > 0.0
                        && planned_work_since_ckpt
                            >= plan.checkpoint_mult * plan.est_checkpoint_write_sec
                    {
                        let writes_flush = std::mem::take(&mut pending_writes);
                        if !writes_flush.is_empty() {
                            st.submit_loader_scoped(move || {
                                for wj in writes_flush {
                                    wj.execute(st)?;
                                }
                                Ok::<_, crate::store::StoreError>(())
                            })
                            .wait()
                            .map_err(|_| MulError::NeedRollback(pid_io + 3))?;
                        }
                        let m_next = active_indices[step_i + 1];
                        let mut live_refs: Vec<SeriesCkptNode<'_>> =
                            Vec::with_capacity(next_nodes.len() + cur_nodes.len());
                        for (i, slot) in next_nodes.iter().enumerate() {
                            if let Some(tr) = slot {
                                live_refs.push(SeriesCkptNode {
                                    level: lv,
                                    index: i as u64,
                                    factor_removed_level: tr.factor_removed_level,
                                    p: SeriesCkptVal::Ram(&tr.p),
                                    q: SeriesCkptVal::Ram(&tr.q),
                                    t: SeriesCkptVal::Ram(&tr.t),
                                });
                            }
                        }
                        for (i, slot) in next_parked.iter().enumerate() {
                            if let Some(pt) = slot {
                                live_refs.push(pt.as_ckpt_node(lv, i as u64));
                            }
                        }
                        if let Some(ref tr) = cur_left_opt {
                            live_refs.push(SeriesCkptNode {
                                level: lv - 1,
                                index: (2 * m_next) as u64,
                                factor_removed_level: tr.factor_removed_level,
                                p: SeriesCkptVal::Ram(&tr.p),
                                q: SeriesCkptVal::Ram(&tr.q),
                                t: SeriesCkptVal::Ram(&tr.t),
                            });
                        }
                        if let Some(ref tr) = cur_right_opt {
                            live_refs.push(SeriesCkptNode {
                                level: lv - 1,
                                index: (2 * m_next + 1) as u64,
                                factor_removed_level: tr.factor_removed_level,
                                p: SeriesCkptVal::Ram(&tr.p),
                                q: SeriesCkptVal::Ram(&tr.q),
                                t: SeriesCkptVal::Ram(&tr.t),
                            });
                        }
                        for (i, slot) in cur_nodes.iter().enumerate() {
                            if let Some(tr) = slot {
                                live_refs.push(SeriesCkptNode {
                                    level: lv - 1,
                                    index: i as u64,
                                    factor_removed_level: tr.factor_removed_level,
                                    p: SeriesCkptVal::Ram(&tr.p),
                                    q: SeriesCkptVal::Ram(&tr.q),
                                    t: SeriesCkptVal::Ram(&tr.t),
                                });
                            }
                        }
                        for (i, slot) in cur_parked.iter().enumerate() {
                            if let Some(pt) = slot {
                                live_refs.push(pt.as_ckpt_node(lv - 1, i as u64));
                            }
                        }
                        if sink.maybe_checkpoint_series(
                            lv - 1,
                            &live_refs,
                            planned_work_since_ckpt,
                        )? {
                            planned_work_since_ckpt = 0.0;
                        }
                    }
                }
                let writes_tail = std::mem::take(&mut pending_writes);
                if !writes_tail.is_empty() {
                    let pid_tail = 0x1800_0000u64 | ((lv as u64) << 40) | 0xFFFF;
                    st.submit_loader_scoped(move || {
                        for wj in writes_tail {
                            wj.execute(st)?;
                        }
                        Ok::<_, crate::store::StoreError>(())
                    })
                    .wait()
                    .map_err(|_| MulError::NeedRollback(pid_tail))?;
                }
            }
        } else {
            for n_idx in 0..nodes_at_lv {
                let idx_u64 = n_idx as u64;
                if is_covered_by_ancestor(lv, idx_u64) {
                    continue;
                }
                if 2 * n_idx + 1 >= prev_len {
                    if let Some(tr) = cur_nodes[2 * n_idx].take() {
                        next_nodes[n_idx] = Some(tr);
                    } else if let Some(pt) = cur_parked[2 * n_idx].take() {
                        next_parked[n_idx] = Some(pt);
                    }
                    continue;
                }
                let pid_base = 0x1800_0000u64 | ((lv as u64) << 40) | (idx_u64 << 2);
                let left = take_or_unpark_triple(
                    ctx,
                    pid_base,
                    2 * n_idx,
                    &mut cur_nodes,
                    &mut cur_parked,
                    prod_workers,
                )?;
                let right = take_or_unpark_triple(
                    ctx,
                    pid_base + 1,
                    2 * n_idx + 1,
                    &mut cur_nodes,
                    &mut cur_parked,
                    prod_workers,
                )?;
                let is_rightmost = n_idx + 1 == nodes_at_lv;
                next_nodes[n_idx] = Some(merge_pair(
                    ctx,
                    plan,
                    shares,
                    cal,
                    lv,
                    idx_u64,
                    is_rightmost,
                    prod_workers,
                    left,
                    right,
                )?);
                planned_work_since_ckpt += est_node_wall_sec;
                if n_idx + 1 < nodes_at_lv
                    && let Some(sink) = ckpt_due()
                    && plan.checkpoint_mult > 0.0
                    && planned_work_since_ckpt
                        >= plan.checkpoint_mult * plan.est_checkpoint_write_sec
                {
                    let mut live_refs: Vec<SeriesCkptNode<'_>> =
                        Vec::with_capacity(next_nodes.len() + cur_nodes.len());
                    for (i, slot) in next_nodes.iter().enumerate() {
                        if let Some(tr) = slot {
                            live_refs.push(SeriesCkptNode {
                                level: lv,
                                index: i as u64,
                                factor_removed_level: tr.factor_removed_level,
                                p: SeriesCkptVal::Ram(&tr.p),
                                q: SeriesCkptVal::Ram(&tr.q),
                                t: SeriesCkptVal::Ram(&tr.t),
                            });
                        }
                    }
                    for (i, slot) in next_parked.iter().enumerate() {
                        if let Some(pt) = slot {
                            live_refs.push(pt.as_ckpt_node(lv, i as u64));
                        }
                    }
                    for (i, slot) in cur_nodes.iter().enumerate() {
                        if let Some(tr) = slot {
                            live_refs.push(SeriesCkptNode {
                                level: lv - 1,
                                index: i as u64,
                                factor_removed_level: tr.factor_removed_level,
                                p: SeriesCkptVal::Ram(&tr.p),
                                q: SeriesCkptVal::Ram(&tr.q),
                                t: SeriesCkptVal::Ram(&tr.t),
                            });
                        }
                    }
                    for (i, slot) in cur_parked.iter().enumerate() {
                        if let Some(pt) = slot {
                            live_refs.push(pt.as_ckpt_node(lv - 1, i as u64));
                        }
                    }
                    if sink.maybe_checkpoint_series(lv - 1, &live_refs, planned_work_since_ckpt)? {
                        planned_work_since_ckpt = 0.0;
                    }
                }
            }
        }
        cur_nodes = next_nodes;
        cur_parked = next_parked;
        }

        // If `lv` is a dividing level, build `F_lv` and its inverse once and divide every live node
        // at level `lv` (that was not already loaded post-division from `resume`)!
        if let Some(div_plan) = plan.dividing_levels.iter().find(|d| d.level == lv) {
            let full_nodes = (active_series_terms(plan)
                / plan.leaf_len.saturating_mul(1u64 << lv).max(1)) as usize;
            let full_nodes = full_nodes.min(nodes_at_lv);
            let use_ooc_div = plan.out_of_core
                && ctx.store.is_some()
                && (cur_parked.iter().any(Option::is_some)
                    || crate::arena::active_numbers_live_bytes().saturating_mul(2)
                        > plan.ram_numbers_allocation);
            if use_ooc_div {
                let st = ctx.store.unwrap();
                let mut max_num_limbs = 0usize;
                let mut max_q_limbs = 0usize;
                let mut max_p_limbs = 0usize;
                let mut div_active: Vec<usize> = Vec::with_capacity(full_nodes);
                for n_idx in 0..full_nodes {
                    if let Some(ref tr) = cur_nodes[n_idx] {
                        if tr.factor_removed_level < lv {
                            div_active.push(n_idx);
                            let (pl, ql, tl) = (tr.p.limbs.len(), tr.q.limbs.len(), tr.t.limbs.len());
                            max_num_limbs = max_num_limbs.max(pl.max(ql).max(tl));
                            max_q_limbs = max_q_limbs.max(ql);
                            max_p_limbs = max_p_limbs.max(pl);
                        }
                    } else if let Some(ref pt) = cur_parked[n_idx] {
                        if pt.factor_removed_level < lv {
                            div_active.push(n_idx);
                            let (pl, ql, tl) = pt.limb_lens();
                            max_num_limbs = max_num_limbs.max(pl.max(ql).max(tl));
                            max_q_limbs = max_q_limbs.max(ql);
                            max_p_limbs = max_p_limbs.max(pl);
                        }
                    }
                }
                if !div_active.is_empty() && max_num_limbs > 0 {
                    let est_q_bits = (max_num_limbs as u64)
                        .saturating_mul(64)
                        .saturating_sub(div_plan.est_factor_bits)
                        .max(64);
                    let usable_cap_div = shares.usable_ram();
                    let use_parked_div = (defer_sub_root_div && lv == completed_lv)
                        || div_plan.block_terms.saturating_mul(480) > usable_cap_div
                        || (max_num_limbs as u64).saturating_mul(8 * 5)
                            > plan.ram_numbers_allocation * 3 / 4
                        || (cur_parked.iter().any(Option::is_some)
                            && (max_num_limbs as u64).saturating_mul(8 * 4)
                                > plan.ram_numbers_allocation / 2);
                    if use_parked_div {
                        // Stream-park any remaining RAM triples before dividing store-to-store!
                        for i in 0..cur_nodes.len() {
                            if let Some(tr) = cur_nodes[i].take() {
                                let pid = 0x2010_0000u64 | ((lv as u64) << 40) | ((i as u64) << 2);
                                cur_parked[i] =
                                    Some(park_block_triple_streaming(ctx, pid, tr, active_w)?);
                            }
                        }

                        let l_cur = div_plan.block_terms;
                        let l_prev = if div_plan.prev_div_level == 0 {
                            0
                        } else {
                            plan.leaf_len.saturating_mul(1u64 << div_plan.prev_div_level)
                        };
                        let span_m = div_plan.level - div_plan.prev_div_level;
                        let factor_bn =
                            build_level_factor(ctx, plan, shares, cal, &primes, l_cur, l_prev, span_m)?;
                        let factor_limbs_w0 = factor_bn.limbs_w0();
                        let factor_is_one = factor_bn.limbs.len() == 1 && factor_bn.limbs[0] == 1;
                        if factor_is_one {
                            crate::limb::put_limb_buf(factor_bn.into_limbs());
                            for &n_idx in &div_active {
                                if let Some(ref mut pt) = cur_parked[n_idx] {
                                    pt.factor_removed_level = lv;
                                }
                            }
                        } else {
                            let fac_len = factor_bn.limbs.len();
                            let max_quot_limbs = max_num_limbs
                                .saturating_sub(fac_len)
                                .saturating_add(2)
                                .max(2);
                            let factor_mp = if (fac_len as u64) * 8
                                > plan.ram_numbers_allocation / 8
                            {
                                crate::mul::MaybeParked::Parked(
                                    crate::mul::ParkedBigNum::park_bignum_sync(
                                        ctx,
                                        0x2020_0000u64 | ((lv as u64) << 40),
                                        factor_bn,
                                        active_w,
                                    )?,
                                )
                            } else {
                                crate::mul::MaybeParked::Ram(factor_bn)
                            };
                            let inv_mp = build_hensel_inverse_parked(
                                ctx,
                                plan,
                                shares,
                                cal,
                                &factor_mp,
                                max_quot_limbs,
                            )?;
                            for &n_idx in &div_active {
                                let Some(pt) = cur_parked[n_idx].take() else {
                                    continue;
                                };
                                let pid_base =
                                    0x2000_0000u64 | ((lv as u64) << 40) | ((n_idx as u64) << 2);
                                let is_rightmost = n_idx + 1 == nodes_at_lv;
                                let q = divide_parked_exact(
                                    ctx,
                                    plan,
                                    shares,
                                    cal,
                                    active_w,
                                    pid_base,
                                    pt.q,
                                    &factor_mp,
                                    factor_limbs_w0,
                                    &inv_mp,
                                )?;
                                let t = divide_parked_exact(
                                    ctx,
                                    plan,
                                    shares,
                                    cal,
                                    active_w,
                                    pid_base + 1,
                                    pt.t,
                                    &factor_mp,
                                    factor_limbs_w0,
                                    &inv_mp,
                                )?;
                                let p = if is_rightmost {
                                    drop(pt.p);
                                    crate::mul::MaybeParked::Ram(BigNum::zero())
                                } else {
                                    divide_parked_exact(
                                        ctx,
                                        plan,
                                        shares,
                                        cal,
                                        active_w,
                                        pid_base + 2,
                                        pt.p,
                                        &factor_mp,
                                        factor_limbs_w0,
                                        &inv_mp,
                                    )?
                                };
                                cur_parked[n_idx] = Some(ParkedTriple {
                                    p,
                                    q,
                                    t,
                                    factor_removed_level: lv,
                                });
                            }
                            drop(inv_mp);
                            drop(factor_mp);
                            if usable_cap_div < 768 * 1024 * 1024 {
                                ctx.clear_ooc_transient_caches();
                            }
                        }
                        planned_work_since_ckpt += (div_active.len() as f64)
                            * 3.0
                            * plan.product_worker_sec(
                                est_q_bits,
                                est_q_bits,
                                false,
                                active_w,
                                shares,
                                cal,
                            )
                            / (active_w as f64);
                    } else {
                    let mut divisor = prepare_level_divisor_ext(
                        ctx,
                        plan,
                        shares,
                        cal,
                        &primes,
                        div_plan,
                        None,
                        max_num_limbs,
                        max_q_limbs,
                        max_p_limbs,
                        active_w,
                        active_w,
                        active_w,
                        1,
                        false,
                    )?;
                    let keep_first_two_div_ram = (max_num_limbs as u64).saturating_mul(8 * 3 * 12)
                        <= plan.ram_numbers_allocation * 3 / 4;

                    let ooc_div_res: Result<(), MulError> = (|| {
                        let first_idx = div_active[0];
                        let pid0 = 0x2000_0000u64 | ((lv as u64) << 40) | ((first_idx as u64) << 2);
                        let mut cur_tr_opt = Some(take_or_unpark_triple(
                            ctx,
                            pid0,
                            first_idx,
                            &mut cur_nodes,
                            &mut cur_parked,
                            active_w,
                        )?);
                        let mut pending_writes: Vec<crate::mul::PreparedWriteJob> = Vec::new();
                        for (step_i, &n_idx) in div_active.iter().enumerate() {
                            let has_next = step_i + 1 < div_active.len();
                            let next_read = if has_next {
                                let next_idx = div_active[step_i + 1];
                                let pid_n = 0x2000_0000u64
                                    | ((lv as u64) << 40)
                                    | ((next_idx as u64) << 2);
                                match cur_parked[next_idx].as_ref() {
                                    Some(pt) => Some(pt.prepare_read_triple(pid_n)?),
                                    None => None,
                                }
                            } else {
                                None
                            };
                            let writes_now = std::mem::take(&mut pending_writes);
                            let loader_h = (!writes_now.is_empty() || next_read.is_some()).then(|| {
                                st.submit_loader_scoped(move || {
                                    for wj in writes_now {
                                        wj.execute(st)?;
                                    }
                                    if let Some(mut arr) = next_read {
                                        for s in arr.iter_mut().flatten() {
                                            s.execute_read(st, ctx.telemetry)?;
                                        }
                                        Ok::<_, crate::store::StoreError>(Some(arr))
                                    } else {
                                        Ok(None)
                                    }
                                })
                            });

                            let mut tr = cur_tr_opt.take().expect("active dividing triple");
                            let idx_u64 = n_idx as u64;
                            let pid_base =
                                0x2000_0000u64 | ((lv as u64) << 40) | (idx_u64 << 2);
                            let is_rightmost = n_idx + 1 == nodes_at_lv;
                            let div_one_res: Result<BlockTriple, MulError> = (|| {
                                let q = divide_bignum_exact(
                                    ctx, plan, shares, cal, active_w, pid_base, &mut tr.q, &divisor,
                                )?;
                                let t = divide_bignum_exact(
                                    ctx,
                                    plan,
                                    shares,
                                    cal,
                                    active_w,
                                    pid_base + 1,
                                    &mut tr.t,
                                    &divisor,
                                )?;
                                let p = if is_rightmost {
                                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(
                                        &mut tr.p.limbs,
                                    ));
                                    BigNum::zero()
                                } else {
                                    divide_bignum_exact(
                                        ctx,
                                        plan,
                                        shares,
                                        cal,
                                        active_w,
                                        pid_base + 2,
                                        &mut tr.p,
                                        &divisor,
                                    )?
                                };
                                Ok(BlockTriple {
                                    p,
                                    q,
                                    t,
                                    factor_removed_level: lv,
                                })
                            })();

                            let prefetched = if let Some(h) = loader_h {
                                match h.wait() {
                                    Ok(v) => v,
                                    Err(_) => return Err(MulError::NeedRollback(pid_base + 3)),
                                }
                            } else {
                                None
                            };
                            let divided = div_one_res?;

                            if has_next {
                                let next_idx = div_active[step_i + 1];
                                let pid_n = 0x2000_0000u64
                                    | ((lv as u64) << 40)
                                    | ((next_idx as u64) << 2);
                                cur_tr_opt = Some(if let Some(pt) = cur_parked[next_idx].take() {
                                    pt.finish_unpark_triple(
                                        ctx,
                                        prefetched.unwrap(),
                                        pid_n,
                                        active_w,
                                    )?
                                } else {
                                    cur_nodes[next_idx].take().expect("next div triple present")
                                });
                            }

                            if !keep_first_two_div_ram || n_idx >= 2 {
                                let (pt, mut wjobs) =
                                    prepare_park_triple(ctx, pid_base + 3, divided, active_w)?;
                                cur_parked[n_idx] = Some(pt);
                                pending_writes.append(&mut wjobs);
                            } else {
                                cur_nodes[n_idx] = Some(divided);
                            }
                        }
                        let writes_tail = std::mem::take(&mut pending_writes);
                        if !writes_tail.is_empty() {
                            let pid_tail = 0x2000_0000u64 | ((lv as u64) << 40) | 0xFFFF;
                            st.submit_loader_scoped(move || {
                                for wj in writes_tail {
                                    wj.execute(st)?;
                                }
                                Ok::<_, crate::store::StoreError>(())
                            })
                            .wait()
                            .map_err(|_| MulError::NeedRollback(pid_tail))?;
                        }
                        Ok(())
                    })();
                    divisor.release_store(ctx.store);
                    ooc_div_res?;
                    planned_work_since_ckpt += (div_active.len() as f64)
                        * 3.0
                        * plan.product_worker_sec(
                            est_q_bits,
                            est_q_bits,
                            false,
                            active_w,
                            shares,
                            cal,
                        )
                        / (active_w as f64);
                    }
                }
            } else if full_nodes > 0 {
                unpark_all_triples(ctx, lv, &mut cur_nodes, &mut cur_parked, active_w)?;
            let max_num_limbs = cur_nodes[..full_nodes]
                .iter()
                .flatten()
                .map(|tr| tr.t.limbs.len().max(tr.q.limbs.len()).max(tr.p.limbs.len()))
                .max()
                .unwrap_or(0);
            let max_q_limbs = cur_nodes[..full_nodes]
                .iter()
                .flatten()
                .map(|tr| tr.q.limbs.len())
                .max()
                .unwrap_or(0);
            let max_p_limbs = cur_nodes[..full_nodes]
                .iter()
                .flatten()
                .map(|tr| tr.p.limbs.len())
                .max()
                .unwrap_or(0);
            if max_num_limbs > 0 {
                let est_q_bits = (max_num_limbs as u64)
                    .saturating_mul(64)
                    .saturating_sub(div_plan.est_factor_bits)
                    .max(64);
                let div_reuse_top = if div_plan.form == DivForm::SingleProduct {
                    full_nodes as u64
                } else {
                    1
                };
                let choose_div_conc = |comp_bits: u64| -> usize {
                    choose_div_conc_for_bits(
                        plan,
                        shares,
                        cal,
                        div_plan.form,
                        comp_bits,
                        full_nodes,
                        div_reuse_top,
                        active_w,
                        &conc_cands,
                        roomy_run,
                    )
                };
                let req_conc_t = choose_div_conc(est_q_bits);
                let req_pw_t = if req_conc_t >= 2 {
                    (active_w / req_conc_t).max(1)
                } else {
                    active_w
                };
                let est_qq_bits = (max_q_limbs as u64)
                    .saturating_mul(64)
                    .saturating_sub(div_plan.est_factor_bits)
                    .max(64);
                let req_conc_q = if max_q_limbs > 0 {
                    choose_div_conc(est_qq_bits)
                } else {
                    req_conc_t
                };
                let req_pw_q = if req_conc_q >= 2 {
                    (active_w / req_conc_q).max(1)
                } else {
                    active_w
                };
                let est_pp_bits = (max_p_limbs as u64)
                    .saturating_mul(64)
                    .saturating_sub(div_plan.est_factor_bits)
                    .max(64);
                let req_conc_p = if max_p_limbs > 0 {
                    choose_div_conc(est_pp_bits)
                } else {
                    req_conc_t
                };
                let req_pw_p = if req_conc_p >= 2 {
                    (active_w / req_conc_p).max(1)
                } else {
                    active_w
                };
                let mut divisor = prepare_level_divisor_ext(
                    ctx,
                    plan,
                    shares,
                    cal,
                    &primes,
                    div_plan,
                    None,
                    max_num_limbs,
                    max_q_limbs,
                    max_p_limbs,
                    req_pw_t,
                    req_pw_q,
                    req_pw_p,
                    full_nodes,
                    roomy_run,
                )?;
                let conc_divs = divisor.t_bidi.as_ref().map_or(req_conc_t, |b| b.conc);
                let div_par_workers = if conc_divs >= 2 {
                    (active_w / conc_divs).max(1)
                } else {
                    active_w
                };
                let q_has_own = divisor.q_inv_method.is_some() || divisor.q_bidi.is_some();
                let eff_conc_q = if let Some(qb) = &divisor.q_bidi {
                    qb.conc
                } else if divisor.q_inv_method.is_some() {
                    req_conc_q
                } else {
                    conc_divs
                };
                let eff_pw_q = if eff_conc_q >= 2 {
                    (active_w / eff_conc_q).max(1)
                } else {
                    active_w
                };
                let p_has_own = divisor.p_inv_method.is_some() || divisor.p_bidi.is_some();
                let p_reuses_q = !p_has_own
                    && q_has_own
                    && divisor.p_max_quot_limbs > 0
                    && divisor.p_max_quot_limbs <= divisor.q_max_quot_limbs;
                let eff_conc_p = if let Some(pb) = &divisor.p_bidi {
                    pb.conc
                } else if divisor.p_inv_method.is_some() {
                    req_conc_p
                } else if p_reuses_q {
                    eff_conc_q
                } else {
                    conc_divs
                };
                let eff_pw_p = if eff_conc_p >= 2 {
                    (active_w / eff_conc_p).max(1)
                } else {
                    active_w
                };
                let par_divs = conc_divs >= 2;

                let div_err: Mutex<Option<MulError>> = Mutex::new(None);
                let has_div_err = AtomicBool::new(false);
                let cur_div_ptr = cur_nodes.as_mut_ptr() as usize;

                if ctx.fault_hook.is_some() {
                    let divide_one_node = |n_idx: usize| {
                        let idx_u64 = n_idx as u64;
                        if has_div_err.load(Ordering::Relaxed) {
                            return;
                        }
                        let slot =
                            unsafe { &mut *(cur_div_ptr as *mut Option<BlockTriple>).add(n_idx) };
                        if let Some(tr) = slot {
                            if tr.factor_removed_level >= lv {
                                return;
                            }
                            let pid_base = 0x2000_0000u64 | ((lv as u64) << 40) | (idx_u64 << 2);
                            let is_rightmost = n_idx + 1 == nodes_at_lv;
                            let dq = divide_bignum_exact(
                                ctx,
                                plan,
                                shares,
                                cal,
                                div_par_workers,
                                pid_base,
                                &mut tr.q,
                                &divisor,
                            );
                            let dt = divide_bignum_exact(
                                ctx,
                                plan,
                                shares,
                                cal,
                                div_par_workers,
                                pid_base + 1,
                                &mut tr.t,
                                &divisor,
                            );
                            let dp = if is_rightmost {
                                Ok(BigNum::zero())
                            } else {
                                divide_bignum_exact(
                                    ctx,
                                    plan,
                                    shares,
                                    cal,
                                    div_par_workers,
                                    pid_base + 2,
                                    &mut tr.p,
                                    &divisor,
                                )
                            };
                            match (dp, dq, dt) {
                                (Ok(p), Ok(q), Ok(t)) => {
                                    *tr = BlockTriple {
                                        p,
                                        q,
                                        t,
                                        factor_removed_level: lv,
                                    };
                                }
                                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                                    has_div_err.store(true, Ordering::Relaxed);
                                    let mut g = div_err.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                }
                            }
                        }
                    };
                    if par_divs && full_nodes >= 2 {
                        ctx.sched.par_for_max(
                            full_nodes,
                            1,
                            conc_divs.min(full_nodes),
                            divide_one_node,
                        );
                    } else {
                        for n_idx in 0..full_nodes {
                            divide_one_node(n_idx);
                            if has_div_err.load(Ordering::Relaxed) {
                                break;
                            }
                        }
                    }
                } else {
                    // Execute divisions component-by-component (`Q`, `P`, `T`) across both parallel
                    // and sequential modes so each cached inverse stays pinned in shared L3!
                    {
                        let div_ref = &divisor;
                        let div_q_one = |n_idx: usize| {
                            let idx_u64 = n_idx as u64;
                            if has_div_err.load(Ordering::Relaxed) {
                                return;
                            }
                            let slot = unsafe {
                                &mut *(cur_div_ptr as *mut Option<BlockTriple>).add(n_idx)
                            };
                            if let Some(tr) = slot {
                                if tr.factor_removed_level >= lv {
                                    return;
                                }
                                let pid_base =
                                    0x2000_0000u64 | ((lv as u64) << 40) | (idx_u64 << 2);
                                match divide_bignum_exact(
                                    ctx,
                                    plan,
                                    shares,
                                    cal,
                                    eff_pw_q,
                                    pid_base,
                                    &mut tr.q,
                                    div_ref,
                                ) {
                                    Ok(q) => tr.q = q,
                                    Err(e) => {
                                        has_div_err.store(true, Ordering::Relaxed);
                                        let mut g = div_err.lock().unwrap();
                                        if g.is_none() {
                                            *g = Some(e);
                                        }
                                    }
                                }
                            }
                        };
                        if eff_conc_q >= 2 && full_nodes >= 2 {
                            ctx.sched.par_for_max(
                                full_nodes,
                                1,
                                eff_conc_q.min(full_nodes),
                                |step| {
                                    div_q_one(full_nodes - 1 - step);
                                },
                            );
                        } else {
                            for n_idx in 0..full_nodes {
                                div_q_one(n_idx);
                                if has_div_err.load(Ordering::Relaxed) {
                                    break;
                                }
                            }
                        }
                    }
                    if !p_reuses_q {
                        if let Some(c) = &mut divisor.q_inv_cached {
                            c.release_store(ctx.store);
                        }
                        divisor.q_inv_cached = None;
                        divisor.q_inv_method = None;
                        divisor.q_max_quot_limbs = 0;
                        crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut divisor.q_inv_limbs));
                    }

                    if !has_div_err.load(Ordering::Relaxed) {
                        let div_ref = &divisor;
                        let div_p_one = |n_idx: usize| {
                            let idx_u64 = n_idx as u64;
                            if has_div_err.load(Ordering::Relaxed) {
                                return;
                            }
                            let slot = unsafe {
                                &mut *(cur_div_ptr as *mut Option<BlockTriple>).add(n_idx)
                            };
                            if let Some(tr) = slot {
                                if tr.factor_removed_level >= lv {
                                    return;
                                }
                                let pid_base =
                                    0x2000_0000u64 | ((lv as u64) << 40) | (idx_u64 << 2);
                                let is_rightmost = n_idx + 1 == nodes_at_lv;
                                if is_rightmost {
                                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut tr.p.limbs));
                                    tr.p = BigNum::zero();
                                } else {
                                    match divide_bignum_exact(
                                        ctx,
                                        plan,
                                        shares,
                                        cal,
                                        eff_pw_p,
                                        pid_base + 2,
                                        &mut tr.p,
                                        div_ref,
                                    ) {
                                        Ok(p) => tr.p = p,
                                        Err(e) => {
                                            has_div_err.store(true, Ordering::Relaxed);
                                            let mut g = div_err.lock().unwrap();
                                            if g.is_none() {
                                                *g = Some(e);
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        if eff_conc_p >= 2 && full_nodes > 1 {
                            if full_nodes == nodes_at_lv {
                                div_p_one(full_nodes - 1);
                                ctx.sched.par_for_max(
                                    full_nodes - 1,
                                    1,
                                    eff_conc_p.min(full_nodes - 1),
                                    |step| {
                                        div_p_one(full_nodes - 2 - step);
                                    },
                                );
                            } else {
                                ctx.sched.par_for_max(
                                    full_nodes,
                                    1,
                                    eff_conc_p.min(full_nodes),
                                    |step| {
                                        div_p_one(full_nodes - 1 - step);
                                    },
                                );
                            }
                        } else {
                            for n_idx in 0..full_nodes {
                                div_p_one(n_idx);
                                if has_div_err.load(Ordering::Relaxed) {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(c) = &mut divisor.q_inv_cached {
                        c.release_store(ctx.store);
                    }
                    divisor.q_inv_cached = None;
                    divisor.q_inv_method = None;
                    divisor.q_max_quot_limbs = 0;
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut divisor.q_inv_limbs));
                    if let Some(c) = &mut divisor.p_inv_cached {
                        c.release_store(ctx.store);
                    }
                    divisor.p_inv_cached = None;
                    divisor.p_inv_method = None;
                    divisor.p_max_quot_limbs = 0;
                    crate::limb::put_limb_buf(crate::limb::take_limb_vec(&mut divisor.p_inv_limbs));

                    if !has_div_err.load(Ordering::Relaxed) {
                        let div_ref = &divisor;
                        let div_t_one = |n_idx: usize| {
                            let idx_u64 = n_idx as u64;
                            if has_div_err.load(Ordering::Relaxed) {
                                return;
                            }
                            let slot = unsafe {
                                &mut *(cur_div_ptr as *mut Option<BlockTriple>).add(n_idx)
                            };
                            if let Some(tr) = slot {
                                if tr.factor_removed_level >= lv {
                                    return;
                                }
                                let pid_base =
                                    0x2000_0000u64 | ((lv as u64) << 40) | (idx_u64 << 2);
                                match divide_bignum_exact(
                                    ctx,
                                    plan,
                                    shares,
                                    cal,
                                    div_par_workers,
                                    pid_base + 1,
                                    &mut tr.t,
                                    div_ref,
                                ) {
                                    Ok(t) => {
                                        tr.t = t;
                                        tr.factor_removed_level = lv;
                                    }
                                    Err(e) => {
                                        has_div_err.store(true, Ordering::Relaxed);
                                        let mut g = div_err.lock().unwrap();
                                        if g.is_none() {
                                            *g = Some(e);
                                        }
                                    }
                                }
                            }
                        };
                        if par_divs && full_nodes >= 2 {
                            ctx.sched.par_for_max(
                                full_nodes,
                                1,
                                conc_divs.min(full_nodes),
                                |step| {
                                    div_t_one(full_nodes - 1 - step);
                                },
                            );
                        } else {
                            for n_idx in 0..full_nodes {
                                div_t_one(n_idx);
                                if has_div_err.load(Ordering::Relaxed) {
                                    break;
                                }
                            }
                        }
                    }
                }
                divisor.release_store(ctx.store);
                if let Some(e) = div_err.into_inner().unwrap() {
                    return Err(e);
                }
                planned_work_since_ckpt += (full_nodes as f64)
                    * 3.0
                    * plan.product_worker_sec(
                        est_q_bits,
                        est_q_bits,
                        false,
                        div_par_workers,
                        shares,
                        cal,
                    )
                    / (active_w as f64);
            }
            }
        }

        // Offer a checkpoint after completing level `lv` (Section 11), streaming parked triples
        // directly from `Store` without unparking into RAM!
        if let Some(sink) = ckpt_due() {
            if plan.checkpoint_mult <= 0.0
                || planned_work_since_ckpt >= plan.checkpoint_mult * plan.est_checkpoint_write_sec
            {
                let mut live_refs = Vec::with_capacity(cur_nodes.len());
                for (n_idx, slot) in cur_nodes.iter().enumerate() {
                    if let Some(tr) = slot {
                        live_refs.push(SeriesCkptNode {
                            level: lv,
                            index: n_idx as u64,
                            factor_removed_level: tr.factor_removed_level,
                            p: SeriesCkptVal::Ram(&tr.p),
                            q: SeriesCkptVal::Ram(&tr.q),
                            t: SeriesCkptVal::Ram(&tr.t),
                        });
                    }
                }
                for (n_idx, slot) in cur_parked.iter().enumerate() {
                    if let Some(pt) = slot {
                        live_refs.push(pt.as_ckpt_node(lv, n_idx as u64));
                    }
                }
                if sink.maybe_checkpoint_series(lv, &live_refs, planned_work_since_ckpt)? {
                    planned_work_since_ckpt = 0.0;
                }
            }
        }
    }

    let _ = mul_bignum_u64;
    let _ = shl_limbs;
    if let Some(pt) = cur_parked[0].take() {
        drop(pt.p);
        return Ok((pt.q, pt.t));
    }
    let root = cur_nodes[0].take().expect("root triple computed");
    crate::limb::put_limb_buf(root.p.into_limbs());
    Ok((
        crate::mul::MaybeParked::Ram(root.q),
        crate::mul::MaybeParked::Ram(root.t),
    ))
}

struct ParkedTriple<'a> {
    p: crate::mul::MaybeParked<'a>,
    q: crate::mul::MaybeParked<'a>,
    t: crate::mul::MaybeParked<'a>,
    factor_removed_level: u32,
}

impl<'a> ParkedTriple<'a> {
    #[inline]
    fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.q.body_bits(),
            self.q.shift(),
            self.t.body_bits(),
            self.p.body_bits(),
        )
    }

    #[inline]
    fn limb_lens(&self) -> (usize, usize, usize) {
        (self.p.limb_len(), self.q.limb_len(), self.t.limb_len())
    }

    #[inline]
    fn total_bytes(&self) -> u64 {
        self.p
            .byte_len()
            .saturating_add(self.q.byte_len())
            .saturating_add(self.t.byte_len())
    }

    fn as_ckpt_node<'b>(&'b self, level: u32, index: u64) -> SeriesCkptNode<'b> {
        let to_val = |m: &'b crate::mul::MaybeParked<'a>| match m {
            crate::mul::MaybeParked::Ram(bn) => SeriesCkptVal::Ram(bn),
            crate::mul::MaybeParked::Parked(pb) => SeriesCkptVal::Parked(pb),
        };
        SeriesCkptNode {
            level,
            index,
            factor_removed_level: self.factor_removed_level,
            p: to_val(&self.p),
            q: to_val(&self.q),
            t: to_val(&self.t),
        }
    }

    /// The triple as one in memory, where none of its numbers is in the store.
    fn into_ram(self) -> Result<BlockTriple, Self> {
        let factor_removed_level = self.factor_removed_level;
        match (self.p, self.q, self.t) {
            (
                crate::mul::MaybeParked::Ram(p),
                crate::mul::MaybeParked::Ram(q),
                crate::mul::MaybeParked::Ram(t),
            ) => Ok(BlockTriple {
                p,
                q,
                t,
                factor_removed_level,
            }),
            (p, q, t) => Err(Self {
                p,
                q,
                t,
                factor_removed_level,
            }),
        }
    }

    /// The triple with its numbers in the store, as `park_block_triple_streaming` leaves one.
    fn all_parked(
        self,
        ctx: &MulCtx<'a>,
        point_id: u64,
        max_workers: usize,
    ) -> Result<Self, MulError> {
        let factor_removed_level = self.factor_removed_level;
        let park = |m: crate::mul::MaybeParked<'a>, pid: u64| match m {
            crate::mul::MaybeParked::Ram(bn) if !bn.is_zero() => {
                crate::mul::ParkedBigNum::park_bignum_sync(ctx, pid, bn, max_workers)
                    .map(crate::mul::MaybeParked::Parked)
            }
            other => Ok(other),
        };
        let p = park(self.p, point_id)?;
        let t = park(self.t, point_id + 2)?;
        let q = park(self.q, point_id + 1)?;
        Ok(Self {
            p,
            q,
            t,
            factor_removed_level,
        })
    }

    fn prepare_read_triple(
        &self,
        point_id: u64,
    ) -> Result<[Option<crate::mul::ParkedReadStage>; 3], MulError> {
        let rp = match &self.p {
            crate::mul::MaybeParked::Parked(pb) => Some(pb.prepare_read(point_id)?),
            crate::mul::MaybeParked::Ram(_) => None,
        };
        let rq = match &self.q {
            crate::mul::MaybeParked::Parked(pb) => Some(pb.prepare_read(point_id + 1)?),
            crate::mul::MaybeParked::Ram(_) => None,
        };
        let rt = match &self.t {
            crate::mul::MaybeParked::Parked(pb) => Some(pb.prepare_read(point_id + 2)?),
            crate::mul::MaybeParked::Ram(_) => None,
        };
        Ok([rp, rq, rt])
    }

    fn finish_unpark_triple(
        self,
        ctx: &MulCtx<'_>,
        stages: [Option<crate::mul::ParkedReadStage>; 3],
        point_id: u64,
        max_workers: usize,
    ) -> Result<BlockTriple, MulError> {
        let [sp, sq, st] = stages;
        let factor_removed_level = self.factor_removed_level;
        let p = match self.p {
            crate::mul::MaybeParked::Ram(bn) => bn,
            crate::mul::MaybeParked::Parked(pb) => {
                pb.finish_unpark_bignum(ctx, sp.unwrap(), point_id, max_workers)?
            }
        };
        let q = match self.q {
            crate::mul::MaybeParked::Ram(bn) => bn,
            crate::mul::MaybeParked::Parked(pb) => {
                pb.finish_unpark_bignum(ctx, sq.unwrap(), point_id + 1, max_workers)?
            }
        };
        let t = match self.t {
            crate::mul::MaybeParked::Ram(bn) => bn,
            crate::mul::MaybeParked::Parked(pb) => {
                pb.finish_unpark_bignum(ctx, st.unwrap(), point_id + 2, max_workers)?
            }
        };
        Ok(BlockTriple {
            p,
            q,
            t,
            factor_removed_level,
        })
    }

    fn unpark_triple_sync(
        self,
        ctx: &MulCtx<'_>,
        point_id: u64,
        max_workers: usize,
    ) -> Result<BlockTriple, MulError> {
        // Stream large triples in bounded `<= 16 MiB` chunks instead of allocating full-size
        // `AlignedSlotBuf`s simultaneously beside the destination `LimbVec`s.
        if self.total_bytes() > 16 * 1024 * 1024 {
            let factor_removed_level = self.factor_removed_level;
            let p = self.p.into_bignum(ctx, point_id, max_workers)?;
            let q = self.q.into_bignum(ctx, point_id + 1, max_workers)?;
            let t = self.t.into_bignum(ctx, point_id + 2, max_workers)?;
            return Ok(BlockTriple {
                p,
                q,
                t,
                factor_removed_level,
            });
        }
        let mut stages = self.prepare_read_triple(point_id)?;
        if let Some(st) = ctx.store
            && stages.iter().any(Option::is_some)
        {
            let stages_ref = &mut stages;
            st.submit_loader_scoped(|| -> Result<(), crate::store::StoreError> {
                for s in stages_ref.iter_mut().flatten() {
                    s.execute_read(st, ctx.telemetry)?;
                }
                Ok(())
            })
            .wait()
            .map_err(|_| MulError::NeedRollback(point_id))?;
        }
        self.finish_unpark_triple(ctx, stages, point_id, max_workers)
    }
}

fn park_block_triple_streaming<'a>(
    ctx: &MulCtx<'a>,
    point_id: u64,
    tr: BlockTriple,
    max_workers: usize,
) -> Result<ParkedTriple<'a>, MulError> {
    let factor_removed_level = tr.factor_removed_level;
    // Park `p` and `t` ahead of `q`: `merge_pair_parked` consumes `p` and `t` first (for `t_out`)
    // and drops them before allocating `q_out`, reclaiming their fast-tier Store room for `q_out`!
    let p = if tr.p.is_zero() {
        crate::mul::MaybeParked::Ram(tr.p)
    } else {
        crate::mul::MaybeParked::Parked(crate::mul::ParkedBigNum::park_bignum_sync(
            ctx,
            point_id,
            tr.p,
            max_workers,
        )?)
    };
    let t = if tr.t.is_zero() {
        crate::mul::MaybeParked::Ram(tr.t)
    } else {
        crate::mul::MaybeParked::Parked(crate::mul::ParkedBigNum::park_bignum_sync(
            ctx,
            point_id + 2,
            tr.t,
            max_workers,
        )?)
    };
    let q = if tr.q.is_zero() {
        crate::mul::MaybeParked::Ram(tr.q)
    } else {
        crate::mul::MaybeParked::Parked(crate::mul::ParkedBigNum::park_bignum_sync(
            ctx,
            point_id + 1,
            tr.q,
            max_workers,
        )?)
    };
    Ok(ParkedTriple {
        p,
        q,
        t,
        factor_removed_level,
    })
}

/// Merge two parked triples directly store-to-store (dropping each dead child immediately to
/// minimize peak `Store` footprint and holding `<= 16 MiB` of numbers RAM).
#[allow(clippy::too_many_arguments)]
fn merge_pair_parked<'a>(
    ctx: &MulCtx<'a>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    level: u32,
    node_idx: u64,
    is_rightmost: bool,
    par_workers: usize,
    left: ParkedTriple<'a>,
    right: ParkedTriple<'a>,
) -> Result<ParkedTriple<'a>, MulError> {
    let st = ctx.store.expect("merge_pair_parked requires Store");
    let base_pid = 0x1000_0000u64 | ((level as u64) << 40) | (node_idx << 4);
    let child_factor_lv = left.factor_removed_level.min(right.factor_removed_level);
    let pw = par_workers.max(1);

    let ParkedTriple {
        p: lp,
        q: lq,
        t: lt,
        ..
    } = left;
    let ParkedTriple {
        p: rp,
        q: rq,
        t: rt,
        ..
    } = right;

    // Drop `R.p` immediately on the rightmost node: never needed!
    let mut lp_opt = Some(lp);
    let mut rp_opt = if is_rightmost {
        drop(rp);
        None
    } else {
        Some(rp)
    };

    // Fast path: fused staggered in-RAM merge directly between Store-parked children and parents
    // (shares `fwd(R.q)` and `fwd(L.p)` when `(2*k + 1)` planes fit RAM -> 9 transforms / 7 at
    // root; otherwise fuses `t_out = R.q*L.t +- L.p*R.t` in `(k + 2)` planes with zero `qt1`/`pt2`
    // Store I/O!).
    // It has a point of its own on the ladder: the products that replace it have `base_pid` and on.
    if let Some((t_fused, q_opt, p_opt)) = ctx.try_fused_merge_parked_staggered(
        base_pid | (1 << 63),
        plan,
        shares,
        cal,
        pw,
        lp_opt.as_ref().unwrap(),
        &lq,
        &lt,
        rp_opt.as_ref(),
        &rq,
        &rt,
    )? {
        drop(lt);
        drop(rt);
        // Drop dead `L.p` (and `R.p`) BEFORE `q_out` allocates in Store so their fast-tier room
        // is immediately available for `q_out` (especially `Q_root` at the rightmost root merge!).
        if p_opt.is_some() || rp_opt.is_none() {
            drop(lp_opt.take());
            drop(rp_opt.take());
        }
        let q_out = if let Some(q_v) = q_opt {
            drop(lq);
            drop(rq);
            q_v
        } else {
            let q_v = ctx.mul_compact_to_parked_auto(
                base_pid + 1,
                plan,
                shares,
                cal,
                pw,
                rq.as_compact_source(ctx.telemetry),
                rq.neg(),
                rq.shift(),
                rq.whole_w0(),
                Some((
                    lq.as_compact_source(ctx.telemetry),
                    lq.neg(),
                    lq.shift(),
                    lq.whole_w0(),
                )),
                None,
                None,
            )?;
            drop(lq);
            drop(rq);
            q_v
        };
        let p_out = if let Some(p_v) = p_opt {
            crate::mul::MaybeParked::Parked(p_v)
        } else if let Some(rp_v) = rp_opt.take() {
            let lp_v = lp_opt.take().unwrap();
            let p_v = ctx.mul_compact_to_parked_auto(
                base_pid + 3,
                plan,
                shares,
                cal,
                pw,
                lp_v.as_compact_source(ctx.telemetry),
                lp_v.neg(),
                lp_v.shift(),
                lp_v.whole_w0(),
                Some((
                    rp_v.as_compact_source(ctx.telemetry),
                    rp_v.neg(),
                    rp_v.shift(),
                    rp_v.whole_w0(),
                )),
                None,
                None,
            )?;
            drop(lp_v);
            drop(rp_v);
            crate::mul::MaybeParked::Parked(p_v)
        } else {
            crate::mul::MaybeParked::Ram(BigNum::zero())
        };
        return Ok(ParkedTriple {
            p: p_out,
            q: crate::mul::MaybeParked::Parked(q_out),
            t: crate::mul::MaybeParked::Parked(t_fused),
            factor_removed_level: child_factor_lv,
        });
    }
    let lp = lp_opt.take().unwrap();

    // 1. Share `fwd(R.q)` across `qt1 = R.q * L.t` and `q_out = R.q * L.q`, then drop `L.t`, `L.q`, `R.q`!
    let (qt1, q_out) = ctx.mul_compact_pair_shared_a_to_parked(
        base_pid,
        base_pid + 1,
        plan,
        shares,
        cal,
        pw,
        rq.as_compact_source(ctx.telemetry),
        rq.neg(),
        rq.shift(),
        rq.whole_w0(),
        lt.as_compact_source(ctx.telemetry),
        lt.neg(),
        lt.shift(),
        lt.whole_w0(),
        lq.as_compact_source(ctx.telemetry),
        lq.neg(),
        lq.shift(),
        lq.whole_w0(),
    )?;
    drop(lt);
    drop(lq);
    drop(rq);

    // 2. Compute `pt2 = L.p * R.t` and (when `!is_rightmost`) `p_out = L.p * R.p`, sharing `fwd(L.p)`!
    let (pt2, p_out) = if let Some(rp_v) = rp_opt {
        let (pt2_v, p_v) = ctx.mul_compact_pair_shared_a_to_parked(
            base_pid + 2,
            base_pid + 3,
            plan,
            shares,
            cal,
            pw,
            lp.as_compact_source(ctx.telemetry),
            lp.neg(),
            lp.shift(),
            lp.whole_w0(),
            rt.as_compact_source(ctx.telemetry),
            rt.neg(),
            rt.shift(),
            rt.whole_w0(),
            rp_v.as_compact_source(ctx.telemetry),
            rp_v.neg(),
            rp_v.shift(),
            rp_v.whole_w0(),
        )?;
        drop(rt);
        drop(lp);
        drop(rp_v);
        (pt2_v, crate::mul::MaybeParked::Parked(p_v))
    } else {
        let pt2_v = ctx.mul_compact_to_parked_auto(
            base_pid + 2,
            plan,
            shares,
            cal,
            pw,
            lp.as_compact_source(ctx.telemetry),
            lp.neg(),
            lp.shift(),
            lp.whole_w0(),
            Some((
                rt.as_compact_source(ctx.telemetry),
                rt.neg(),
                rt.shift(),
                rt.whole_w0(),
            )),
            None,
            None,
        )?;
        drop(rt);
        drop(lp);
        (pt2_v, crate::mul::MaybeParked::Ram(BigNum::zero()))
    };

    // 3. `t_out = qt1 + pt2`, then drop `qt1` and `pt2`.
    let t_out = crate::mul::ParkedBigNum::add_signed_shifted_to_store(
        st,
        qt1.as_compact_source(ctx.telemetry),
        qt1.neg,
        qt1.shift,
        qt1.chk.c0,
        pt2.as_compact_source(ctx.telemetry),
        pt2.neg,
        pt2.shift,
        pt2.chk.c0,
        ctx.kernels,
        ctx.sched,
        pw,
    )
    .map_err(|_| MulError::NeedRollback(base_pid + 4))?;
    drop(qt1);
    drop(pt2);

    Ok(ParkedTriple {
        p: p_out,
        q: crate::mul::MaybeParked::Parked(q_out),
        t: crate::mul::MaybeParked::Parked(t_out),
        factor_removed_level: child_factor_lv,
    })
}

/// Out-of-core 2-adic Hensel inverse `factor^{-1} mod 2^{64 * target_limbs}`: runs fast in RAM
/// up to a bounded slice of `ram_numbers_allocation`, then doubles store-to-store in `<= 16 MiB`
/// RAM.
fn build_hensel_inverse_parked<'a>(
    ctx: &MulCtx<'a>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    factor: &crate::mul::MaybeParked<'a>,
    target_limbs: usize,
) -> Result<crate::mul::MaybeParked<'a>, MulError> {
    let st = ctx.store.expect("build_hensel_inverse_parked requires Store");
    let n_tgt = target_limbs.max(1);
    let pw = shares.active_workers.max(1);
    let ram_prec = ((plan.ram_numbers_allocation / 64) as usize).clamp(64, n_tgt);

    // Load only the low `ram_prec` limbs of `factor` to bootstrap fast in-RAM Hensel doubling.
    let f_seed_len = factor.limb_len().min(ram_prec);
    let mut f_seed_limbs = take_limb_buf_uninit(f_seed_len);
    unsafe {
        f_seed_limbs.set_len(f_seed_len);
    }
    match factor {
        crate::mul::MaybeParked::Ram(bn) => f_seed_limbs.copy_from_slice(&bn.limbs[..f_seed_len]),
        crate::mul::MaybeParked::Parked(pb) => {
            pb.read_limb_range_par(0, &mut f_seed_limbs, ctx.kernels, ctx.sched, pw, ctx.telemetry)
                .map_err(|_| MulError::NeedRollback(0xFB10_0000))?;
        }
    }
    let f_seed = BigNum::from_limbs_par(f_seed_limbs, false, 0, ctx.kernels, ctx.sched, pw);
    let v_ram = build_hensel_inverse(ctx, plan, shares, cal, &f_seed, ram_prec)?;
    put_limb_buf(f_seed.into_limbs());
    if ram_prec >= n_tgt {
        return if (v_ram.limbs.len() as u64) * 8 > plan.ram_numbers_allocation / 8 {
            Ok(crate::mul::MaybeParked::Parked(
                crate::mul::ParkedBigNum::park_bignum_sync(ctx, 0xFB11_0000, v_ram, pw)?,
            ))
        } else {
            Ok(crate::mul::MaybeParked::Ram(v_ram))
        };
    }

    let mut v = crate::mul::ParkedBigNum::park_bignum_sync(ctx, 0xFB12_0000, v_ram, pw)?;
    let mut prec = ram_prec;
    let mut pid = 0xFB20_0000u64 ^ (n_tgt as u64);

    while prec < n_tgt {
        let next_prec = (prec * 2).min(n_tgt);
        let rem_prec = next_prec - prec;
        let f_trunc_len = factor.limb_len().min(next_prec);

        let fv = ctx.mul_compact_to_parked_auto(
            pid,
            plan,
            shares,
            cal,
            pw,
            factor.as_compact_slice(0, f_trunc_len, ctx.telemetry),
            false,
            0,
            0,
            Some((v.as_compact_source(ctx.telemetry), false, 0, v.chk.c0)),
            Some(next_prec),
            None,
        )?;
        pid = pid.wrapping_add(1);
        if fv.limb_len <= prec {
            drop(fv);
            prec = next_prec;
            continue;
        }
        let k_len = fv.limb_len.min(next_prec) - prec;
        let v_low_len = v.limb_len.min(rem_prec);
        let vk = ctx.mul_compact_to_parked_auto(
            pid,
            plan,
            shares,
            cal,
            pw,
            crate::ntt::CompactLimbSource::InStoreSlice {
                parked: &v,
                start_limb: 0,
                limb_len: v_low_len,
                telemetry: ctx.telemetry,
            },
            false,
            0,
            0,
            Some((
                crate::ntt::CompactLimbSource::InStoreSlice {
                    parked: &fv,
                    start_limb: prec,
                    limb_len: k_len,
                    telemetry: ctx.telemetry,
                },
                false,
                0,
                0,
            )),
            Some(rem_prec),
            None,
        )?;
        drop(fv);
        pid = pid.wrapping_add(1);
        if vk.is_zero() {
            drop(vk);
            prec = next_prec;
            continue;
        }

        // Stream `v_next = [v[0..prec], (0 - vk[0..rem_prec]) mod 2^{64*rem_prec}]` into Store.
        let chunk_limbs = (4 * 1024 * 1024 / 8).min(next_prec).max(1);
        let mut buf: Vec<u64, crate::arena::TransformsAlloc> =
            Vec::with_capacity_in(chunk_limbs, crate::arena::TransformsAlloc);
        buf.resize(chunk_limbs, 0);
        let mut writer = crate::ntt::StreamingProductWriter::new_with_allocation(
            st,
            next_prec,
            4 * 1024 * 1024,
        )
        .map_err(|_| MulError::NeedRollback(pid))?;
        let mut off = 0usize;
        while off < prec {
            let take = (prec - off).min(chunk_limbs);
            buf[..take].fill(0);
            let avail = v.limb_len.saturating_sub(off).min(take);
            if avail > 0 {
                v.read_limb_range_par(off, &mut buf[..avail], ctx.kernels, ctx.sched, pw, ctx.telemetry)
                    .map_err(|_| MulError::NeedRollback(pid))?;
            }
            writer
                .push_slice_par(&buf[..take], ctx.kernels, ctx.sched, pw)
                .map_err(|_| MulError::NeedRollback(pid))?;
            off += take;
        }
        let mut borrow = 0u64;
        let mut hi_off = 0usize;
        while hi_off < rem_prec {
            let take = (rem_prec - hi_off).min(chunk_limbs);
            buf[..take].fill(0);
            let avail = vk.limb_len.saturating_sub(hi_off).min(take);
            if avail > 0 {
                vk.read_limb_range_par(
                    hi_off,
                    &mut buf[..avail],
                    ctx.kernels,
                    ctx.sched,
                    pw,
                    ctx.telemetry,
                )
                .map_err(|_| MulError::NeedRollback(pid))?;
            }
            for w in &mut buf[..take] {
                let (d1, b1) = 0u64.overflowing_sub(*w);
                let (d2, b2) = d1.overflowing_sub(borrow);
                *w = d2;
                borrow = u64::from(b1 | b2);
            }
            writer
                .push_slice_par(&buf[..take], ctx.kernels, ctx.sched, pw)
                .map_err(|_| MulError::NeedRollback(pid))?;
            hi_off += take;
        }
        let sp = writer
            .finish(ctx.kernels)
            .map_err(|_| MulError::NeedRollback(pid))?;
        let w0 = whole_value_w0(sp.w0, false, 0);
        drop(v);
        drop(vk);
        v = crate::mul::ParkedBigNum::from_stored_product(st, sp, false, 0, w0);
        prec = next_prec;
    }

    Ok(crate::mul::MaybeParked::Parked(v))
}

/// Exact division `num / factor` directly store-to-store using `inv == factor^{-1} mod 2^{64*q_len}`,
/// checking `quot_w0 * factor_w0 == num_w0 (mod 2^61 - 1)`.
#[allow(clippy::too_many_arguments)]
fn divide_parked_exact<'a>(
    ctx: &MulCtx<'a>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    par_workers: usize,
    point_id: u64,
    num: crate::mul::MaybeParked<'a>,
    factor: &crate::mul::MaybeParked<'a>,
    factor_limbs_w0: u64,
    inv: &crate::mul::MaybeParked<'a>,
) -> Result<crate::mul::MaybeParked<'a>, MulError> {
    if num.is_zero() {
        return Ok(crate::mul::MaybeParked::Ram(BigNum::zero()));
    }
    let f_len = factor.limb_len();
    let n_len = num.limb_len();
    let q_len = n_len.saturating_sub(f_len).saturating_add(1).max(1);
    let num_lw0 = num.limbs_w0();
    let exp_q_lw0 = (factor_limbs_w0 != 0)
        .then(|| mod61_mul(num_lw0, crate::mul::mod61_inv(factor_limbs_w0)));
    let q_pb = ctx.mul_compact_to_parked_auto(
        point_id,
        plan,
        shares,
        cal,
        par_workers,
        num.as_compact_slice(0, q_len, ctx.telemetry),
        num.neg(),
        num.shift(),
        0,
        Some((inv.as_compact_slice(0, q_len, ctx.telemetry), false, 0, 0)),
        Some(q_len),
        exp_q_lw0,
    )?;
    drop(num);
    Ok(crate::mul::MaybeParked::Parked(q_pb))
}

fn prepare_park_triple<'a>(
    ctx: &MulCtx<'a>,
    point_id: u64,
    mut tr: BlockTriple,
    max_workers: usize,
) -> Result<(ParkedTriple<'a>, Vec<crate::mul::PreparedWriteJob>), MulError> {
    // Stream large triples (`> 16 MiB`) with bounded `<= 8 MiB` staging instead of allocating a
    // full-size `AlignedSlotBuf` beside the live `BigNum`s.
    let tr_bytes =
        ((tr.p.limbs.len() + tr.q.limbs.len() + tr.t.limbs.len()) as u64).saturating_mul(8);
    if tr_bytes > 16 * 1024 * 1024 {
        let pt = park_block_triple_streaming(ctx, point_id, tr, max_workers)?;
        return Ok((pt, Vec::new()));
    }
    let mut jobs = Vec::with_capacity(3);
    let factor_removed_level = tr.factor_removed_level;
    let p = match crate::mul::PreparedParkWrite::prepare_bignum(
        ctx,
        point_id,
        &mut tr.p,
        max_workers,
    )? {
        Some(prep) => {
            let (pb, wj) = prep.split_write_job();
            jobs.push(wj);
            crate::mul::MaybeParked::Parked(pb)
        }
        None => crate::mul::MaybeParked::Ram(tr.p),
    };
    let q = match crate::mul::PreparedParkWrite::prepare_bignum(
        ctx,
        point_id + 1,
        &mut tr.q,
        max_workers,
    )? {
        Some(prep) => {
            let (pb, wj) = prep.split_write_job();
            jobs.push(wj);
            crate::mul::MaybeParked::Parked(pb)
        }
        None => crate::mul::MaybeParked::Ram(tr.q),
    };
    let t = match crate::mul::PreparedParkWrite::prepare_bignum(
        ctx,
        point_id + 2,
        &mut tr.t,
        max_workers,
    )? {
        Some(prep) => {
            let (pb, wj) = prep.split_write_job();
            jobs.push(wj);
            crate::mul::MaybeParked::Parked(pb)
        }
        None => crate::mul::MaybeParked::Ram(tr.t),
    };
    Ok((
        ParkedTriple {
            p,
            q,
            t,
            factor_removed_level,
        },
        jobs,
    ))
}

fn take_or_unpark_triple<'a>(
    ctx: &MulCtx<'a>,
    point_id: u64,
    slot_idx: usize,
    cur_nodes: &mut [Option<BlockTriple>],
    cur_parked: &mut [Option<ParkedTriple<'a>>],
    max_workers: usize,
) -> Result<BlockTriple, MulError> {
    if let Some(tr) = cur_nodes[slot_idx].take() {
        return Ok(tr);
    }
    let pt = cur_parked[slot_idx]
        .take()
        .expect("series node triple present in RAM or Store");
    pt.unpark_triple_sync(ctx, point_id, max_workers)
}

fn unpark_all_triples<'a>(
    ctx: &MulCtx<'a>,
    lv: u32,
    cur_nodes: &mut [Option<BlockTriple>],
    cur_parked: &mut [Option<ParkedTriple<'a>>],
    max_workers: usize,
) -> Result<(), MulError> {
    for idx in 0..cur_parked.len() {
        if let Some(pt) = cur_parked[idx].take() {
            let pid = 0x1900_0000u64 | ((lv as u64) << 40) | ((idx as u64) << 2);
            cur_nodes[idx] = Some(pt.unpark_triple_sync(ctx, pid, max_workers)?);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_tail_subtree_split(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    sub_divs: &[(u32, PreparedLevelDivisor)],
    level: u32,
    node_idx: u64,
    is_rightmost: bool,
    split_depth: u32,
) -> Result<BlockTriple, MulError> {
    if split_depth == 0 || level <= 2 {
        return eval_sequential_subtree(
            ctx,
            plan,
            shares,
            cal,
            sub_divs,
            level,
            node_idx,
            is_rightmost,
        );
    }
    let right_active = (2 * node_idx + 1) < (active_nodes_at(plan, level - 1) as u64);
    if !right_active {
        return eval_tail_subtree_split(
            ctx,
            plan,
            shares,
            cal,
            sub_divs,
            level - 1,
            2 * node_idx,
            is_rightmost,
            split_depth - 1,
        );
    }
    let (left_res, right_res) = ctx.sched.join(
        || {
            eval_tail_subtree_split(
                ctx,
                plan,
                shares,
                cal,
                sub_divs,
                level - 1,
                2 * node_idx,
                false,
                split_depth - 1,
            )
        },
        || {
            eval_tail_subtree_split(
                ctx,
                plan,
                shares,
                cal,
                sub_divs,
                level - 1,
                2 * node_idx + 1,
                is_rightmost,
                split_depth - 1,
            )
        },
    );
    let left = left_res?;
    let right = right_res?;
    let mut tr = merge_pair(
        ctx,
        plan,
        shares,
        cal,
        level,
        node_idx,
        is_rightmost,
        1,
        left,
        right,
    )?;
    if is_full_block(plan, level, node_idx)
        && let Some((_, divisor)) = sub_divs.iter().find(|(dlv, _)| *dlv == level)
    {
        let pid_base = 0x2000_0000u64 | ((level as u64) << 40) | (node_idx << 2);
        tr.q = divide_bignum_exact(ctx, plan, shares, cal, 1, pid_base, &mut tr.q, divisor)?;
        tr.t = divide_bignum_exact(ctx, plan, shares, cal, 1, pid_base + 1, &mut tr.t, divisor)?;
        tr.p = if is_rightmost {
            BigNum::zero()
        } else {
            divide_bignum_exact(ctx, plan, shares, cal, 1, pid_base + 2, &mut tr.p, divisor)?
        };
        tr.factor_removed_level = level;
    }
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn eval_sequential_subtree(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    sub_divs: &[(u32, PreparedLevelDivisor)],
    level: u32,
    node_idx: u64,
    is_rightmost: bool,
) -> Result<BlockTriple, MulError> {
    // Section 10: a worker running a subtree alone keeps its subtree numbers in its own LIFO
    // region (`SubtreeLifoScope`), promoting only the escaping frontier `BlockTriple` into the
    // plan-assigned `Numbers` region above that depth.
    let _subtree_lifo = SubtreeLifoScope::enter();
    let escapes_to_upper = level < plan.tree_height;
    eval_sequential_subtree_inner(
        ctx,
        plan,
        shares,
        cal,
        sub_divs,
        level,
        node_idx,
        is_rightmost,
        escapes_to_upper,
    )
}


#[allow(clippy::too_many_arguments)]
fn eval_sequential_subtree_inner(
    ctx: &MulCtx<'_>,
    plan: &Plan,
    shares: &Shares,
    cal: &Calibration,
    sub_divs: &[(u32, PreparedLevelDivisor)],
    level: u32,
    node_idx: u64,
    is_rightmost: bool,
    is_frontier_top: bool,
) -> Result<BlockTriple, MulError> {
    let has_div_here =
        sub_divs.iter().any(|(dlv, _)| *dlv == level) && is_full_block(plan, level, node_idx);
    let promote_merge = is_frontier_top && !has_div_here;
    if level == 0 {
        let _upper = promote_merge.then(SubtreeLifoScope::pause);
        let start_k = node_idx * plan.leaf_len;
        return Ok(compute_leaf_plain(
            ctx,
            start_k,
            plan.leaf_len,
            !is_rightmost,
            cal.basecase_max_limbs,
        ));
    }
    let mut tr = if level <= 6
        && ctx.fault_hook.is_none()
        && plan.overrides.force_merge_form.is_none()
        && plan.overrides.split_override == SplitFormOverride::Auto
        && !sub_divs.iter().any(|(dlv, _)| *dlv < level)
        && {
            let sub_terms = plan.leaf_len.saturating_mul(1u64 << level);
            let end_k = node_idx.saturating_add(1).saturating_mul(sub_terms).max(2);
            let bpt = 54u64 + 3 * (64 - (end_k - 1).leading_zeros()) as u64;
            let est_child_limbs = ((sub_terms / 2) * bpt).div_ceil(64) + 2;
            est_child_limbs <= ((cal.karatsuba_max_limbs as u64) * 3 / 2).max(160)
        }
    {
        let _upper = promote_merge.then(SubtreeLifoScope::pause);
        let sub_terms = plan.leaf_len.saturating_mul(1u64 << level);
        let start_k = node_idx * sub_terms;
        let actual_terms = active_series_terms(plan)
            .saturating_sub(start_k)
            .min(sub_terms)
            .max(1);
        compute_leaf_plain(
            ctx,
            start_k,
            actual_terms,
            !is_rightmost,
            cal.basecase_max_limbs,
        )
    } else if (2 * node_idx + 1) >= (active_nodes_at(plan, level - 1) as u64) {
        eval_sequential_subtree_inner(
            ctx,
            plan,
            shares,
            cal,
            sub_divs,
            level - 1,
            2 * node_idx,
            is_rightmost,
            promote_merge,
        )?
    } else {
        let left = eval_sequential_subtree_inner(
            ctx,
            plan,
            shares,
            cal,
            sub_divs,
            level - 1,
            2 * node_idx,
            false,
            false,
        )?;
        let right = eval_sequential_subtree_inner(
            ctx,
            plan,
            shares,
            cal,
            sub_divs,
            level - 1,
            2 * node_idx + 1,
            is_rightmost,
            false,
        )?;
        let _upper = promote_merge.then(SubtreeLifoScope::pause);
        merge_pair(
            ctx,
            plan,
            shares,
            cal,
            level,
            node_idx,
            is_rightmost,
            1,
            left,
            right,
        )?
    };

    if has_div_here
        && let Some((_, divisor)) = sub_divs.iter().find(|(dlv, _)| *dlv == level)
    {
        let _upper = is_frontier_top.then(SubtreeLifoScope::pause);
        let pid_base = 0x2000_0000u64 | ((level as u64) << 40) | (node_idx << 2);
        tr.q = divide_bignum_exact(ctx, plan, shares, cal, 1, pid_base, &mut tr.q, divisor)?;
        tr.t = divide_bignum_exact(ctx, plan, shares, cal, 1, pid_base + 1, &mut tr.t, divisor)?;
        tr.p = if is_rightmost {
            BigNum::zero()
        } else {
            divide_bignum_exact(ctx, plan, shares, cal, 1, pid_base + 2, &mut tr.p, divisor)?
        };
        tr.factor_removed_level = level;
    }

    Ok(tr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Calibration, DeviceCalibration, OutputFormat, PlanOverrides};
    use crate::tier::Profile;

    const MIB: u64 = 1024 * 1024;

    fn calibration() -> Calibration {
        let ssd = DeviceCalibration {
            name: "ssd".to_string(),
            idle_rate_bps: 12.0e9,
            beside_sweep_rate_bps: 10.0e9,
            sweep_step_beside_sec: 1.5e-5,
            min_batch_range_bytes: 64 * 1024,
            stripe_width: 1,
        };
        Calibration::synthetic(5.0e9, 180.0e9, true, vec![ssd])
    }

    fn shares(ram: u64, ssd: &[u64]) -> Shares {
        Shares::from_profile(&Profile::synthetic(8, 16, 48 * 1024, MIB, 96 * MIB, ram, &[], ssd))
    }

    /// Out of core the subtrees that the workers compute at the same time fit the memory side by
    /// side. They were once sized by their count alone: sixteen workers on a billion digits held
    /// over 500 MiB in subtrees, whatever the memory. A worker was measured to hold some 140
    /// bytes for a term of its subtree.
    #[test]
    fn subtrees_computed_at_once_fit_the_memory() {
        const MOST_NODES: u64 = 256;
        let cal = calibration();
        let (mut by_memory, mut by_count) = (0, 0);
        for digits in [100_000_000u64, 500_000_000, 1_000_000_000, 5_000_000_000] {
            for ram in [200, 256, 320, 400, 512, 640, 1024, 2048, 4096] {
                let shares = shares(ram * MIB, &[1 << 40]);
                let Ok(plan) =
                    Plan::build(digits, OutputFormat::Text, &shares, &cal, PlanOverrides::default())
                else {
                    continue;
                };
                if !plan.out_of_core {
                    continue;
                }
                let level = steal_frontier_level(&plan, &shares, &cal, MOST_NODES);
                let nodes = 1u64 << (plan.tree_height - level);
                let held = shares.active_workers as u64 * (plan.leaf_len << level) * 140;
                assert!(
                    nodes >= MOST_NODES && held <= shares.usable_ram(),
                    "{digits} digits in {ram} MiB: {nodes} subtrees, {} MiB at once",
                    held / MIB
                );
                if nodes > MOST_NODES {
                    by_memory += 1;
                } else {
                    by_count += 1;
                }
            }
        }
        assert!(by_memory >= 4 && by_count >= 4, "{by_memory} by memory, {by_count} by count");
    }

    /// Out of core the workers compute as many subtrees at the same time as the memory holds
    /// beside what all of them share, by what one subtree held that was computed alone. They
    /// once computed one for every worker, each counted at nine times the size of its `T`: at
    /// 210 million digits in 116 MiB with sixteen workers a subtree held ten times that size
    /// (twelve where its common factors are divided out at its top), and the arenas stood up to
    /// 10 MiB over their cap.
    #[test]
    fn subtrees_are_computed_at_once_as_one_alone_held() {
        // A share is an eighth more than the one subtree held: here 9/8 MiB.
        assert_eq!(subtrees_at_once(18 * MIB, MIB, 16), usize::MAX);
        assert_eq!(subtrees_at_once(18 * MIB - 1, MIB, 16), 15);
        assert_eq!(subtrees_at_once(9 * MIB, MIB, 16), 8);
        // One at the least, and no limit where the subtree held nothing.
        assert_eq!(subtrees_at_once(MIB, 4 * MIB, 16), 1);
        assert_eq!(subtrees_at_once(0, MIB, 16), 1);
        assert_eq!(subtrees_at_once(MIB, 0, 16), usize::MAX);
    }

    /// The numbers of a node are as large as the choice of a block counts on, with no factor taken
    /// out and with one, so that a block is chosen with room for the division inside it. It once
    /// was not: at a billion digits in 1.7 GiB of memory that division went 480 MiB beyond them.
    #[test]
    fn nodes_hold_the_bits_that_are_counted_for_them() {
        const LEVEL: u32 = 10;
        let kernels = crate::refk::Kernels::reference_only();
        let shares = shares(4096 * MIB, &[]);
        let cal = calibration();
        let sched = crate::par::Scheduler::new(&shares, None);
        let fft_cache = crate::fft::FftTableCache::default();
        let ntt_cache = crate::ntt::NttTableCache::default();
        let ladder = crate::check::Ladder::default();
        let tel = crate::check::Telemetry::default();
        let ctx = MulCtx::new(&kernels, &fft_cache, &ntt_cache, &sched, None, &ladder, &tel);
        let plan =
            Plan::build(10_000_000, OutputFormat::Text, &shares, &cal, PlanOverrides::default())
                .unwrap();
        let terms = |level: u32| plan.leaf_len << level;
        let primes = segmented_primes_up_to(terms(LEVEL), 32 * 1024, &AtomicU64::new(0));
        // The last whole node, whose numbers are the largest.
        let node = active_series_terms(&plan) / terms(LEVEL) - 1;
        for divided_at in [0, LEVEL - 3] {
            let div_plan = DivLevelPlan {
                level: divided_at,
                prev_div_level: 0,
                block_terms: terms(divided_at),
                form: DivForm::SingleProduct,
                est_factor_bits: 0,
            };
            let divisors: Vec<_> = (divided_at > 0)
                .then(|| {
                    let limbs = (terms(divided_at) * 2) as usize;
                    let d = prepare_level_divisor(
                        &ctx, &plan, &shares, &cal, &primes, &div_plan, limbs, limbs, limbs, 1,
                    );
                    (divided_at, d.unwrap())
                })
                .into_iter()
                .collect();
            let tr =
                eval_sequential_subtree(&ctx, &plan, &shares, &cal, &divisors, LEVEL, node, false)
                    .unwrap();
            assert_eq!(tr.factor_removed_level, divided_at);
            let t = tr.t.body_bits() as f64;
            let all = t + (tr.p.body_bits() + tr.q.body_bits()) as f64;
            let counted_t = terms(LEVEL) as f64 * t_bits_per_term(&plan, divided_at);
            let counted = terms(LEVEL) as f64 * node_bits_per_term(&plan, divided_at);
            for (held, counted) in [(t, counted_t), (all, counted)] {
                assert!(
                    (0.95..=1.01).contains(&(held / counted)),
                    "divided at level {divided_at}: {held} bits, {counted} counted"
                );
            }
        }
    }

    /// Out of core, `Q` and `P` of a level are divided with an inverse of their own where its
    /// transform fits beside that of the inverse for `T`, and with that one elsewhere. Their
    /// quotients are the same.
    #[test]
    fn q_and_p_share_the_inverse_for_t_where_memory_is_short() {
        const TERMS: u64 = 4_096;
        const QUOT_LIMBS: [usize; 3] = [160_000, 120_000, 60_000]; // of `T`, `Q`, and `P`
        let kernels = crate::refk::Kernels::reference_only();
        let cal = calibration();
        for (ram, own) in [(24, false), (400, true)] {
            let shares = shares(ram * MIB, &[1 << 40]);
            let sched = crate::par::Scheduler::new(&shares, None);
            let fft_cache = crate::fft::FftTableCache::default();
            let ntt_cache = crate::ntt::NttTableCache::default();
            let ladder = crate::check::Ladder::default();
            let tel = crate::check::Telemetry::default();
            let ctx = MulCtx::new(&kernels, &fft_cache, &ntt_cache, &sched, None, &ladder, &tel);
            let mut plan =
                Plan::build(1_000_000, OutputFormat::Text, &shares, &cal, PlanOverrides::default())
                    .unwrap();
            plan.out_of_core = true;
            let workers = shares.active_workers;
            let primes = segmented_primes_up_to(TERMS, 32 * 1024, &AtomicU64::new(0));
            let factor =
                build_level_factor(&ctx, &plan, &shares, &cal, &primes, TERMS, 0, 0).unwrap();
            let div_plan = DivLevelPlan {
                level: 1,
                prev_div_level: 0,
                block_terms: TERMS,
                form: DivForm::SingleProduct,
                est_factor_bits: 0,
            };
            let [t, q, p] = QUOT_LIMBS.map(|n| n + factor.limbs.len());
            let divisor = prepare_level_divisor_ext(
                &ctx, &plan, &shares, &cal, &primes, &div_plan, None, t, q, p, workers, workers,
                workers, 1, false,
            )
            .unwrap();
            assert!(divisor.inv_cached.is_some());
            assert_eq!(
                (divisor.q_inv_cached.is_some(), divisor.p_inv_cached.is_some()),
                (own, own),
                "inverses of their own in {ram} MiB"
            );
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            for n in QUOT_LIMBS {
                let limbs = (0..n).map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x
                });
                let quot = BigNum::from_limbs(limbs.collect::<Vec<_>>(), false, 0, &kernels);
                let m = plan.select_mul_method(
                    quot.body_bits(),
                    factor.body_bits(),
                    false,
                    true,
                    workers,
                    &shares,
                    &cal,
                );
                let mut num = ctx.mul_whole_immut(1, &m, &quot, &factor).unwrap();
                let got =
                    divide_bignum_exact(&ctx, &plan, &shares, &cal, workers, 2, &mut num, &divisor)
                        .unwrap();
                assert_eq!(got.limbs, quot.limbs, "quotient of {n} limbs in {ram} MiB");
            }
        }
    }

    /// The factor of a level is the product of the odd primes' powers that it stands for, from a
    /// few words to many leaves.
    #[test]
    fn level_factor_is_the_product_of_its_prime_powers() {
        let kernels = crate::refk::Kernels::reference_only();
        let shares = shares(4096 * MIB, &[]);
        let cal = calibration();
        let sched = crate::par::Scheduler::new(&shares, None);
        let fft_cache = crate::fft::FftTableCache::default();
        let ntt_cache = crate::ntt::NttTableCache::default();
        let ladder = crate::check::Ladder::default();
        let tel = crate::check::Telemetry::default();
        let ctx = MulCtx::new(&kernels, &fft_cache, &ntt_cache, &sched, None, &ladder, &tel);
        let plan = Plan::build(
            1_000_000,
            OutputFormat::Text,
            &shares,
            &cal,
            PlanOverrides::default(),
        )
        .unwrap();
        const L: u64 = 200_000;
        let primes = segmented_primes_up_to(L, 32 * 1024, &AtomicU64::new(0));
        let powmod = |mut b: u64, mut e: u64, m: u64| {
            let mut r = 1u64;
            while e > 0 {
                if e & 1 == 1 {
                    r = (r as u128 * b as u128 % m as u128) as u64;
                }
                b = (b as u128 * b as u128 % m as u128) as u64;
                e >>= 1;
            }
            r
        };
        for (l_cur, l_prev, span_m) in [(40u64, 0u64, 0u32), (3_000, 0, 0), (L, 50_000, 2), (L, 0, 0)] {
            let factor =
                build_level_factor(&ctx, &plan, &shares, &cal, &primes, l_cur, l_prev, span_m).unwrap();
            assert!(!factor.neg && factor.shift == 0);
            assert!(l_cur < L || factor.limbs.len() > 20 * FACTOR_LEAF_WORDS, "few leaves");
            for m in [(1u64 << 61) - 1, (1 << 31) - 1, 1_000_000_007, 998_244_353] {
                let got = factor
                    .limbs
                    .iter()
                    .rev()
                    .fold(0u128, |r, &w| ((r << 64) | w as u128) % m as u128) as u64;
                let want = primes.iter().filter(|&&r| r >= 3 && r <= l_cur).fold(1u64, |acc, &r| {
                    let times = if l_prev == 0 { 0 } else { 1u64 << span_m };
                    let e = prime_reduction_exp(l_cur, r) - times * prime_reduction_exp(l_prev, r);
                    let e = if r == 3 { e } else { 3 * e };
                    (acc as u128 * powmod(r % m, e, m) as u128 % m as u128) as u64
                });
                assert_eq!(got, want, "L = {l_cur}, modulo {m}");
            }
        }
    }
}
