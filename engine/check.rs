//! Contract:
//! - Inputs: Spans of 64-bit limbs, expected check words `(w0, w1, w2)`, `Kernels` reference, and
//!   `CheckpointRecord` metadata / binary frame slices.
//! - Outputs: Dual-copy check words (`DualCheck`) for numbers in memory, 3-word check triples for
//!   stored pieces, in-place Rung-1 single-limb error correction, 4-rung `Ladder` decisions with
//!   per-point rollback tracking, fault/scrub `Telemetry` per `(core, page, device)`, `add_n`/
//!   `sub_n` parity piece construction/reconstruction, and `CheckpointRecord` frame codec.
//! - Data format: `w0` modulo `2^61 - 1`; `w1` modulo `159*2^42 + 1`; `w2` modulo `115*2^42 + 1`;
//!   checkpoint records as versioned binary frames with embedded `w0` integrity word.
//! - Work & bytes moved: O(n) single pass for check-word evaluation and single-limb fault location;
//!   zero extra passes on the happy path when kernels emit `w0` directly.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::refk::{
    Kernels, MOD_W0, PRIME_LOC1, PRIME_LOC2, fma_mul_mod, mod_pow_u64, mod61_add, mod61_mul,
    mod61_pow2, mod61_reduce, mod61_sub,
};

pub const RECORD_MAGIC: u64 = 0x5355_5049_5245_4331; // "SUPIREC1"
// (2: no checkpoint is written once the leaf whose last digits are dropped is converted; a
// record of version 1 may lack those digits, which go into the check word of the run)
pub const RECORD_FORMAT_VERSION: u32 = 2;
pub const RECORD_SLOT_BYTES: u64 = 65536;

/// Dual-copy first check word carried by every number in memory (Section 11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualCheck {
    pub c0: u64,
    pub c1: u64,
}

impl DualCheck {
    #[inline]
    pub const fn new(w0: u64) -> Self {
        Self { c0: w0, c1: w0 }
    }

    /// Resolve the authoritative `w0` of a number in memory against its recomputed limb `w0`,
    /// repairing a single corrupted check-word copy in place (Rung 1, Section 11).
    pub fn verify_or_repair_at_rest(&mut self, actual_w0: u64, telemetry: &Telemetry) -> bool {
        if self.c0 == actual_w0 && self.c1 == actual_w0 {
            return true;
        }
        let page_addr = (self as *const Self as usize) & !4095usize;
        if self.c0 == actual_w0 && self.c1 != actual_w0 {
            self.c1 = actual_w0;
            telemetry.record_correction(crate::par::current_core_id(), page_addr, None);
            return true;
        }
        if self.c1 == actual_w0 && self.c0 != actual_w0 {
            self.c0 = actual_w0;
            telemetry.record_correction(crate::par::current_core_id(), page_addr, None);
            return true;
        }
        false
    }
}

/// Compute whole-value `w0` modulo `2^61 - 1` from unsigned limb check word, sign, and bit shift.
#[inline]
pub fn whole_value_w0(limbs_w0: u64, neg: bool, shift: u64) -> u64 {
    if limbs_w0 == 0 {
        return 0;
    }
    let shifted = mod61_mul(limbs_w0, mod61_pow2(shift));
    if neg && shifted != 0 {
        MOD_W0 - shifted
    } else {
        shifted
    }
}

/// Recover unsigned limb check word `limbs_w0` modulo `2^61 - 1` in `O(1)` from `whole_w0`, sign,
/// and `shift` (inverse of `whole_value_w0` since `2^61 == 1 (mod 2^61 - 1)`).
#[inline]
pub fn limbs_w0_from_whole(whole_w0: u64, neg: bool, shift: u64) -> u64 {
    let w = whole_w0 % MOD_W0;
    if w == 0 {
        return 0;
    }
    let unsigned_shifted = if neg { MOD_W0 - w } else { w };
    let inv_exp = (61 - (shift % 61)) % 61;
    mod61_mul(unsigned_shifted, mod61_pow2(inv_exp))
}

/// Compute `w0` of a span of limbs through the active kernel table.
#[inline]
pub fn compute_limbs_w0(kernels: &Kernels, limbs: &[u64]) -> u64 {
    if kernels.count_work {
        kernels
            .stats
            .check_limbs
            .fetch_add(limbs.len() as u64, Ordering::Relaxed);
    }
    if limbs.len() <= 4 {
        let acc: u128 = match limbs.len() {
            0 => return 0,
            1 => limbs[0] as u128,
            2 => (limbs[0] as u128) + ((limbs[1] as u128) << 3),
            3 => (limbs[0] as u128) + ((limbs[1] as u128) << 3) + ((limbs[2] as u128) << 6),
            _ => {
                (limbs[0] as u128)
                    + ((limbs[1] as u128) << 3)
                    + ((limbs[2] as u128) << 6)
                    + ((limbs[3] as u128) << 9)
            }
        };
        return mod61_reduce(acc);
    }
    if limbs.len() <= 16 {
        let mut w0 = 0u64;
        for &limb in limbs.iter().rev() {
            let l_mod = mod61_reduce(limb as u128);
            let shifted = mod61_reduce((w0 as u128) << 3);
            w0 = mod61_add(shifted, l_mod);
        }
        return w0;
    }
    let mut out = [0u64; 3];
    unsafe { (kernels.active.check_n)(limbs.as_ptr(), limbs.len() as u64, &mut out, 0) }
}

/// Compute `w0` of a large span of limbs in parallel across `max_workers` workers.
pub fn compute_limbs_w0_par(
    kernels: &Kernels,
    sched: &crate::par::Scheduler,
    limbs: &[u64],
    max_workers: usize,
) -> u64 {
    if max_workers <= 1 || limbs.len() < 65_536 {
        return compute_limbs_w0(kernels, limbs);
    }
    let chunk = 32_768usize;
    let num_chunks = limbs.len().div_ceil(chunk);
    let mut chunk_w0s = vec![0u64; num_chunks];
    let cw_ptr = chunk_w0s.as_mut_ptr() as usize;
    sched.par_for_leaf_max(num_chunks, 1, max_workers, |ci| {
        let start = ci * chunk;
        let end = (start + chunk).min(limbs.len());
        let w = compute_limbs_w0(kernels, &limbs[start..end]);
        unsafe {
            *(cw_ptr as *mut u64).add(ci) = w;
        }
    });
    let step_shift = mod61_pow2((chunk as u64) * 3);
    let mut shift = 1u64;
    let mut total_w0 = 0u64;
    for &cw in &chunk_w0s {
        total_w0 = mod61_add(total_w0, mod61_mul(cw, shift));
        shift = mod61_mul(shift, step_shift);
    }
    total_w0
}

/// Compute all three check words `(w0, w1, w2)` of a span of limbs.
#[inline]
pub fn compute_limbs_all3(kernels: &Kernels, limbs: &[u64]) -> [u64; 3] {
    if kernels.count_work {
        kernels
            .stats
            .check_limbs
            .fetch_add((limbs.len() as u64) * 3, Ordering::Relaxed);
    }
    let mut out = [0u64; 3];
    unsafe {
        (kernels.active.check_n)(limbs.as_ptr(), limbs.len() as u64, &mut out, 1);
    }
    out
}

/// Expected whole-product check word from a wrapped transform of bit-length `L` (Section 11).
#[inline]
pub fn wrapped_product_expected_w0(
    wrapped_w0: u64,
    folded_w0: u64,
    transform_bits_l: u64,
    carry_left_all_zeros: bool,
) -> u64 {
    let two_l_minus_1 = mod61_sub(mod61_pow2(transform_bits_l), 1);
    let folded_adj = if carry_left_all_zeros {
        mod61_add(folded_w0, 1)
    } else {
        folded_w0
    };
    mod61_add(wrapped_w0, mod61_mul(two_l_minus_1, folded_adj))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorrectionOutcome {
    Clean,
    Corrected { limb_index: usize },
    BeyondOneLimb,
}

/// Rung 1 single-limb error locator and corrector using `(w0, w1, w2)` (Section 11).
/// Locates `j` and signed error `e` with `|e| < 2^64` via CRT on `(P_1, P_2)` and disambiguates
/// any false pair via `w0` (`2^61 - 1`). Repairs in place iff a unique single-limb fix matches.
pub fn try_correct_single_limb(
    limbs: &mut [u64],
    actual: [u64; 3],
    expected: [u64; 3],
) -> CorrectionOutcome {
    if actual == expected {
        return CorrectionOutcome::Clean;
    }
    if limbs.is_empty()
        || actual[0] >= MOD_W0
        || expected[0] >= MOD_W0
        || expected[1] >= PRIME_LOC1
        || expected[2] >= PRIME_LOC2
    {
        return CorrectionOutcome::BeyondOneLimb;
    }

    let d0 = mod61_sub(actual[0], expected[0]);
    let d1 = (actual[1] + PRIME_LOC1 - (expected[1] % PRIME_LOC1)) % PRIME_LOC1;
    let d2 = (actual[2] + PRIME_LOC2 - (expected[2] % PRIME_LOC2)) % PRIME_LOC2;

    let two64_p1 = ((1u128 << 64) % (PRIME_LOC1 as u128)) as u64;
    let two64_p2 = ((1u128 << 64) % (PRIME_LOC2 as u128)) as u64;
    let inv_step1 = mod_pow_u64(two64_p1, PRIME_LOC1 - 2, PRIME_LOC1) as f64;
    let inv_step2 = mod_pow_u64(two64_p2, PRIME_LOC2 - 2, PRIME_LOC2) as f64;

    let p1_f = PRIME_LOC1 as f64;
    let inv_p1_f = 1.0 / p1_f;
    let p2_f = PRIME_LOC2 as f64;
    let inv_p2_f = 1.0 / p2_f;

    let p1_mod_p2 = PRIME_LOC1 % PRIME_LOC2;
    let inv_p1_mod_p2 = mod_pow_u64(p1_mod_p2, PRIME_LOC2 - 2, PRIME_LOC2) as f64;

    // Max k for |e| < 2^64 with P_1 = 159*2^42 + 1 (~6.993e14): floor(2^64 / P_1) = 26,379.
    const MAX_K: u64 = 26_382;

    let mut alpha1 = d1 as f64;
    let mut alpha2 = d2 as f64;
    let mut found: Option<(usize, u64)> = None;

    for (j, &cur_limb) in limbs.iter().enumerate() {
        let a1 = alpha1 as u64;
        let a2 = alpha2 as u64;
        let w0_weight = 1u64 << ((3 * j) % 61);

        // Candidate +e in (0, 2^64): u'_j = u_j + e => fixed = u'_j - e
        let a1_m2 = a1 % PRIME_LOC2;
        let diff_pos = if a2 >= a1_m2 {
            a2 - a1_m2
        } else {
            a2 + PRIME_LOC2 - a1_m2
        };
        let k_pos = fma_mul_mod(diff_pos as f64, inv_p1_mod_p2, p2_f, inv_p2_f) as u64;
        if k_pos <= MAX_K {
            let e128 = (a1 as u128) + (k_pos as u128) * (PRIME_LOC1 as u128);
            if e128 > 0 && e128 <= (u64::MAX as u128) {
                let e64 = e128 as u64;
                if let Some(fixed) = cur_limb.checked_sub(e64) {
                    if mod61_mul(mod61_reduce(e128), w0_weight) == d0 {
                        if found.is_some() {
                            return CorrectionOutcome::BeyondOneLimb;
                        }
                        found = Some((j, fixed));
                    }
                }
            }
        }

        // Candidate -m where m in (0, 2^64): u'_j = u_j - m => fixed = u'_j + m
        let b1 = if a1 == 0 { 0 } else { PRIME_LOC1 - a1 };
        let b2 = if a2 == 0 { 0 } else { PRIME_LOC2 - a2 };
        let b1_m2 = b1 % PRIME_LOC2;
        let diff_neg = if b2 >= b1_m2 {
            b2 - b1_m2
        } else {
            b2 + PRIME_LOC2 - b1_m2
        };
        let k_neg = fma_mul_mod(diff_neg as f64, inv_p1_mod_p2, p2_f, inv_p2_f) as u64;
        if k_neg <= MAX_K {
            let m128 = (b1 as u128) + (k_neg as u128) * (PRIME_LOC1 as u128);
            if m128 > 0 && m128 <= (u64::MAX as u128) {
                let m64 = m128 as u64;
                if let Some(fixed) = cur_limb.checked_add(m64) {
                    let neg_delta0 = mod61_sub(0, mod61_mul(mod61_reduce(m128), w0_weight));
                    if neg_delta0 == d0 {
                        if let Some((prev_j, prev_f)) = found {
                            if prev_j != j || prev_f != fixed {
                                return CorrectionOutcome::BeyondOneLimb;
                            }
                        } else {
                            found = Some((j, fixed));
                        }
                    }
                }
            }
        }

        alpha1 = fma_mul_mod(alpha1, inv_step1, p1_f, inv_p1_f);
        alpha2 = fma_mul_mod(alpha2, inv_step2, p2_f, inv_p2_f);
    }

    match found {
        Some((idx, fixed_val)) => {
            limbs[idx] = fixed_val;
            CorrectionOutcome::Corrected { limb_index: idx }
        }
        None => CorrectionOutcome::BeyondOneLimb,
    }
}

/// The four rungs of the correctness ladder (Section 11).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rung {
    Correct = 1,
    MakeAgain = 2,
    GoBack = 3,
    Stop = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetryMode {
    SameMethod,
    ForceNtt,
    ForceReference,
}

/// Ladder state tracking consecutive failures at a given operation/point so that any rung failing
/// twice at the same point escalates to the next rung, and repeated rollbacks stop cleanly.
pub struct Ladder {
    point_counts: Mutex<HashMap<(u64, u8), u32>>,
    /// Whether `point_counts` holds anything, so that products need not lock it where nothing fails.
    any_claim: AtomicBool,
    goback_points: Mutex<HashMap<u64, u32>>,
    pub total_gobacks: AtomicU64,
    pub max_gobacks: u64,
}

impl Default for Ladder {
    fn default() -> Self {
        Self::new(8)
    }
}

impl Ladder {
    pub fn new(max_gobacks: u64) -> Self {
        Self {
            point_counts: Mutex::new(HashMap::new()),
            any_claim: AtomicBool::new(false),
            goback_points: Mutex::new(HashMap::new()),
            total_gobacks: AtomicU64::new(0),
            max_gobacks,
        }
    }

    /// Record an attempt on `rung` at `point_id`; if `rung` has already failed twice at `point_id`,
    /// escalates to the next rung (Section 11: "a rung that has failed twice at the same thing gives
    /// way to the next"). Rollback accounting (`goback_points`, `total_gobacks`) is recorded by
    /// `record_goback` once device-exclusion checks complete.
    pub fn claim_rung(&self, point_id: u64, mut desired: Rung) -> Rung {
        let mut map = self.point_counts.lock().unwrap();
        self.any_claim.store(true, Ordering::Relaxed);
        while (desired as u8) < (Rung::GoBack as u8) {
            let key = (point_id, desired as u8);
            let cnt = map.entry(key).or_insert(0);
            if *cnt < 2 {
                *cnt += 1;
                return desired;
            }
            desired = match desired {
                Rung::Correct => Rung::MakeAgain,
                Rung::MakeAgain => Rung::GoBack,
                Rung::GoBack | Rung::Stop => Rung::Stop,
            };
        }
        desired
    }

    /// How many times the item at `point_id` has to be recomputed, the one to come included. The
    /// first time it is made as it was, or as an NTT product, with any cached transform it uses
    /// made again too; the second time with the reference kernels (Section 11).
    pub fn recomputes(&self, point_id: u64) -> u32 {
        if !self.any_claim.load(Ordering::Relaxed) {
            return 0;
        }
        let claimed = (point_id, Rung::MakeAgain as u8);
        self.point_counts.lock().unwrap().get(&claimed).copied().unwrap_or(0)
    }

    /// Clear per-point Rung-1 and Rung-2 attempt counts when rolling back to an earlier checkpoint,
    /// while preserving `goback_points` and `total_gobacks` across the run.
    pub fn reset_below_goback(&self) {
        self.point_counts.lock().unwrap().clear();
        self.any_claim.store(false, Ordering::Relaxed);
    }

    /// Record a Rung-3 rollback at `point_id` when no device is being excluded.
    /// Section 11: "Going back a second time at the same point stops at the fourth rung."
    pub fn record_goback(&self, point_id: u64) -> Rung {
        let mut gb = self.goback_points.lock().unwrap();
        let p_cnt = gb.entry(point_id).or_insert(0);
        *p_cnt += 1;
        let tot = self.total_gobacks.fetch_add(1, Ordering::Relaxed) + 1;
        if *p_cnt >= 2 || tot > self.max_gobacks {
            Rung::Stop
        } else {
            Rung::GoBack
        }
    }
}

#[derive(Default)]
pub struct Telemetry {
    pub corrections: AtomicU64,
    pub retries: AtomicU64,
    pub scrubs: AtomicU64,
    pub core_faults: Mutex<HashMap<u64, u64>>,
    pub page_faults: Mutex<HashMap<usize, u64>>,
    pub device_faults: Mutex<HashMap<String, u64>>,
    pub stopped_devices: Mutex<HashSet<String>>,
    pub rollback_suspect_devices: Mutex<HashSet<String>>,
    pub device_gobacks: Mutex<HashMap<String, u32>>,
}

impl Telemetry {
    pub fn record_scrub(&self) {
        self.scrubs.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_correction(&self, core_id: u64, addr: usize, device: Option<&str>) {
        self.corrections.fetch_add(1, Ordering::Relaxed);
        self.note_origin(core_id, addr, device);
    }

    pub fn record_failure(&self, core_id: u64, addr: usize, device: Option<&str>) -> u64 {
        self.retries.fetch_add(1, Ordering::Relaxed);
        if let Some(dev) = device {
            self.rollback_suspect_devices
                .lock()
                .unwrap()
                .insert(dev.to_string());
        }
        self.note_origin(core_id, addr, device)
    }

    pub fn record_retry(&self, core_id: u64, addr: usize, device: Option<&str>) {
        let _ = self.record_failure(core_id, addr, device);
    }

    pub fn mark_device_stopped(&self, dev: &str) {
        self.stopped_devices.lock().unwrap().insert(dev.to_string());
        self.rollback_suspect_devices
            .lock()
            .unwrap()
            .insert(dev.to_string());
    }

    pub fn is_device_stopped(&self, dev: &str) -> bool {
        self.stopped_devices.lock().unwrap().contains(dev)
    }

    pub fn take_rollback_device_gobacks(&self) -> Vec<(String, u32)> {
        let suspects: Vec<String> = self
            .rollback_suspect_devices
            .lock()
            .unwrap()
            .drain()
            .collect();
        if suspects.is_empty() {
            return Vec::new();
        }
        let mut gb = self.device_gobacks.lock().unwrap();
        let mut out = Vec::with_capacity(suspects.len());
        for dev in suspects {
            let cnt = gb.entry(dev.clone()).or_insert(0);
            *cnt += 1;
            out.push((dev, *cnt));
        }
        out
    }

    pub fn device_goback_count(&self, dev: &str) -> u32 {
        self.device_gobacks
            .lock()
            .unwrap()
            .get(dev)
            .copied()
            .unwrap_or(0)
    }

    fn note_origin(&self, core_id: u64, addr: usize, device: Option<&str>) -> u64 {
        if let Some(dev) = device {
            let mut dm = self.device_faults.lock().unwrap();
            let c = dm.entry(dev.to_string()).or_insert(0);
            *c += 1;
            return *c;
        }
        *self.core_faults.lock().unwrap().entry(core_id).or_insert(0) += 1;
        if addr != 0 {
            let page = addr >> 12;
            *self.page_faults.lock().unwrap().entry(page).or_insert(0) += 1;
        }
        0
    }

    pub fn summary_line(&self) -> String {
        let mut cores: Vec<(u64, u64)> = self
            .core_faults
            .lock()
            .unwrap()
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        cores.sort_unstable_by_key(|&(k, _)| k);
        let cores_str = cores
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect::<Vec<_>>()
            .join(",");

        let mut pages: Vec<(usize, u64)> = self
            .page_faults
            .lock()
            .unwrap()
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        pages.sort_unstable_by_key(|&(k, _)| k);
        let pages_str = pages
            .iter()
            .map(|(k, v)| format!("{k:#x}:{v}"))
            .collect::<Vec<_>>()
            .join(",");

        let mut devs: Vec<(String, u64)> = self
            .device_faults
            .lock()
            .unwrap()
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        devs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let devs_str = devs
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect::<Vec<_>>()
            .join(",");

        format!(
            "scrubs={} corrections={} retries={} cores=[{cores_str}] pages=[{pages_str}] devices=[{devs_str}]",
            self.scrubs.load(Ordering::Relaxed),
            self.corrections.load(Ordering::Relaxed),
            self.retries.load(Ordering::Relaxed),
        )
    }
}

// ============================================================================
// Checkpoint Parity Rounds & Dual-Slot Record Serialization (Section 11)
// ============================================================================

/// Compute limb-wise parity piece `sum = (p_0 + p_1 + ... + p_{k-1}) mod 2^{64*L}` via `add_n`
/// with carry out dropped (Section 11).
pub fn build_parity_piece(kernels: &Kernels, data_pieces: &[&[u64]], out_sum: &mut [u64]) {
    let len = out_sum.len();
    out_sum.fill(0);
    for piece in data_pieces {
        debug_assert_eq!(piece.len(), len);
        unsafe {
            (kernels.active.add_n)(
                out_sum.as_mut_ptr(),
                out_sum.as_ptr(),
                piece.as_ptr(),
                len as u64,
            );
        }
    }
}

/// Reconstruct one missing piece `missing_idx` in a round of `m >= 2` pieces (where `m - 1` is the
/// parity sum piece): uses `add_n` if `missing_idx == m - 1`, else `sub_n` with borrow dropped.
pub fn reconstruct_missing_piece(
    kernels: &Kernels,
    pieces: &[Option<&[u64]>],
    missing_idx: usize,
    recovered: &mut [u64],
) -> bool {
    let m = pieces.len();
    if m < 2 || missing_idx >= m {
        return false;
    }
    let len = recovered.len();
    if missing_idx == m - 1 {
        recovered.fill(0);
        for i in 0..(m - 1) {
            let Some(p) = pieces[i] else { return false };
            if p.len() != len {
                return false;
            }
            unsafe {
                (kernels.active.add_n)(
                    recovered.as_mut_ptr(),
                    recovered.as_ptr(),
                    p.as_ptr(),
                    len as u64,
                );
            }
        }
        true
    } else {
        let Some(sum_piece) = pieces[m - 1] else {
            return false;
        };
        if sum_piece.len() != len {
            return false;
        }
        recovered.copy_from_slice(sum_piece);
        for i in 0..(m - 1) {
            if i == missing_idx {
                continue;
            }
            let Some(p) = pieces[i] else { return false };
            if p.len() != len {
                return false;
            }
            unsafe {
                (kernels.active.sub_n)(
                    recovered.as_mut_ptr(),
                    recovered.as_ptr(),
                    p.as_ptr(),
                    len as u64,
                );
            }
        }
        true
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageRecord {
    Series {
        term_count: u64,
        leaf_len: u64,
        dividing_mask: u64,
        completed_leaves: u64,
    },
    Finish {
        precision_limbs: u64,
        step_index: u32,
    },
    Convert {
        leaf_digits: u64,
        completed_leaves: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedNumberMeta {
    pub tag: u64,
    pub neg: bool,
    pub shift: u64,
    pub limb_len: u64,
    pub w0: u64,
    /// For Series blocks, the highest dividing level whose factor has already been removed
    /// from this block (0 before any division, or for Finish/Convert items; Section 11).
    pub factor_removed_level: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointRecord {
    pub format_version: u32,
    pub serial: u64,
    pub ssd_member_id: String,
    pub digits: u64,
    pub output_path: String,
    pub format_text: bool,
    pub piece_limbs: u64,
    pub stripe_width: u32,
    pub data_offset_bytes: u64,
    pub excluded_devices: Vec<String>,
    pub stage: StageRecord,
    pub numbers: Vec<SavedNumberMeta>,
    /// When the metadata table does not fit inline in the 64 KiB record slot, `numbers` is empty
    /// and the table is stored as the first `overflow_meta_limbs` limbs of the checkpoint data
    /// bank, protected by the same SSD parity stripe and verified by `overflow_meta_w0`.
    pub overflow_meta_limbs: u64,
    pub overflow_meta_w0: u64,
}

impl CheckpointRecord {
    /// Encode a metadata table of arbitrary length as 64-bit limbs for storage in the checkpoint
    /// data bank when inline serialization would exceed `RECORD_SLOT_BYTES` (64 KiB).
    pub fn encode_meta_limbs(numbers: &[SavedNumberMeta]) -> Vec<u64> {
        let mut out = Vec::with_capacity(1 + numbers.len() * 5);
        out.push(numbers.len() as u64);
        for n in numbers {
            let flags = u64::from(n.neg) | ((n.factor_removed_level as u64) << 1);
            out.push(n.tag);
            out.push(flags);
            out.push(n.shift);
            out.push(n.limb_len);
            out.push(n.w0);
        }
        out
    }

    /// Decode an overflow metadata table previously encoded by `encode_meta_limbs`.
    pub fn decode_meta_limbs(limbs: &[u64]) -> Result<Vec<SavedNumberMeta>, RecordError> {
        if limbs.is_empty() {
            return Err(RecordError::Corrupt);
        }
        let count = usize::try_from(limbs[0]).map_err(|_| RecordError::Corrupt)?;
        let expected_len = 1usize
            .checked_add(count.checked_mul(5).ok_or(RecordError::Corrupt)?)
            .ok_or(RecordError::Corrupt)?;
        if limbs.len() < expected_len {
            return Err(RecordError::Corrupt);
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = 1 + i * 5;
            let flags = limbs[base + 1];
            out.push(SavedNumberMeta {
                tag: limbs[base],
                neg: (flags & 1) != 0,
                factor_removed_level: (flags >> 1) as u32,
                shift: limbs[base + 2],
                limb_len: limbs[base + 3],
                w0: limbs[base + 4],
            });
        }
        Ok(out)
    }

    pub fn encode(&self, kernels: &Kernels) -> Vec<u8> {
        let mut payload = Vec::with_capacity(512);
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            let b = s.as_bytes();
            buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
            buf.extend_from_slice(b);
        };

        push_u64(&mut payload, RECORD_MAGIC);
        push_u32(&mut payload, self.format_version);
        push_u32(&mut payload, u32::from(self.format_text));
        push_u64(&mut payload, self.serial);
        push_str(&mut payload, &self.ssd_member_id);
        push_u64(&mut payload, self.digits);
        push_str(&mut payload, &self.output_path);
        push_u64(&mut payload, self.piece_limbs);
        push_u32(&mut payload, self.stripe_width);
        push_u32(&mut payload, self.excluded_devices.len() as u32);
        push_u64(&mut payload, self.data_offset_bytes);
        for d in &self.excluded_devices {
            push_str(&mut payload, d);
        }

        match &self.stage {
            StageRecord::Series {
                term_count,
                leaf_len,
                dividing_mask,
                completed_leaves,
            } => {
                push_u32(&mut payload, 1);
                push_u32(&mut payload, 0);
                push_u64(&mut payload, *term_count);
                push_u64(&mut payload, *leaf_len);
                push_u64(&mut payload, *dividing_mask);
                push_u64(&mut payload, *completed_leaves);
            }
            StageRecord::Finish {
                precision_limbs,
                step_index,
            } => {
                push_u32(&mut payload, 2);
                push_u32(&mut payload, *step_index);
                push_u64(&mut payload, *precision_limbs);
            }
            StageRecord::Convert {
                leaf_digits,
                completed_leaves,
            } => {
                push_u32(&mut payload, 3);
                push_u32(&mut payload, 0);
                push_u64(&mut payload, *leaf_digits);
                push_u64(&mut payload, *completed_leaves);
            }
        }

        let has_overflow = u32::from(self.overflow_meta_limbs > 0);
        push_u32(&mut payload, self.numbers.len() as u32);
        push_u32(&mut payload, has_overflow);
        if has_overflow != 0 {
            push_u64(&mut payload, self.overflow_meta_limbs);
            push_u64(&mut payload, self.overflow_meta_w0);
        }
        for n in &self.numbers {
            let flags = u64::from(n.neg) | ((n.factor_removed_level as u64) << 1);
            push_u64(&mut payload, n.tag);
            push_u64(&mut payload, flags);
            push_u64(&mut payload, n.shift);
            push_u64(&mut payload, n.limb_len);
            push_u64(&mut payload, n.w0);
        }

        while payload.len() % 8 != 0 {
            payload.push(0);
        }
        let limb_len = payload.len() / 8;
        let mut limbs = Vec::with_capacity(limb_len);
        for chunk in payload.chunks_exact(8) {
            limbs.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        let rec_w0 = compute_limbs_w0(kernels, &limbs);

        let mut frame = Vec::with_capacity(16 + payload.len());
        frame.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        frame.extend_from_slice(&rec_w0.to_le_bytes());
        frame.extend_from_slice(&payload);
        frame
    }

    pub fn decode(frame: &[u8], kernels: &Kernels) -> Result<Self, RecordError> {
        if frame.len() < 24 {
            return Err(RecordError::Corrupt);
        }
        let payload_len = u64::from_le_bytes(frame[0..8].try_into().unwrap()) as usize;
        let expected_w0 = u64::from_le_bytes(frame[8..16].try_into().unwrap());
        if payload_len == 0 || payload_len % 8 != 0 || 16 + payload_len > frame.len() {
            return Err(RecordError::EmptyOrTruncated);
        }
        let payload = &frame[16..(16 + payload_len)];
        let magic = u64::from_le_bytes(payload[0..8].try_into().unwrap());
        if magic == 0 {
            return Err(RecordError::EmptyOrTruncated);
        }
        if magic != RECORD_MAGIC {
            return Err(RecordError::Corrupt);
        }

        let mut limbs = Vec::with_capacity(payload_len / 8);
        for chunk in payload.chunks_exact(8) {
            limbs.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        let actual_w0 = compute_limbs_w0(kernels, &limbs);
        if actual_w0 != expected_w0 {
            return Err(RecordError::Corrupt);
        }

        let mut pos = 8usize;
        let read_u32 = |p: &mut usize| -> Result<u32, RecordError> {
            if *p + 4 > payload.len() {
                return Err(RecordError::Corrupt);
            }
            let v = u32::from_le_bytes(payload[*p..(*p + 4)].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_u64 = |p: &mut usize| -> Result<u64, RecordError> {
            if *p + 8 > payload.len() {
                return Err(RecordError::Corrupt);
            }
            let v = u64::from_le_bytes(payload[*p..(*p + 8)].try_into().unwrap());
            *p += 8;
            Ok(v)
        };
        let read_str = |p: &mut usize| -> Result<String, RecordError> {
            let len = read_u32(p)? as usize;
            if *p + len > payload.len() {
                return Err(RecordError::Corrupt);
            }
            let s = std::str::from_utf8(&payload[*p..(*p + len)])
                .map_err(|_| RecordError::Corrupt)?
                .to_string();
            *p += len;
            Ok(s)
        };

        let format_version = read_u32(&mut pos)?;
        if format_version != RECORD_FORMAT_VERSION {
            return Err(RecordError::WrongVersion(format_version));
        }
        let format_text = read_u32(&mut pos)? != 0;
        let serial = read_u64(&mut pos)?;
        let ssd_member_id = read_str(&mut pos)?;
        let digits = read_u64(&mut pos)?;
        let output_path = read_str(&mut pos)?;
        let piece_limbs = read_u64(&mut pos)?;
        let stripe_width = read_u32(&mut pos)?;
        let excl_len = read_u32(&mut pos)? as usize;
        let data_offset_bytes = read_u64(&mut pos)?;
        let mut excluded_devices = Vec::with_capacity(excl_len);
        for _ in 0..excl_len {
            excluded_devices.push(read_str(&mut pos)?);
        }

        let stage_tag = read_u32(&mut pos)?;
        let stage_aux = read_u32(&mut pos)?;
        let stage = match stage_tag {
            1 => StageRecord::Series {
                term_count: read_u64(&mut pos)?,
                leaf_len: read_u64(&mut pos)?,
                dividing_mask: read_u64(&mut pos)?,
                completed_leaves: read_u64(&mut pos)?,
            },
            2 => StageRecord::Finish {
                precision_limbs: read_u64(&mut pos)?,
                step_index: stage_aux,
            },
            3 => StageRecord::Convert {
                leaf_digits: read_u64(&mut pos)?,
                completed_leaves: read_u64(&mut pos)?,
            },
            _ => return Err(RecordError::Corrupt),
        };

        let num_cnt = read_u32(&mut pos)? as usize;
        let has_overflow = read_u32(&mut pos)?;
        let (overflow_meta_limbs, overflow_meta_w0) = if has_overflow != 0 {
            (read_u64(&mut pos)?, read_u64(&mut pos)?)
        } else {
            (0, 0)
        };
        let mut numbers = Vec::with_capacity(num_cnt);
        for _ in 0..num_cnt {
            let tag = read_u64(&mut pos)?;
            let flags = read_u64(&mut pos)?;
            numbers.push(SavedNumberMeta {
                tag,
                neg: (flags & 1) != 0,
                factor_removed_level: (flags >> 1) as u32,
                shift: read_u64(&mut pos)?,
                limb_len: read_u64(&mut pos)?,
                w0: read_u64(&mut pos)?,
            });
        }

        Ok(Self {
            format_version,
            serial,
            ssd_member_id,
            digits,
            output_path,
            format_text,
            piece_limbs,
            stripe_width,
            data_offset_bytes,
            excluded_devices,
            stage,
            numbers,
            overflow_meta_limbs,
            overflow_meta_w0,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordError {
    EmptyOrTruncated,
    WrongVersion(u32),
    Corrupt,
}

// ---------------------------------------------------------------------------
// Checkpoint discovery, parity-striped storage, resume loading, and member wrapper
// ---------------------------------------------------------------------------

use std::sync::Arc;
use std::time::Instant;

use crate::limb::BigNum;
use crate::mul::{CheckpointVal, MaybeParked, MulError, ParkedBigNum, ParkedLimbReader};
use crate::newton::{NewtonCheckpointSink, NewtonResumeState};
use crate::plan::OutputFormat;
use crate::radix::{
    DigitSink, PendingFraction, PendingFractionRef, RadixCheckpointSink, RadixResumeState,
    SavedLimbs,
};
use crate::splitting::{SeriesCheckpointSink, SeriesCkptNode, SeriesCkptVal, SeriesResumeState};
use crate::store::{ByteRange, ExtentMember, MemberKind, StoreError};
use crate::{CheckpointStageKind, EngineError, StopCondition};

pub const RECORD_REGION_BYTES: u64 = RECORD_SLOT_BYTES * 2;
pub const CKPT_PIECE_LIMBS: usize = 509; // 509 * 8 + 24 = 4096 bytes exact per 4 KiB SSD slot

/// Select the SSD stripe for checkpoints by the Section 10 rate rule (`k * min_rate`, preferring
/// larger `k` on ties), keeping `k >= 2` whenever 2+ usable SSDs exist so `add_n`/`sub_n` parity
/// holds across every checkpoint round (Section 11).
pub fn select_checkpoint_ssds(
    ssds_with_rates: &[(Arc<dyn ExtentMember>, f64)],
) -> Vec<Arc<dyn ExtentMember>> {
    let mut pool: Vec<(Arc<dyn ExtentMember>, f64)> = ssds_with_rates
        .iter()
        .filter(|(m, _)| m.capacity() >= RECORD_REGION_BYTES + 65_536)
        .map(|(m, r)| (Arc::clone(m), r.max(1.0)))
        .collect();
    if pool.len() <= 1 {
        return pool.into_iter().map(|(m, _)| m).collect();
    }
    pool.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.0.capacity().cmp(&a.0.capacity()))
            .then_with(|| a.0.id().cmp(b.0.id()))
    });
    let mut best_k = 2usize;
    let mut best_rate = 2.0 * pool[1].1;
    for k in 3..=pool.len() {
        let cand_rate = (k as f64) * pool[k - 1].1;
        if cand_rate + 1e-6 >= best_rate {
            best_rate = cand_rate;
            best_k = k;
        }
    }
    pool.into_iter().take(best_k).map(|(m, _)| m).collect()
}

/// Compute checkpoint reservation on an SSD member (`[0 .. store_base_offset)`).
/// Sized so narrowing a stripe down to a single data column after SSD exclusions still fits.
pub(crate) fn ssd_checkpoint_layout(ssd_cap: u64, digits: u64, _num_ssds: usize) -> (u64, u64) {
    if ssd_cap < RECORD_REGION_BYTES + 65_536 {
        return (0, 0);
    }
    let align = 4096u64;
    // With `CKPT_PIECE_LIMBS = 509` (exact 4096 B slots, zero alignment padding waste), the
    // largest checkpoint (`Finish` / `Series`) is ~3.2x `digits * log2(10) / 8`, so 4x reserves
    // >23% headroom per bank without starving Store capacity on small SSD allocations.
    let est_state_bytes = (((digits as f64) * crate::plan::LOG2_10 / 8.0).ceil() as u64)
        .saturating_mul(4)
        .saturating_add(262_144);
    let per_ssd_need = (est_state_bytes + 65_536).div_ceil(align) * align;
    let max_allow = ((ssd_cap - RECORD_REGION_BYTES) / 3 / align) * align;
    let bank_bytes = per_ssd_need.min(max_allow).max(16_384);
    let store_base = RECORD_REGION_BYTES + 2 * bank_bytes;
    if store_base >= ssd_cap {
        (0, ssd_cap.min(RECORD_REGION_BYTES))
    } else {
        (bank_bytes, store_base)
    }
}

/// The state a resumed run goes on from, with each saved number where the loader put it.
pub(crate) enum LoadedResume<'a> {
    Series(SeriesResumeState<'a>),
    Finish {
        q_root: MaybeParked<'a>,
        t_root: MaybeParked<'a>,
        state: NewtonResumeState<'a>,
    },
    Convert(RadixResumeState<'a>),
}

/// The store that takes the saved numbers of an out-of-core run, as the run parks its own.
pub(crate) struct LoadIntoStore<'a, 's> {
    pub(crate) store: &'a crate::store::Store,
    pub(crate) sched: &'s crate::par::Scheduler,
    pub(crate) workers: usize,
    /// z and u of the finish stay in memory up to this many bytes each.
    pub(crate) step_ram_bytes: u64,
}

/// Why a checkpoint was not loaded.
pub(crate) enum LoadError {
    /// It cannot be read whole.
    Record(EngineError),
    /// The store did not take one of its numbers.
    Store,
}

/// A saved number while its limbs arrive: in memory, or on its way into the store.
enum Filling<'a> {
    Ram(crate::limb::LimbVec),
    Store(crate::ntt::StreamingProductWriter<'a>),
}

#[derive(Clone)]
pub(crate) struct DiscoveredCheckpoint {
    pub(crate) serial: u64,
    pub(crate) canonical: CheckpointRecord,
    pub(crate) slot_members: Vec<Option<Arc<dyn ExtentMember>>>,
}

fn parse_slot_prefix(ssd_member_id: &str) -> Option<usize> {
    let (left, _) = ssd_member_id.split_once(':')?;
    left.parse::<usize>().ok()
}

pub(crate) fn inspect_ssd_records(
    ssds: &[Arc<dyn ExtentMember>],
    kernels: &Kernels,
) -> Result<Option<DiscoveredCheckpoint>, EngineError> {
    if ssds.is_empty() {
        return Ok(None);
    }

    let mut valid_records: Vec<(Arc<dyn ExtentMember>, CheckpointRecord)> = Vec::new();
    let mut wrong_version: Option<u32> = None;
    let mut saw_corrupt_nonblank = false;
    let mut eligible_ssds = 0usize;
    let mut lost_ssds = 0usize;

    let mut slot_buf = vec![0u8; RECORD_SLOT_BYTES as usize];
    for ssd in ssds {
        if ssd.capacity() < RECORD_REGION_BYTES {
            continue;
        }
        eligible_ssds += 1;
        let mut best_on_ssd: Option<CheckpointRecord> = None;
        let mut ssd_lost = false;
        for slot_idx in 0..2u64 {
            slot_buf.fill(0);
            let range = [ByteRange {
                device_offset: slot_idx * RECORD_SLOT_BYTES,
                host_offset: 0,
                len: RECORD_SLOT_BYTES as usize,
            }];
            if let Err(e) = ssd.read(&range, &mut slot_buf) {
                if e == StoreError::DeviceLost {
                    ssd_lost = true;
                }
                continue;
            }
            if slot_buf.iter().all(|&b| b == 0) {
                continue;
            }
            match CheckpointRecord::decode(&slot_buf, kernels) {
                Ok(rec) => {
                    if best_on_ssd
                        .as_ref()
                        .is_none_or(|prev| rec.serial > prev.serial)
                    {
                        best_on_ssd = Some(rec);
                    }
                }
                Err(RecordError::WrongVersion(v)) => {
                    wrong_version = Some(v);
                }
                Err(RecordError::Corrupt | RecordError::EmptyOrTruncated) => {
                    saw_corrupt_nonblank = true;
                }
            }
        }
        if ssd_lost {
            lost_ssds += 1;
        }
        if let Some(rec) = best_on_ssd {
            valid_records.push((Arc::clone(ssd), rec));
        }
    }

    if valid_records.is_empty() {
        if eligible_ssds > 0 && lost_ssds == eligible_ssds {
            return Err(EngineError::FatalStop(format!(
                "Last SSD '{}' stopped answering during record inspection",
                ssds[0].id()
            )));
        }
        if let Some(v) = wrong_version {
            return Err(EngineError::WrongRecordVersion(v));
        }
        if saw_corrupt_nonblank {
            return Err(EngineError::NoWholeRecord);
        }
        return Ok(None);
    }

    let newest_serial = valid_records.iter().map(|(_, r)| r.serial).max().unwrap();
    let newest_set: Vec<(Arc<dyn ExtentMember>, CheckpointRecord)> = valid_records
        .into_iter()
        .filter(|(_, r)| r.serial == newest_serial)
        .collect();

    let canonical = newest_set[0].1.clone();
    let width = (canonical.stripe_width as usize).max(1);
    let mut slot_members: Vec<Option<Arc<dyn ExtentMember>>> = vec![None; width];
    for (ssd, rec) in newest_set {
        let idx = parse_slot_prefix(&rec.ssd_member_id).unwrap_or(0);
        if idx < width {
            slot_members[idx] = Some(ssd);
        }
    }

    Ok(Some(DiscoveredCheckpoint {
        serial: newest_serial,
        canonical,
        slot_members,
    }))
}

pub(crate) fn clear_all_ssd_records(ssds: &[Arc<dyn ExtentMember>]) {
    let zeros = vec![0u8; RECORD_REGION_BYTES as usize];
    let range = [ByteRange {
        device_offset: 0,
        host_offset: 0,
        len: RECORD_REGION_BYTES as usize,
    }];
    for ssd in ssds {
        if ssd.capacity() >= RECORD_REGION_BYTES {
            let _ = ssd.write(&range, &zeros);
        }
    }
}

fn piece_slot_stride(ssds: &[Option<Arc<dyn ExtentMember>>], piece_limbs: usize) -> u64 {
    let max_align = ssds
        .iter()
        .flatten()
        .map(|m| m.alignment().max(4096))
        .max()
        .unwrap_or(4096);
    let raw = (piece_limbs as u64) * 8 + 24;
    raw.div_ceil(max_align) * max_align
}

/// Reconstruct all saved numbers from a `DiscoveredCheckpoint`, streaming parallel batched reads
/// across participating SSDs, repairing single-limb piece errors in place (Rung 1), and
/// reconstructing any 1 missing/damaged SSD column per round via `add_n` / `sub_n` parity
/// (Rung 2, Section 11). Supports both inline records and bank-stored overflow metadata tables.
///
/// With `into_store`, the numbers of an out-of-core run go into the store while they are read,
/// in batches, so that the resumed run holds in memory what the run before it held there: the
/// nodes of the series, Q and T of the finish, its z and u once they are large, and the fraction
/// of the conversion. Without it, every number is loaded into memory.
pub(crate) fn load_checkpoint_state<'a>(
    disc: &DiscoveredCheckpoint,
    kernels: &Kernels,
    telemetry: &Telemetry,
    into_store: Option<&LoadIntoStore<'a, '_>>,
) -> Result<LoadedResume<'a>, LoadError> {
    let store_refused = std::cell::Cell::new(false);
    match load_checkpoint_numbers(disc, kernels, telemetry, into_store, &store_refused) {
        Ok(loaded) => Ok(loaded),
        Err(_) if store_refused.get() => Err(LoadError::Store),
        Err(e) => Err(LoadError::Record(e)),
    }
}

fn load_checkpoint_numbers<'a>(
    disc: &DiscoveredCheckpoint,
    kernels: &Kernels,
    telemetry: &Telemetry,
    into_store: Option<&LoadIntoStore<'a, '_>>,
    store_refused: &std::cell::Cell<bool>,
) -> Result<LoadedResume<'a>, EngineError> {
    let rec = &disc.canonical;
    let m = (rec.stripe_width as usize).max(1);
    let piece_limbs = (rec.piece_limbs as usize).max(1);
    let slot_bytes = piece_slot_stride(&disc.slot_members, piece_limbs) as usize;
    let data_cols = if m >= 2 { m - 1 } else { 1 };
    let data_bytes = piece_limbs * 8;

    const LOAD_BATCH_ROUNDS: usize = 64;
    let max_align = disc
        .slot_members
        .iter()
        .flatten()
        .map(|s| s.alignment().max(4096))
        .max()
        .unwrap_or(4096);
    let slot_align = (max_align as usize).max(65_536);
    let dummy_tr = || {
        Arc::new((
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
        ))
    };
    let mut rbuf_cols: Vec<crate::store::AlignedSlotBuf> = (0..m)
        .map(|_| {
            crate::store::AlignedSlotBuf::new_tracked(
                LOAD_BATCH_ROUNDS * slot_bytes,
                slot_align,
                dummy_tr(),
            )
        })
        .collect();
    let mut single_r =
        crate::store::AlignedSlotBuf::new_tracked(slot_bytes, slot_align, dummy_tr());

    let mut read_round_batch = |r_base: usize,
                                b_cnt: usize,
                                on_data_piece: &mut dyn FnMut(&[u64]) -> Result<(), EngineError>|
     -> Result<(), EngineError> {
        let b_bytes = b_cnt * slot_bytes;
        let b_range = [ByteRange {
            device_offset: rec.data_offset_bytes + (r_base as u64) * (slot_bytes as u64),
            host_offset: 0,
            len: b_bytes,
        }];
        let mut col_batch_ok = vec![false; m];
        {
            let mut pending: Vec<(usize, crate::store::PendingIo<'_>)> = Vec::with_capacity(m);
            for (col, rbuf) in rbuf_cols.iter_mut().enumerate() {
                let Some(ssd) = disc.slot_members.get(col).and_then(|o| o.as_ref()) else {
                    continue;
                };
                let dst = unsafe { &mut rbuf.as_import_slice_mut()[..b_bytes] };
                let dst_page = (dst.as_ptr() as usize) & !4095usize;
                dst.fill(0);
                match ssd.submit_read(&b_range, dst) {
                    Ok(waiter) => pending.push((col, waiter)),
                    Err(e) => {
                        if e == StoreError::DeviceLost {
                            telemetry.mark_device_stopped(ssd.id());
                        }
                        telemetry.record_retry(
                            crate::par::current_core_id(),
                            dst_page,
                            Some(ssd.id()),
                        );
                    }
                }
            }
            for (col, waiter) in pending {
                let ssd = disc.slot_members[col].as_ref().unwrap();
                match waiter() {
                    Ok(()) => col_batch_ok[col] = true,
                    Err(e) => {
                        if e == StoreError::DeviceLost {
                            telemetry.mark_device_stopped(ssd.id());
                        }
                        telemetry.record_retry(
                            crate::par::current_core_id(),
                            0,
                            Some(ssd.id()),
                        );
                    }
                }
            }
        }

        let mut limbs_buf = vec![0u64; piece_limbs];
        for bi in 0..b_cnt {
            let r_idx = r_base + bi;
            let dev_off = rec.data_offset_bytes + (r_idx as u64) * (slot_bytes as u64);
            let s_off = bi * slot_bytes;
            let mut round_pieces: Vec<Option<Vec<u64>>> = vec![None; m];

            for col in 0..m {
                let Some(ssd) = disc.slot_members.get(col).and_then(|o| o.as_ref()) else {
                    continue;
                };
                let slot_slice: &mut [u8] = if col_batch_ok[col] {
                    unsafe { &mut rbuf_cols[col].as_import_slice_mut()[s_off..(s_off + slot_bytes)] }
                } else {
                    let sbuf = unsafe { &mut single_r.as_import_slice_mut()[..slot_bytes] };
                    sbuf.fill(0);
                    let range = [ByteRange {
                        device_offset: dev_off,
                        host_offset: 0,
                        len: slot_bytes,
                    }];
                    if let Err(e) = ssd.read(&range, sbuf) {
                        if e == StoreError::DeviceLost {
                            telemetry.mark_device_stopped(ssd.id());
                        }
                        telemetry.record_retry(
                            crate::par::current_core_id(),
                            (sbuf.as_ptr() as usize) & !4095usize,
                            Some(ssd.id()),
                        );
                        continue;
                    }
                    sbuf
                };
                telemetry.record_scrub();
                for (i, chunk) in slot_slice[..data_bytes].chunks_exact(8).enumerate() {
                    limbs_buf[i] = u64::from_le_bytes(chunk.try_into().unwrap());
                }
                let exp_w0 = u64::from_le_bytes(
                    slot_slice[data_bytes..(data_bytes + 8)].try_into().unwrap(),
                );
                let exp_w1 = u64::from_le_bytes(
                    slot_slice[(data_bytes + 8)..(data_bytes + 16)]
                        .try_into()
                        .unwrap(),
                );
                let exp_w2 = u64::from_le_bytes(
                    slot_slice[(data_bytes + 16)..(data_bytes + 24)]
                        .try_into()
                        .unwrap(),
                );
                let expected = [exp_w0, exp_w1, exp_w2];
                let actual = compute_limbs_all3(kernels, &limbs_buf);
                if actual == expected {
                    round_pieces[col] = Some(limbs_buf.clone());
                } else {
                    let page_addr = (slot_slice.as_ptr() as usize) & !4095usize;
                    let match_cnt = usize::from(actual[0] == expected[0])
                        + usize::from(actual[1] == expected[1])
                        + usize::from(actual[2] == expected[2]);
                    let mut limbs_rep = limbs_buf.clone();
                    let repaired = if match_cnt >= 2 {
                        telemetry.record_correction(
                            crate::par::current_core_id(),
                            page_addr,
                            Some(ssd.id()),
                        );
                        true
                    } else {
                        match try_correct_single_limb(&mut limbs_rep, actual, expected) {
                            CorrectionOutcome::Clean | CorrectionOutcome::Corrected { .. } => {
                                telemetry.record_correction(
                                    crate::par::current_core_id(),
                                    page_addr,
                                    Some(ssd.id()),
                                );
                                true
                            }
                            CorrectionOutcome::BeyondOneLimb => false,
                        }
                    };

                    if repaired {
                        let fresh = compute_limbs_all3(kernels, &limbs_rep);
                        for (i, &w) in limbs_rep.iter().enumerate() {
                            slot_slice[(i * 8)..((i + 1) * 8)].copy_from_slice(&w.to_le_bytes());
                        }
                        slot_slice[data_bytes..(data_bytes + 8)]
                            .copy_from_slice(&fresh[0].to_le_bytes());
                        slot_slice[(data_bytes + 8)..(data_bytes + 16)]
                            .copy_from_slice(&fresh[1].to_le_bytes());
                        slot_slice[(data_bytes + 16)..(data_bytes + 24)]
                            .copy_from_slice(&fresh[2].to_le_bytes());
                        let range = [ByteRange {
                            device_offset: dev_off,
                            host_offset: 0,
                            len: slot_bytes,
                        }];
                        if ssd.write(&range, slot_slice).is_err() {
                            telemetry.mark_device_stopped(ssd.id());
                            telemetry.record_retry(
                                crate::par::current_core_id(),
                                page_addr,
                                Some(ssd.id()),
                            );
                        }
                        round_pieces[col] = Some(limbs_rep);
                    } else {
                        telemetry.record_retry(
                            crate::par::current_core_id(),
                            page_addr,
                            Some(ssd.id()),
                        );
                    }
                }
            }

            for col in 0..data_cols {
                if round_pieces[col].is_none() {
                    if m < 2 {
                        return Err(EngineError::CheckpointUnreadable(format!(
                            "Single-SSD checkpoint piece at round {r_idx} failed check words beyond 1 limb"
                        )));
                    }
                    let refs: Vec<Option<&[u64]>> =
                        round_pieces.iter().map(|opt| opt.as_deref()).collect();
                    let mut recov = vec![0u64; piece_limbs];
                    if !reconstruct_missing_piece(kernels, &refs, col, &mut recov) {
                        return Err(EngineError::CheckpointUnreadable(format!(
                            "More than one SSD piece lost in checkpoint round {r_idx}"
                        )));
                    }
                    telemetry.record_retry(crate::par::current_core_id(), 0, None);
                    round_pieces[col] = Some(recov);
                }
                on_data_piece(round_pieces[col].as_ref().unwrap())?;
            }
        }
        Ok(())
    };

    // 1. Resolve saved-number metadata table: inline in the 64 KiB record or overflowed into the
    //    leading `overflow_meta_limbs` limbs of the parity-protected data bank.
    let overflow_len = rec.overflow_meta_limbs as usize;
    let mut next_round = 0usize;
    let mut carryover_limbs: Vec<u64> = Vec::new();
    let metas: Vec<SavedNumberMeta> = if overflow_len > 0 {
        let meta_rounds = overflow_len.div_ceil(piece_limbs).div_ceil(data_cols);
        let mut meta_limbs = Vec::with_capacity(overflow_len);
        while next_round < meta_rounds {
            let b_cnt = (meta_rounds - next_round).min(LOAD_BATCH_ROUNDS);
            read_round_batch(next_round, b_cnt, &mut |piece| {
                if meta_limbs.len() < overflow_len {
                    let take = (overflow_len - meta_limbs.len()).min(piece.len());
                    meta_limbs.extend_from_slice(&piece[..take]);
                    if take < piece.len() {
                        carryover_limbs.extend_from_slice(&piece[take..]);
                    }
                } else {
                    carryover_limbs.extend_from_slice(piece);
                }
                Ok(())
            })?;
            next_round += b_cnt;
        }
        if meta_limbs.len() != overflow_len
            || compute_limbs_w0(kernels, &meta_limbs) != rec.overflow_meta_w0
        {
            return Err(EngineError::CheckpointUnreadable(
                "Checkpoint overflow metadata table failed check-word verification".to_string(),
            ));
        }
        CheckpointRecord::decode_meta_limbs(&meta_limbs).map_err(|_| {
            EngineError::CheckpointUnreadable(
                "Checkpoint overflow metadata table could not be decoded".to_string(),
            )
        })?
    } else {
        rec.numbers.clone()
    };

    // 2. Stream reconstructed data pieces directly into each number: into its `NumbersAlloc`
    //    `LimbVec`, or through a bounded writer into the store, without materializing a
    //    full-checkpoint `flat_limbs` copy on the system heap!
    let total_saved_limbs: usize = metas.iter().map(|n| n.limb_len as usize).sum();
    let total_all_limbs = overflow_len.saturating_add(total_saved_limbs);
    let total_rounds = total_all_limbs.div_ceil(piece_limbs).div_ceil(data_cols);

    // The numbers of an out-of-core run that go into the store. The small numbers of a stage's
    // own state stay in memory.
    let goes_to_store = |meta: &SavedNumberMeta| -> bool {
        let Some(dest) = into_store else {
            return false;
        };
        if meta.limb_len == 0 {
            return false;
        }
        match &rec.stage {
            StageRecord::Series { .. } => true,
            StageRecord::Finish { .. } => match meta.tag {
                0 | 1 => true,
                2 | 3 => meta.limb_len.saturating_mul(8) > dest.step_ram_bytes,
                _ => false,
            },
            StageRecord::Convert { .. } => (meta.tag & 0xF000_0000) == 0x2000_0000,
        }
    };
    let store_failed = || -> EngineError {
        store_refused.set(true);
        EngineError::FatalStop(String::new())
    };

    let mut restored: Vec<(SavedNumberMeta, MaybeParked<'a>)> = Vec::with_capacity(metas.len());
    let mut item_idx = 0usize;
    let mut cur_fill: Option<Filling<'a>> = None;
    let mut cur_pos = 0usize;

    let finalize_zeros = |item_idx: &mut usize,
                          restored: &mut Vec<(SavedNumberMeta, MaybeParked<'a>)>|
     -> Result<(), EngineError> {
        while *item_idx < metas.len() && metas[*item_idx].limb_len == 0 {
            let meta = &metas[*item_idx];
            let full_w0 = whole_value_w0(0, meta.neg, meta.shift);
            if full_w0 != meta.w0 {
                return Err(EngineError::CheckpointUnreadable(format!(
                    "Saved empty number tag={:#x} check word mismatch (expected {}, got {})",
                    meta.tag, meta.w0, full_w0
                )));
            }
            restored.push((meta.clone(), MaybeParked::Ram(BigNum::zero())));
            *item_idx += 1;
        }
        Ok(())
    };
    finalize_zeros(&mut item_idx, &mut restored)?;

    let mut consume_limbs = |mut slice: &[u64]| -> Result<(), EngineError> {
        while !slice.is_empty() && item_idx < metas.len() {
            let meta = &metas[item_idx];
            let target_len = meta.limb_len as usize;
            if cur_fill.is_none() {
                cur_fill = Some(match into_store.filter(|_| goes_to_store(meta)) {
                    Some(dest) => Filling::Store(
                        crate::ntt::StreamingProductWriter::new_with_allocation(
                            dest.store,
                            target_len,
                            8 * 1024 * 1024,
                        )
                        .map_err(|_| store_failed())?,
                    ),
                    None => {
                        let mut v = crate::limb::take_limb_buf_uninit(target_len);
                        unsafe {
                            v.set_len(target_len);
                        }
                        Filling::Ram(v)
                    }
                });
            }
            let take = (target_len - cur_pos).min(slice.len());
            match (cur_fill.as_mut().unwrap(), into_store) {
                (Filling::Ram(dst), _) => {
                    dst[cur_pos..(cur_pos + take)].copy_from_slice(&slice[..take]);
                }
                (Filling::Store(writer), Some(dest)) => {
                    writer
                        .push_slice_par(&slice[..take], kernels, dest.sched, dest.workers)
                        .map_err(|_| store_failed())?;
                }
                (Filling::Store(_), None) => return Err(store_failed()),
            }
            cur_pos += take;
            slice = &slice[take..];
            if cur_pos == target_len {
                cur_pos = 0;
                let number = match (cur_fill.take().unwrap(), into_store) {
                    (Filling::Ram(limbs), _) => {
                        let raw_w0 = compute_limbs_w0(kernels, &limbs);
                        let full_w0 = whole_value_w0(raw_w0, meta.neg, meta.shift);
                        if full_w0 != meta.w0 {
                            crate::limb::put_limb_buf(limbs);
                            return Err(EngineError::CheckpointUnreadable(format!(
                                "Saved number tag={:#x} check word mismatch (expected {}, got {})",
                                meta.tag, meta.w0, full_w0
                            )));
                        }
                        MaybeParked::Ram(BigNum {
                            limbs,
                            neg: meta.neg,
                            shift: meta.shift,
                            chk: DualCheck::new(full_w0),
                        })
                    }
                    (Filling::Store(writer), Some(dest)) => {
                        let stored = writer.finish(kernels).map_err(|_| store_failed())?;
                        let full_w0 = whole_value_w0(stored.w0, meta.neg, meta.shift);
                        // The parked number owns its extent from here, also where it is dropped
                        // for a check word that does not match.
                        let parked = ParkedBigNum::from_stored_product(
                            dest.store,
                            stored,
                            meta.neg,
                            meta.shift,
                            full_w0,
                        );
                        if full_w0 != meta.w0 {
                            return Err(EngineError::CheckpointUnreadable(format!(
                                "Saved number tag={:#x} check word mismatch (expected {}, got {})",
                                meta.tag, meta.w0, full_w0
                            )));
                        }
                        MaybeParked::Parked(parked)
                    }
                    (Filling::Store(_), None) => return Err(store_failed()),
                };
                restored.push((meta.clone(), number));
                item_idx += 1;
                finalize_zeros(&mut item_idx, &mut restored)?;
            }
        }
        Ok(())
    };

    if !carryover_limbs.is_empty() {
        consume_limbs(&carryover_limbs)?;
    }
    while next_round < total_rounds {
        let b_cnt = (total_rounds - next_round).min(LOAD_BATCH_ROUNDS);
        read_round_batch(next_round, b_cnt, &mut |piece| consume_limbs(piece))?;
        next_round += b_cnt;
    }
    if item_idx != metas.len() || cur_fill.is_some() {
        if let Some(Filling::Ram(v)) = cur_fill {
            crate::limb::put_limb_buf(v);
        }
        return Err(EngineError::CheckpointUnreadable(
            "Checkpoint payload shorter than saved number metadata".to_string(),
        ));
    }

    match &rec.stage {
        StageRecord::Series { .. } => {
            let mut state = SeriesResumeState::default();
            for (meta, number) in restored {
                let lv = (meta.tag >> 56) as u32;
                let node_idx = (meta.tag >> 2) & ((1u64 << 54) - 1);
                state.put(lv, node_idx, meta.tag & 3, number, meta.factor_removed_level);
            }
            Ok(LoadedResume::Series(state))
        }
        StageRecord::Finish {
            precision_limbs, ..
        } => {
            let mut q_root = MaybeParked::Ram(BigNum::zero());
            let mut t_root = MaybeParked::Ram(BigNum::zero());
            let mut z = MaybeParked::Ram(BigNum::zero());
            let mut u = MaybeParked::Ram(BigNum::zero());
            let mut step_limbs = *precision_limbs as usize;
            let mut acc_bits = (*precision_limbs) * 64 - 32;
            for (meta, number) in restored {
                match (meta.tag, number) {
                    (0, number) => q_root = number,
                    (1, number) => t_root = number,
                    (2, number) => z = number,
                    (3, number) => u = number,
                    (4, MaybeParked::Ram(bn)) if bn.limbs.len() >= 2 => {
                        step_limbs = bn.limbs[0] as usize;
                        acc_bits = bn.limbs[1];
                    }
                    _ => {}
                }
            }
            Ok(LoadedResume::Finish {
                q_root,
                t_root,
                state: NewtonResumeState {
                    step_limbs,
                    acc_bits,
                    z,
                    u,
                },
            })
        }
        StageRecord::Convert { .. } => {
            let mut headers: HashMap<u64, Vec<u64>> = HashMap::new();
            let mut payloads: HashMap<u64, SavedLimbs<'a>> = HashMap::new();
            let mut completed_w0: HashMap<(u64, u64), u64> = HashMap::new();
            for (meta, number) in restored {
                let kind = meta.tag & 0xF000_0000;
                let idx = meta.tag & 0x0FFF_FFFF;
                match number {
                    MaybeParked::Parked(parked) => {
                        if kind == 0x2000_0000 {
                            payloads.insert(idx, SavedLimbs::Parked(parked));
                        }
                    }
                    MaybeParked::Ram(bn) => {
                        if kind == 0x1000_0000 {
                            headers.insert(idx, bn.into_limbs().to_vec());
                        } else if kind == 0x2000_0000 {
                            payloads.insert(idx, SavedLimbs::Ram(bn.into_limbs()));
                        } else if meta.tag == 0x3000_0000 {
                            for ch in bn.limbs.chunks_exact(3) {
                                completed_w0.insert((ch[0], ch[1]), ch[2]);
                            }
                        }
                    }
                }
            }
            let mut indices: Vec<u64> = headers.keys().copied().collect();
            indices.sort_unstable();
            let mut fractions = Vec::with_capacity(indices.len());
            for idx in indices {
                let hdr = &headers[&idx];
                if hdr.len() >= 4 {
                    let frac = payloads
                        .remove(&idx)
                        .unwrap_or_else(|| SavedLimbs::Ram(crate::limb::empty_limb_vec()));
                    let req = if hdr[3] == u64::MAX {
                        None
                    } else {
                        Some(hdr[3])
                    };
                    fractions.push(PendingFraction {
                        start_leaf: hdr[0],
                        leaf_count: hdr[1],
                        frac,
                        frac_k_limbs: hdr[2] as usize,
                        required_w0: req,
                    });
                }
            }
            Ok(LoadedResume::Convert(RadixResumeState {
                fractions,
                completed_w0,
            }))
        }
    }
}

pub(crate) struct CheckpointWriterState {
    pub(crate) ssd_pool: Vec<(Arc<dyn ExtentMember>, f64)>,
    pub(crate) excluded_devices: Vec<String>,
    pub(crate) event_reports: Vec<String>,
    pub(crate) next_serial: u64,
    pub(crate) bank_base: u64,
    pub(crate) bank_bytes: u64,
    pub(crate) checkpoints_written: u64,
    pub(crate) truncated_once: bool,
    pub(crate) stopped_stage: Option<(u64, CheckpointStageKind)>,
}

pub(crate) struct CheckpointManager<'a> {
    pub(crate) kernels: &'a Kernels,
    pub(crate) telemetry: &'a Telemetry,
    pub(crate) digits: u64,
    pub(crate) format: OutputFormat,
    pub(crate) output_id: String,
    pub(crate) digit_sink: &'a dyn DigitSink,
    pub(crate) est_write_sec: f64,
    pub(crate) checkpoint_mult: f64,
    pub(crate) stop_condition: Option<StopCondition>,
    pub(crate) progress_reporter: Option<&'a (dyn Fn(&str) + Send + Sync)>,
    pub(crate) state: Mutex<CheckpointWriterState>,
}

fn pack_ckpt_piece_slot(kernels: &Kernels, limbs: &[u64], wbuf: &mut [u8]) {
    let dbytes = CKPT_PIECE_LIMBS * 8;
    wbuf.fill(0);
    let [w0, w1, w2] = compute_limbs_all3(kernels, limbs);
    for (i, &w) in limbs.iter().enumerate() {
        wbuf[(i * 8)..((i + 1) * 8)].copy_from_slice(&w.to_le_bytes());
    }
    wbuf[dbytes..(dbytes + 8)].copy_from_slice(&w0.to_le_bytes());
    wbuf[(dbytes + 8)..(dbytes + 16)].copy_from_slice(&w1.to_le_bytes());
    wbuf[(dbytes + 16)..(dbytes + 24)].copy_from_slice(&w2.to_le_bytes());
}

struct CkptItem<'a> {
    tag: u64,
    factor_removed_level: u32,
    val: CheckpointVal<'a>,
}

/// Bounded-memory sequential limb stream over an optional overflow metadata table followed by
/// borrowed RAM or `Store`-parked checkpoint items (zero full-state clones, zero unparking).
struct CkptLimbStream<'a> {
    overflow_meta: &'a [u64],
    meta_pos: usize,
    items: &'a [CkptItem<'a>],
    item_idx: usize,
    item_pos: usize,
    parked_reader: Option<ParkedLimbReader<'a>>,
}

impl<'a> CkptLimbStream<'a> {
    fn new(overflow_meta: &'a [u64], items: &'a [CkptItem<'a>]) -> Self {
        Self {
            overflow_meta,
            meta_pos: 0,
            items,
            item_idx: 0,
            item_pos: 0,
            parked_reader: None,
        }
    }

    /// Fill `dst` with the next `dst.len()` limbs in stream order, zero-padding past the end.
    fn fill_piece(
        &mut self,
        dst: &mut [u64],
        kernels: &Kernels,
        telemetry: &Telemetry,
    ) -> Result<(), MulError> {
        let mut out_pos = 0usize;
        while out_pos < dst.len() && self.meta_pos < self.overflow_meta.len() {
            let take = (dst.len() - out_pos).min(self.overflow_meta.len() - self.meta_pos);
            dst[out_pos..(out_pos + take)]
                .copy_from_slice(&self.overflow_meta[self.meta_pos..(self.meta_pos + take)]);
            self.meta_pos += take;
            out_pos += take;
        }
        while out_pos < dst.len() && self.item_idx < self.items.len() {
            let item = &self.items[self.item_idx];
            match &item.val {
                CheckpointVal::Ram(bn) => {
                    let rem = bn.limbs.len().saturating_sub(self.item_pos);
                    if rem == 0 {
                        self.item_idx += 1;
                        self.item_pos = 0;
                        continue;
                    }
                    let take = (dst.len() - out_pos).min(rem);
                    dst[out_pos..(out_pos + take)]
                        .copy_from_slice(&bn.limbs[self.item_pos..(self.item_pos + take)]);
                    self.item_pos += take;
                    out_pos += take;
                    if self.item_pos >= bn.limbs.len() {
                        self.item_idx += 1;
                        self.item_pos = 0;
                    }
                }
                CheckpointVal::RawLimbs { limbs, .. } => {
                    let rem = limbs.len().saturating_sub(self.item_pos);
                    if rem == 0 {
                        self.item_idx += 1;
                        self.item_pos = 0;
                        continue;
                    }
                    let take = (dst.len() - out_pos).min(rem);
                    dst[out_pos..(out_pos + take)]
                        .copy_from_slice(&limbs[self.item_pos..(self.item_pos + take)]);
                    self.item_pos += take;
                    out_pos += take;
                    if self.item_pos >= limbs.len() {
                        self.item_idx += 1;
                        self.item_pos = 0;
                    }
                }
                CheckpointVal::Parked(pb) => {
                    if self.parked_reader.is_none() {
                        self.parked_reader = Some(pb.stream_reader());
                    }
                    let reader = self.parked_reader.as_mut().unwrap();
                    if reader.remaining() == 0 {
                        self.parked_reader = None;
                        self.item_idx += 1;
                        self.item_pos = 0;
                        continue;
                    }
                    let got = reader
                        .read_into(&mut dst[out_pos..], kernels, telemetry)
                        .map_err(|_| {
                            MulError::NeedRollback(
                                0xC000_0000_0000_0000 | (item.tag & 0x0FFF_FFFF_FFFF_FFFF),
                            )
                        })?;
                    out_pos += got;
                    self.item_pos += got;
                    if reader.remaining() == 0 {
                        self.parked_reader = None;
                        self.item_idx += 1;
                        self.item_pos = 0;
                    }
                }
            }
        }
        if out_pos < dst.len() {
            dst[out_pos..].fill(0);
        }
        Ok(())
    }
}

/// Incremental whole-number `w0` verifier over read-back checkpoint data pieces (zero
/// `reassembled_limbs` heap copy).
struct IncrementalW0Verifier<'a> {
    kernels: &'a Kernels,
    meta_rem: usize,
    meta_pos: usize,
    meta_acc_w0: u64,
    expected_meta_w0: u64,
    metas: &'a [SavedNumberMeta],
    item_idx: usize,
    item_pos: usize,
    item_acc_w0: u64,
}

impl<'a> IncrementalW0Verifier<'a> {
    fn new(
        kernels: &'a Kernels,
        meta_len: usize,
        expected_meta_w0: u64,
        metas: &'a [SavedNumberMeta],
    ) -> Result<Self, MulError> {
        let mut s = Self {
            kernels,
            meta_rem: meta_len,
            meta_pos: 0,
            meta_acc_w0: 0,
            expected_meta_w0,
            metas,
            item_idx: 0,
            item_pos: 0,
            item_acc_w0: 0,
        };
        if s.meta_rem == 0 {
            s.advance_zeros()?;
        }
        Ok(s)
    }

    fn advance_zeros(&mut self) -> Result<(), MulError> {
        while self.item_idx < self.metas.len() && self.metas[self.item_idx].limb_len == 0 {
            let meta = &self.metas[self.item_idx];
            if whole_value_w0(0, meta.neg, meta.shift) != meta.w0 {
                return Err(MulError::NeedRollback(
                    0xC100_0000_0000_0000 | (meta.tag & 0x0FFF_FFFF_FFFF_FFFF),
                ));
            }
            self.item_idx += 1;
        }
        Ok(())
    }

    fn feed_piece(&mut self, mut slice: &[u64]) -> Result<(), MulError> {
        if self.meta_rem > 0 && !slice.is_empty() {
            let take = self.meta_rem.min(slice.len());
            let cw = compute_limbs_w0(self.kernels, &slice[..take]);
            let shift = mod61_pow2((self.meta_pos as u64).saturating_mul(3));
            self.meta_acc_w0 = mod61_add(self.meta_acc_w0, mod61_mul(cw, shift));
            self.meta_pos += take;
            self.meta_rem -= take;
            slice = &slice[take..];
            if self.meta_rem == 0 {
                if self.meta_acc_w0 != self.expected_meta_w0 {
                    return Err(MulError::NeedRollback(0xC1FF_FFFF_FFFF_FFFF));
                }
                self.advance_zeros()?;
            }
        }
        while !slice.is_empty() && self.item_idx < self.metas.len() {
            let meta = &self.metas[self.item_idx];
            let target_len = meta.limb_len as usize;
            let take = (target_len - self.item_pos).min(slice.len());
            let cw = compute_limbs_w0(self.kernels, &slice[..take]);
            let shift = mod61_pow2((self.item_pos as u64).saturating_mul(3));
            self.item_acc_w0 = mod61_add(self.item_acc_w0, mod61_mul(cw, shift));
            self.item_pos += take;
            slice = &slice[take..];
            if self.item_pos == target_len {
                if whole_value_w0(self.item_acc_w0, meta.neg, meta.shift) != meta.w0 {
                    return Err(MulError::NeedRollback(
                        0xC100_0000_0000_0000 | (meta.tag & 0x0FFF_FFFF_FFFF_FFFF),
                    ));
                }
                self.item_idx += 1;
                self.item_pos = 0;
                self.item_acc_w0 = 0;
                self.advance_zeros()?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), MulError> {
        if self.meta_rem != 0 {
            return Err(MulError::NeedRollback(0xC1FF_FFFF_FFFF_FFFF));
        }
        self.advance_zeros()?;
        if self.item_idx != self.metas.len() || self.item_pos != 0 {
            let tag = self
                .metas
                .get(self.item_idx)
                .map_or(0, |m| m.tag & 0x0FFF_FFFF_FFFF_FFFF);
            return Err(MulError::NeedRollback(0xC100_0000_0000_0000 | tag));
        }
        Ok(())
    }
}

impl<'a> CheckpointManager<'a> {
    fn should_write(&self, work_sec_since_last: f64) -> bool {
        let g = self.state.lock().unwrap();
        if g.ssd_pool.is_empty() || g.bank_bytes == 0 {
            return false;
        }
        if self.checkpoint_mult <= 0.0 {
            return true;
        }
        work_sec_since_last >= self.checkpoint_mult * self.est_write_sec
    }

    fn write_stage_checkpoint(
        &self,
        stage_kind: CheckpointStageKind,
        stage_rec: StageRecord,
        items: &[CkptItem<'_>],
    ) -> Result<bool, MulError> {
        // Patrol check every RAM number at rest before writing checkpoint (Section 11);
        // parked items are piece-scrubbed with 3 check words on stream read and verified whole on
        // read-back!
        let mut metas = Vec::with_capacity(items.len());
        let mut total_item_limbs = 0usize;
        for item in items {
            match &item.val {
                CheckpointVal::Ram(bn) => {
                    self.telemetry.record_scrub();
                    let raw_w0 = compute_limbs_w0(self.kernels, &bn.limbs);
                    let actual_w0 = whole_value_w0(raw_w0, bn.neg, bn.shift);
                    if bn.chk.c0 != actual_w0 && bn.chk.c1 != actual_w0 {
                        let page = if bn.limbs.is_empty() {
                            0
                        } else {
                            (bn.limbs.as_ptr() as usize) & !4095usize
                        };
                        self.telemetry.record_failure(
                            crate::par::current_core_id(),
                            page,
                            None,
                        );
                        return Err(MulError::NeedRollback(
                            0xC000_0000_0000_0000 | (item.tag & 0x0FFF_FFFF_FFFF_FFFF),
                        ));
                    }
                    if bn.chk.c0 != bn.chk.c1 {
                        self.telemetry.record_correction(
                            crate::par::current_core_id(),
                            (&bn.chk as *const DualCheck as usize) & !4095usize,
                            None,
                        );
                    }
                    metas.push(SavedNumberMeta {
                        tag: item.tag,
                        neg: bn.neg,
                        shift: bn.shift,
                        limb_len: bn.limbs.len() as u64,
                        w0: actual_w0,
                        factor_removed_level: item.factor_removed_level,
                    });
                    total_item_limbs = total_item_limbs.saturating_add(bn.limbs.len());
                }
                CheckpointVal::RawLimbs {
                    limbs,
                    neg,
                    shift,
                    w0,
                } => {
                    self.telemetry.record_scrub();
                    let raw_w0 = compute_limbs_w0(self.kernels, limbs);
                    let actual_w0 = whole_value_w0(raw_w0, *neg, *shift);
                    if actual_w0 != *w0 {
                        let page = if limbs.is_empty() {
                            0
                        } else {
                            (limbs.as_ptr() as usize) & !4095usize
                        };
                        self.telemetry.record_failure(
                            crate::par::current_core_id(),
                            page,
                            None,
                        );
                        return Err(MulError::NeedRollback(
                            0xC000_0000_0000_0000 | (item.tag & 0x0FFF_FFFF_FFFF_FFFF),
                        ));
                    }
                    metas.push(SavedNumberMeta {
                        tag: item.tag,
                        neg: *neg,
                        shift: *shift,
                        limb_len: limbs.len() as u64,
                        w0: actual_w0,
                        factor_removed_level: item.factor_removed_level,
                    });
                    total_item_limbs = total_item_limbs.saturating_add(limbs.len());
                }
                CheckpointVal::Parked(pb) => {
                    let w0 = if pb.chk.c0 == pb.chk.c1 {
                        pb.chk.c0
                    } else {
                        pb.chk.c0
                    };
                    metas.push(SavedNumberMeta {
                        tag: item.tag,
                        neg: pb.neg,
                        shift: pb.shift,
                        limb_len: pb.limb_len as u64,
                        w0,
                        factor_removed_level: item.factor_removed_level,
                    });
                    total_item_limbs = total_item_limbs.saturating_add(pb.limb_len);
                }
            }
        }

        if stage_kind == CheckpointStageKind::Convert {
            // Section 11: flush output file to device before a Convert checkpoint counts!
            self.digit_sink.flush().map_err(MulError::FatalStop)?;
        }

        let mut g = self.state.lock().unwrap();
        loop {
            let ckpt_ssds = select_checkpoint_ssds(&g.ssd_pool);
            if ckpt_ssds.is_empty() || g.bank_bytes == 0 {
                return Ok(false);
            }

            let m = ckpt_ssds.len();
            let data_cols = if m >= 2 { m - 1 } else { 1 };
            let max_align = ckpt_ssds
                .iter()
                .map(|s| s.alignment().max(4096))
                .max()
                .unwrap_or(4096);
            let slot_bytes =
                (((CKPT_PIECE_LIMBS as u64) * 8 + 24).div_ceil(max_align) * max_align) as usize;
            let dbytes = CKPT_PIECE_LIMBS * 8;

            let serial = g.next_serial;
            let bank_idx = serial & 1;
            let data_offset_bytes = g.bank_base + bank_idx * g.bank_bytes;

            // Check whether `metas` fits inline in the 64 KiB record slot for the longest SSD ID;
            // if not, store the metadata table in the parity-protected data bank so checkpoints of
            // arbitrary block count never silently skip or overflow 64 KiB!
            let longest_id_len = ckpt_ssds
                .iter()
                .enumerate()
                .map(|(col, s)| format!("{col}:{}", s.id()).len())
                .max()
                .unwrap_or(16);
            let probe_rec = CheckpointRecord {
                format_version: RECORD_FORMAT_VERSION,
                serial,
                ssd_member_id: "x".repeat(longest_id_len),
                digits: self.digits,
                output_path: self.output_id.clone(),
                format_text: self.format == OutputFormat::Text,
                piece_limbs: CKPT_PIECE_LIMBS as u64,
                stripe_width: m as u32,
                data_offset_bytes,
                excluded_devices: g.excluded_devices.clone(),
                stage: stage_rec.clone(),
                numbers: metas.clone(),
                overflow_meta_limbs: 0,
                overflow_meta_w0: 0,
            };
            let use_overflow_meta = probe_rec.encode(self.kernels).len() > RECORD_SLOT_BYTES as usize;
            let (overflow_meta_limbs, overflow_meta_w0, inline_numbers) = if use_overflow_meta {
                let encoded_meta = CheckpointRecord::encode_meta_limbs(&metas);
                let meta_w0 = compute_limbs_w0(self.kernels, &encoded_meta);
                (encoded_meta, meta_w0, Vec::new())
            } else {
                (Vec::new(), 0u64, metas.clone())
            };

            let total_stream_limbs = overflow_meta_limbs.len().saturating_add(total_item_limbs);
            let total_data_pieces = total_stream_limbs.div_ceil(CKPT_PIECE_LIMBS).max(1);
            let num_rounds = total_data_pieces.div_ceil(data_cols);
            let needed_bank = (num_rounds as u64) * (slot_bytes as u64);
            if needed_bank > g.bank_bytes {
                return Ok(false);
            }

            const BATCH_ROUNDS: usize = 512; // up to 2 MiB/batch per SSD column
            let batch_max_rounds = num_rounds.clamp(1, BATCH_ROUNDS);
            let batch_cap_bytes = batch_max_rounds * slot_bytes;
            let slot_align = (max_align as usize).max(65_536);
            let dummy_tr = || {
                Arc::new((
                    std::sync::atomic::AtomicU64::new(0),
                    std::sync::atomic::AtomicU64::new(0),
                ))
            };
            let mut bad_ssd_id: Option<(String, StoreError)> = None;
            let mut wbuf_cols: Vec<crate::store::AlignedSlotBuf> = (0..m)
                .map(|_| {
                    crate::store::AlignedSlotBuf::new_tracked(
                        batch_cap_bytes,
                        slot_align,
                        dummy_tr(),
                    )
                })
                .collect();
            let mut rbuf_cols: Vec<crate::store::AlignedSlotBuf> = (0..m)
                .map(|_| {
                    crate::store::AlignedSlotBuf::new_tracked(
                        batch_cap_bytes,
                        slot_align,
                        dummy_tr(),
                    )
                })
                .collect();
            let mut single_w =
                crate::store::AlignedSlotBuf::new_tracked(slot_bytes, slot_align, dummy_tr());
            let mut single_r =
                crate::store::AlignedSlotBuf::new_tracked(slot_bytes, slot_align, dummy_tr());
            let mut data_col_scratch: Vec<Vec<u64>> = (0..data_cols)
                .map(|_| vec![0u64; CKPT_PIECE_LIMBS])
                .collect();
            let mut parity_limbs = vec![0u64; CKPT_PIECE_LIMBS];

            let pack_batch = |stream: &mut CkptLimbStream<'_>,
                              b_cnt: usize,
                              wbuf_cols: &mut [crate::store::AlignedSlotBuf],
                              data_col_scratch: &mut [Vec<u64>],
                              parity_limbs: &mut [u64]|
             -> Result<(), MulError> {
                for bi in 0..b_cnt {
                    let s_off = bi * slot_bytes;
                    for col in 0..data_cols {
                        stream.fill_piece(
                            &mut data_col_scratch[col],
                            self.kernels,
                            self.telemetry,
                        )?;
                        let wslot = unsafe {
                            &mut wbuf_cols[col].as_import_slice_mut()[s_off..(s_off + slot_bytes)]
                        };
                        pack_ckpt_piece_slot(self.kernels, &data_col_scratch[col], wslot);
                    }
                    if m >= 2 {
                        let refs: Vec<&[u64]> =
                            data_col_scratch.iter().map(|v| v.as_slice()).collect();
                        build_parity_piece(self.kernels, &refs, parity_limbs);
                        let pslot = unsafe {
                            &mut wbuf_cols[m - 1].as_import_slice_mut()
                                [s_off..(s_off + slot_bytes)]
                        };
                        pack_ckpt_piece_slot(self.kernels, parity_limbs, pslot);
                    }
                }
                Ok(())
            };

            // Phase 1: Stream & write ALL rounds across the checkpoint SSD stripe in parallel!
            let mut write_stream = CkptLimbStream::new(&overflow_meta_limbs, items);
            let mut r_base = 0usize;
            while r_base < num_rounds && bad_ssd_id.is_none() {
                let b_cnt = (num_rounds - r_base).min(BATCH_ROUNDS);
                let b_bytes = b_cnt * slot_bytes;
                pack_batch(
                    &mut write_stream,
                    b_cnt,
                    &mut wbuf_cols,
                    &mut data_col_scratch,
                    &mut parity_limbs,
                )?;
                let b_range = [ByteRange {
                    device_offset: data_offset_bytes + (r_base as u64) * (slot_bytes as u64),
                    host_offset: 0,
                    len: b_bytes,
                }];

                let mut col_ok = vec![false; m];
                {
                    let mut pending: Vec<(usize, Instant, crate::store::PendingIo<'_>)> =
                        Vec::with_capacity(m);
                    for (col, (ssd, wbuf)) in ckpt_ssds.iter().zip(wbuf_cols.iter()).enumerate() {
                        let w_all = unsafe { &wbuf.as_import_slice()[..b_bytes] };
                        let t_bw = Instant::now();
                        match ssd.submit_write(&b_range, w_all) {
                            Ok(waiter) => pending.push((col, t_bw, waiter)),
                            Err(_) => {}
                        }
                    }
                    for (col, t_bw, waiter) in pending {
                        if waiter().is_ok()
                            && t_bw.elapsed().as_secs_f64() <= MEMBER_CALL_TIMEOUT_SEC
                        {
                            col_ok[col] = true;
                        }
                    }
                }

                for (col, ssd) in ckpt_ssds.iter().enumerate() {
                    if col_ok[col] {
                        continue;
                    }
                    let w_all = unsafe { &wbuf_cols[col].as_import_slice()[..b_bytes] };
                    for bi in 0..b_cnt {
                        let r_idx = r_base + bi;
                        let s_off = bi * slot_bytes;
                        let sw = unsafe { &mut single_w.as_import_slice_mut()[..slot_bytes] };
                        sw.copy_from_slice(&w_all[s_off..(s_off + slot_bytes)]);
                        let page = (sw.as_ptr() as usize) & !4095usize;
                        let range = [ByteRange {
                            device_offset: data_offset_bytes
                                + (r_idx as u64) * (slot_bytes as u64),
                            host_offset: 0,
                            len: slot_bytes,
                        }];
                        let mut wrote = false;
                        let mut last_err = StoreError::IoFailed;
                        for attempt in 0..2 {
                            if attempt > 0 {
                                self.telemetry.record_retry(
                                    crate::par::current_core_id(),
                                    page,
                                    Some(ssd.id()),
                                );
                            }
                            let t_w = Instant::now();
                            match ssd.write(&range, sw) {
                                Ok(())
                                    if t_w.elapsed().as_secs_f64() <= MEMBER_CALL_TIMEOUT_SEC =>
                                {
                                    wrote = true;
                                    break;
                                }
                                Ok(()) => {
                                    self.telemetry.mark_device_stopped(ssd.id());
                                    last_err = StoreError::DeviceLost;
                                }
                                Err(e) => {
                                    self.telemetry.mark_device_stopped(ssd.id());
                                    last_err = e;
                                }
                            }
                        }
                        if !wrote {
                            bad_ssd_id = Some((ssd.id().to_string(), last_err));
                            break;
                        }
                    }
                    if bad_ssd_id.is_some() {
                        break;
                    }
                }
                r_base += b_cnt;
            }

            // Phase 2: Read back the ENTIRE checkpoint whole across all rounds and columns in
            // parallel (overlapping NVMe reads with expected-slot regeneration), retrying any
            // disagreeing piece once on Rung 2, and verifying every whole number's `w0`
            // incrementally without allocating `reassembled_limbs` (Section 11)!
            if bad_ssd_id.is_none() {
                let mut verify_stream = CkptLimbStream::new(&overflow_meta_limbs, items);
                let mut verifier = IncrementalW0Verifier::new(
                    self.kernels,
                    overflow_meta_limbs.len(),
                    overflow_meta_w0,
                    &metas,
                )?;
                let mut rb_piece_limbs = [0u64; CKPT_PIECE_LIMBS];
                let mut r_base = 0usize;
                while r_base < num_rounds && bad_ssd_id.is_none() {
                    let b_cnt = (num_rounds - r_base).min(BATCH_ROUNDS);
                    let b_bytes = b_cnt * slot_bytes;
                    let b_range = [ByteRange {
                        device_offset: data_offset_bytes + (r_base as u64) * (slot_bytes as u64),
                        host_offset: 0,
                        len: b_bytes,
                    }];

                    // Submit all SSD batch reads in parallel, then pack expected slots while I/O
                    // is in flight!
                    let mut col_batch_ok = vec![false; m];
                    let pack_res: Result<(), MulError>;
                    {
                        let mut pending: Vec<(usize, Instant, crate::store::PendingIo<'_>)> =
                            Vec::with_capacity(m);
                        for (col, (ssd, rbuf)) in
                            ckpt_ssds.iter().zip(rbuf_cols.iter_mut()).enumerate()
                        {
                            let r_all = unsafe { &mut rbuf.as_import_slice_mut()[..b_bytes] };
                            r_all.fill(0);
                            let t_br = Instant::now();
                            match ssd.submit_read(&b_range, r_all) {
                                Ok(waiter) => pending.push((col, t_br, waiter)),
                                Err(e) => {
                                    if e == StoreError::DeviceLost
                                        || t_br.elapsed().as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC
                                    {
                                        self.telemetry.mark_device_stopped(ssd.id());
                                    }
                                }
                            }
                        }
                        pack_res = pack_batch(
                            &mut verify_stream,
                            b_cnt,
                            &mut wbuf_cols,
                            &mut data_col_scratch,
                            &mut parity_limbs,
                        );
                        for (col, t_br, waiter) in pending {
                            let ssd = &ckpt_ssds[col];
                            let res = waiter();
                            let br_to = t_br.elapsed().as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC;
                            match res {
                                Ok(()) if !br_to => col_batch_ok[col] = true,
                                Ok(()) => self.telemetry.mark_device_stopped(ssd.id()),
                                Err(e) => {
                                    if e == StoreError::DeviceLost || br_to {
                                        self.telemetry.mark_device_stopped(ssd.id());
                                    }
                                }
                            }
                        }
                    }
                    pack_res?;

                    for bi in 0..b_cnt {
                        let r_idx = r_base + bi;
                        let dev_off = data_offset_bytes + (r_idx as u64) * (slot_bytes as u64);
                        let range = [ByteRange {
                            device_offset: dev_off,
                            host_offset: 0,
                            len: slot_bytes,
                        }];
                        let s_off = bi * slot_bytes;

                        for (col, ssd) in ckpt_ssds.iter().enumerate() {
                            let wbuf = unsafe {
                                &wbuf_cols[col].as_import_slice()[s_off..(s_off + slot_bytes)]
                            };
                            let r_piece = unsafe {
                                &mut rbuf_cols[col].as_import_slice_mut()
                                    [s_off..(s_off + slot_bytes)]
                            };
                            let page = (r_piece.as_ptr() as usize) & !4095usize;
                            let first_ok = if col_batch_ok[col] {
                                self.telemetry.record_scrub();
                                r_piece == wbuf
                            } else {
                                let rbuf =
                                    unsafe { &mut single_r.as_import_slice_mut()[..slot_bytes] };
                                rbuf.fill(0);
                                let t_r = Instant::now();
                                let read_res = ssd.read(&range, rbuf);
                                let r_timed_out =
                                    t_r.elapsed().as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC;
                                self.telemetry.record_scrub();
                                match read_res {
                                    Ok(()) if !r_timed_out && rbuf == wbuf => {
                                        r_piece.copy_from_slice(rbuf);
                                        true
                                    }
                                    Ok(()) if r_timed_out => {
                                        self.telemetry.mark_device_stopped(ssd.id());
                                        false
                                    }
                                    Ok(()) => false,
                                    Err(e) => {
                                        if e == StoreError::DeviceLost || r_timed_out {
                                            self.telemetry.mark_device_stopped(ssd.id());
                                        }
                                        false
                                    }
                                }
                            };

                            if !first_ok {
                                // Rung 2: write the disagreeing piece again and read it back!
                                self.telemetry.record_retry(
                                    crate::par::current_core_id(),
                                    page,
                                    Some(ssd.id()),
                                );
                                let sw =
                                    unsafe { &mut single_w.as_import_slice_mut()[..slot_bytes] };
                                sw.copy_from_slice(wbuf);
                                let t_w2 = Instant::now();
                                let w2_res = ssd.write(&range, sw);
                                let w2_to = t_w2.elapsed().as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC;
                                let mut retry_ok = false;
                                let mut last_err = StoreError::IntegrityBeyondRepair;
                                match w2_res {
                                    Ok(()) if !w2_to => {
                                        let rbuf = unsafe {
                                            &mut single_r.as_import_slice_mut()[..slot_bytes]
                                        };
                                        rbuf.fill(0);
                                        let t_r2 = Instant::now();
                                        match ssd.read(&range, rbuf) {
                                            Ok(())
                                                if t_r2.elapsed().as_secs_f64()
                                                    <= MEMBER_CALL_TIMEOUT_SEC
                                                    && rbuf == wbuf =>
                                            {
                                                self.telemetry.record_scrub();
                                                r_piece.copy_from_slice(rbuf);
                                                retry_ok = true;
                                            }
                                            Ok(())
                                                if t_r2.elapsed().as_secs_f64()
                                                    > MEMBER_CALL_TIMEOUT_SEC =>
                                            {
                                                self.telemetry.mark_device_stopped(ssd.id());
                                                last_err = StoreError::DeviceLost;
                                            }
                                            Ok(()) => {
                                                self.telemetry.record_scrub();
                                                self.telemetry.record_failure(
                                                    crate::par::current_core_id(),
                                                    page,
                                                    Some(ssd.id()),
                                                );
                                                last_err = StoreError::IntegrityBeyondRepair;
                                            }
                                            Err(e) => {
                                                if e == StoreError::DeviceLost {
                                                    self.telemetry.mark_device_stopped(ssd.id());
                                                }
                                                self.telemetry.record_failure(
                                                    crate::par::current_core_id(),
                                                    page,
                                                    Some(ssd.id()),
                                                );
                                                last_err = e;
                                            }
                                        }
                                    }
                                    Ok(()) => {
                                        self.telemetry.mark_device_stopped(ssd.id());
                                        self.telemetry.record_failure(
                                            crate::par::current_core_id(),
                                            page,
                                            Some(ssd.id()),
                                        );
                                        last_err = StoreError::DeviceLost;
                                    }
                                    Err(e) => {
                                        self.telemetry.mark_device_stopped(ssd.id());
                                        self.telemetry.record_failure(
                                            crate::par::current_core_id(),
                                            page,
                                            Some(ssd.id()),
                                        );
                                        last_err = e;
                                    }
                                }
                                if !retry_ok {
                                    bad_ssd_id = Some((ssd.id().to_string(), last_err));
                                    break;
                                }
                            }

                            if col < data_cols {
                                for (i, chunk) in r_piece[..dbytes].chunks_exact(8).enumerate() {
                                    rb_piece_limbs[i] = u64::from_le_bytes(chunk.try_into().unwrap());
                                }
                                verifier.feed_piece(&rb_piece_limbs)?;
                            }
                        }
                        if bad_ssd_id.is_some() {
                            break;
                        }
                    }
                    r_base += b_cnt;
                }
                if bad_ssd_id.is_none() {
                    verifier.finish()?;
                }
            }

            if let Some((bad_id, err)) = bad_ssd_id {
                if g.ssd_pool.len() > 1 {
                    g.ssd_pool.retain(|(s, _)| s.id() != bad_id);
                    if !g.excluded_devices.iter().any(|d| d == &bad_id) {
                        g.excluded_devices.push(bad_id);
                    }
                    continue;
                } else {
                    if err == StoreError::DeviceLost || self.telemetry.is_device_stopped(&bad_id) {
                        return Err(MulError::FatalStop(format!(
                            "Last SSD '{bad_id}' stopped answering during checkpoint write"
                        )));
                    }
                    return Err(MulError::NeedRollback(0xC200_0000_0000_0000 | serial));
                }
            }

            if self.stop_condition == Some(StopCondition::TruncateRecordWriteOnce)
                && !g.truncated_once
            {
                g.truncated_once = true;
                let rec_slot_off = (serial & 1) * RECORD_SLOT_BYTES;
                let rec = CheckpointRecord {
                    format_version: RECORD_FORMAT_VERSION,
                    serial,
                    ssd_member_id: format!("0:{}", ckpt_ssds[0].id()),
                    digits: self.digits,
                    output_path: self.output_id.clone(),
                    format_text: self.format == OutputFormat::Text,
                    piece_limbs: CKPT_PIECE_LIMBS as u64,
                    stripe_width: m as u32,
                    data_offset_bytes,
                    excluded_devices: g.excluded_devices.clone(),
                    stage: stage_rec.clone(),
                    numbers: inline_numbers.clone(),
                    overflow_meta_limbs: overflow_meta_limbs.len() as u64,
                    overflow_meta_w0,
                };
                let full_frame = rec.encode(self.kernels);
                let mut partial_slot = vec![0u8; RECORD_SLOT_BYTES as usize];
                let cut = (full_frame.len() / 2).max(12);
                partial_slot[..cut].copy_from_slice(&full_frame[..cut]);
                let range = [ByteRange {
                    device_offset: rec_slot_off,
                    host_offset: 0,
                    len: RECORD_SLOT_BYTES as usize,
                }];
                let _ = ckpt_ssds[0].write(&range, &partial_slot);
                g.stopped_stage = Some((serial, stage_kind));
                return Err(MulError::FatalStop("TEST_STOP".to_string()));
            }

            // Phase 3: Write and read back the 64 KiB commit record across all SSDs in parallel!
            let rec_slot_off = (serial & 1) * RECORD_SLOT_BYTES;
            let rec_range = [ByteRange {
                device_offset: rec_slot_off,
                host_offset: 0,
                len: RECORD_SLOT_BYTES as usize,
            }];

            let mut recs: Vec<CheckpointRecord> = Vec::with_capacity(m);
            let mut encs: Vec<Vec<u8>> = Vec::with_capacity(m);
            let mut rec_wbufs: Vec<Vec<u8>> = Vec::with_capacity(m);
            let mut rec_rbufs: Vec<Vec<u8>> = Vec::with_capacity(m);
            for (col, ssd) in ckpt_ssds.iter().enumerate() {
                let rec = CheckpointRecord {
                    format_version: RECORD_FORMAT_VERSION,
                    serial,
                    ssd_member_id: format!("{col}:{}", ssd.id()),
                    digits: self.digits,
                    output_path: self.output_id.clone(),
                    format_text: self.format == OutputFormat::Text,
                    piece_limbs: CKPT_PIECE_LIMBS as u64,
                    stripe_width: m as u32,
                    data_offset_bytes,
                    excluded_devices: g.excluded_devices.clone(),
                    stage: stage_rec.clone(),
                    numbers: inline_numbers.clone(),
                    overflow_meta_limbs: overflow_meta_limbs.len() as u64,
                    overflow_meta_w0,
                };
                let encoded = rec.encode(self.kernels);
                if encoded.len() > RECORD_SLOT_BYTES as usize {
                    return Err(MulError::FatalStop(format!(
                        "Checkpoint header record ({} B) exceeded 64 KiB slot even with overflow metadata",
                        encoded.len()
                    )));
                }
                let mut slot_w = vec![0u8; RECORD_SLOT_BYTES as usize];
                slot_w[..encoded.len()].copy_from_slice(&encoded);
                recs.push(rec);
                encs.push(encoded);
                rec_wbufs.push(slot_w);
                rec_rbufs.push(vec![0u8; RECORD_SLOT_BYTES as usize]);
            }

            let mut rec_ok = vec![false; m];
            let mut rec_err: Vec<StoreError> = vec![StoreError::IoFailed; m];
            {
                let mut write_pending: Vec<(usize, Instant, crate::store::PendingIo<'_>)> =
                    Vec::with_capacity(m);
                let mut write_ok = vec![false; m];
                for (col, (ssd, slot_w)) in ckpt_ssds.iter().zip(rec_wbufs.iter()).enumerate() {
                    let t_w = Instant::now();
                    match ssd.submit_write(&rec_range, slot_w) {
                        Ok(waiter) => write_pending.push((col, t_w, waiter)),
                        Err(e) => {
                            self.telemetry.mark_device_stopped(ssd.id());
                            rec_err[col] = e;
                        }
                    }
                }
                for (col, t_w, waiter) in write_pending {
                    let ssd = &ckpt_ssds[col];
                    match waiter() {
                        Ok(()) if t_w.elapsed().as_secs_f64() <= MEMBER_CALL_TIMEOUT_SEC => {
                            write_ok[col] = true;
                        }
                        Ok(()) => {
                            self.telemetry.mark_device_stopped(ssd.id());
                            rec_err[col] = StoreError::DeviceLost;
                        }
                        Err(e) => {
                            self.telemetry.mark_device_stopped(ssd.id());
                            rec_err[col] = e;
                        }
                    }
                }

                let mut read_done = vec![false; m];
                {
                    let mut read_pending: Vec<(usize, Instant, crate::store::PendingIo<'_>)> =
                        Vec::with_capacity(m);
                    for (col, (ssd, slot_r)) in
                        ckpt_ssds.iter().zip(rec_rbufs.iter_mut()).enumerate()
                    {
                        if !write_ok[col] {
                            continue;
                        }
                        let t_r = Instant::now();
                        match ssd.submit_read(&rec_range, slot_r) {
                            Ok(waiter) => read_pending.push((col, t_r, waiter)),
                            Err(e) => {
                                if e == StoreError::DeviceLost {
                                    self.telemetry.mark_device_stopped(ssd.id());
                                }
                                rec_err[col] = e;
                            }
                        }
                    }
                    for (col, t_r, waiter) in read_pending {
                        let ssd = &ckpt_ssds[col];
                        match waiter() {
                            Ok(()) if t_r.elapsed().as_secs_f64() <= MEMBER_CALL_TIMEOUT_SEC => {
                                read_done[col] = true;
                            }
                            Ok(()) => {
                                self.telemetry.mark_device_stopped(ssd.id());
                                rec_err[col] = StoreError::DeviceLost;
                            }
                            Err(e) => {
                                if e == StoreError::DeviceLost {
                                    self.telemetry.mark_device_stopped(ssd.id());
                                }
                                rec_err[col] = e;
                            }
                        }
                    }
                }
                for col in 0..m {
                    if !read_done[col] {
                        continue;
                    }
                    self.telemetry.record_scrub();
                    let slot_r = &rec_rbufs[col];
                    let encoded = &encs[col];
                    if slot_r[..encoded.len()] == encoded[..]
                        && CheckpointRecord::decode(slot_r, self.kernels).as_ref()
                            == Ok(&recs[col])
                    {
                        rec_ok[col] = true;
                    } else {
                        rec_err[col] = StoreError::IntegrityBeyondRepair;
                    }
                }
            }

            let mut bad_rec_ssd: Option<(String, StoreError)> = None;
            for (col, ssd) in ckpt_ssds.iter().enumerate() {
                if rec_ok[col] {
                    continue;
                }
                let page = (rec_wbufs[col].as_ptr() as usize) & !4095usize;
                self.telemetry
                    .record_retry(crate::par::current_core_id(), page, Some(ssd.id()));
                let mut ok = false;
                let mut last_err = rec_err[col];
                let t_w = Instant::now();
                match ssd.write(&rec_range, &rec_wbufs[col]) {
                    Ok(()) if t_w.elapsed().as_secs_f64() <= MEMBER_CALL_TIMEOUT_SEC => {
                        let t_r = Instant::now();
                        match ssd.read(&rec_range, &mut rec_rbufs[col]) {
                            Ok(())
                                if t_r.elapsed().as_secs_f64() <= MEMBER_CALL_TIMEOUT_SEC
                                    && rec_rbufs[col][..encs[col].len()] == encs[col][..] =>
                            {
                                self.telemetry.record_scrub();
                                if CheckpointRecord::decode(&rec_rbufs[col], self.kernels).as_ref()
                                    == Ok(&recs[col])
                                {
                                    ok = true;
                                } else {
                                    last_err = StoreError::IntegrityBeyondRepair;
                                }
                            }
                            Ok(()) if t_r.elapsed().as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC => {
                                self.telemetry.mark_device_stopped(ssd.id());
                                last_err = StoreError::DeviceLost;
                            }
                            Ok(()) => {
                                self.telemetry.record_scrub();
                                last_err = StoreError::IntegrityBeyondRepair;
                            }
                            Err(e) => {
                                if e == StoreError::DeviceLost {
                                    self.telemetry.mark_device_stopped(ssd.id());
                                }
                                last_err = e;
                            }
                        }
                    }
                    Ok(()) => {
                        self.telemetry.mark_device_stopped(ssd.id());
                        last_err = StoreError::DeviceLost;
                    }
                    Err(e) => {
                        self.telemetry.mark_device_stopped(ssd.id());
                        last_err = e;
                    }
                }
                if !ok {
                    self.telemetry.record_failure(
                        crate::par::current_core_id(),
                        page,
                        Some(ssd.id()),
                    );
                    bad_rec_ssd = Some((ssd.id().to_string(), last_err));
                    break;
                }
            }

            if let Some((bad_id, err)) = bad_rec_ssd {
                if g.ssd_pool.len() > 1 {
                    g.ssd_pool.retain(|(s, _)| s.id() != bad_id);
                    if !g.excluded_devices.iter().any(|d| d == &bad_id) {
                        g.excluded_devices.push(bad_id);
                    }
                    continue;
                } else {
                    if err == StoreError::DeviceLost || self.telemetry.is_device_stopped(&bad_id) {
                        return Err(MulError::FatalStop(format!(
                            "Last SSD '{bad_id}' stopped answering during record write"
                        )));
                    }
                    return Err(MulError::NeedRollback(0xC300_0000_0000_0000 | serial));
                }
            }

            g.next_serial += 1;
            g.checkpoints_written += 1;

            let ckpt_report = format!(
                "Checkpoint serial={serial} stage={stage_kind:?} | {}",
                self.telemetry.summary_line()
            );
            g.event_reports.push(ckpt_report.clone());
            if let Some(cb) = self.progress_reporter {
                cb(&ckpt_report);
            }

            let should_stop = match self.stop_condition {
                Some(StopCondition::AfterAnyCheckpoint(target_n)) => {
                    g.checkpoints_written >= target_n
                }
                Some(StopCondition::AfterStageCheckpoint(target_st)) => target_st == stage_kind,
                _ => false,
            };
            if should_stop {
                g.stopped_stage = Some((serial, stage_kind));
                return Err(MulError::FatalStop("TEST_STOP".to_string()));
            }

            return Ok(true);
        }
    }
}

pub(crate) struct SeriesCkptAdapter<'a, 'b> {
    pub(crate) mgr: &'a CheckpointManager<'b>,
    pub(crate) term_count: u64,
    pub(crate) leaf_len: u64,
    pub(crate) dividing_mask: u64,
}

impl SeriesCheckpointSink for SeriesCkptAdapter<'_, '_> {
    fn maybe_checkpoint_series(
        &self,
        completed_level: u32,
        live_nodes: &[SeriesCkptNode<'_>],
        work_sec_since_last: f64,
    ) -> Result<bool, MulError> {
        if !self.mgr.should_write(work_sec_since_last) {
            return Ok(false);
        }
        fn to_ckpt_val<'x>(v: &SeriesCkptVal<'x>) -> CheckpointVal<'x> {
            match v {
                SeriesCkptVal::Ram(bn) => CheckpointVal::Ram(bn),
                SeriesCkptVal::Parked(pb) => CheckpointVal::Parked(pb),
            }
        }
        let mut items = Vec::with_capacity(live_nodes.len() * 3);
        for node in live_nodes {
            let base = ((node.level as u64) << 56) | (node.index << 2);
            items.push(CkptItem {
                tag: base,
                factor_removed_level: node.factor_removed_level,
                val: to_ckpt_val(&node.p),
            });
            items.push(CkptItem {
                tag: base | 1,
                factor_removed_level: node.factor_removed_level,
                val: to_ckpt_val(&node.q),
            });
            items.push(CkptItem {
                tag: base | 2,
                factor_removed_level: node.factor_removed_level,
                val: to_ckpt_val(&node.t),
            });
        }
        let stage = StageRecord::Series {
            term_count: self.term_count,
            leaf_len: self.leaf_len,
            dividing_mask: self.dividing_mask,
            completed_leaves: completed_level as u64,
        };
        self.mgr
            .write_stage_checkpoint(CheckpointStageKind::Series, stage, &items)
    }
}

impl NewtonCheckpointSink for CheckpointManager<'_> {
    fn should_checkpoint(&self, work_sec_since_last: f64) -> bool {
        self.should_write(work_sec_since_last)
    }

    fn maybe_checkpoint_newton(
        &self,
        step_index: u32,
        step_limbs: usize,
        acc_bits: u64,
        z_val: CheckpointVal<'_>,
        u_val: CheckpointVal<'_>,
        q_root: CheckpointVal<'_>,
        t_root: CheckpointVal<'_>,
        work_sec_since_last: f64,
    ) -> Result<bool, MulError> {
        if !self.should_write(work_sec_since_last) {
            return Ok(false);
        }
        let meta_limbs = [step_limbs as u64, acc_bits];
        let meta_w0 = compute_limbs_w0(self.kernels, &meta_limbs);
        let items = [
            CkptItem {
                tag: 0,
                factor_removed_level: 0,
                val: q_root,
            },
            CkptItem {
                tag: 1,
                factor_removed_level: 0,
                val: t_root,
            },
            CkptItem {
                tag: 2,
                factor_removed_level: 0,
                val: z_val,
            },
            CkptItem {
                tag: 3,
                factor_removed_level: 0,
                val: u_val,
            },
            CkptItem {
                tag: 4,
                factor_removed_level: 0,
                val: CheckpointVal::RawLimbs {
                    limbs: &meta_limbs,
                    neg: false,
                    shift: 0,
                    w0: meta_w0,
                },
            },
        ];
        let stage = StageRecord::Finish {
            precision_limbs: step_limbs as u64,
            step_index,
        };
        self.write_stage_checkpoint(CheckpointStageKind::Finish, stage, &items)
    }
}

pub(crate) struct RadixCkptAdapter<'a, 'b> {
    pub(crate) mgr: &'a CheckpointManager<'b>,
    pub(crate) conv_leaf_digits: u64,
}

impl RadixCheckpointSink for RadixCkptAdapter<'_, '_> {
    fn maybe_checkpoint_radix(
        &self,
        pending: &[PendingFractionRef<'_>],
        completed_w0: &[(u64, u64, u64)],
        work_sec_since_last: f64,
    ) -> Result<bool, MulError> {
        // The digits that the last kept leaf drops go into the check word of the run, and no
        // checkpoint holds them. None is written once that leaf is converted: only the leaf of
        // guard digits remains then.
        let leaf_digits = crate::radix::LEAF_DIGITS as u64;
        let last_kept_leaf = self.mgr.digits / leaf_digits;
        if !self.mgr.digits.is_multiple_of(leaf_digits)
            && pending.iter().all(|pf| pf.start_leaf > last_kept_leaf)
        {
            return Ok(false);
        }
        if !self.mgr.should_write(work_sec_since_last) {
            return Ok(false);
        }
        let hdrs: Vec<[u64; 4]> = pending
            .iter()
            .map(|pf| {
                [
                    pf.start_leaf,
                    pf.leaf_count,
                    pf.frac_k_limbs as u64,
                    pf.required_w0.unwrap_or(u64::MAX),
                ]
            })
            .collect();
        let mut flat_w0 = Vec::with_capacity(completed_w0.len() * 3);
        for &(s, c, w) in completed_w0 {
            flat_w0.push(s);
            flat_w0.push(c);
            flat_w0.push(w);
        }
        let mut items = Vec::with_capacity(pending.len() * 2 + 1);
        for (i, (pf, hdr)) in pending.iter().zip(hdrs.iter()).enumerate() {
            let idx = i as u64;
            let hdr_w0 = compute_limbs_w0(self.mgr.kernels, hdr);
            items.push(CkptItem {
                tag: 0x1000_0000 | idx,
                factor_removed_level: 0,
                val: CheckpointVal::RawLimbs {
                    limbs: hdr,
                    neg: false,
                    shift: 0,
                    w0: hdr_w0,
                },
            });
            items.push(CkptItem {
                tag: 0x2000_0000 | idx,
                factor_removed_level: 0,
                val: pf.frac_val,
            });
        }
        if !flat_w0.is_empty() {
            let w0 = compute_limbs_w0(self.mgr.kernels, &flat_w0);
            items.push(CkptItem {
                tag: 0x3000_0000,
                factor_removed_level: 0,
                val: CheckpointVal::RawLimbs {
                    limbs: &flat_w0,
                    neg: false,
                    shift: 0,
                    w0,
                },
            });
        }
        let stage = StageRecord::Convert {
            leaf_digits: self.conv_leaf_digits,
            completed_leaves: completed_w0.len() as u64,
        };
        self.mgr
            .write_stage_checkpoint(CheckpointStageKind::Convert, stage, &items)
    }
}

pub(crate) const MEMBER_CALL_TIMEOUT_SEC: f64 = 5.0;
pub(crate) const DEVICE_FAULT_LIMIT: u64 = 6;

/// Offset-translating `ExtentMember` wrapper that reserves `[0 .. base_offset)` for SSD checkpoint
/// banks while dealing every `allocate` and `free` call directly to `inner`, releasing all remaining
/// spans on `Drop` across Rung-3 rollbacks or run teardown.
pub(crate) struct BumpOffsetMember {
    inner: Arc<dyn ExtentMember>,
    base_offset: u64,
    usable_bytes: AtomicU64,
    reserved_head: bool,
    live_spans: Mutex<Vec<(u64, u64)>>,
    telemetry: Arc<Telemetry>,
}

impl BumpOffsetMember {
    pub(crate) fn new(inner: Arc<dyn ExtentMember>, base_offset: u64, telemetry: Arc<Telemetry>) -> Self {
        Self::new_with_tail(inner, base_offset, 0, telemetry)
    }

    pub(crate) fn new_with_tail(
        inner: Arc<dyn ExtentMember>,
        base_offset: u64,
        tail_reserve: u64,
        telemetry: Arc<Telemetry>,
    ) -> Self {
        let cap = inner.capacity();
        let usable = cap.saturating_sub(base_offset).saturating_sub(tail_reserve);
        let reserved_head = if base_offset > 0 && base_offset <= cap {
            inner.allocate(base_offset).is_ok()
        } else {
            false
        };
        Self {
            inner,
            base_offset,
            usable_bytes: AtomicU64::new(usable),
            reserved_head,
            live_spans: Mutex::new(Vec::new()),
            telemetry,
        }
    }

    pub(crate) fn release_tail_reserve(&self) {
        let full = self.inner.capacity().saturating_sub(self.base_offset);
        self.usable_bytes.store(full, Ordering::Release);
    }
}

impl Drop for BumpOffsetMember {
    fn drop(&mut self) {
        let spans = std::mem::take(&mut *self.live_spans.lock().unwrap());
        for (raw_off, bytes) in spans {
            self.inner.free(raw_off, bytes);
        }
        if self.reserved_head {
            self.inner.free(0, self.base_offset);
        }
    }
}

impl ExtentMember for BumpOffsetMember {
    fn id(&self) -> &str {
        self.inner.id()
    }
    fn kind(&self) -> MemberKind {
        self.inner.kind()
    }
    fn alignment(&self) -> u64 {
        self.inner.alignment()
    }
    fn capacity(&self) -> u64 {
        self.usable_bytes.load(Ordering::Acquire)
    }
    fn allocate(&self, bytes: u64) -> Result<u64, StoreError> {
        let usable = self.usable_bytes.load(Ordering::Acquire);
        if bytes > usable {
            return Err(StoreError::OutOfSpace);
        }
        let align = self.inner.alignment().max(1);
        let al = bytes.checked_add(align - 1).ok_or(StoreError::OutOfSpace)? / align * align;
        match self.inner.allocate(al) {
            Ok(raw_off) => {
                if raw_off < self.base_offset
                    || raw_off.saturating_add(al) > self.base_offset.saturating_add(usable)
                {
                    self.inner.free(raw_off, al);
                    return Err(StoreError::OutOfSpace);
                }
                self.live_spans.lock().unwrap().push((raw_off, al));
                Ok(raw_off - self.base_offset)
            }
            Err(e) => {
                if e == StoreError::DeviceLost {
                    self.telemetry.mark_device_stopped(self.id());
                    self.telemetry.record_failure(0, 0, Some(self.id()));
                }
                Err(e)
            }
        }
    }
    fn read(&self, ranges: &[ByteRange], host_buf: &mut [u8]) -> Result<(), StoreError> {
        let shifted: Vec<ByteRange> = ranges
            .iter()
            .map(|r| ByteRange {
                device_offset: self.base_offset + r.device_offset,
                host_offset: r.host_offset,
                len: r.len,
            })
            .collect();
        let t0 = Instant::now();
        let res = self.inner.read(&shifted, host_buf);
        let timed_out = t0.elapsed().as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC;
        match res {
            Ok(()) if timed_out => {
                self.telemetry.mark_device_stopped(self.id());
                self.telemetry.record_failure(0, 0, Some(self.id()));
                Err(StoreError::DeviceLost)
            }
            Ok(()) => Ok(()),
            Err(e) => {
                if e == StoreError::DeviceLost || timed_out {
                    self.telemetry.mark_device_stopped(self.id());
                }
                self.telemetry.record_failure(0, 0, Some(self.id()));
                Err(e)
            }
        }
    }
    fn write(&self, ranges: &[ByteRange], host_buf: &[u8]) -> Result<(), StoreError> {
        let shifted: Vec<ByteRange> = ranges
            .iter()
            .map(|r| ByteRange {
                device_offset: self.base_offset + r.device_offset,
                host_offset: r.host_offset,
                len: r.len,
            })
            .collect();
        let t0 = Instant::now();
        let res = self.inner.write(&shifted, host_buf);
        let timed_out = t0.elapsed().as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC;
        match res {
            Ok(()) if timed_out => {
                self.telemetry.mark_device_stopped(self.id());
                self.telemetry.record_failure(0, 0, Some(self.id()));
                Err(StoreError::DeviceLost)
            }
            Ok(()) => Ok(()),
            Err(e) => {
                // Section 11: a write failure, DeviceLost, or timeout means the device stopped answering.
                self.telemetry.mark_device_stopped(self.id());
                self.telemetry.record_failure(0, 0, Some(self.id()));
                Err(e)
            }
        }
    }
    fn submit_read<'a>(
        &'a self,
        ranges: &[ByteRange],
        host_buf: &'a mut [u8],
    ) -> Result<crate::store::PendingIo<'a>, StoreError> {
        let shifted: Vec<ByteRange> = ranges
            .iter()
            .map(|r| ByteRange {
                device_offset: self.base_offset + r.device_offset,
                host_offset: r.host_offset,
                len: r.len,
            })
            .collect();
        let t0 = Instant::now();
        let page = (host_buf.as_ptr() as usize) & !4095usize;
        let waiter = match self.inner.submit_read(&shifted, host_buf) {
            Ok(w) => w,
            Err(e) => {
                if e == StoreError::DeviceLost {
                    self.telemetry.mark_device_stopped(self.id());
                }
                self.telemetry
                    .record_failure(crate::par::current_core_id(), page, Some(self.id()));
                return Err(e);
            }
        };
        let submitting = t0.elapsed();
        Ok(Box::new(move || {
            let t1 = Instant::now();
            let res = waiter();
            let timed_out = (submitting + t1.elapsed()).as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC;
            match res {
                Ok(()) if timed_out => {
                    self.telemetry.mark_device_stopped(self.id());
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), page, Some(self.id()));
                    Err(StoreError::DeviceLost)
                }
                Ok(()) => Ok(()),
                Err(e) => {
                    if e == StoreError::DeviceLost || timed_out {
                        self.telemetry.mark_device_stopped(self.id());
                    }
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), page, Some(self.id()));
                    Err(e)
                }
            }
        }))
    }
    fn submit_write<'a>(
        &'a self,
        ranges: &[ByteRange],
        host_buf: &'a [u8],
    ) -> Result<crate::store::PendingIo<'a>, StoreError> {
        let shifted: Vec<ByteRange> = ranges
            .iter()
            .map(|r| ByteRange {
                device_offset: self.base_offset + r.device_offset,
                host_offset: r.host_offset,
                len: r.len,
            })
            .collect();
        let t0 = Instant::now();
        let page = (host_buf.as_ptr() as usize) & !4095usize;
        let waiter = match self.inner.submit_write(&shifted, host_buf) {
            Ok(w) => w,
            Err(e) => {
                self.telemetry.mark_device_stopped(self.id());
                self.telemetry
                    .record_failure(crate::par::current_core_id(), page, Some(self.id()));
                return Err(e);
            }
        };
        let submitting = t0.elapsed();
        Ok(Box::new(move || {
            let t1 = Instant::now();
            let res = waiter();
            let timed_out = (submitting + t1.elapsed()).as_secs_f64() > MEMBER_CALL_TIMEOUT_SEC;
            match res {
                Ok(()) if timed_out => {
                    self.telemetry.mark_device_stopped(self.id());
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), page, Some(self.id()));
                    Err(StoreError::DeviceLost)
                }
                Ok(()) => Ok(()),
                Err(e) => {
                    self.telemetry.mark_device_stopped(self.id());
                    self.telemetry
                        .record_failure(crate::par::current_core_id(), page, Some(self.id()));
                    Err(e)
                }
            }
        }))
    }
    fn free(&self, device_offset: u64, bytes: u64) {
        let align = self.inner.alignment().max(1);
        let Some(al) = bytes.checked_add(align - 1).map(|v| v / align * align) else {
            return;
        };
        let raw_off = self.base_offset + device_offset;
        {
            let mut g = self.live_spans.lock().unwrap();
            if let Some(pos) = g.iter().position(|&(o, b)| o == raw_off && b == al) {
                g.swap_remove(pos);
            }
        }
        self.inner.free(raw_off, al);
    }
}
