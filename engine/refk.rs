//! Contract:
//! - Inputs: Pointers, 64-bit lengths, and plain `#[repr(C)]` parameter structs for all 24 leaf
//!   kernels, plus a `BindFn` callback (`supi_bind`) for startup kernel table binding and self-test.
//! - Outputs: Exact reference results for limb, NTT, movement, digit, and check-word kernels, and
//!   reference complex-double weighted-convolution results for the 6-kernel FFT chain; bound and
//!   startup-verified `Kernels` dispatch table.
//! - Data format: 64-bit limbs least-significant first; complex doubles interleaved `(re, im)`;
//!   NTT residues as integer-valued `f64` in `[0, p)`; 50-bit packed residues as 50-byte blocks per
//!   8 residues; decimal digits as 19-digit `u64` words or ASCII bytes.
//! - Work & bytes moved: Each kernel performs only the arithmetic and memory accesses of the slice
//!   lengths passed in its arguments; optional atomic counters record exact kernel work at the
//!   seam.

use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SUPI_ABI_VERSION: u64 = 7;
pub const NUM_KERNELS: usize = 24;

pub const MOD_W0: u64 = (1u64 << 61) - 1;
pub const PRIME_LOC1: u64 = (159u64 << 42) + 1;
pub const PRIME_LOC2: u64 = (115u64 << 42) + 1;

pub const KERNEL_NAMES: [&str; NUM_KERNELS] = [
    "add_n",
    "sub_n",
    "mul_1",
    "addmul_1",
    "mul_base",
    "sqr_base",
    "fft_split",
    "fft_fwd",
    "fft_inv",
    "fft_pmul",
    "fft_pmuladd",
    "fft_carry",
    "ntt_split",
    "ntt_fwd",
    "ntt_inv",
    "ntt_fwd_cols",
    "ntt_inv_cols",
    "ntt_pmul",
    "ntt_pmuladd",
    "ntt_crt",
    "gather",
    "scatter",
    "to_digits",
    "check_n",
];

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FftSplitCfg {
    pub in_limbs: u64,
    pub n_complex: u64,
    pub coeff_bits: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FftCarryCfg {
    pub out_limbs: u64,
    pub n_complex: u64,
    pub coeff_bits: u64,
    /// Out: the carry out of the last coefficient, an `i64`. The limbs written are the sum of
    /// the coefficients below `2^(2 * n_complex * coeff_bits)` (and this carry above it where
    /// it is positive and `out_limbs` leaves room). A product longer than the transform comes
    /// out modulo `2^L + 1`; its caller needs this carry to tie the limbs to the product.
    pub top_carry: u64,
    pub max_err: f64,
    pub check_word: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NttPrime {
    pub p: f64,
    pub inv_p: f64,
    pub scale: f64,
    pub l1_sub: u64,
    pub l2_sub: u64,
    pub fwd_tw: *const f64,
    pub pmul_b: *const f64,
}

unsafe impl Send for NttPrime {}
unsafe impl Sync for NttPrime {}

impl NttPrime {
    #[inline]
    pub fn new(p_int: u64, scale_int: u64) -> Self {
        Self::with_blocks(p_int, scale_int, u64::MAX, u64::MAX)
    }

    #[inline]
    pub fn with_blocks(p_int: u64, scale_int: u64, l1_sub: u64, l2_sub: u64) -> Self {
        let p = p_int as f64;
        Self {
            p,
            inv_p: 1.0 / p,
            scale: scale_int as f64,
            l1_sub,
            l2_sub,
            fwd_tw: std::ptr::null(),
            pmul_b: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NttColsCfg {
    pub rows: u64,
    pub cols: u64,
    pub l1_sub_rows: u64,
    pub l2_sub_rows: u64,
    pub scratch: *mut f64,
}

impl NttColsCfg {
    #[inline]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows: rows as u64,
            cols: cols as u64,
            l1_sub_rows: u64::MAX,
            l2_sub_rows: u64::MAX,
            scratch: std::ptr::null_mut(),
        }
    }

    #[inline]
    pub fn with_blocks(
        rows: usize,
        cols: usize,
        l1_sub_rows: u64,
        l2_sub_rows: u64,
        scratch: *mut f64,
    ) -> Self {
        Self {
            rows: rows as u64,
            cols: cols as u64,
            l1_sub_rows,
            l2_sub_rows,
            scratch,
        }
    }
}

/// Explicit mode selector for `NttSplitCfg.mode` (replaces overloaded `p == 0` / `in_limbs == u64::MAX` sentinels).
pub const NTT_SPLIT_MODE_DIRECT: u64 = 0;
pub const NTT_SPLIT_MODE_EXTRACT_PLANAR: u64 = 1;
pub const NTT_SPLIT_MODE_REDUCE_PLANAR: u64 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NttSplitCfg {
    pub in_limbs: u64,
    pub start_coeff: u64,
    pub count: u64,
    pub coeff_bits: u64,
    pub col_stride: u64,
    pub cols_per_row: u64,
    pub p: f64,
    pub inv_p: f64,
    /// Explicit split operation mode: `NTT_SPLIT_MODE_DIRECT` (0),
    /// `NTT_SPLIT_MODE_EXTRACT_PLANAR` (1), or `NTT_SPLIT_MODE_REDUCE_PLANAR` (2).
    pub mode: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NttVecCfg {
    pub n: u64,
    pub p: f64,
    pub inv_p: f64,
    pub sub_second: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NttCrtCfg {
    pub k_primes: u64,
    pub count: u64,
    pub coeff_bits: u64,
    pub out_limbs: u64,
    pub signed: u64,
    pub wrap_cyclic: u64,
    pub primes: *const f64,
    pub inv_primes: *const f64,
    pub garner_inv: *const f64,
    pub prefix_prods: *const u64,
    pub k_words: u64,
    pub carry_limbs: *mut u64,
    pub segs: NttCrtSegs,
}

/// Many equal streams in one `ntt_crt` call. With `segments >= 2`, stream `s` reads
/// `residues[i] + s * res_stride`, writes the config's `out_limbs` limbs at
/// `out + s * out_stride`, starts from a zero carry, leaves its carry at
/// `carry_limbs + s * carry_stride` and its check word at `w0[s * w0_stride]`. The call then
/// returns 0, `carry_limbs` is not null and `wrap_cyclic` is 0. With `segments <= 1` the call
/// is one stream and the other fields are not read.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NttCrtSegs {
    pub segments: u64,
    /// In residues.
    pub res_stride: u64,
    /// In limbs.
    pub out_stride: u64,
    /// In words.
    pub carry_stride: u64,
    pub w0: *mut u64,
    pub w0_stride: u64,
}

impl NttCrtSegs {
    /// One stream.
    pub const ONE: Self = Self {
        segments: 0,
        res_stride: 0,
        out_stride: 0,
        carry_stride: 0,
        w0: std::ptr::null_mut(),
        w0_stride: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoveCfg {
    pub rows: u64,
    pub cols: u64,
    pub outer_stride_bytes: u64,
    pub packed: u64,
    pub use_nt: u64,
    /// Optional explicit source row stride in bytes for unpacked `scatter` (`0` means `cols * 8`).
    pub src_stride_bytes: u64,
}

pub type FnAddN = unsafe extern "C" fn(*mut u64, *const u64, *const u64, u64) -> u64;
pub type FnSubN = unsafe extern "C" fn(*mut u64, *const u64, *const u64, u64) -> u64;
pub type FnMul1 = unsafe extern "C" fn(*mut u64, *const u64, u64, u64) -> u64;
pub type FnAddMul1 = unsafe extern "C" fn(*mut u64, *const u64, u64, u64) -> u64;
pub type FnMulBase = unsafe extern "C" fn(*mut u64, *const u64, *const u64, *const [u64; 3]);
pub type FnSqrBase = unsafe extern "C" fn(*mut u64, *const u64, u64, u64);

pub type FnFftSplit = unsafe extern "C" fn(*mut f64, *const u64, *const f64, *const FftSplitCfg);
pub type FnFftFwd = unsafe extern "C" fn(*mut f64, *const f64, u64, u64);
pub type FnFftInv = unsafe extern "C" fn(*mut f64, *const f64, u64, u64);
pub type FnFftPmul = unsafe extern "C" fn(*mut f64, *const f64, *const f64, u64);
pub type FnFftPmulAdd = unsafe extern "C" fn(*mut f64, *const [*const f64; 4], u64, u64);
pub type FnFftCarry = unsafe extern "C" fn(*mut u64, *const f64, *const f64, *mut FftCarryCfg);

pub type FnNttSplit = unsafe extern "C" fn(*mut f64, *const u64, *const NttSplitCfg);
pub type FnNttFwd = unsafe extern "C" fn(*mut f64, *const f64, u64, *const NttPrime);
pub type FnNttInv = unsafe extern "C" fn(*mut f64, *const f64, u64, *const NttPrime);
pub type FnNttFwdCols = unsafe extern "C" fn(*mut f64, *const f64, *const NttColsCfg, *const NttPrime);
pub type FnNttInvCols = unsafe extern "C" fn(*mut f64, *const f64, *const NttColsCfg, *const NttPrime);
pub type FnNttPmul = unsafe extern "C" fn(*mut f64, *const f64, *const f64, *const NttVecCfg);
pub type FnNttPmulAdd = unsafe extern "C" fn(*mut f64, *const [*const f64; 4], *const NttVecCfg);
pub type FnNttCrt = unsafe extern "C" fn(*mut u64, *const *const f64, *mut NttCrtCfg) -> u64;

pub type FnGather = unsafe extern "C" fn(*mut f64, *const u8, *const MoveCfg);
pub type FnScatter = unsafe extern "C" fn(*mut u8, *const f64, *const MoveCfg);

pub type FnToDigits = unsafe extern "C" fn(*mut u8, *const u64, u64, u64) -> u64;
pub type FnCheckN = unsafe extern "C" fn(*const u64, u64, *mut [u64; 3], u64) -> u64;

pub type BindFn = unsafe extern "C" fn(*mut usize, u64);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelTable {
    pub add_n: FnAddN,
    pub sub_n: FnSubN,
    pub mul_1: FnMul1,
    pub addmul_1: FnAddMul1,
    pub mul_base: FnMulBase,
    pub sqr_base: FnSqrBase,

    pub fft_split: FnFftSplit,
    pub fft_fwd: FnFftFwd,
    pub fft_inv: FnFftInv,
    pub fft_pmul: FnFftPmul,
    pub fft_pmuladd: FnFftPmulAdd,
    pub fft_carry: FnFftCarry,

    pub ntt_split: FnNttSplit,
    pub ntt_fwd: FnNttFwd,
    pub ntt_inv: FnNttInv,
    pub ntt_fwd_cols: FnNttFwdCols,
    pub ntt_inv_cols: FnNttInvCols,
    pub ntt_pmul: FnNttPmul,
    pub ntt_pmuladd: FnNttPmulAdd,
    pub ntt_crt: FnNttCrt,

    pub gather: FnGather,
    pub scatter: FnScatter,

    pub to_digits: FnToDigits,
    pub check_n: FnCheckN,
}

impl KernelTable {
    pub const fn reference() -> Self {
        Self {
            add_n: ref_add_n,
            sub_n: ref_sub_n,
            mul_1: ref_mul_1,
            addmul_1: ref_addmul_1,
            mul_base: ref_mul_base,
            sqr_base: ref_sqr_base,
            fft_split: ref_fft_split,
            fft_fwd: ref_fft_fwd,
            fft_inv: ref_fft_inv,
            fft_pmul: ref_fft_pmul,
            fft_pmuladd: ref_fft_pmuladd,
            fft_carry: ref_fft_carry,
            ntt_split: ref_ntt_split,
            ntt_fwd: ref_ntt_fwd,
            ntt_inv: ref_ntt_inv,
            ntt_fwd_cols: ref_ntt_fwd_cols,
            ntt_inv_cols: ref_ntt_inv_cols,
            ntt_pmul: ref_ntt_pmul,
            ntt_pmuladd: ref_ntt_pmuladd,
            ntt_crt: ref_ntt_crt,
            gather: ref_gather,
            scatter: ref_scatter,
            to_digits: ref_to_digits,
            check_n: ref_check_n,
        }
    }

    pub fn as_raw_ptrs(&self) -> [usize; NUM_KERNELS] {
        // SAFETY: KernelTable is #[repr(C)] with exactly 24 function pointers.
        unsafe { std::mem::transmute_copy(self) }
    }

    pub unsafe fn from_raw_ptrs(ptrs: &[usize; NUM_KERNELS]) -> Self {
        unsafe { std::mem::transmute_copy(ptrs) }
    }
}

#[derive(Default)]
pub struct WorkStats {
    pub limb_ops: AtomicU64,
    pub fft_butterflies: AtomicU64,
    pub ntt_butterflies: AtomicU64,
    pub crt_ops: AtomicU64,
    pub bytes_moved: AtomicU64,
    pub check_limbs: AtomicU64,
    pub digit_words: AtomicU64,
}

impl WorkStats {
    pub fn snapshot(&self) -> WorkSnapshot {
        WorkSnapshot {
            limb_ops: self.limb_ops.load(Ordering::Relaxed),
            fft_butterflies: self.fft_butterflies.load(Ordering::Relaxed),
            ntt_butterflies: self.ntt_butterflies.load(Ordering::Relaxed),
            crt_ops: self.crt_ops.load(Ordering::Relaxed),
            bytes_moved: self.bytes_moved.load(Ordering::Relaxed),
            check_limbs: self.check_limbs.load(Ordering::Relaxed),
            digit_words: self.digit_words.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkSnapshot {
    pub limb_ops: u64,
    pub fft_butterflies: u64,
    pub ntt_butterflies: u64,
    pub crt_ops: u64,
    pub bytes_moved: u64,
    pub check_limbs: u64,
    pub digit_words: u64,
}

#[derive(Clone, Debug)]
pub struct BindReport {
    pub bound_mask: u32,
    pub mismatched: Vec<&'static str>,
    pub untested: Vec<&'static str>,
}

impl BindReport {
    pub fn bound_count(&self) -> u32 {
        self.bound_mask.count_ones()
    }
}

pub struct Kernels {
    pub active: KernelTable,
    pub reference: KernelTable,
    pub bound_mask: u32,
    pub stats: WorkStats,
    pub count_work: bool,
    /// Calibrated row-vs-vector crossover for `mul_base` (`u64::MAX` before calibration).
    pub mul_base_rows_max: AtomicU64,
    /// Calibrated scalar-triangle-vs-vector crossover for `sqr_base` (`u64::MAX` before calibration).
    pub sqr_base_rows_max: AtomicU64,
    /// Cache-derived L1 sub-transform complex count for `fft_fwd` and `fft_inv`.
    pub fft_l1_sub_n: AtomicU64,
    /// Cache-derived L1 sub-transform length for `ntt_fwd` and `ntt_inv`.
    pub ntt_l1_sub_n: AtomicU64,
    /// Cache-derived L2 sub-transform length for `ntt_fwd` and `ntt_inv`.
    pub ntt_l2_sub_n: AtomicU64,
    /// Cache-derived L1 strip row block for `ntt_fwd_cols` and `ntt_inv_cols`.
    pub ntt_cols_l1_sub_rows: AtomicU64,
    /// Cache-derived L2 strip row block for `ntt_fwd_cols` and `ntt_inv_cols`.
    pub ntt_cols_l2_sub_rows: AtomicU64,
}

impl Kernels {
    pub fn reference_only() -> Self {
        let reference = KernelTable::reference();
        Self {
            active: reference,
            reference,
            bound_mask: 0,
            stats: WorkStats::default(),
            count_work: false,
            mul_base_rows_max: AtomicU64::new(u64::MAX),
            sqr_base_rows_max: AtomicU64::new(u64::MAX),
            fft_l1_sub_n: AtomicU64::new(u64::MAX),
            ntt_l1_sub_n: AtomicU64::new(u64::MAX),
            ntt_l2_sub_n: AtomicU64::new(u64::MAX),
            ntt_cols_l1_sub_rows: AtomicU64::new(u64::MAX),
            ntt_cols_l2_sub_rows: AtomicU64::new(u64::MAX),
        }
    }

    /// The reference kernels of everything that is recomputed a second time (Section 11).
    pub fn shared_reference() -> &'static Self {
        static SHARED: OnceLock<Kernels> = OnceLock::new();
        SHARED.get_or_init(Self::reference_only)
    }

    /// Populate every cache-derived sub-block parameter on `Kernels` from the run's `Shares`.
    pub fn configure_from_shares(&self, shares: &crate::tier::Shares) {
        self.fft_l1_sub_n
            .store(shares.fft_l1_sub_n, Ordering::Relaxed);
        self.ntt_l1_sub_n
            .store(shares.ntt_l1_sub_n, Ordering::Relaxed);
        self.ntt_l2_sub_n
            .store(shares.ntt_l2_sub_n, Ordering::Relaxed);
        self.ntt_cols_l1_sub_rows
            .store(shares.ntt_cols_l1_sub_rows, Ordering::Relaxed);
        self.ntt_cols_l2_sub_rows
            .store(shares.ntt_cols_l2_sub_rows, Ordering::Relaxed);
    }

    /// The lengths `mul_base` takes for operands of `na` and `nb` limbs.
    #[inline(always)]
    pub fn mul_base_lens(&self, na: usize, nb: usize) -> [u64; 3] {
        [na as u64, nb as u64, self.mul_base_rows_max.load(Ordering::Relaxed)]
    }

    #[inline(always)]
    pub fn sqr_rows_max(&self) -> u64 {
        self.sqr_base_rows_max.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn fft_sub_n(&self) -> u64 {
        self.fft_l1_sub_n.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn ntt_prime(&self, p_int: u64, scale_int: u64) -> NttPrime {
        NttPrime::with_blocks(
            p_int,
            scale_int,
            self.ntt_l1_sub_n.load(Ordering::Relaxed),
            self.ntt_l2_sub_n.load(Ordering::Relaxed),
        )
    }

    /// Number of `f64` elements needed in worker TLS scratch for one 8-column strip (`rows >= 16`),
    /// avoiding repeated per-call stack probing inside the column NTT kernels.
    #[inline(always)]
    pub fn ntt_cols_scratch_f64s(&self, rows: usize) -> usize {
        let l1 = self.ntt_cols_l1_sub_rows.load(Ordering::Relaxed);
        let l2 = self.ntt_cols_l2_sub_rows.load(Ordering::Relaxed);
        let r = rows as u64;
        let strip_rows = if r <= l2 { r } else { l1.min(r) };
        if strip_rows < 16 {
            0
        } else {
            (strip_rows as usize).saturating_mul(8).saturating_add(8)
        }
    }

    #[inline(always)]
    pub fn ntt_cols_cfg(&self, rows: usize, cols: usize, scratch_buf: &mut [f64]) -> NttColsCfg {
        let l1 = self.ntt_cols_l1_sub_rows.load(Ordering::Relaxed);
        let l2 = self.ntt_cols_l2_sub_rows.load(Ordering::Relaxed);
        let r = rows as u64;
        let strip_rows = if r <= l2 { r } else { l1.min(r) };
        let need_f64s = (strip_rows as usize).saturating_mul(8);
        let scratch = if need_f64s > 0 && scratch_buf.len() >= need_f64s {
            let base = scratch_buf.as_mut_ptr() as usize;
            let aligned = (base + 63) & !63usize;
            let off_f64 = (aligned - base) / std::mem::size_of::<f64>();
            if off_f64 + need_f64s <= scratch_buf.len() {
                unsafe { scratch_buf.as_mut_ptr().add(off_f64) }
            } else {
                std::ptr::null_mut()
            }
        } else {
            std::ptr::null_mut()
        };
        NttColsCfg {
            rows: r,
            cols: cols as u64,
            l1_sub_rows: l1,
            l2_sub_rows: l2,
            scratch,
        }
    }

    pub fn bind_and_verify(bind_fn: BindFn) -> (Self, BindReport) {
        let reference = KernelTable::reference();
        let ref_ptrs = reference.as_raw_ptrs();
        let mut cand_ptrs = ref_ptrs;
        unsafe {
            bind_fn(cand_ptrs.as_mut_ptr(), SUPI_ABI_VERSION);
        }
        let mut cand = unsafe { KernelTable::from_raw_ptrs(&cand_ptrs) };
        let mut bound_mask: u32 = 0;
        for i in 0..NUM_KERNELS {
            if cand_ptrs[i] != ref_ptrs[i] {
                bound_mask |= 1u32 << i;
            }
        }

        let agreed = selftest_kernels(bound_mask, &cand, &reference);
        let mut mismatched = Vec::new();
        let mut untested = Vec::new();

        // FFT family (indices 6..12) is bound, tested, and restored as one unit (DESIGN.md s7).
        let fft_mask = 0b111111u32 << 6;
        if (bound_mask & fft_mask) != 0 {
            if (agreed & fft_mask) != fft_mask {
                for idx in 6..12 {
                    if (bound_mask & (1u32 << idx)) != 0 {
                        mismatched.push(KERNEL_NAMES[idx]);
                    }
                    cand_ptrs[idx] = ref_ptrs[idx];
                }
                bound_mask &= !fft_mask;
                cand = unsafe { KernelTable::from_raw_ptrs(&cand_ptrs) };
            }
        } else {
            for idx in 6..12 {
                untested.push(KERNEL_NAMES[idx]);
            }
        }

        // Each of the other 18 kernels is tested individually against its reference.
        for idx in (0..6).chain(12..24) {
            if (bound_mask & (1u32 << idx)) != 0 {
                if (agreed & (1u32 << idx)) == 0 {
                    mismatched.push(KERNEL_NAMES[idx]);
                    cand_ptrs[idx] = ref_ptrs[idx];
                    bound_mask &= !(1u32 << idx);
                    cand = unsafe { KernelTable::from_raw_ptrs(&cand_ptrs) };
                }
            } else {
                untested.push(KERNEL_NAMES[idx]);
            }
        }

        let report = BindReport {
            bound_mask,
            mismatched,
            untested,
        };
        let kernels = Self {
            active: cand,
            reference,
            bound_mask,
            stats: WorkStats::default(),
            count_work: false,
            mul_base_rows_max: AtomicU64::new(u64::MAX),
            sqr_base_rows_max: AtomicU64::new(u64::MAX),
            fft_l1_sub_n: AtomicU64::new(u64::MAX),
            ntt_l1_sub_n: AtomicU64::new(u64::MAX),
            ntt_l2_sub_n: AtomicU64::new(u64::MAX),
            ntt_cols_l1_sub_rows: AtomicU64::new(u64::MAX),
            ntt_cols_l2_sub_rows: AtomicU64::new(u64::MAX),
        };
        (kernels, report)
    }

    pub fn with_reference_view(&self) -> Self {
        Self {
            active: self.reference,
            reference: self.reference,
            bound_mask: 0,
            stats: WorkStats::default(),
            count_work: self.count_work,
            mul_base_rows_max: AtomicU64::new(self.mul_base_rows_max.load(Ordering::Relaxed)),
            sqr_base_rows_max: AtomicU64::new(self.sqr_base_rows_max.load(Ordering::Relaxed)),
            fft_l1_sub_n: AtomicU64::new(self.fft_l1_sub_n.load(Ordering::Relaxed)),
            ntt_l1_sub_n: AtomicU64::new(self.ntt_l1_sub_n.load(Ordering::Relaxed)),
            ntt_l2_sub_n: AtomicU64::new(self.ntt_l2_sub_n.load(Ordering::Relaxed)),
            ntt_cols_l1_sub_rows: AtomicU64::new(self.ntt_cols_l1_sub_rows.load(Ordering::Relaxed)),
            ntt_cols_l2_sub_rows: AtomicU64::new(self.ntt_cols_l2_sub_rows.load(Ordering::Relaxed)),
        }
    }
}

// ============================================================================
// Exact Arithmetic Helpers
// ============================================================================

#[inline(always)]
pub fn mod61_reduce(x: u128) -> u64 {
    let m = MOD_W0 as u128;
    let s1 = (x & m) + (x >> 61);
    let s2 = (s1 & m) + (s1 >> 61);
    let r = s2 as u64;
    if r >= MOD_W0 { r - MOD_W0 } else { r }
}

#[inline(always)]
pub fn mod61_add(a: u64, b: u64) -> u64 {
    debug_assert!(a < MOD_W0 && b < MOD_W0);
    let s = a + b;
    if s >= MOD_W0 { s - MOD_W0 } else { s }
}

#[inline(always)]
pub fn mod61_sub(a: u64, b: u64) -> u64 {
    debug_assert!(a < MOD_W0 && b < MOD_W0);
    if a >= b { a - b } else { a + MOD_W0 - b }
}

#[inline(always)]
pub fn mod61_mul(a: u64, b: u64) -> u64 {
    debug_assert!(a < MOD_W0 && b < MOD_W0);
    mod61_reduce((a as u128) * (b as u128))
}

#[inline(always)]
pub fn mod61_pow2(bit_shift: u64) -> u64 {
    let rem = (bit_shift % 61) as u32;
    1u64 << rem
}

#[inline(always)]
pub fn fma_mul_mod(a: f64, b: f64, p: f64, inv_p: f64) -> f64 {
    debug_assert!(a >= 0.0 && a < p && b >= 0.0 && b < p);
    let h = a * b;
    let l = a.mul_add(b, -h);
    let q = (h * inv_p).round_ties_even();
    let r_hi = (-q).mul_add(p, h);
    let r = r_hi + l;
    let out = if r < 0.0 { r + p } else { r };
    debug_assert_eq!(
        out as u64 as u128,
        ((a as u64 as u128) * (b as u64 as u128)) % (p as u64 as u128)
    );
    out
}

#[inline(always)]
pub fn fma_add_mod(a: f64, b: f64, p: f64) -> f64 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

#[inline(always)]
pub fn fma_sub_mod(a: f64, b: f64, p: f64) -> f64 {
    let d = a - b;
    if d < 0.0 { d + p } else { d }
}

const F64_U52_MAGIC: f64 = 4503599627370496.0; // 2^52 = 0x4330_0000_0000_0000
const F64_U52_BITS: u64 = 0x4330_0000_0000_0000;
const F64_I51_MAGIC: f64 = 6755399441055744.0; // 3 * 2^51 = 0x4338_0000_0000_0000
const F64_I51_BITS: u64 = 0x4338_0000_0000_0000;
const F64_I51_LIMIT: f64 = 2251799813685248.0; // 2^51

/// Exact branchless conversion of an integer-valued `f64` in `[0, 2^52)` to `u64` (auto-vectorizes).
#[inline(always)]
fn f64_to_u64_52(x: f64) -> u64 {
    debug_assert!(x >= 0.0 && x < F64_U52_MAGIC);
    (x + F64_U52_MAGIC).to_bits() ^ F64_U52_BITS
}

/// Exact branchless conversion of an integer-valued `f64` in `[-2^51, 2^51)` to `i64` (auto-vectorizes).
#[inline(always)]
fn f64_to_i64_51(x: f64) -> i64 {
    debug_assert!(x >= -F64_I51_LIMIT && x < F64_I51_LIMIT);
    (x + F64_I51_MAGIC).to_bits().wrapping_sub(F64_I51_BITS) as i64
}

/// Exact branchless conversion of `u` in `[0, 2^52)` to `f64` (auto-vectorizes).
#[inline(always)]
fn u64_52_to_f64(u: u64) -> f64 {
    debug_assert!(u < (1u64 << 52));
    f64::from_bits(u | F64_U52_BITS) - F64_U52_MAGIC
}

/// Exact signed modular product for `|b| < p`, `p < 2^50`: in `(-p, p)` for `|a| < 2p`, and in
/// `(-1.5p, 1.5p)` for `|a| < 4p`.
#[inline(always)]
fn fma_mul_signed(a: f64, b: f64, p: f64, inv_p: f64) -> f64 {
    let h = a * b;
    let l = a.mul_add(b, -h);
    let q = (h * inv_p).round_ties_even();
    (-q).mul_add(p, h) + l
}

/// Shoup signed modular product using precomputed `w_inv_p = w * inv_p` so `a * w_inv_p` runs in
/// parallel with `a * w`. For `|a| <= 1.3p`, result lies strictly in `(-p, p)`.
#[inline(always)]
fn fma_mul_shoup(a: f64, w: f64, w_inv_p: f64, p: f64) -> f64 {
    let h = a * w;
    let q = (a * w_inv_p).round_ties_even();
    let l = a.mul_add(w, -h);
    (-q).mul_add(p, h) + l
}

/// Exact signed reduction of `|x| < 7.5p` into `[-0.51p, +0.51p]`.
#[inline(always)]
fn fma_reduce_signed(x: f64, p: f64, inv_p: f64) -> f64 {
    let q = (x * inv_p).round_ties_even();
    (-q).mul_add(p, x)
}

/// Canonicalize `r` in `(-p, p)` into `[0, p)`.
#[inline(always)]
fn fma_fix_neg(r: f64, p: f64) -> f64 {
    if r < 0.0 { r + p } else { r }
}

/// Exact canonical reduction of `|x| < 7.5p` into `[0, p)`.
#[inline(always)]
fn fma_canon(x: f64, p: f64, inv_p: f64) -> f64 {
    fma_fix_neg(fma_reduce_signed(x, p, inv_p), p)
}

#[inline(always)]
fn ptrs_disjoint(a: *const f64, b: *const f64, n: usize) -> bool {
    let aa = a as usize;
    let bb = b as usize;
    let bytes = n.saturating_mul(std::mem::size_of::<f64>());
    aa.abs_diff(bb) >= bytes
}

// ============================================================================
// Family 1: Reference Limb Kernels (6)
// ============================================================================

pub unsafe extern "C" fn ref_add_n(dst: *mut u64, a: *const u64, b: *const u64, n: u64) -> u64 {
    let len = n as usize;
    let mut carry = false;
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let (s0, c0) = (*a.add(i)).carrying_add(*b.add(i), carry);
            let (s1, c1) = (*a.add(i + 1)).carrying_add(*b.add(i + 1), c0);
            let (s2, c2) = (*a.add(i + 2)).carrying_add(*b.add(i + 2), c1);
            let (s3, c3) = (*a.add(i + 3)).carrying_add(*b.add(i + 3), c2);
            let (s4, c4) = (*a.add(i + 4)).carrying_add(*b.add(i + 4), c3);
            let (s5, c5) = (*a.add(i + 5)).carrying_add(*b.add(i + 5), c4);
            let (s6, c6) = (*a.add(i + 6)).carrying_add(*b.add(i + 6), c5);
            let (s7, c7) = (*a.add(i + 7)).carrying_add(*b.add(i + 7), c6);
            *dst.add(i) = s0;
            *dst.add(i + 1) = s1;
            *dst.add(i + 2) = s2;
            *dst.add(i + 3) = s3;
            *dst.add(i + 4) = s4;
            *dst.add(i + 5) = s5;
            *dst.add(i + 6) = s6;
            *dst.add(i + 7) = s7;
            carry = c7;
        }
        i += 8;
    }
    while i < len {
        unsafe {
            let (s, c) = (*a.add(i)).carrying_add(*b.add(i), carry);
            *dst.add(i) = s;
            carry = c;
        }
        i += 1;
    }
    carry as u64
}

pub unsafe extern "C" fn ref_sub_n(dst: *mut u64, a: *const u64, b: *const u64, n: u64) -> u64 {
    let len = n as usize;
    let mut borrow = false;
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let (d0, b0) = (*a.add(i)).borrowing_sub(*b.add(i), borrow);
            let (d1, b1) = (*a.add(i + 1)).borrowing_sub(*b.add(i + 1), b0);
            let (d2, b2) = (*a.add(i + 2)).borrowing_sub(*b.add(i + 2), b1);
            let (d3, b3) = (*a.add(i + 3)).borrowing_sub(*b.add(i + 3), b2);
            let (d4, b4) = (*a.add(i + 4)).borrowing_sub(*b.add(i + 4), b3);
            let (d5, b5) = (*a.add(i + 5)).borrowing_sub(*b.add(i + 5), b4);
            let (d6, b6) = (*a.add(i + 6)).borrowing_sub(*b.add(i + 6), b5);
            let (d7, b7) = (*a.add(i + 7)).borrowing_sub(*b.add(i + 7), b6);
            *dst.add(i) = d0;
            *dst.add(i + 1) = d1;
            *dst.add(i + 2) = d2;
            *dst.add(i + 3) = d3;
            *dst.add(i + 4) = d4;
            *dst.add(i + 5) = d5;
            *dst.add(i + 6) = d6;
            *dst.add(i + 7) = d7;
            borrow = b7;
        }
        i += 8;
    }
    while i < len {
        unsafe {
            let (d, b) = (*a.add(i)).borrowing_sub(*b.add(i), borrow);
            *dst.add(i) = d;
            borrow = b;
        }
        i += 1;
    }
    borrow as u64
}

pub unsafe extern "C" fn ref_mul_1(dst: *mut u64, a: *const u64, n: u64, m: u64) -> u64 {
    let len = n as usize;
    let mul = m as u128;
    let mut carry = 0u128;
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let p0 = (*a.add(i) as u128) * mul + carry;
            *dst.add(i) = p0 as u64;
            let p1 = (*a.add(i + 1) as u128) * mul + (p0 >> 64);
            *dst.add(i + 1) = p1 as u64;
            let p2 = (*a.add(i + 2) as u128) * mul + (p1 >> 64);
            *dst.add(i + 2) = p2 as u64;
            let p3 = (*a.add(i + 3) as u128) * mul + (p2 >> 64);
            *dst.add(i + 3) = p3 as u64;
            carry = p3 >> 64;
        }
        i += 4;
    }
    while i < len {
        unsafe {
            let prod = (*a.add(i) as u128) * mul + carry;
            *dst.add(i) = prod as u64;
            carry = prod >> 64;
        }
        i += 1;
    }
    carry as u64
}

pub unsafe extern "C" fn ref_addmul_1(dst: *mut u64, a: *const u64, n: u64, m: u64) -> u64 {
    let len = n as usize;
    let mul = m as u128;
    let mut carry = 0u128;
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let p0 = (*a.add(i) as u128) * mul + (*dst.add(i) as u128) + carry;
            *dst.add(i) = p0 as u64;
            let p1 = (*a.add(i + 1) as u128) * mul + (*dst.add(i + 1) as u128) + (p0 >> 64);
            *dst.add(i + 1) = p1 as u64;
            let p2 = (*a.add(i + 2) as u128) * mul + (*dst.add(i + 2) as u128) + (p1 >> 64);
            *dst.add(i + 2) = p2 as u64;
            let p3 = (*a.add(i + 3) as u128) * mul + (*dst.add(i + 3) as u128) + (p2 >> 64);
            *dst.add(i + 3) = p3 as u64;
            carry = p3 >> 64;
        }
        i += 4;
    }
    while i < len {
        unsafe {
            let prod = (*a.add(i) as u128) * mul + (*dst.add(i) as u128) + carry;
            *dst.add(i) = prod as u64;
            carry = prod >> 64;
        }
        i += 1;
    }
    carry as u64
}

/// Accumulate `a[0..na] * (b0, b1)` into `dst[0..na+2]` with one pass and zero register spills.
#[inline(always)]
unsafe fn addmul_2_rows(dst: *mut u64, a: *const u64, na: usize, b0: u64, b1: u64) {
    let (m0, m1) = (b0 as u128, b1 as u128);
    let mut c0 = 0u128;
    let mut c1 = 0u128;
    unsafe {
        let mut s0 = *dst as u128;
        for i in 0..na {
            let av = *a.add(i) as u128;
            let p0 = av * m0 + s0 + c0;
            *dst.add(i) = p0 as u64;
            c0 = p0 >> 64;

            let p1 = av * m1 + (*dst.add(i + 1) as u128) + c1;
            s0 = p1 & 0xFFFF_FFFF_FFFF_FFFF;
            c1 = p1 >> 64;
        }
        let f0 = s0 + c0;
        *dst.add(na) = f0 as u64;
        *dst.add(na + 1) = (c1 + (f0 >> 64)) as u64;
    }
}

/// `dst[..na + nb] = a * b`. `lens` is `[na, nb, rows_max]`: the limbs of the two operands, and
/// the length of the shorter operand up to which a body with two ways of multiplying stays on
/// its rows of limbs. The plan measures that length (`Calibration::mul_base_rows_max`); it
/// changes no result, and this plain form, which has only rows, takes no notice of it.
pub unsafe extern "C" fn ref_mul_base(
    dst: *mut u64,
    a: *const u64,
    b: *const u64,
    lens: *const [u64; 3],
) {
    let [na_raw, nb_raw, _rows_max] = unsafe { *lens };
    let (a, na, b, nb) = if na_raw >= nb_raw {
        (a, na_raw as usize, b, nb_raw as usize)
    } else {
        (b, nb_raw as usize, a, na_raw as usize)
    };
    debug_assert!(na > 0 && nb > 0);
    unsafe {
        std::ptr::write_bytes(dst, 0, na + nb);
    }
    let mut j = 0usize;
    if j < nb {
        let c = unsafe { ref_mul_1(dst, a, na as u64, *b) };
        unsafe { *dst.add(na) = c };
        j = 1;
    }
    while j + 2 <= nb {
        unsafe {
            addmul_2_rows(dst.add(j), a, na, *b.add(j), *b.add(j + 1));
        }
        j += 2;
    }
    while j < nb {
        let bj = unsafe { *b.add(j) };
        let c = unsafe { ref_addmul_1(dst.add(j), a, na as u64, bj) };
        unsafe { *dst.add(j + na) = c };
        j += 1;
    }
}

pub unsafe extern "C" fn ref_sqr_base(dst: *mut u64, a: *const u64, n: u64, _rows_max: u64) {
    let len = n as usize;
    if len == 0 {
        return;
    }
    unsafe {
        std::ptr::write_bytes(dst, 0, 2 * len);
    }
    // Accumulate off-diagonal upper triangle `a[i] * a[j]` (`i < j`) in spill-free 2-row strips.
    let mut i = 0usize;
    while i + 2 < len {
        unsafe {
            let a0 = *a.add(i);
            let a1 = *a.add(i + 1);
            // Single corner pair `(i, i + 1)` at offset `2*i + 1`.
            let p01 = (a0 as u128) * (a1 as u128) + (*dst.add(2 * i + 1) as u128);
            *dst.add(2 * i + 1) = p01 as u64;
            let mut cy = (p01 >> 64) + (*dst.add(2 * i + 2) as u128);
            *dst.add(2 * i + 2) = cy as u64;
            let mut k = 2 * i + 3;
            cy >>= 64;
            while cy != 0 {
                let s = (*dst.add(k) as u128) + cy;
                *dst.add(k) = s as u64;
                cy = s >> 64;
                k += 1;
            }
            // Rectangular panel: `a[i..i+2] * a[i+2..len]` at offset `2*i + 2`.
            let rem = len - (i + 2);
            addmul_2_rows(dst.add(2 * i + 2), a.add(i + 2), rem, a0, a1);
        }
        i += 2;
    }
    while i + 1 < len {
        let ai = unsafe { *a.add(i) };
        let c = unsafe { ref_addmul_1(dst.add(2 * i + 1), a.add(i + 1), (len - 1 - i) as u64, ai) };
        unsafe { *dst.add(i + len) = c };
        i += 1;
    }
    // Fuse off-diagonal doubling (`<< 1`) with adding diagonal squares `a[i]^2` in one pass.
    let mut shift_carry = 0u64;
    let mut add_carry = 0u128;
    for i in 0..len {
        unsafe {
            let ai = *a.add(i) as u128;
            let sq = ai * ai;
            let v0 = *dst.add(2 * i);
            let d0 = (v0 << 1) | shift_carry;
            shift_carry = v0 >> 63;
            let lo = (sq as u64) as u128 + (d0 as u128) + add_carry;
            *dst.add(2 * i) = lo as u64;

            let v1 = *dst.add(2 * i + 1);
            let d1 = (v1 << 1) | shift_carry;
            shift_carry = v1 >> 63;
            let hi = (sq >> 64) + (d1 as u128) + (lo >> 64);
            *dst.add(2 * i + 1) = hi as u64;
            add_carry = hi >> 64;
        }
    }
}

// ============================================================================
// Family 2: Reference FFT Kernels (6), Right-Angle Weighted Complex FFT
// ============================================================================

#[inline(always)]
unsafe fn extract_raw_fft_bits(limbs: *const u64, in_len: usize, bit_pos: usize, mask: u64) -> i64 {
    let total_bits = in_len * 64;
    if bit_pos >= total_bits {
        return 0;
    }
    #[cfg(target_endian = "little")]
    {
        let byte_pos = bit_pos >> 3;
        if byte_pos + 8 <= in_len * 8 {
            let w = unsafe { std::ptr::read_unaligned((limbs as *const u8).add(byte_pos) as *const u64) };
            return ((w >> (bit_pos & 7)) & mask) as i64;
        }
    }
    let li = bit_pos >> 6;
    let bo = (bit_pos & 63) as u32;
    let lo = unsafe { *limbs.add(li) };
    let hi = if li + 1 < in_len { unsafe { *limbs.add(li + 1) } } else { 0 };
    (hi.funnel_shr(lo, bo) & mask) as i64
}

#[inline(always)]
unsafe fn extract_balanced_chunk(
    limbs: *const u64,
    in_len: usize,
    b: usize,
    half: i64,
    mask: u64,
    bit_pos: &mut usize,
    carry: &mut i64,
    dst: &mut [i32],
    unbalanced_last: bool,
) {
    let len = dst.len();
    let bal_len = if unbalanced_last { len.saturating_sub(1) } else { len };
    let total_bits = in_len * 64;
    let mut bp = *bit_pos;
    let mut c = *carry;
    let mut k = 0usize;

    #[cfg(target_endian = "little")]
    {
        let safe_bytes = in_len * 8;
        let base_bytes = limbs as *const u8;
        if bal_len > 0 && ((bp + (bal_len - 1) * b) >> 3) + 8 <= safe_bytes {
            while k < bal_len {
                let w = unsafe { std::ptr::read_unaligned(base_bytes.add(bp >> 3) as *const u64) };
                let raw = ((w >> (bp & 7)) & mask) as i64;
                bp += b;
                let v = raw + c;
                let ge = (v >= half) as i64;
                c = ge;
                dst[k] = (v - (ge << b)) as i32;
                k += 1;
            }
        }
    }
    while k < bal_len && bp < total_bits {
        let raw = unsafe { extract_raw_fft_bits(limbs, in_len, bp, mask) };
        bp += b;
        let v = raw + c;
        let ge = (v >= half) as i64;
        c = ge;
        dst[k] = (v - (ge << b)) as i32;
        k += 1;
    }
    if k < bal_len {
        dst[k] = c as i32;
        c = 0;
        bp += b;
        k += 1;
        while k < bal_len {
            dst[k] = 0;
            bp += b;
            k += 1;
        }
    }
    if unbalanced_last && len > 0 {
        let raw = unsafe { extract_raw_fft_bits(limbs, in_len, bp, mask) };
        bp += b;
        dst[len - 1] = (raw + c) as i32;
        c = 0;
    }
    *bit_pos = bp;
    *carry = c;
}

#[inline(always)]
fn fft_convert_and_weight_chunk(re_i: &[i32], im_i: &[i32], w: &[f64], out: &mut [f64]) {
    let len = re_i.len().min(im_i.len()).min(w.len() >> 1).min(out.len() >> 1);
    let mut rf = [0.0f64; 256];
    let mut if_ = [0.0f64; 256];
    for k in 0..len {
        rf[k] = re_i[k] as f64;
        if_[k] = im_i[k] as f64;
    }
    for k in 0..len {
        let wr = w[2 * k];
        let wi = w[2 * k + 1];
        let r = rf[k];
        let i = if_[k];
        out[2 * k] = r.mul_add(wr, -(i * wi));
        out[2 * k + 1] = r.mul_add(wi, i * wr);
    }
}

pub unsafe extern "C" fn ref_fft_split(
    out_complex: *mut f64,
    limbs: *const u64,
    weights: *const f64,
    cfg: *const FftSplitCfg,
) {
    let cfg = unsafe { *cfg };
    let in_len = cfg.in_limbs as usize;
    let n = cfg.n_complex as usize;
    let b = cfg.coeff_bits as usize;
    debug_assert!(n.is_power_of_two() && b > 0 && b <= 24 && b % 61 != 0);
    if n == 0 {
        return;
    }

    let out = unsafe { std::slice::from_raw_parts_mut(out_complex, 2 * n) };
    let w = unsafe { std::slice::from_raw_parts(weights, 2 * n) };
    let half = 1i64 << (b - 1);
    let mask = (1u64 << b) - 1;
    let total_in_bits = in_len * 64;

    // Determine incoming balanced carry for the imaginary half (`digits[n]`) in O(1) expected time
    // so both halves can be extracted, converted (`i32 -> f64`), and weighted in a single pass.
    let mut c_im = 0i64;
    if b == 1 {
        let mut k = n.min(total_in_bits);
        while k > 0 {
            k -= 1;
            if unsafe { extract_raw_fft_bits(limbs, in_len, k, mask) } != 0 {
                c_im = 1;
                break;
            }
        }
    } else {
        let mut k = n;
        while k > 0 {
            k -= 1;
            let r = unsafe { extract_raw_fft_bits(limbs, in_len, k * b, mask) };
            if r >= half {
                c_im = 1;
                break;
            }
            if r < half - 1 {
                break;
            }
        }
    }

    let mut c_re = 0i64;
    let mut re_bp = 0usize;
    let mut im_bp = n * b;
    let mut re_i = [0i32; 256];
    let mut im_i = [0i32; 256];
    let mut base = 0usize;
    while base < n {
        let len = (n - base).min(256);
        let is_last = base + len == n;
        unsafe {
            extract_balanced_chunk(
                limbs, in_len, b, half, mask, &mut re_bp, &mut c_re, &mut re_i[..len], false,
            );
            extract_balanced_chunk(
                limbs, in_len, b, half, mask, &mut im_bp, &mut c_im, &mut im_i[..len], is_last,
            );
        }
        fft_convert_and_weight_chunk(
            &re_i[..len],
            &im_i[..len],
            &w[2 * base..2 * (base + len)],
            &mut out[2 * base..2 * (base + len)],
        );
        base += len;
    }
}

/// Unit-stride split-complex radix-2 forward pass: zero shuffles, zero spills (auto-vectorizes).
#[inline(always)]
fn fft_fwd_r2_split(
    r0: &mut [f64],
    i0: &mut [f64],
    r1: &mut [f64],
    i1: &mut [f64],
    wr: f64,
    wi: f64,
) {
    let n = r0.len().min(i0.len()).min(r1.len()).min(i1.len());
    for k in 0..n {
        let (ur, ui, xr, xi) = (r0[k], i0[k], r1[k], i1[k]);
        let vr = xr.mul_add(wr, -(xi * wi));
        let vi = xr.mul_add(wi, xi * wr);
        r0[k] = ur + vr;
        i0[k] = ui + vi;
        r1[k] = ur - vr;
        i1[k] = ui - vi;
    }
}

/// Unit-stride split-complex radix-4 forward pass with contiguous vector loads and zero shuffles.
#[inline(always)]
fn fft_fwd_r4_split(
    r0: &mut [f64],
    i0: &mut [f64],
    r1: &mut [f64],
    i1: &mut [f64],
    r2: &mut [f64],
    i2: &mut [f64],
    r3: &mut [f64],
    i3: &mut [f64],
    w1r: f64,
    w1i: f64,
    w2r: f64,
    w2i: f64,
    w3r: f64,
    w3i: f64,
) {
    let n = r0
        .len()
        .min(i0.len())
        .min(r1.len())
        .min(i1.len())
        .min(r2.len())
        .min(i2.len())
        .min(r3.len())
        .min(i3.len());
    for k in 0..n {
        let (a0r, a0i) = (r0[k], i0[k]);
        let (a1r, a1i) = (r1[k], i1[k]);
        let (a2r, a2i) = (r2[k], i2[k]);
        let (a3r, a3i) = (r3[k], i3[k]);
        let t2r = a2r.mul_add(w1r, -(a2i * w1i));
        let t2i = a2r.mul_add(w1i, a2i * w1r);
        let t3r = a3r.mul_add(w1r, -(a3i * w1i));
        let t3i = a3r.mul_add(w1i, a3i * w1r);
        let (u0r, u0i) = (a0r + t2r, a0i + t2i);
        let (u2r, u2i) = (a0r - t2r, a0i - t2i);
        let (u1r, u1i) = (a1r + t3r, a1i + t3i);
        let (u3r, u3i) = (a1r - t3r, a1i - t3i);
        let v1r = u1r.mul_add(w2r, -(u1i * w2i));
        let v1i = u1r.mul_add(w2i, u1i * w2r);
        let v3r = u3r.mul_add(w3r, -(u3i * w3i));
        let v3i = u3r.mul_add(w3i, u3i * w3r);
        r0[k] = u0r + v1r;
        i0[k] = u0i + v1i;
        r1[k] = u0r - v1r;
        i1[k] = u0i - v1i;
        r2[k] = u2r + v3r;
        i2[k] = u2i + v3i;
        r3[k] = u2r - v3r;
        i3[k] = u2i - v3i;
    }
}

#[inline(always)]
fn fft_deinterleave(src: &[f64], re: &mut [f64], im: &mut [f64]) {
    let n = re.len().min(im.len()).min(src.len() >> 1);
    for k in 0..n {
        re[k] = src[2 * k];
        im[k] = src[2 * k + 1];
    }
}

/// Deinterleaves `src` into the front of `re` and `im`, memory unwritten until then, and gives
/// back what it wrote.
#[inline(always)]
fn fft_deinterleave_new<'a>(
    src: &[f64],
    re: &'a mut [MaybeUninit<f64>],
    im: &'a mut [MaybeUninit<f64>],
) -> (&'a mut [f64], &'a mut [f64]) {
    let n = src.len() >> 1;
    let (re, im) = (&mut re[..n], &mut im[..n]);
    for k in 0..n {
        re[k].write(src[2 * k]);
        im[k].write(src[2 * k + 1]);
    }
    // Every one of the `n` values of both has been written.
    unsafe { (re.assume_init_mut(), im.assume_init_mut()) }
}

#[inline(always)]
fn fft_reinterleave(re: &[f64], im: &[f64], dst: &mut [f64]) {
    let n = re.len().min(im.len()).min(dst.len() >> 1);
    for k in 0..n {
        dst[2 * k] = re[k];
        dst[2 * k + 1] = im[k];
    }
}

/// Chunked split-complex outer radix-2 forward pass on interleaved memory (`n > l1_cap`).
#[inline(always)]
fn fft_fwd_r2_outer(s0: &mut [f64], s1: &mut [f64], wr: f64, wi: f64) {
    const CH: usize = 64;
    let n_c = (s0.len().min(s1.len())) >> 1;
    let mut r0 = [0.0f64; CH];
    let mut i0 = [0.0f64; CH];
    let mut r1 = [0.0f64; CH];
    let mut i1 = [0.0f64; CH];
    let mut off = 0usize;
    while off < n_c {
        let len = (n_c - off).min(CH);
        let base = off * 2;
        fft_deinterleave(&s0[base..base + 2 * len], &mut r0[..len], &mut i0[..len]);
        fft_deinterleave(&s1[base..base + 2 * len], &mut r1[..len], &mut i1[..len]);
        fft_fwd_r2_split(&mut r0[..len], &mut i0[..len], &mut r1[..len], &mut i1[..len], wr, wi);
        fft_reinterleave(&r0[..len], &i0[..len], &mut s0[base..base + 2 * len]);
        fft_reinterleave(&r1[..len], &i1[..len], &mut s1[base..base + 2 * len]);
        off += len;
    }
}

/// Chunked split-complex outer radix-4 forward pass on interleaved memory (`n > l1_cap`).
#[inline(always)]
fn fft_fwd_r4_outer(buf: &mut [f64], tw: &[f64], node: usize) {
    const CH: usize = 64;
    let q2 = buf.len() >> 2;
    let q = q2 >> 1;
    let (s0, rest) = buf.split_at_mut(q2);
    let (s1, rest) = rest.split_at_mut(q2);
    let (s2, s3) = rest.split_at_mut(q2);
    let (w1r, w1i, w2r, w2i, w3r, w3i) = unsafe {
        (
            *tw.get_unchecked(2 * node),
            *tw.get_unchecked(2 * node + 1),
            *tw.get_unchecked(4 * node),
            *tw.get_unchecked(4 * node + 1),
            *tw.get_unchecked(4 * node + 2),
            *tw.get_unchecked(4 * node + 3),
        )
    };
    let mut r0 = [0.0f64; CH];
    let mut i0 = [0.0f64; CH];
    let mut r1 = [0.0f64; CH];
    let mut i1 = [0.0f64; CH];
    let mut r2 = [0.0f64; CH];
    let mut i2 = [0.0f64; CH];
    let mut r3 = [0.0f64; CH];
    let mut i3 = [0.0f64; CH];
    let mut off = 0usize;
    while off < q {
        let len = (q - off).min(CH);
        let base = off * 2;
        fft_deinterleave(&s0[base..base + 2 * len], &mut r0[..len], &mut i0[..len]);
        fft_deinterleave(&s1[base..base + 2 * len], &mut r1[..len], &mut i1[..len]);
        fft_deinterleave(&s2[base..base + 2 * len], &mut r2[..len], &mut i2[..len]);
        fft_deinterleave(&s3[base..base + 2 * len], &mut r3[..len], &mut i3[..len]);
        fft_fwd_r4_split(
            &mut r0[..len],
            &mut i0[..len],
            &mut r1[..len],
            &mut i1[..len],
            &mut r2[..len],
            &mut i2[..len],
            &mut r3[..len],
            &mut i3[..len],
            w1r,
            w1i,
            w2r,
            w2i,
            w3r,
            w3i,
        );
        fft_reinterleave(&r0[..len], &i0[..len], &mut s0[base..base + 2 * len]);
        fft_reinterleave(&r1[..len], &i1[..len], &mut s1[base..base + 2 * len]);
        fft_reinterleave(&r2[..len], &i2[..len], &mut s2[base..base + 2 * len]);
        fft_reinterleave(&r3[..len], &i3[..len], &mut s3[base..base + 2 * len]);
        off += len;
    }
}

/// L1-resident forward FFT (`sub_n <= CAP` complex): deinterleave once into split-complex
/// `re`/`im`, run all radix-4 passes at unit stride with zero shuffles/spills, then reinterleave.
#[inline(never)]
fn fft_fwd_l1_iter<const CAP: usize>(buf: &mut [f64], tw: &[f64], node: usize) {
    let sub_n = buf.len() >> 1;
    debug_assert!(sub_n <= CAP && sub_n >= 4 && (sub_n.ilog2() & 1) == 0);
    let mut re = [MaybeUninit::uninit(); CAP];
    let mut im = [MaybeUninit::uninit(); CAP];
    let (re, im) = fft_deinterleave_new(buf, &mut re, &mut im);

    let mut b_loc = 1usize;
    let mut step = sub_n;
    while step > 4 {
        let q = step >> 2;
        for j in 0..b_loc {
            let off = j * step;
            let nd = node * b_loc + j;
            let (w1r, w1i, w2r, w2i, w3r, w3i) = unsafe {
                (
                    *tw.get_unchecked(2 * nd),
                    *tw.get_unchecked(2 * nd + 1),
                    *tw.get_unchecked(4 * nd),
                    *tw.get_unchecked(4 * nd + 1),
                    *tw.get_unchecked(4 * nd + 2),
                    *tw.get_unchecked(4 * nd + 3),
                )
            };
            let (r0, rr) = re[off..off + step].split_at_mut(q);
            let (r1, rr) = rr.split_at_mut(q);
            let (r2, r3) = rr.split_at_mut(q);
            let (i0, ir) = im[off..off + step].split_at_mut(q);
            let (i1, ir) = ir.split_at_mut(q);
            let (i2, i3) = ir.split_at_mut(q);
            fft_fwd_r4_split(r0, i0, r1, i1, r2, i2, r3, i3, w1r, w1i, w2r, w2i, w3r, w3i);
        }
        b_loc <<= 2;
        step >>= 2;
    }

    // Terminal radix-4 pass (`step == 4`) across contiguous 4-element blocks (auto-vectorizes).
    let base_node = node * b_loc;
    for j in 0..b_loc {
        let off = j * 4;
        let nd = base_node + j;
        let (w1r, w1i, w2r, w2i, w3r, w3i) = unsafe {
            (
                *tw.get_unchecked(2 * nd),
                *tw.get_unchecked(2 * nd + 1),
                *tw.get_unchecked(4 * nd),
                *tw.get_unchecked(4 * nd + 1),
                *tw.get_unchecked(4 * nd + 2),
                *tw.get_unchecked(4 * nd + 3),
            )
        };
        let (a0r, a1r, a2r, a3r) = (re[off], re[off + 1], re[off + 2], re[off + 3]);
        let (a0i, a1i, a2i, a3i) = (im[off], im[off + 1], im[off + 2], im[off + 3]);
        let t2r = a2r.mul_add(w1r, -(a2i * w1i));
        let t2i = a2r.mul_add(w1i, a2i * w1r);
        let t3r = a3r.mul_add(w1r, -(a3i * w1i));
        let t3i = a3r.mul_add(w1i, a3i * w1r);
        let (u0r, u0i) = (a0r + t2r, a0i + t2i);
        let (u2r, u2i) = (a0r - t2r, a0i - t2i);
        let (u1r, u1i) = (a1r + t3r, a1i + t3i);
        let (u3r, u3i) = (a1r - t3r, a1i - t3i);
        let v1r = u1r.mul_add(w2r, -(u1i * w2i));
        let v1i = u1r.mul_add(w2i, u1i * w2r);
        let v3r = u3r.mul_add(w3r, -(u3i * w3i));
        let v3i = u3r.mul_add(w3i, u3i * w3r);
        re[off] = u0r + v1r;
        im[off] = u0i + v1i;
        re[off + 1] = u0r - v1r;
        im[off + 1] = u0i - v1i;
        re[off + 2] = u2r + v3r;
        im[off + 2] = u2i + v3i;
        re[off + 3] = u2r - v3r;
        im[off + 3] = u2i - v3i;
    }

    fft_reinterleave(re, im, buf);
}

fn fft_fwd_rec(buf: &mut [f64], tw: &[f64], node: usize, l1_cap: usize) {
    let n = buf.len() >> 1;
    if n <= 1 {
        return;
    }
    if n == 2 {
        let (wr, wi) = unsafe { (*tw.get_unchecked(2 * node), *tw.get_unchecked(2 * node + 1)) };
        let (ur, ui, xr, xi) = (buf[0], buf[1], buf[2], buf[3]);
        let vr = xr.mul_add(wr, -(xi * wi));
        let vi = xr.mul_add(wi, xi * wr);
        buf[0] = ur + vr;
        buf[1] = ui + vi;
        buf[2] = ur - vr;
        buf[3] = ui - vi;
        return;
    }
    if (n.ilog2() & 1) != 0 {
        let (wr, wi) = unsafe { (*tw.get_unchecked(2 * node), *tw.get_unchecked(2 * node + 1)) };
        let half = buf.len() >> 1;
        let (lo, hi) = buf.split_at_mut(half);
        fft_fwd_r2_outer(lo, hi, wr, wi);
        fft_fwd_rec(lo, tw, 2 * node, l1_cap);
        fft_fwd_rec(hi, tw, 2 * node + 1, l1_cap);
        return;
    }
    if n <= l1_cap {
        if n <= 1024 {
            fft_fwd_l1_iter::<1024>(buf, tw, node);
        } else {
            fft_fwd_l1_iter::<4096>(buf, tw, node);
        }
        return;
    }
    fft_fwd_r4_outer(buf, tw, node);
    let q2 = buf.len() >> 2;
    let (s0, rest) = buf.split_at_mut(q2);
    let (s1, rest) = rest.split_at_mut(q2);
    let (s2, s3) = rest.split_at_mut(q2);
    let c = 4 * node;
    fft_fwd_rec(s0, tw, c, l1_cap);
    fft_fwd_rec(s1, tw, c + 1, l1_cap);
    fft_fwd_rec(s2, tw, c + 2, l1_cap);
    fft_fwd_rec(s3, tw, c + 3, l1_cap);
}

pub unsafe extern "C" fn ref_fft_fwd(
    buf: *mut f64,
    twiddles: *const f64,
    n_complex: u64,
    l1_sub_n: u64,
) {
    let n = n_complex as usize;
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let l1_cap = if l1_sub_n == u64::MAX {
        1024usize
    } else {
        (l1_sub_n as usize).clamp(16, 4096)
    };
    let b = unsafe { std::slice::from_raw_parts_mut(buf, 2 * n) };
    let tw = unsafe { std::slice::from_raw_parts(twiddles, 2 * n) };
    fft_fwd_rec(b, tw, 1, l1_cap);
}

#[inline(always)]
fn fft_inv_r2_split(
    r0: &mut [f64],
    i0: &mut [f64],
    r1: &mut [f64],
    i1: &mut [f64],
    wr: f64,
    wi: f64,
    scale: f64,
) {
    let n = r0.len().min(i0.len()).min(r1.len()).min(i1.len());
    if scale == 1.0 {
        for k in 0..n {
            let (ur, ui, vr, vi) = (r0[k], i0[k], r1[k], i1[k]);
            let (dr, di) = (ur - vr, ui - vi);
            r0[k] = ur + vr;
            i0[k] = ui + vi;
            r1[k] = dr.mul_add(wr, -(di * wi));
            i1[k] = dr.mul_add(wi, di * wr);
        }
    } else {
        let (swr, swi) = (wr * scale, wi * scale);
        for k in 0..n {
            let (ur, ui, vr, vi) = (r0[k], i0[k], r1[k], i1[k]);
            let (dr, di) = (ur - vr, ui - vi);
            r0[k] = (ur + vr) * scale;
            i0[k] = (ui + vi) * scale;
            r1[k] = dr.mul_add(swr, -(di * swi));
            i1[k] = dr.mul_add(swi, di * swr);
        }
    }
}

#[inline(always)]
fn fft_inv_r4_split(
    r0: &mut [f64],
    i0: &mut [f64],
    r1: &mut [f64],
    i1: &mut [f64],
    r2: &mut [f64],
    i2: &mut [f64],
    r3: &mut [f64],
    i3: &mut [f64],
    w1r: f64,
    w1i: f64,
    w2r: f64,
    w2i: f64,
    w3r: f64,
    w3i: f64,
    scale: f64,
) {
    let n = r0
        .len()
        .min(i0.len())
        .min(r1.len())
        .min(i1.len())
        .min(r2.len())
        .min(i2.len())
        .min(r3.len())
        .min(i3.len());
    if scale == 1.0 {
        for k in 0..n {
            let (a0r, a0i) = (r0[k], i0[k]);
            let (a1r, a1i) = (r1[k], i1[k]);
            let (a2r, a2i) = (r2[k], i2[k]);
            let (a3r, a3i) = (r3[k], i3[k]);
            let (u0r, u0i) = (a0r + a1r, a0i + a1i);
            let (d1r, d1i) = (a0r - a1r, a0i - a1i);
            let u1r = d1r.mul_add(w2r, -(d1i * w2i));
            let u1i = d1r.mul_add(w2i, d1i * w2r);
            let (u2r, u2i) = (a2r + a3r, a2i + a3i);
            let (d3r, d3i) = (a2r - a3r, a2i - a3i);
            let u3r = d3r.mul_add(w3r, -(d3i * w3i));
            let u3i = d3r.mul_add(w3i, d3i * w3r);
            let (x2r, x2i) = (u0r - u2r, u0i - u2i);
            let (x3r, x3i) = (u1r - u3r, u1i - u3i);
            r0[k] = u0r + u2r;
            i0[k] = u0i + u2i;
            r1[k] = u1r + u3r;
            i1[k] = u1i + u3i;
            r2[k] = x2r.mul_add(w1r, -(x2i * w1i));
            i2[k] = x2r.mul_add(w1i, x2i * w1r);
            r3[k] = x3r.mul_add(w1r, -(x3i * w1i));
            i3[k] = x3r.mul_add(w1i, x3i * w1r);
        }
    } else {
        let (sw1r, sw1i) = (w1r * scale, w1i * scale);
        for k in 0..n {
            let (a0r, a0i) = (r0[k], i0[k]);
            let (a1r, a1i) = (r1[k], i1[k]);
            let (a2r, a2i) = (r2[k], i2[k]);
            let (a3r, a3i) = (r3[k], i3[k]);
            let (u0r, u0i) = (a0r + a1r, a0i + a1i);
            let (d1r, d1i) = (a0r - a1r, a0i - a1i);
            let u1r = d1r.mul_add(w2r, -(d1i * w2i));
            let u1i = d1r.mul_add(w2i, d1i * w2r);
            let (u2r, u2i) = (a2r + a3r, a2i + a3i);
            let (d3r, d3i) = (a2r - a3r, a2i - a3i);
            let u3r = d3r.mul_add(w3r, -(d3i * w3i));
            let u3i = d3r.mul_add(w3i, d3i * w3r);
            let (x2r, x2i) = (u0r - u2r, u0i - u2i);
            let (x3r, x3i) = (u1r - u3r, u1i - u3i);
            r0[k] = (u0r + u2r) * scale;
            i0[k] = (u0i + u2i) * scale;
            r1[k] = (u1r + u3r) * scale;
            i1[k] = (u1i + u3i) * scale;
            r2[k] = x2r.mul_add(sw1r, -(x2i * sw1i));
            i2[k] = x2r.mul_add(sw1i, x2i * sw1r);
            r3[k] = x3r.mul_add(sw1r, -(x3i * sw1i));
            i3[k] = x3r.mul_add(sw1i, x3i * sw1r);
        }
    }
}

#[inline(always)]
fn fft_inv_r2_outer(s0: &mut [f64], s1: &mut [f64], wr: f64, wi: f64, scale: f64) {
    const CH: usize = 64;
    let n_c = (s0.len().min(s1.len())) >> 1;
    let mut r0 = [0.0f64; CH];
    let mut i0 = [0.0f64; CH];
    let mut r1 = [0.0f64; CH];
    let mut i1 = [0.0f64; CH];
    let mut off = 0usize;
    while off < n_c {
        let len = (n_c - off).min(CH);
        let base = off * 2;
        fft_deinterleave(&s0[base..base + 2 * len], &mut r0[..len], &mut i0[..len]);
        fft_deinterleave(&s1[base..base + 2 * len], &mut r1[..len], &mut i1[..len]);
        fft_inv_r2_split(&mut r0[..len], &mut i0[..len], &mut r1[..len], &mut i1[..len], wr, wi, scale);
        fft_reinterleave(&r0[..len], &i0[..len], &mut s0[base..base + 2 * len]);
        fft_reinterleave(&r1[..len], &i1[..len], &mut s1[base..base + 2 * len]);
        off += len;
    }
}

#[inline(always)]
fn fft_inv_r4_outer(buf: &mut [f64], inv_tw: &[f64], node: usize, scale: f64) {
    const CH: usize = 64;
    let q2 = buf.len() >> 2;
    let q = q2 >> 1;
    let (s0, rest) = buf.split_at_mut(q2);
    let (s1, rest) = rest.split_at_mut(q2);
    let (s2, s3) = rest.split_at_mut(q2);
    let (w1r, w1i, w2r, w2i, w3r, w3i) = unsafe {
        (
            *inv_tw.get_unchecked(2 * node),
            *inv_tw.get_unchecked(2 * node + 1),
            *inv_tw.get_unchecked(4 * node),
            *inv_tw.get_unchecked(4 * node + 1),
            *inv_tw.get_unchecked(4 * node + 2),
            *inv_tw.get_unchecked(4 * node + 3),
        )
    };
    let mut r0 = [0.0f64; CH];
    let mut i0 = [0.0f64; CH];
    let mut r1 = [0.0f64; CH];
    let mut i1 = [0.0f64; CH];
    let mut r2 = [0.0f64; CH];
    let mut i2 = [0.0f64; CH];
    let mut r3 = [0.0f64; CH];
    let mut i3 = [0.0f64; CH];
    let mut off = 0usize;
    while off < q {
        let len = (q - off).min(CH);
        let base = off * 2;
        fft_deinterleave(&s0[base..base + 2 * len], &mut r0[..len], &mut i0[..len]);
        fft_deinterleave(&s1[base..base + 2 * len], &mut r1[..len], &mut i1[..len]);
        fft_deinterleave(&s2[base..base + 2 * len], &mut r2[..len], &mut i2[..len]);
        fft_deinterleave(&s3[base..base + 2 * len], &mut r3[..len], &mut i3[..len]);
        fft_inv_r4_split(
            &mut r0[..len],
            &mut i0[..len],
            &mut r1[..len],
            &mut i1[..len],
            &mut r2[..len],
            &mut i2[..len],
            &mut r3[..len],
            &mut i3[..len],
            w1r,
            w1i,
            w2r,
            w2i,
            w3r,
            w3i,
            scale,
        );
        fft_reinterleave(&r0[..len], &i0[..len], &mut s0[base..base + 2 * len]);
        fft_reinterleave(&r1[..len], &i1[..len], &mut s1[base..base + 2 * len]);
        fft_reinterleave(&r2[..len], &i2[..len], &mut s2[base..base + 2 * len]);
        fft_reinterleave(&r3[..len], &i3[..len], &mut s3[base..base + 2 * len]);
        off += len;
    }
}

#[inline(never)]
fn fft_inv_l1_iter<const CAP: usize>(buf: &mut [f64], inv_tw: &[f64], node: usize, scale: f64) {
    let sub_n = buf.len() >> 1;
    debug_assert!(sub_n <= CAP && sub_n >= 4 && (sub_n.ilog2() & 1) == 0);
    let mut re = [MaybeUninit::uninit(); CAP];
    let mut im = [MaybeUninit::uninit(); CAP];
    let (re, im) = fft_deinterleave_new(buf, &mut re, &mut im);

    let b4 = sub_n >> 2;
    let base_node = node * b4;
    let sc4 = if sub_n == 4 { scale } else { 1.0 };
    for j in 0..b4 {
        let off = j * 4;
        let nd = base_node + j;
        let (w1r, w1i, w2r, w2i, w3r, w3i) = unsafe {
            (
                *inv_tw.get_unchecked(2 * nd) * sc4,
                *inv_tw.get_unchecked(2 * nd + 1) * sc4,
                *inv_tw.get_unchecked(4 * nd),
                *inv_tw.get_unchecked(4 * nd + 1),
                *inv_tw.get_unchecked(4 * nd + 2),
                *inv_tw.get_unchecked(4 * nd + 3),
            )
        };
        let (a0r, a1r, a2r, a3r) = (re[off], re[off + 1], re[off + 2], re[off + 3]);
        let (a0i, a1i, a2i, a3i) = (im[off], im[off + 1], im[off + 2], im[off + 3]);
        let (u0r, u0i) = (a0r + a1r, a0i + a1i);
        let (d1r, d1i) = (a0r - a1r, a0i - a1i);
        let u1r = d1r.mul_add(w2r, -(d1i * w2i));
        let u1i = d1r.mul_add(w2i, d1i * w2r);
        let (u2r, u2i) = (a2r + a3r, a2i + a3i);
        let (d3r, d3i) = (a2r - a3r, a2i - a3i);
        let u3r = d3r.mul_add(w3r, -(d3i * w3i));
        let u3i = d3r.mul_add(w3i, d3i * w3r);
        let (x2r, x2i) = (u0r - u2r, u0i - u2i);
        let (x3r, x3i) = (u1r - u3r, u1i - u3i);
        re[off] = (u0r + u2r) * sc4;
        im[off] = (u0i + u2i) * sc4;
        re[off + 1] = (u1r + u3r) * sc4;
        im[off + 1] = (u1i + u3i) * sc4;
        re[off + 2] = x2r.mul_add(w1r, -(x2i * w1i));
        im[off + 2] = x2r.mul_add(w1i, x2i * w1r);
        re[off + 3] = x3r.mul_add(w1r, -(x3i * w1i));
        im[off + 3] = x3r.mul_add(w1i, x3i * w1r);
    }

    let mut step = 16usize;
    while step <= sub_n {
        let b_loc = sub_n / step;
        let q = step >> 2;
        let sc = if step == sub_n { scale } else { 1.0 };
        for j in 0..b_loc {
            let off = j * step;
            let nd = node * b_loc + j;
            let (w1r, w1i, w2r, w2i, w3r, w3i) = unsafe {
                (
                    *inv_tw.get_unchecked(2 * nd),
                    *inv_tw.get_unchecked(2 * nd + 1),
                    *inv_tw.get_unchecked(4 * nd),
                    *inv_tw.get_unchecked(4 * nd + 1),
                    *inv_tw.get_unchecked(4 * nd + 2),
                    *inv_tw.get_unchecked(4 * nd + 3),
                )
            };
            let (r0, rr) = re[off..off + step].split_at_mut(q);
            let (r1, rr) = rr.split_at_mut(q);
            let (r2, r3) = rr.split_at_mut(q);
            let (i0, ir) = im[off..off + step].split_at_mut(q);
            let (i1, ir) = ir.split_at_mut(q);
            let (i2, i3) = ir.split_at_mut(q);
            fft_inv_r4_split(r0, i0, r1, i1, r2, i2, r3, i3, w1r, w1i, w2r, w2i, w3r, w3i, sc);
        }
        step <<= 2;
    }

    fft_reinterleave(re, im, buf);
}

fn fft_inv_rec(buf: &mut [f64], inv_tw: &[f64], node: usize, scale: f64, l1_cap: usize) {
    let n = buf.len() >> 1;
    if n <= 1 {
        if scale != 1.0 && n == 1 {
            buf[0] *= scale;
            buf[1] *= scale;
        }
        return;
    }
    if n == 2 {
        let (wr, wi) = unsafe { (*inv_tw.get_unchecked(2 * node), *inv_tw.get_unchecked(2 * node + 1)) };
        let (swr, swi) = (wr * scale, wi * scale);
        let (ur, ui, vr, vi) = (buf[0], buf[1], buf[2], buf[3]);
        let (dr, di) = (ur - vr, ui - vi);
        buf[0] = (ur + vr) * scale;
        buf[1] = (ui + vi) * scale;
        buf[2] = dr.mul_add(swr, -(di * swi));
        buf[3] = dr.mul_add(swi, di * swr);
        return;
    }
    if (n.ilog2() & 1) != 0 {
        let half = buf.len() >> 1;
        let (lo, hi) = buf.split_at_mut(half);
        fft_inv_rec(lo, inv_tw, 2 * node, 1.0, l1_cap);
        fft_inv_rec(hi, inv_tw, 2 * node + 1, 1.0, l1_cap);
        let (wr, wi) = unsafe { (*inv_tw.get_unchecked(2 * node), *inv_tw.get_unchecked(2 * node + 1)) };
        fft_inv_r2_outer(lo, hi, wr, wi, scale);
        return;
    }
    if n <= l1_cap {
        if n <= 1024 {
            fft_inv_l1_iter::<1024>(buf, inv_tw, node, scale);
        } else {
            fft_inv_l1_iter::<4096>(buf, inv_tw, node, scale);
        }
        return;
    }
    let q2 = buf.len() >> 2;
    let (s0, rest) = buf.split_at_mut(q2);
    let (s1, rest) = rest.split_at_mut(q2);
    let (s2, s3) = rest.split_at_mut(q2);
    let c = 4 * node;
    fft_inv_rec(s0, inv_tw, c, 1.0, l1_cap);
    fft_inv_rec(s1, inv_tw, c + 1, 1.0, l1_cap);
    fft_inv_rec(s2, inv_tw, c + 2, 1.0, l1_cap);
    fft_inv_rec(s3, inv_tw, c + 3, 1.0, l1_cap);
    fft_inv_r4_outer(buf, inv_tw, node, scale);
}

pub unsafe extern "C" fn ref_fft_inv(
    buf: *mut f64,
    inv_twiddles: *const f64,
    n_complex: u64,
    l1_sub_n: u64,
) {
    let n = n_complex as usize;
    debug_assert!(n.is_power_of_two());
    if n == 0 {
        return;
    }
    let l1_cap = if l1_sub_n == u64::MAX {
        1024usize
    } else {
        (l1_sub_n as usize).clamp(16, 4096)
    };
    let b = unsafe { std::slice::from_raw_parts_mut(buf, 2 * n) };
    let itw = unsafe { std::slice::from_raw_parts(inv_twiddles, 2 * n) };
    fft_inv_rec(b, itw, 1, 1.0 / (n as f64), l1_cap);
}

pub unsafe extern "C" fn ref_fft_pmul(
    dst: *mut f64,
    a: *const f64,
    b: *const f64,
    n_complex: u64,
) {
    let len = 2 * (n_complex as usize);
    if len == 0 {
        return;
    }
    if dst == a as *mut f64 && a == b {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        for c in d.chunks_exact_mut(2) {
            let (ar, ai) = (c[0], c[1]);
            c[0] = ar.mul_add(ar, -(ai * ai));
            c[1] = (ar + ar) * ai;
        }
    } else if dst == a as *mut f64 && ptrs_disjoint(dst, b, len) {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        let bs = unsafe { std::slice::from_raw_parts(b, len) };
        for (c, y) in d.chunks_exact_mut(2).zip(bs.chunks_exact(2)) {
            let (ar, ai, br, bi) = (c[0], c[1], y[0], y[1]);
            c[0] = ar.mul_add(br, -(ai * bi));
            c[1] = ar.mul_add(bi, ai * br);
        }
    } else if dst == b as *mut f64 && ptrs_disjoint(dst, a, len) {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        let as_ = unsafe { std::slice::from_raw_parts(a, len) };
        for (c, x) in d.chunks_exact_mut(2).zip(as_.chunks_exact(2)) {
            let (ar, ai, br, bi) = (x[0], x[1], c[0], c[1]);
            c[0] = ar.mul_add(br, -(ai * bi));
            c[1] = ar.mul_add(bi, ai * br);
        }
    } else if ptrs_disjoint(dst, a, len) && ptrs_disjoint(dst, b, len) {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        let as_ = unsafe { std::slice::from_raw_parts(a, len) };
        let bs = unsafe { std::slice::from_raw_parts(b, len) };
        for ((c, x), y) in d.chunks_exact_mut(2).zip(as_.chunks_exact(2)).zip(bs.chunks_exact(2)) {
            let (ar, ai, br, bi) = (x[0], x[1], y[0], y[1]);
            c[0] = ar.mul_add(br, -(ai * bi));
            c[1] = ar.mul_add(bi, ai * br);
        }
    } else {
        let mut j = 0usize;
        while j < len {
            unsafe {
                let (ar, ai, br, bi) = (*a.add(j), *a.add(j + 1), *b.add(j), *b.add(j + 1));
                *dst.add(j) = ar.mul_add(br, -(ai * bi));
                *dst.add(j + 1) = ar.mul_add(bi, ai * br);
            }
            j += 2;
        }
    }
}

pub unsafe extern "C" fn ref_fft_pmuladd(
    dst: *mut f64,
    ptrs: *const [*const f64; 4],
    n_complex: u64,
    sub_second: u64,
) {
    let [a1, b1, a2, b2] = unsafe { *ptrs };
    let len = 2 * (n_complex as usize);
    if len == 0 {
        return;
    }
    let sub = sub_second != 0;
    if ptrs_disjoint(dst, a1, len)
        && ptrs_disjoint(dst, b1, len)
        && ptrs_disjoint(dst, a2, len)
        && ptrs_disjoint(dst, b2, len)
    {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        let s_a1 = unsafe { std::slice::from_raw_parts(a1, len) };
        let s_b1 = unsafe { std::slice::from_raw_parts(b1, len) };
        let s_a2 = unsafe { std::slice::from_raw_parts(a2, len) };
        let s_b2 = unsafe { std::slice::from_raw_parts(b2, len) };
        if sub {
            for ((((o, x1), y1), x2), y2) in d
                .chunks_exact_mut(2)
                .zip(s_a1.chunks_exact(2))
                .zip(s_b1.chunks_exact(2))
                .zip(s_a2.chunks_exact(2))
                .zip(s_b2.chunks_exact(2))
            {
                let p1r = x1[0].mul_add(y1[0], -(x1[1] * y1[1]));
                let p1i = x1[0].mul_add(y1[1], x1[1] * y1[0]);
                let p2r = x2[0].mul_add(y2[0], -(x2[1] * y2[1]));
                let p2i = x2[0].mul_add(y2[1], x2[1] * y2[0]);
                o[0] = p1r - p2r;
                o[1] = p1i - p2i;
            }
        } else {
            for ((((o, x1), y1), x2), y2) in d
                .chunks_exact_mut(2)
                .zip(s_a1.chunks_exact(2))
                .zip(s_b1.chunks_exact(2))
                .zip(s_a2.chunks_exact(2))
                .zip(s_b2.chunks_exact(2))
            {
                let p1r = x1[0].mul_add(y1[0], -(x1[1] * y1[1]));
                let p1i = x1[0].mul_add(y1[1], x1[1] * y1[0]);
                let p2r = x2[0].mul_add(y2[0], -(x2[1] * y2[1]));
                let p2i = x2[0].mul_add(y2[1], x2[1] * y2[0]);
                o[0] = p1r + p2r;
                o[1] = p1i + p2i;
            }
        }
        return;
    }
    let mut j = 0usize;
    if sub {
        while j < len {
            unsafe {
                let (a1r, a1i) = (*a1.add(j), *a1.add(j + 1));
                let (b1r, b1i) = (*b1.add(j), *b1.add(j + 1));
                let (a2r, a2i) = (*a2.add(j), *a2.add(j + 1));
                let (b2r, b2i) = (*b2.add(j), *b2.add(j + 1));
                *dst.add(j) =
                    a1r.mul_add(b1r, -(a1i * b1i)) - a2r.mul_add(b2r, -(a2i * b2i));
                *dst.add(j + 1) =
                    a1r.mul_add(b1i, a1i * b1r) - a2r.mul_add(b2i, a2i * b2r);
            }
            j += 2;
        }
    } else {
        while j < len {
            unsafe {
                let (a1r, a1i) = (*a1.add(j), *a1.add(j + 1));
                let (b1r, b1i) = (*b1.add(j), *b1.add(j + 1));
                let (a2r, a2i) = (*a2.add(j), *a2.add(j + 1));
                let (b2r, b2i) = (*b2.add(j), *b2.add(j + 1));
                *dst.add(j) =
                    a1r.mul_add(b1r, -(a1i * b1i)) + a2r.mul_add(b2r, -(a2i * b2i));
                *dst.add(j + 1) =
                    a1r.mul_add(b1i, a1i * b1r) + a2r.mul_add(b2i, a2i * b2r);
            }
            j += 2;
        }
    }
}

#[inline(always)]
fn fft_unweight_round(bs: &[f64], iws: &[f64], out_r: &mut [f64], out_err: &mut [f64], imag: bool) {
    if !imag {
        for (((r_dst, e_dst), z), w) in out_r
            .iter_mut()
            .zip(out_err.iter_mut())
            .zip(bs.chunks_exact(2))
            .zip(iws.chunks_exact(2))
        {
            let y = z[0].mul_add(w[0], -(z[1] * w[1]));
            let r = y.round_ties_even();
            *r_dst = r;
            *e_dst = (y - r).abs();
        }
    } else {
        for (((r_dst, e_dst), z), w) in out_r
            .iter_mut()
            .zip(out_err.iter_mut())
            .zip(bs.chunks_exact(2))
            .zip(iws.chunks_exact(2))
        {
            let y = z[0].mul_add(w[1], z[1] * w[0]);
            let r = y.round_ties_even();
            *r_dst = r;
            *e_dst = (y - r).abs();
        }
    }
}

pub unsafe extern "C" fn ref_fft_carry(
    out_limbs: *mut u64,
    buf: *const f64,
    inv_weights: *const f64,
    cfg: *mut FftCarryCfg,
) {
    let c = unsafe { &mut *cfg };
    let out_len = c.out_limbs as usize;
    let n = c.n_complex as usize;
    let b = c.coeff_bits as usize;
    let bs = unsafe { std::slice::from_raw_parts(buf, 2 * n) };
    let iws = unsafe { std::slice::from_raw_parts(inv_weights, 2 * n) };

    let mask = (1i64 << b) - 1;
    let mut carry: i64 = 0;
    let mut bit_buf: u64 = 0;
    let mut bit_cnt: usize = 0;
    let mut limb_idx: usize = 0;
    let mut max_err = 0.0f64;

    // Stream real half (`digits[0..n]`) then imag half (`digits[n..2*n]`) through L1-resident
    // stack arrays so unweighting and rounding vectorize cleanly across contiguous lanes.
    let mut r_buf = [0.0f64; 256];
    let mut e_buf = [0.0f64; 256];
    let mut d_buf = [0i64; 256];
    for pass in 0..2 {
        let imag = pass != 0;
        let mut base = 0usize;
        while base < n {
            let len = (n - base).min(256);
            fft_unweight_round(
                &bs[2 * base..2 * (base + len)],
                &iws[2 * base..2 * (base + len)],
                &mut r_buf[..len],
                &mut e_buf[..len],
                imag,
            );
            let mut m4 = [0.0f64; 4];
            let mut a4 = [0.0f64; 4];
            let len4 = len & !3;
            let mut k = 0usize;
            while k < len4 {
                for l in 0..4 {
                    let e = e_buf[k + l];
                    if e > m4[l] {
                        m4[l] = e;
                    }
                    let av = r_buf[k + l].abs();
                    if av > a4[l] {
                        a4[l] = av;
                    }
                }
                k += 4;
            }
            let mut max_abs = 0.0f64;
            for l in 0..4 {
                if m4[l] > max_err {
                    max_err = m4[l];
                }
                if a4[l] > max_abs {
                    max_abs = a4[l];
                }
            }
            while k < len {
                if e_buf[k] > max_err {
                    max_err = e_buf[k];
                }
                let av = r_buf[k].abs();
                if av > max_abs {
                    max_abs = av;
                }
                k += 1;
            }
            if max_abs < F64_I51_LIMIT {
                for i in 0..len {
                    d_buf[i] = f64_to_i64_51(r_buf[i]);
                }
            } else {
                // A damaged value can have any size, or be no number: the check word finds it.
                for i in 0..len {
                    d_buf[i] = r_buf[i] as i64;
                }
            }
            for &d in &d_buf[..len] {
                let val = d + carry;
                let coeff = (val & mask) as u64;
                carry = val >> b;
                bit_buf |= coeff << bit_cnt;
                bit_cnt += b;
                if bit_cnt >= 64 {
                    if limb_idx < out_len {
                        unsafe { *out_limbs.add(limb_idx) = bit_buf };
                    }
                    limb_idx += 1;
                    bit_cnt -= 64;
                    bit_buf = coeff >> (b - bit_cnt);
                }
            }
            base += len;
        }
    }
    let mut final_buf = bit_buf as u128;
    if carry > 0 {
        final_buf |= (carry as u128) << bit_cnt;
    }
    while limb_idx < out_len && final_buf != 0 {
        unsafe { *out_limbs.add(limb_idx) = final_buf as u64 };
        limb_idx += 1;
        final_buf >>= 64;
    }
    if limb_idx < out_len {
        unsafe { std::ptr::write_bytes(out_limbs.add(limb_idx), 0, out_len - limb_idx) };
    }

    let mut dummy = [0u64; 3];
    let w0 = unsafe { ref_check_n(out_limbs, c.out_limbs, &mut dummy, 0) };
    c.top_carry = carry as u64;
    c.max_err = max_err;
    c.check_word = w0;
}

// ============================================================================
// Family 3: Reference NTT Kernels (8)
// ============================================================================

#[inline(always)]
fn extract_bits_u64_fast(limbs: *const u64, in_len: usize, bit_pos: usize, width: usize) -> u64 {
    debug_assert!(width > 0 && width <= 48);
    let li = bit_pos >> 6;
    if li >= in_len {
        return 0;
    }
    let bo = (bit_pos & 63) as u32;
    let mask = (1u64 << width) - 1;
    let lo = unsafe { *limbs.add(li) };
    let hi = if li + 1 < in_len { unsafe { *limbs.add(li + 1) } } else { 0 };
    hi.funnel_shr(lo, bo) & mask
}

#[inline]
fn extract_coeff_mod_p(limbs: *const u64, in_len: usize, bit_pos: usize, width: usize, p: f64, inv_p: f64) -> f64 {
    if bit_pos >= in_len * 64 {
        return 0.0;
    }
    if width <= 32 {
        let v = u64_52_to_f64(extract_bits_u64_fast(limbs, in_len, bit_pos, width));
        return if v >= p { v - p } else { v };
    }
    // Extract in 32-bit chunks from most-significant chunk down to least-significant chunk,
    // evaluating modulo p via exact f64 FMA modular multiplication.
    let two32_mod = ((1u64 << 32) % (p as u64)) as f64;
    let num_chunks = width.div_ceil(32);
    let mut acc = 0.0f64;
    for chunk in (0..num_chunks).rev() {
        let c_bit = bit_pos + chunk * 32;
        let c_w = (width - chunk * 32).min(32);
        let part = u64_52_to_f64(extract_bits_u64_fast(limbs, in_len, c_bit, c_w));
        let part_red = if part >= p { part - p } else { part };
        if chunk + 1 < num_chunks {
            acc = fma_mul_mod(acc, two32_mod, p, inv_p);
        }
        acc = fma_add_mod(acc, part_red, p);
    }
    acc
}

/// Stride in `f64` elements between 48-bit planes produced/consumed by planar `ntt_split`
/// (`NTT_SPLIT_MODE_EXTRACT_PLANAR` and `NTT_SPLIT_MODE_REDUCE_PLANAR`). Rounds `count >= 32` up to
/// a multiple of 8 plus 8 (`+64` bytes) so every plane starts 64-byte aligned and consecutive
/// planes stagger across cache sets instead of aliasing at power-of-two strides.
#[inline]
pub const fn ntt_planar_stride(count: usize) -> usize {
    if count >= 32 {
        ((count + 7) & !7) + 8
    } else {
        count
    }
}

#[inline(always)]
fn reduce_planar_small_k<const NC: usize>(
    dst: &mut [f64],
    planes: &[f64],
    src_base: usize,
    stride_el: usize,
    two48: f64,
    p: f64,
    inv_p: f64,
) {
    let n = dst.len();
    let t48p = two48 * inv_p;
    let mut ptrs = [std::ptr::null::<f64>(); NC];
    for ch in 0..NC {
        ptrs[ch] = unsafe { planes.as_ptr().add(ch * stride_el + src_base) };
    }
    for i in 0..n {
        let mut acc = unsafe { *ptrs[NC - 1].add(i) };
        for ch in (0..(NC - 1)).rev() {
            let part = unsafe { *ptrs[ch].add(i) };
            acc = fma_mul_shoup(acc, two48, t48p, p) + part;
        }
        dst[i] = fma_canon(acc, p, inv_p);
    }
}

#[inline(always)]
fn reduce_planar_row(
    dst: &mut [f64],
    planes: &[f64],
    src_base: usize,
    stride_el: usize,
    num_chunks: usize,
    two48: f64,
    p: f64,
    inv_p: f64,
) {
    let n = dst.len();
    let small_planes = p > ((1u64 << 48) as f64);
    if small_planes {
        match num_chunks {
            1 => dst.copy_from_slice(&planes[src_base..src_base + n]),
            2 => reduce_planar_small_k::<2>(dst, planes, src_base, stride_el, two48, p, inv_p),
            3 => reduce_planar_small_k::<3>(dst, planes, src_base, stride_el, two48, p, inv_p),
            4 => reduce_planar_small_k::<4>(dst, planes, src_base, stride_el, two48, p, inv_p),
            5 => reduce_planar_small_k::<5>(dst, planes, src_base, stride_el, two48, p, inv_p),
            6 => reduce_planar_small_k::<6>(dst, planes, src_base, stride_el, two48, p, inv_p),
            7 => reduce_planar_small_k::<7>(dst, planes, src_base, stride_el, two48, p, inv_p),
            8 => reduce_planar_small_k::<8>(dst, planes, src_base, stride_el, two48, p, inv_p),
            _ => {
                let t48p = two48 * inv_p;
                for i in 0..n {
                    let mut acc = planes[(num_chunks - 1) * stride_el + src_base + i];
                    for ch in (0..(num_chunks - 1)).rev() {
                        let part = planes[ch * stride_el + src_base + i];
                        acc = fma_mul_shoup(acc, two48, t48p, p) + part;
                    }
                    dst[i] = fma_canon(acc, p, inv_p);
                }
            }
        }
        return;
    }
    for i in 0..n {
        let mut acc = 0.0f64;
        for ch in (0..num_chunks).rev() {
            let mut part = planes[ch * stride_el + src_base + i];
            if part >= p {
                part -= p;
            }
            if ch + 1 < num_chunks {
                acc = fma_mul_mod(acc, two48, p, inv_p);
            }
            acc = fma_add_mod(acc, part, p);
        }
        dst[i] = acc;
    }
}

#[inline(always)]
unsafe fn extract_planar_span_k<const NC: usize>(
    dst: *mut f64,
    out_base: usize,
    stride_el: usize,
    limbs: *const u64,
    in_len: usize,
    start_idx: usize,
    len: usize,
    b: usize,
) {
    let total_in_bits = in_len * 64;
    let safe_bits = in_len.saturating_sub(1) * 64;
    let last_w = b - (NC - 1) * 48;
    let m48 = (1u64 << 48) - 1;
    let m_last = (1u64 << last_w) - 1;
    let mut ptrs = [std::ptr::null_mut::<f64>(); NC];
    for ch in 0..NC {
        ptrs[ch] = unsafe { dst.add(ch * stride_el + out_base) };
    }
    let mut bit_pos = start_idx * b;
    let mut i = 0usize;
    let top_off = (NC - 1) * 48;
    while i < len && bit_pos + top_off < safe_bits {
        for ch in 0..NC {
            let bp = bit_pos + ch * 48;
            let li = bp >> 6;
            let bo = (bp & 63) as u32;
            let v = unsafe { (*limbs.add(li + 1)).funnel_shr(*limbs.add(li), bo) };
            let mask = if ch + 1 == NC { m_last } else { m48 };
            unsafe { *ptrs[ch].add(i) = u64_52_to_f64(v & mask) };
        }
        bit_pos += b;
        i += 1;
    }
    while i < len {
        for ch in 0..NC {
            let bp = bit_pos + ch * 48;
            let cw = if ch + 1 == NC { last_w } else { 48 };
            let v = if bp < total_in_bits {
                u64_52_to_f64(extract_bits_u64_fast(limbs, in_len, bp, cw))
            } else {
                0.0
            };
            unsafe { *ptrs[ch].add(i) = v };
        }
        bit_pos += b;
        i += 1;
    }
}

#[inline(always)]
unsafe fn extract_planar_span(
    dst: *mut f64,
    out_base: usize,
    stride_el: usize,
    limbs: *const u64,
    in_len: usize,
    start_idx: usize,
    len: usize,
    b: usize,
    num_chunks: usize,
) {
    match num_chunks {
        1 => unsafe { extract_planar_span_k::<1>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        2 => unsafe { extract_planar_span_k::<2>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        3 => unsafe { extract_planar_span_k::<3>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        4 => unsafe { extract_planar_span_k::<4>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        5 => unsafe { extract_planar_span_k::<5>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        6 => unsafe { extract_planar_span_k::<6>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        7 => unsafe { extract_planar_span_k::<7>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        8 => unsafe { extract_planar_span_k::<8>(dst, out_base, stride_el, limbs, in_len, start_idx, len, b) },
        _ => {
            let total_in_bits = in_len * 64;
            let mut bit_pos = start_idx * b;
            for i in 0..len {
                for ch in 0..num_chunks {
                    let c_bit = bit_pos + ch * 48;
                    let c_w = (b - ch * 48).min(48);
                    let part = if c_bit < total_in_bits {
                        u64_52_to_f64(extract_bits_u64_fast(limbs, in_len, c_bit, c_w))
                    } else {
                        0.0
                    };
                    unsafe { *dst.add(ch * stride_el + out_base + i) = part };
                }
                bit_pos += b;
            }
        }
    }
}

#[inline(always)]
unsafe fn direct_split_span(
    dst_slice: &mut [f64],
    limbs: *const u64,
    in_len: usize,
    start_idx: usize,
    b: usize,
    num_chunks_48: usize,
    use_48: bool,
    two48_mod: f64,
    p: f64,
    inv_p: f64,
) {
    let len = dst_slice.len();
    if use_48 && num_chunks_48 <= 8 {
        if num_chunks_48 == 1 {
            unsafe {
                extract_planar_span_k::<1>(
                    dst_slice.as_mut_ptr(),
                    0,
                    len,
                    limbs,
                    in_len,
                    start_idx,
                    len,
                    b,
                );
            }
            return;
        }
        // Extract 64-element batches into L1-resident stack planes, then run vectorized Horner.
        let mut planes = [0.0f64; 64 * 8];
        let mut off = 0usize;
        while off < len {
            let clen = (len - off).min(64);
            unsafe {
                extract_planar_span(
                    planes.as_mut_ptr(),
                    0,
                    64,
                    limbs,
                    in_len,
                    start_idx + off,
                    clen,
                    b,
                    num_chunks_48,
                );
            }
            reduce_planar_row(
                &mut dst_slice[off..off + clen],
                &planes,
                0,
                64,
                num_chunks_48,
                two48_mod,
                p,
                inv_p,
            );
            off += clen;
        }
        return;
    }
    let total_in_bits = in_len * 64;
    if use_48 {
        for i in 0..len {
            let bit_pos = (start_idx + i) * b;
            if bit_pos >= total_in_bits {
                dst_slice[i] = 0.0;
                continue;
            }
            let mut acc = 0.0f64;
            for ch in (0..num_chunks_48).rev() {
                let c_bit = bit_pos + ch * 48;
                let c_w = (b - ch * 48).min(48);
                let part = if c_bit < total_in_bits {
                    u64_52_to_f64(extract_bits_u64_fast(limbs, in_len, c_bit, c_w))
                } else {
                    0.0
                };
                if ch + 1 < num_chunks_48 {
                    acc = fma_mul_mod(acc, two48_mod, p, inv_p);
                }
                acc = fma_add_mod(acc, part, p);
            }
            dst_slice[i] = acc;
        }
    } else {
        for i in 0..len {
            dst_slice[i] = extract_coeff_mod_p(limbs, in_len, (start_idx + i) * b, b, p, inv_p);
        }
    }
}

pub unsafe extern "C" fn ref_ntt_split(
    dst: *mut f64,
    limbs: *const u64,
    cfg: *const NttSplitCfg,
) {
    let c = unsafe { *cfg };
    let count = c.count as usize;
    if count == 0 {
        return;
    }
    let b = c.coeff_bits as usize;
    if c.mode == NTT_SPLIT_MODE_REDUCE_PLANAR {
        let num_chunks = b.div_ceil(48);
        let plane_cnt = if c.col_stride != 0 {
            c.in_limbs as usize
        } else {
            count
        };
        let stride_el = ntt_planar_stride(plane_cnt);
        let total_el = (num_chunks - 1) * stride_el + plane_cnt;
        let planes = unsafe { std::slice::from_raw_parts(limbs as *const f64, total_el) };
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst, count) };
        let two48_mod = ((1u64 << 48) % (c.p as u64)) as f64;
        let col_stride = c.col_stride as usize;
        if col_stride == 0 {
            reduce_planar_row(dst_slice, planes, 0, stride_el, num_chunks, two48_mod, c.p, c.inv_p);
        } else {
            let cpr = (c.cols_per_row as usize).max(1);
            let start_col = c.start_coeff as usize;
            let mut off = 0usize;
            let mut r = 0usize;
            while off < count {
                let row_len = (count - off).min(cpr);
                let src_base = r * col_stride + start_col;
                reduce_planar_row(
                    &mut dst_slice[off..off + row_len],
                    planes,
                    src_base,
                    stride_el,
                    num_chunks,
                    two48_mod,
                    c.p,
                    c.inv_p,
                );
                off += row_len;
                r += 1;
            }
        }
        return;
    }

    let in_len = c.in_limbs as usize;
    let start = c.start_coeff as usize;
    let stride = c.col_stride as usize;
    let cols = c.cols_per_row as usize;

    if c.mode == NTT_SPLIT_MODE_EXTRACT_PLANAR {
        let num_chunks = b.div_ceil(48);
        let stride_el = ntt_planar_stride(count);
        if stride == 0 {
            unsafe {
                extract_planar_span(dst, 0, stride_el, limbs, in_len, start, count, b, num_chunks);
            }
        } else {
            debug_assert!(cols > 0 && count % cols == 0);
            let rows = count / cols;
            for r in 0..rows {
                unsafe {
                    extract_planar_span(
                        dst,
                        r * cols,
                        stride_el,
                        limbs,
                        in_len,
                        start + r * stride,
                        cols,
                        b,
                        num_chunks,
                    );
                }
            }
        }
        return;
    }

    // Direct mode: use 48-bit vectorized Horner whenever `p > 2^48` (all standard NTT primes).
    let use_48 = c.p > ((1u64 << 48) as f64);
    let two48_mod = if use_48 {
        ((1u64 << 48) % (c.p as u64)) as f64
    } else {
        0.0
    };
    let num_chunks_48 = b.div_ceil(48);
    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst, count) };
    if stride == 0 {
        unsafe {
            direct_split_span(
                dst_slice,
                limbs,
                in_len,
                start,
                b,
                num_chunks_48,
                use_48,
                two48_mod,
                c.p,
                c.inv_p,
            );
        }
    } else {
        debug_assert!(cols > 0 && count % cols == 0);
        let rows = count / cols;
        for r in 0..rows {
            let out_base = r * cols;
            unsafe {
                direct_split_span(
                    &mut dst_slice[out_base..out_base + cols],
                    limbs,
                    in_len,
                    start + r * stride,
                    b,
                    num_chunks_48,
                    use_48,
                    two48_mod,
                    c.p,
                    c.inv_p,
                );
            }
        }
    }
}

#[inline(always)]
fn ntt_fwd_r2_slices(s0: &mut [f64], s1: &mut [f64], w: f64, p: f64, inv_p: f64, canon: bool) {
    let n = s0.len().min(s1.len());
    let wp = w * inv_p;
    if canon {
        for i in 0..n {
            let a0 = s0[i];
            let t = fma_mul_shoup(s1[i], w, wp, p);
            s0[i] = fma_canon(a0 + t, p, inv_p);
            s1[i] = fma_canon(a0 - t, p, inv_p);
        }
    } else {
        for i in 0..n {
            let a0 = s0[i];
            let t = fma_mul_shoup(s1[i], w, wp, p);
            s0[i] = fma_reduce_signed(a0 + t, p, inv_p);
            s1[i] = fma_reduce_signed(a0 - t, p, inv_p);
        }
    }
}

/// Forward radix-4 butterfly using only 2 signed reductions per 4 elements (instead of 4),
/// maintaining the loop invariant `|x| < 1.9p` with low vector register pressure. Products of
/// sums of such values can lie outside `(-p, p)`, so the last pass reduces its results (`canon`).
#[inline(always)]
fn ntt_fwd_r4_slices(
    s0: &mut [f64],
    s1: &mut [f64],
    s2: &mut [f64],
    s3: &mut [f64],
    w1: f64,
    w2: f64,
    w3: f64,
    p: f64,
    inv_p: f64,
    canon: bool,
) {
    let q = s0.len().min(s1.len()).min(s2.len()).min(s3.len());
    let w1p = w1 * inv_p;
    if canon {
        for i in 0..q {
            let a0 = s0[i];
            let a1 = s1[i];
            let t2 = fma_mul_shoup(s2[i], w1, w1p, p);
            let t3 = fma_mul_shoup(s3[i], w1, w1p, p);
            let u0 = a0 + t2;
            let u2 = a0 - t2;
            let v1 = fma_mul_signed(a1 + t3, w2, p, inv_p);
            let v3 = fma_mul_signed(a1 - t3, w3, p, inv_p);
            s0[i] = fma_canon(u0 + v1, p, inv_p);
            s1[i] = fma_canon(u0 - v1, p, inv_p);
            s2[i] = fma_canon(u2 + v3, p, inv_p);
            s3[i] = fma_canon(u2 - v3, p, inv_p);
        }
    } else {
        for i in 0..q {
            let a0 = s0[i];
            let a1 = s1[i];
            let t2 = fma_mul_shoup(s2[i], w1, w1p, p);
            let t3 = fma_mul_shoup(s3[i], w1, w1p, p);
            let u0 = fma_reduce_signed(a0 + t2, p, inv_p);
            let u2 = fma_reduce_signed(a0 - t2, p, inv_p);
            let v1 = fma_mul_signed(a1 + t3, w2, p, inv_p);
            let v3 = fma_mul_signed(a1 - t3, w3, p, inv_p);
            s0[i] = u0 + v1;
            s1[i] = u0 - v1;
            s2[i] = u2 + v3;
            s3[i] = u2 - v3;
        }
    }
}

#[inline(always)]
fn ntt_fwd_r4_pass(
    buf: &mut [f64],
    w1: f64,
    w2: f64,
    w3: f64,
    p: f64,
    inv_p: f64,
    canon: bool,
) {
    let q = buf.len() >> 2;
    let (s0, rest) = buf.split_at_mut(q);
    let (s1, rest) = rest.split_at_mut(q);
    let (s2, s3) = rest.split_at_mut(q);
    ntt_fwd_r4_slices(s0, s1, s2, s3, w1, w2, w3, p, inv_p, canon);
}

#[inline(always)]
fn ntt_fwd_4_canon(buf: &mut [f64], tw: &[f64], node: usize, p: f64, inv_p: f64) {
    let (w1, w2, w3) = unsafe {
        (
            *tw.get_unchecked(node),
            *tw.get_unchecked(2 * node),
            *tw.get_unchecked(2 * node + 1),
        )
    };
    let t2 = fma_mul_signed(buf[2], w1, p, inv_p);
    let t3 = fma_mul_signed(buf[3], w1, p, inv_p);
    let u0 = buf[0] + t2;
    let u2 = buf[0] - t2;
    let v1 = fma_mul_signed(buf[1] + t3, w2, p, inv_p);
    let v3 = fma_mul_signed(buf[1] - t3, w3, p, inv_p);
    buf[0] = fma_canon(u0 + v1, p, inv_p);
    buf[1] = fma_canon(u0 - v1, p, inv_p);
    buf[2] = fma_canon(u2 + v3, p, inv_p);
    buf[3] = fma_canon(u2 - v3, p, inv_p);
}

/// Vectorizable batch of terminal 4-point forward butterflies (`step == 4`).
#[inline(always)]
fn ntt_fwd_4_batch(buf: &mut [f64], tw: &[f64], base_node: usize, p: f64, inv_p: f64) {
    let b4 = buf.len() >> 2;
    for j in 0..b4 {
        let off = j * 4;
        let nd = base_node + j;
        let (w1, w2, w3) = unsafe {
            (
                *tw.get_unchecked(nd),
                *tw.get_unchecked(2 * nd),
                *tw.get_unchecked(2 * nd + 1),
            )
        };
        let t2 = fma_mul_signed(buf[off + 2], w1, p, inv_p);
        let t3 = fma_mul_signed(buf[off + 3], w1, p, inv_p);
        let u0 = buf[off] + t2;
        let u2 = buf[off] - t2;
        let v1 = fma_mul_signed(buf[off + 1] + t3, w2, p, inv_p);
        let v3 = fma_mul_signed(buf[off + 1] - t3, w3, p, inv_p);
        buf[off] = fma_canon(u0 + v1, p, inv_p);
        buf[off + 1] = fma_canon(u0 - v1, p, inv_p);
        buf[off + 2] = fma_canon(u2 + v3, p, inv_p);
        buf[off + 3] = fma_canon(u2 - v3, p, inv_p);
    }
}

#[inline(never)]
fn ntt_fwd_l1_iter(buf: &mut [f64], tw: &[f64], node: usize, p: f64, inv_p: f64) {
    let sub_n = buf.len();
    let mut b_loc = 1usize;
    let mut step = sub_n;
    while step > 4 {
        for j in 0..b_loc {
            let blk = node * b_loc + j;
            let (w1, w2, w3) = unsafe {
                (
                    *tw.get_unchecked(blk),
                    *tw.get_unchecked(2 * blk),
                    *tw.get_unchecked(2 * blk + 1),
                )
            };
            let base = j * step;
            ntt_fwd_r4_pass(&mut buf[base..base + step], w1, w2, w3, p, inv_p, false);
        }
        b_loc <<= 2;
        step >>= 2;
    }
    ntt_fwd_4_batch(buf, tw, node * b_loc, p, inv_p);
}

fn ntt_fwd_rec(buf: &mut [f64], tw: &[f64], node: usize, l1_cap: usize, p: f64, inv_p: f64) {
    let n = buf.len();
    if n <= 8 {
        match n {
            8 => {
                let (s0, s1) = buf.split_at_mut(4);
                let w = unsafe { *tw.get_unchecked(node) };
                ntt_fwd_r2_slices(s0, s1, w, p, inv_p, false);
                ntt_fwd_4_canon(s0, tw, 2 * node, p, inv_p);
                ntt_fwd_4_canon(s1, tw, 2 * node + 1, p, inv_p);
            }
            4 => ntt_fwd_4_canon(buf, tw, node, p, inv_p),
            2 => {
                let u = buf[0];
                let v = fma_mul_mod(buf[1], unsafe { *tw.get_unchecked(node) }, p, inv_p);
                buf[0] = fma_add_mod(u, v, p);
                buf[1] = fma_sub_mod(u, v, p);
            }
            _ => {}
        }
        return;
    }
    if (n.ilog2() & 1) != 0 {
        let half = n >> 1;
        let (s0, s1) = buf.split_at_mut(half);
        let w = unsafe { *tw.get_unchecked(node) };
        ntt_fwd_r2_slices(s0, s1, w, p, inv_p, false);
        ntt_fwd_rec(s0, tw, 2 * node, l1_cap, p, inv_p);
        ntt_fwd_rec(s1, tw, 2 * node + 1, l1_cap, p, inv_p);
        return;
    }
    if n <= l1_cap {
        ntt_fwd_l1_iter(buf, tw, node, p, inv_p);
        return;
    }
    let (w1, w2, w3) = unsafe {
        (
            *tw.get_unchecked(node),
            *tw.get_unchecked(2 * node),
            *tw.get_unchecked(2 * node + 1),
        )
    };
    ntt_fwd_r4_pass(buf, w1, w2, w3, p, inv_p, false);
    let q = n >> 2;
    let (s0, rest) = buf.split_at_mut(q);
    let (s1, rest) = rest.split_at_mut(q);
    let (s2, s3) = rest.split_at_mut(q);
    let c = 4 * node;
    ntt_fwd_rec(s0, tw, c, l1_cap, p, inv_p);
    ntt_fwd_rec(s1, tw, c + 1, l1_cap, p, inv_p);
    ntt_fwd_rec(s2, tw, c + 2, l1_cap, p, inv_p);
    ntt_fwd_rec(s3, tw, c + 3, l1_cap, p, inv_p);
}

pub unsafe extern "C" fn ref_ntt_fwd(
    buf: *mut f64,
    twiddles: *const f64,
    n: u64,
    prime: *const NttPrime,
) {
    let n = n as usize;
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let pr = unsafe { *prime };
    let l1_cap = if pr.l1_sub == u64::MAX {
        2048usize
    } else {
        (pr.l1_sub as usize).max(16)
    };
    let b = unsafe { std::slice::from_raw_parts_mut(buf, n) };
    let tw = unsafe { std::slice::from_raw_parts(twiddles, n) };
    ntt_fwd_rec(b, tw, 1, l1_cap, pr.p, pr.inv_p);
}

#[inline(always)]
fn ntt_inv_r2_canon_slices(
    s0: &mut [f64],
    s1: &mut [f64],
    w: f64,
    scale: f64,
    p: f64,
    inv_p: f64,
) {
    let n = s0.len().min(s1.len());
    if scale == 1.0 {
        let wp = w * inv_p;
        for i in 0..n {
            let u = s0[i];
            let v = s1[i];
            let d = fma_reduce_signed(u - v, p, inv_p);
            s0[i] = fma_canon(u + v, p, inv_p);
            s1[i] = fma_fix_neg(fma_mul_shoup(d, w, wp, p), p);
        }
    } else {
        let ws = fma_mul_mod(w, scale, p, inv_p);
        let (scp, wsp) = (scale * inv_p, ws * inv_p);
        for i in 0..n {
            let u = s0[i];
            let v = s1[i];
            let s = fma_reduce_signed(u + v, p, inv_p);
            let d = fma_reduce_signed(u - v, p, inv_p);
            s0[i] = fma_fix_neg(fma_mul_shoup(s, scale, scp, p), p);
            s1[i] = fma_fix_neg(fma_mul_shoup(d, ws, wsp, p), p);
        }
    }
}

#[inline(always)]
fn ntt_inv_r4_signed_slices(
    s0: &mut [f64],
    s1: &mut [f64],
    s2: &mut [f64],
    s3: &mut [f64],
    w1: f64,
    w2: f64,
    w3: f64,
    p: f64,
    inv_p: f64,
) {
    let q = s0.len().min(s1.len()).min(s2.len()).min(s3.len());
    let (w1p, w2p, w3p) = (w1 * inv_p, w2 * inv_p, w3 * inv_p);
    for i in 0..q {
        let a0 = s0[i];
        let a1 = s1[i];
        let a2 = s2[i];
        let a3 = s3[i];
        let u0 = a0 + a1;
        let u1 = fma_mul_shoup(a0 - a1, w2, w2p, p);
        let u2 = a2 + a3;
        let u3 = fma_mul_shoup(a2 - a3, w3, w3p, p);
        let d2 = fma_reduce_signed(u0 - u2, p, inv_p);
        s0[i] = fma_reduce_signed(u0 + u2, p, inv_p);
        s1[i] = fma_reduce_signed(u1 + u3, p, inv_p);
        s2[i] = fma_mul_shoup(d2, w1, w1p, p);
        s3[i] = fma_mul_signed(u1 - u3, w1, p, inv_p);
    }
}

#[inline(always)]
fn ntt_inv_r4_signed(buf: &mut [f64], w1: f64, w2: f64, w3: f64, p: f64, inv_p: f64) {
    let q = buf.len() >> 2;
    let (s0, rest) = buf.split_at_mut(q);
    let (s1, rest) = rest.split_at_mut(q);
    let (s2, s3) = rest.split_at_mut(q);
    ntt_inv_r4_signed_slices(s0, s1, s2, s3, w1, w2, w3, p, inv_p);
}

#[inline(always)]
fn ntt_inv_r4_canon_slices(
    s0: &mut [f64],
    s1: &mut [f64],
    s2: &mut [f64],
    s3: &mut [f64],
    w1: f64,
    w2: f64,
    w3: f64,
    scale: f64,
    p: f64,
    inv_p: f64,
) {
    let q = s0.len().min(s1.len()).min(s2.len()).min(s3.len());
    let (w2p, w3p) = (w2 * inv_p, w3 * inv_p);
    if scale == 1.0 {
        let w1p = w1 * inv_p;
        for i in 0..q {
            let a0 = s0[i];
            let a1 = s1[i];
            let a2 = s2[i];
            let a3 = s3[i];
            let u0 = a0 + a1;
            let u1 = fma_mul_shoup(a0 - a1, w2, w2p, p);
            let u2 = a2 + a3;
            let u3 = fma_mul_shoup(a2 - a3, w3, w3p, p);
            let d2 = fma_reduce_signed(u0 - u2, p, inv_p);
            let d3 = fma_reduce_signed(u1 - u3, p, inv_p);
            s0[i] = fma_canon(u0 + u2, p, inv_p);
            s1[i] = fma_canon(u1 + u3, p, inv_p);
            s2[i] = fma_fix_neg(fma_mul_shoup(d2, w1, w1p, p), p);
            s3[i] = fma_fix_neg(fma_mul_shoup(d3, w1, w1p, p), p);
        }
    } else {
        let w1s = fma_mul_mod(w1, scale, p, inv_p);
        let (scp, w1sp) = (scale * inv_p, w1s * inv_p);
        for i in 0..q {
            let a0 = s0[i];
            let a1 = s1[i];
            let a2 = s2[i];
            let a3 = s3[i];
            let u0 = a0 + a1;
            let u1 = fma_mul_shoup(a0 - a1, w2, w2p, p);
            let u2 = a2 + a3;
            let u3 = fma_mul_shoup(a2 - a3, w3, w3p, p);
            let o0 = fma_reduce_signed(u0 + u2, p, inv_p);
            let o1 = fma_reduce_signed(u1 + u3, p, inv_p);
            let d2 = fma_reduce_signed(u0 - u2, p, inv_p);
            let d3 = fma_reduce_signed(u1 - u3, p, inv_p);
            s0[i] = fma_fix_neg(fma_mul_shoup(o0, scale, scp, p), p);
            s1[i] = fma_fix_neg(fma_mul_shoup(o1, scale, scp, p), p);
            s2[i] = fma_fix_neg(fma_mul_shoup(d2, w1s, w1sp, p), p);
            s3[i] = fma_fix_neg(fma_mul_shoup(d3, w1s, w1sp, p), p);
        }
    }
}

#[inline(always)]
fn ntt_inv_r4_canon(
    buf: &mut [f64],
    w1: f64,
    w2: f64,
    w3: f64,
    scale: f64,
    p: f64,
    inv_p: f64,
) {
    let q = buf.len() >> 2;
    let (s0, rest) = buf.split_at_mut(q);
    let (s1, rest) = rest.split_at_mut(q);
    let (s2, s3) = rest.split_at_mut(q);
    ntt_inv_r4_canon_slices(s0, s1, s2, s3, w1, w2, w3, scale, p, inv_p);
}

/// 4-point inverse butterfly for small sizes (`n == 4` or `n == 8`).
#[inline(always)]
fn ntt_inv_4(
    buf: &mut [f64],
    inv_tw: &[f64],
    node: usize,
    final_scale: Option<f64>,
    p: f64,
    inv_p: f64,
) {
    let (w1, w2, w3) = unsafe {
        (
            *inv_tw.get_unchecked(node),
            *inv_tw.get_unchecked(2 * node),
            *inv_tw.get_unchecked(2 * node + 1),
        )
    };
    if let Some(sc) = final_scale {
        ntt_inv_r4_canon(buf, w1, w2, w3, sc, p, inv_p);
    } else {
        ntt_inv_r4_signed(buf, w1, w2, w3, p, inv_p);
    }
}

/// Vectorizable batch of initial 4-point inverse butterflies (`step == 4`).
#[inline(always)]
fn ntt_inv_4_batch_signed(buf: &mut [f64], inv_tw: &[f64], base_node: usize, p: f64, inv_p: f64) {
    let b4 = buf.len() >> 2;
    for j in 0..b4 {
        let off = j * 4;
        let nd = base_node + j;
        let (w1, w2, w3) = unsafe {
            (
                *inv_tw.get_unchecked(nd),
                *inv_tw.get_unchecked(2 * nd),
                *inv_tw.get_unchecked(2 * nd + 1),
            )
        };
        let u0 = buf[off] + buf[off + 1];
        let u1 = fma_mul_signed(buf[off] - buf[off + 1], w2, p, inv_p);
        let u2 = buf[off + 2] + buf[off + 3];
        let u3 = fma_mul_signed(buf[off + 2] - buf[off + 3], w3, p, inv_p);
        let d2 = fma_reduce_signed(u0 - u2, p, inv_p);
        buf[off] = fma_reduce_signed(u0 + u2, p, inv_p);
        buf[off + 1] = fma_reduce_signed(u1 + u3, p, inv_p);
        buf[off + 2] = fma_mul_signed(d2, w1, p, inv_p);
        buf[off + 3] = fma_mul_signed(u1 - u3, w1, p, inv_p);
    }
}

#[inline(never)]
fn ntt_inv_l1_iter(
    buf: &mut [f64],
    inv_tw: &[f64],
    node: usize,
    final_scale: Option<f64>,
    p: f64,
    inv_p: f64,
) {
    let sub_n = buf.len();
    let b4 = sub_n >> 2;
    ntt_inv_4_batch_signed(buf, inv_tw, node * b4, p, inv_p);
    let mut step = 16usize;
    while step <= sub_n {
        let b_loc = sub_n / step;
        if step == sub_n && let Some(sc) = final_scale {
            let (w1, w2, w3) = unsafe {
                (
                    *inv_tw.get_unchecked(node),
                    *inv_tw.get_unchecked(2 * node),
                    *inv_tw.get_unchecked(2 * node + 1),
                )
            };
            ntt_inv_r4_canon(buf, w1, w2, w3, sc, p, inv_p);
        } else {
            for j in 0..b_loc {
                let blk = node * b_loc + j;
                let (w1, w2, w3) = unsafe {
                    (
                        *inv_tw.get_unchecked(blk),
                        *inv_tw.get_unchecked(2 * blk),
                        *inv_tw.get_unchecked(2 * blk + 1),
                    )
                };
                let base = j * step;
                ntt_inv_r4_signed(&mut buf[base..base + step], w1, w2, w3, p, inv_p);
            }
        }
        step <<= 2;
    }
}

fn ntt_inv_rec(
    buf: &mut [f64],
    inv_tw: &[f64],
    node: usize,
    l1_cap: usize,
    final_scale: Option<f64>,
    p: f64,
    inv_p: f64,
) {
    let n = buf.len();
    if n <= 8 {
        match n {
            8 => {
                let (s0, s1) = buf.split_at_mut(4);
                ntt_inv_4(s0, inv_tw, 2 * node, None, p, inv_p);
                ntt_inv_4(s1, inv_tw, 2 * node + 1, None, p, inv_p);
                let w = unsafe { *inv_tw.get_unchecked(node) };
                ntt_inv_r2_canon_slices(s0, s1, w, final_scale.unwrap_or(1.0), p, inv_p);
            }
            4 => ntt_inv_4(buf, inv_tw, node, final_scale, p, inv_p),
            2 => {
                let (u, v) = (buf[0], buf[1]);
                let w = unsafe { *inv_tw.get_unchecked(node) };
                let sum = fma_add_mod(u, v, p);
                let diff = fma_sub_mod(u, v, p);
                let sc = final_scale.unwrap_or(1.0);
                if sc == 1.0 {
                    buf[0] = sum;
                    buf[1] = fma_mul_mod(diff, w, p, inv_p);
                } else {
                    buf[0] = fma_mul_mod(sum, sc, p, inv_p);
                    buf[1] = fma_mul_mod(diff, fma_mul_mod(w, sc, p, inv_p), p, inv_p);
                }
            }
            1 => {
                if let Some(sc) = final_scale && sc != 1.0 {
                    buf[0] = fma_mul_mod(buf[0], sc, p, inv_p);
                }
            }
            _ => {}
        }
        return;
    }
    if (n.ilog2() & 1) != 0 {
        let half = n >> 1;
        let (s0, s1) = buf.split_at_mut(half);
        ntt_inv_rec(s0, inv_tw, 2 * node, l1_cap, None, p, inv_p);
        ntt_inv_rec(s1, inv_tw, 2 * node + 1, l1_cap, None, p, inv_p);
        let w = unsafe { *inv_tw.get_unchecked(node) };
        ntt_inv_r2_canon_slices(s0, s1, w, final_scale.unwrap_or(1.0), p, inv_p);
        return;
    }
    if n <= l1_cap {
        ntt_inv_l1_iter(buf, inv_tw, node, final_scale, p, inv_p);
        return;
    }
    let q = n >> 2;
    let (s0, rest) = buf.split_at_mut(q);
    let (s1, rest) = rest.split_at_mut(q);
    let (s2, s3) = rest.split_at_mut(q);
    let c = 4 * node;
    ntt_inv_rec(s0, inv_tw, c, l1_cap, None, p, inv_p);
    ntt_inv_rec(s1, inv_tw, c + 1, l1_cap, None, p, inv_p);
    ntt_inv_rec(s2, inv_tw, c + 2, l1_cap, None, p, inv_p);
    ntt_inv_rec(s3, inv_tw, c + 3, l1_cap, None, p, inv_p);
    let (w1, w2, w3) = unsafe {
        (
            *inv_tw.get_unchecked(node),
            *inv_tw.get_unchecked(2 * node),
            *inv_tw.get_unchecked(2 * node + 1),
        )
    };
    if let Some(sc) = final_scale {
        ntt_inv_r4_canon(buf, w1, w2, w3, sc, p, inv_p);
    } else {
        ntt_inv_r4_signed(buf, w1, w2, w3, p, inv_p);
    }
}

pub unsafe extern "C" fn ref_ntt_inv(
    buf: *mut f64,
    inv_twiddles: *const f64,
    n: u64,
    prime: *const NttPrime,
) {
    let pr = unsafe { *prime };
    if !pr.fwd_tw.is_null() {
        let mut pr_fwd = pr;
        pr_fwd.scale = 1.0;
        pr_fwd.fwd_tw = std::ptr::null();
        pr_fwd.pmul_b = std::ptr::null();
        unsafe {
            ref_ntt_fwd(buf, pr.fwd_tw, n, &pr_fwd);
        }
    }
    if !pr.pmul_b.is_null() {
        let vcfg = NttVecCfg {
            n,
            p: pr.p,
            inv_p: pr.inv_p,
            sub_second: 0,
        };
        unsafe {
            ref_ntt_pmul(buf, buf as *const f64, pr.pmul_b, &vcfg);
        }
    }
    let n = n as usize;
    debug_assert!(n.is_power_of_two());
    if n == 0 {
        return;
    }
    let l1_cap = if pr.l1_sub == u64::MAX {
        2048usize
    } else {
        (pr.l1_sub as usize).max(16)
    };
    let b = unsafe { std::slice::from_raw_parts_mut(buf, n) };
    let itw = unsafe { std::slice::from_raw_parts(inv_twiddles, n) };
    ntt_inv_rec(b, itw, 1, l1_cap, Some(pr.scale), pr.p, pr.inv_p);
}

#[inline(never)]
fn ntt_fwd_cols_l1_iter(
    buf: &mut [f64],
    tw: &[f64],
    sub_rows: usize,
    cols: usize,
    node: usize,
    p: f64,
    inv_p: f64,
) {
    let mut b_loc = 1usize;
    let mut step = sub_rows;
    while step >= 4 {
        let canon = step == 4;
        let step_el = step * cols;
        for j in 0..b_loc {
            let blk = node * b_loc + j;
            let (w1, w2, w3) = unsafe {
                (
                    *tw.get_unchecked(blk),
                    *tw.get_unchecked(2 * blk),
                    *tw.get_unchecked(2 * blk + 1),
                )
            };
            let base = j * step_el;
            ntt_fwd_r4_pass(&mut buf[base..base + step_el], w1, w2, w3, p, inv_p, canon);
        }
        b_loc <<= 2;
        step >>= 2;
    }
}

fn ntt_fwd_cols_rec(
    buf: &mut [f64],
    tw: &[f64],
    rows: usize,
    cols: usize,
    node: usize,
    l1_rows_cap: usize,
    p: f64,
    inv_p: f64,
) {
    if rows <= 1 {
        return;
    }
    if rows == 2 {
        let (s0, s1) = buf.split_at_mut(cols);
        ntt_fwd_r2_slices(s0, s1, unsafe { *tw.get_unchecked(node) }, p, inv_p, true);
        return;
    }
    if (rows.ilog2() & 1) != 0 {
        let half_rows = rows >> 1;
        let (s0, s1) = buf.split_at_mut(half_rows * cols);
        ntt_fwd_r2_slices(s0, s1, unsafe { *tw.get_unchecked(node) }, p, inv_p, false);
        ntt_fwd_cols_rec(s0, tw, half_rows, cols, 2 * node, l1_rows_cap, p, inv_p);
        ntt_fwd_cols_rec(s1, tw, half_rows, cols, 2 * node + 1, l1_rows_cap, p, inv_p);
        return;
    }
    if rows <= l1_rows_cap {
        ntt_fwd_cols_l1_iter(buf, tw, rows, cols, node, p, inv_p);
        return;
    }
    let (w1, w2, w3) = unsafe {
        (
            *tw.get_unchecked(node),
            *tw.get_unchecked(2 * node),
            *tw.get_unchecked(2 * node + 1),
        )
    };
    ntt_fwd_r4_pass(buf, w1, w2, w3, p, inv_p, false);
    let q_rows = rows >> 2;
    let q_el = q_rows * cols;
    let (s0, rest) = buf.split_at_mut(q_el);
    let (s1, rest) = rest.split_at_mut(q_el);
    let (s2, s3) = rest.split_at_mut(q_el);
    let c = 4 * node;
    ntt_fwd_cols_rec(s0, tw, q_rows, cols, c, l1_rows_cap, p, inv_p);
    ntt_fwd_cols_rec(s1, tw, q_rows, cols, c + 1, l1_rows_cap, p, inv_p);
    ntt_fwd_cols_rec(s2, tw, q_rows, cols, c + 2, l1_rows_cap, p, inv_p);
    ntt_fwd_cols_rec(s3, tw, q_rows, cols, c + 3, l1_rows_cap, p, inv_p);
}

pub unsafe extern "C" fn ref_ntt_fwd_cols(
    buf: *mut f64,
    twiddles: *const f64,
    cfg: *const NttColsCfg,
    prime: *const NttPrime,
) {
    let c = unsafe { *cfg };
    let rows = c.rows as usize;
    let cols = c.cols as usize;
    debug_assert!(rows.is_power_of_two());
    if rows <= 1 || cols == 0 {
        return;
    }
    let pr = unsafe { *prime };
    let l1_rows_cap = if c.l1_sub_rows == u64::MAX {
        128usize
    } else {
        (c.l1_sub_rows as usize).max(4)
    };
    let b = unsafe { std::slice::from_raw_parts_mut(buf, rows * cols) };
    let tw = unsafe { std::slice::from_raw_parts(twiddles, rows) };
    ntt_fwd_cols_rec(b, tw, rows, cols, 1, l1_rows_cap, pr.p, pr.inv_p);
}

#[inline(never)]
fn ntt_inv_cols_l1_iter(
    buf: &mut [f64],
    inv_tw: &[f64],
    sub_rows: usize,
    cols: usize,
    node: usize,
    final_scale: Option<f64>,
    p: f64,
    inv_p: f64,
) {
    let mut step = 4usize;
    while step <= sub_rows {
        let b_loc = sub_rows / step;
        let step_el = step * cols;
        if step == sub_rows && let Some(sc) = final_scale {
            let (w1, w2, w3) = unsafe {
                (
                    *inv_tw.get_unchecked(node),
                    *inv_tw.get_unchecked(2 * node),
                    *inv_tw.get_unchecked(2 * node + 1),
                )
            };
            ntt_inv_r4_canon(buf, w1, w2, w3, sc, p, inv_p);
        } else {
            for j in 0..b_loc {
                let blk = node * b_loc + j;
                let (w1, w2, w3) = unsafe {
                    (
                        *inv_tw.get_unchecked(blk),
                        *inv_tw.get_unchecked(2 * blk),
                        *inv_tw.get_unchecked(2 * blk + 1),
                    )
                };
                let base = j * step_el;
                ntt_inv_r4_signed(&mut buf[base..base + step_el], w1, w2, w3, p, inv_p);
            }
        }
        step <<= 2;
    }
}

fn ntt_inv_cols_rec(
    buf: &mut [f64],
    inv_tw: &[f64],
    rows: usize,
    cols: usize,
    node: usize,
    l1_rows_cap: usize,
    final_scale: Option<f64>,
    p: f64,
    inv_p: f64,
) {
    if rows <= 1 {
        if rows == 1 && let Some(sc) = final_scale && sc != 1.0 {
            let scp = sc * inv_p;
            for x in &mut buf[..cols] {
                *x = fma_fix_neg(fma_mul_shoup(*x, sc, scp, p), p);
            }
        }
        return;
    }
    if rows == 2 {
        let (s0, s1) = buf.split_at_mut(cols);
        ntt_inv_r2_canon_slices(
            s0,
            s1,
            unsafe { *inv_tw.get_unchecked(node) },
            final_scale.unwrap_or(1.0),
            p,
            inv_p,
        );
        return;
    }
    if (rows.ilog2() & 1) != 0 {
        let half_rows = rows >> 1;
        let (s0, s1) = buf.split_at_mut(half_rows * cols);
        ntt_inv_cols_rec(s0, inv_tw, half_rows, cols, 2 * node, l1_rows_cap, None, p, inv_p);
        ntt_inv_cols_rec(s1, inv_tw, half_rows, cols, 2 * node + 1, l1_rows_cap, None, p, inv_p);
        ntt_inv_r2_canon_slices(
            s0,
            s1,
            unsafe { *inv_tw.get_unchecked(node) },
            final_scale.unwrap_or(1.0),
            p,
            inv_p,
        );
        return;
    }
    if rows <= l1_rows_cap {
        ntt_inv_cols_l1_iter(buf, inv_tw, rows, cols, node, final_scale, p, inv_p);
        return;
    }
    let q_rows = rows >> 2;
    let q_el = q_rows * cols;
    let (s0, rest) = buf.split_at_mut(q_el);
    let (s1, rest) = rest.split_at_mut(q_el);
    let (s2, s3) = rest.split_at_mut(q_el);
    let c = 4 * node;
    ntt_inv_cols_rec(s0, inv_tw, q_rows, cols, c, l1_rows_cap, None, p, inv_p);
    ntt_inv_cols_rec(s1, inv_tw, q_rows, cols, c + 1, l1_rows_cap, None, p, inv_p);
    ntt_inv_cols_rec(s2, inv_tw, q_rows, cols, c + 2, l1_rows_cap, None, p, inv_p);
    ntt_inv_cols_rec(s3, inv_tw, q_rows, cols, c + 3, l1_rows_cap, None, p, inv_p);
    let (w1, w2, w3) = unsafe {
        (
            *inv_tw.get_unchecked(node),
            *inv_tw.get_unchecked(2 * node),
            *inv_tw.get_unchecked(2 * node + 1),
        )
    };
    if let Some(sc) = final_scale {
        ntt_inv_r4_canon(buf, w1, w2, w3, sc, p, inv_p);
    } else {
        ntt_inv_r4_signed(buf, w1, w2, w3, p, inv_p);
    }
}

pub unsafe extern "C" fn ref_ntt_inv_cols(
    buf: *mut f64,
    inv_twiddles: *const f64,
    cfg: *const NttColsCfg,
    prime: *const NttPrime,
) {
    let c = unsafe { *cfg };
    let rows = c.rows as usize;
    let cols = c.cols as usize;
    debug_assert!(rows.is_power_of_two());
    if rows == 0 || cols == 0 {
        return;
    }
    let pr = unsafe { *prime };
    let l1_rows_cap = if c.l1_sub_rows == u64::MAX {
        128usize
    } else {
        (c.l1_sub_rows as usize).max(4)
    };
    let b = unsafe { std::slice::from_raw_parts_mut(buf, rows * cols) };
    let itw = unsafe { std::slice::from_raw_parts(inv_twiddles, rows) };
    ntt_inv_cols_rec(b, itw, rows, cols, 1, l1_rows_cap, Some(pr.scale), pr.p, pr.inv_p);
}

pub unsafe extern "C" fn ref_ntt_pmul(
    dst: *mut f64,
    a: *const f64,
    b: *const f64,
    cfg: *const NttVecCfg,
) {
    let c = unsafe { *cfg };
    let n = c.n as usize;
    if n == 0 {
        return;
    }
    let (p, inv_p) = (c.p, c.inv_p);
    if c.sub_second != 0 {
        let cols = c.sub_second as usize;
        debug_assert!(cols > 0 && n.is_multiple_of(cols));
        let rows = n / cols;
        if ptrs_disjoint(dst, a, n) && ptrs_disjoint(dst, b, rows) {
            let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
            let as_ = unsafe { std::slice::from_raw_parts(a, n) };
            let bs = unsafe { std::slice::from_raw_parts(b, rows) };
            for r in 0..rows {
                let sf = bs[r];
                let sfp = sf * inv_p;
                let base = r * cols;
                let dr = &mut d[base..base + cols];
                let ar = &as_[base..base + cols];
                for i in 0..cols {
                    let t = fma_mul_signed(dr[i], ar[i], p, inv_p);
                    dr[i] = fma_fix_neg(fma_mul_shoup(t, sf, sfp, p), p);
                }
            }
        } else {
            for r in 0..rows {
                let sf = unsafe { *b.add(r) };
                let sfp = sf * inv_p;
                let base = r * cols;
                for col in 0..cols {
                    let idx = base + col;
                    unsafe {
                        let t = fma_mul_signed(*dst.add(idx), *a.add(idx), p, inv_p);
                        *dst.add(idx) = fma_fix_neg(fma_mul_shoup(t, sf, sfp, p), p);
                    }
                }
            }
        }
        return;
    }
    if dst == a as *mut f64 && a == b {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        for x in d.iter_mut() {
            let v = *x;
            *x = fma_fix_neg(fma_mul_signed(v, v, p, inv_p), p);
        }
    } else if dst == a as *mut f64 && ptrs_disjoint(dst, b, n) {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        let bs = unsafe { std::slice::from_raw_parts(b, n) };
        for i in 0..n {
            d[i] = fma_fix_neg(fma_mul_signed(d[i], bs[i], p, inv_p), p);
        }
    } else if dst == b as *mut f64 && ptrs_disjoint(dst, a, n) {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        let as_ = unsafe { std::slice::from_raw_parts(a, n) };
        for i in 0..n {
            d[i] = fma_fix_neg(fma_mul_signed(as_[i], d[i], p, inv_p), p);
        }
    } else if ptrs_disjoint(dst, a, n) && ptrs_disjoint(dst, b, n) {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        let as_ = unsafe { std::slice::from_raw_parts(a, n) };
        let bs = unsafe { std::slice::from_raw_parts(b, n) };
        for i in 0..n {
            d[i] = fma_fix_neg(fma_mul_signed(as_[i], bs[i], p, inv_p), p);
        }
    } else {
        for i in 0..n {
            unsafe {
                *dst.add(i) = fma_mul_mod(*a.add(i), *b.add(i), p, inv_p);
            }
        }
    }
}

pub unsafe extern "C" fn ref_ntt_pmuladd(
    dst: *mut f64,
    ptrs: *const [*const f64; 4],
    cfg: *const NttVecCfg,
) {
    let [a1, b1, a2, b2] = unsafe { *ptrs };
    let c = unsafe { *cfg };
    let n = c.n as usize;
    if n == 0 {
        return;
    }
    let (p, inv_p) = (c.p, c.inv_p);
    let sub = c.sub_second != 0;
    if b1.is_null() {
        if dst == a1 as *mut f64 && ptrs_disjoint(dst, a2, n) && ptrs_disjoint(dst, b2, n) {
            let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
            let sa2 = unsafe { std::slice::from_raw_parts(a2, n) };
            let sb2 = unsafe { std::slice::from_raw_parts(b2, n) };
            if sub {
                for i in 0..n {
                    let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                    let s = d[i] - p2;
                    let s = if s >= p { s - p } else { s };
                    d[i] = if s < 0.0 { s + p } else { s };
                }
            } else {
                for i in 0..n {
                    let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                    let s = d[i] + p2;
                    let s = if s >= p { s - p } else { s };
                    d[i] = if s < 0.0 { s + p } else { s };
                }
            }
            return;
        }
        if ptrs_disjoint(dst, a1, n) && ptrs_disjoint(dst, a2, n) && ptrs_disjoint(dst, b2, n) {
            let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
            let sa1 = unsafe { std::slice::from_raw_parts(a1, n) };
            let sa2 = unsafe { std::slice::from_raw_parts(a2, n) };
            let sb2 = unsafe { std::slice::from_raw_parts(b2, n) };
            if sub {
                for i in 0..n {
                    let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                    let s = sa1[i] - p2;
                    let s = if s >= p { s - p } else { s };
                    d[i] = if s < 0.0 { s + p } else { s };
                }
            } else {
                for i in 0..n {
                    let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                    let s = sa1[i] + p2;
                    let s = if s >= p { s - p } else { s };
                    d[i] = if s < 0.0 { s + p } else { s };
                }
            }
            return;
        }
        for i in 0..n {
            unsafe {
                let p1 = *a1.add(i);
                let p2 = fma_mul_mod(*a2.add(i), *b2.add(i), p, inv_p);
                *dst.add(i) = if sub {
                    fma_sub_mod(p1, p2, p)
                } else {
                    fma_add_mod(p1, p2, p)
                };
            }
        }
        return;
    }

    if ptrs_disjoint(dst, a1, n)
        && ptrs_disjoint(dst, b1, n)
        && ptrs_disjoint(dst, a2, n)
        && ptrs_disjoint(dst, b2, n)
    {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        let sa1 = unsafe { std::slice::from_raw_parts(a1, n) };
        let sb1 = unsafe { std::slice::from_raw_parts(b1, n) };
        let sa2 = unsafe { std::slice::from_raw_parts(a2, n) };
        let sb2 = unsafe { std::slice::from_raw_parts(b2, n) };
        if sub {
            for i in 0..n {
                let p1 = fma_mul_signed(sa1[i], sb1[i], p, inv_p);
                let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                d[i] = fma_canon(p1 - p2, p, inv_p);
            }
        } else {
            for i in 0..n {
                let p1 = fma_mul_signed(sa1[i], sb1[i], p, inv_p);
                let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                d[i] = fma_canon(p1 + p2, p, inv_p);
            }
        }
        return;
    }
    if dst == a1 as *mut f64
        && ptrs_disjoint(dst, b1, n)
        && ptrs_disjoint(dst, a2, n)
        && ptrs_disjoint(dst, b2, n)
    {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        let sb1 = unsafe { std::slice::from_raw_parts(b1, n) };
        let sa2 = unsafe { std::slice::from_raw_parts(a2, n) };
        let sb2 = unsafe { std::slice::from_raw_parts(b2, n) };
        if sub {
            for i in 0..n {
                let p1 = fma_mul_signed(d[i], sb1[i], p, inv_p);
                let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                d[i] = fma_canon(p1 - p2, p, inv_p);
            }
        } else {
            for i in 0..n {
                let p1 = fma_mul_signed(d[i], sb1[i], p, inv_p);
                let p2 = fma_mul_signed(sa2[i], sb2[i], p, inv_p);
                d[i] = fma_canon(p1 + p2, p, inv_p);
            }
        }
        return;
    }
    for i in 0..n {
        unsafe {
            let p1 = fma_mul_mod(*a1.add(i), *b1.add(i), p, inv_p);
            let p2 = fma_mul_mod(*a2.add(i), *b2.add(i), p, inv_p);
            *dst.add(i) = if sub {
                fma_sub_mod(p1, p2, p)
            } else {
                fma_add_mod(p1, p2, p)
            };
        }
    }
}

#[inline]
fn big_sub_assign(acc: &mut [u64], sub_words: &[u64]) {
    let mut borrow = 0u64;
    for i in 0..acc.len() {
        let (d1, b1) = acc[i].overflowing_sub(sub_words[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        acc[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
    }
}

#[inline]
fn big_add_signed(acc: &mut [u64], carry: &[u64]) {
    let mut c = 0u64;
    for i in 0..acc.len() {
        let (s1, c1) = acc[i].overflowing_add(carry[i]);
        let (s2, c2) = s1.overflowing_add(c);
        acc[i] = s2;
        c = (c1 as u64) + (c2 as u64);
    }
}

#[inline]
fn big_ashr(acc: &[u64], out: &mut [u64], shift: usize) {
    let k = acc.len();
    let sign_fill = if (acc[k - 1] as i64) < 0 { u64::MAX } else { 0u64 };
    let word_shift = shift >> 6;
    let bit_shift = shift & 63;
    for i in 0..k {
        let lo = if i + word_shift < k {
            acc[i + word_shift]
        } else {
            sign_fill
        };
        let hi = if i + word_shift + 1 < k {
            acc[i + word_shift + 1]
        } else {
            sign_fill
        };
        out[i] = hi.funnel_shr(lo, bit_shift as u32);
    }
}

pub unsafe extern "C" fn ref_ntt_crt(
    out_limbs: *mut u64,
    residues: *const *const f64,
    cfg: *mut NttCrtCfg,
) -> u64 {
    let c = unsafe { &*cfg };
    let segs = c.segs;
    if segs.segments < 2 {
        return unsafe { ref_ntt_crt_one(out_limbs, residues, cfg) };
    }
    // Many streams: each one is the single-stream contract on its own pointers.
    let k_primes = c.k_primes as usize;
    let res = unsafe { std::slice::from_raw_parts(residues, k_primes) };
    let mut seg_res = [std::ptr::null::<f64>(); 18];
    for s in 0..(segs.segments as usize) {
        for i in 0..k_primes {
            seg_res[i] = unsafe { res[i].add(s * (segs.res_stride as usize)) };
        }
        let carry = unsafe { c.carry_limbs.add(s * (segs.carry_stride as usize)) };
        for w in 0..(c.k_words as usize) {
            unsafe { *carry.add(w) = 0 };
        }
        let mut one = NttCrtCfg {
            carry_limbs: carry,
            segs: NttCrtSegs::ONE,
            ..*c
        };
        let w0 = unsafe {
            ref_ntt_crt_one(
                out_limbs.add(s * (segs.out_stride as usize)),
                seg_res.as_ptr(),
                &mut one,
            )
        };
        unsafe { *segs.w0.add(s * (segs.w0_stride as usize)) = w0 };
    }
    0
}

/// Register-resident limb emission and arithmetic right shift for compile-time `W` and `FW = b >> 6`.
#[inline(always)]
unsafe fn crt_emit_and_shift_fw<const W: usize, const FW: usize>(
    cv: &[u64; W],
    carry: &mut [u64; W],
    rem_bits: usize,
    rem_mask: u64,
    out_limbs: *mut u64,
    out_len: usize,
    bit_buf: &mut u128,
    bit_cnt: &mut usize,
    limb_idx: &mut usize,
) {
    for w in 0..FW {
        let word = cv[w];
        if *bit_cnt == 0 {
            if *limb_idx < out_len {
                unsafe { *out_limbs.add(*limb_idx) = word };
            }
            *limb_idx += 1;
        } else {
            let combined = *bit_buf | ((word as u128) << *bit_cnt);
            if *limb_idx < out_len {
                unsafe { *out_limbs.add(*limb_idx) = combined as u64 };
            }
            *limb_idx += 1;
            *bit_buf = (word as u128) >> (64 - *bit_cnt);
        }
    }
    if rem_bits > 0 && FW < W {
        let part = cv[FW] & rem_mask;
        *bit_buf |= (part as u128) << *bit_cnt;
        *bit_cnt += rem_bits;
        if *bit_cnt >= 64 {
            if *limb_idx < out_len {
                unsafe { *out_limbs.add(*limb_idx) = *bit_buf as u64 };
            }
            *limb_idx += 1;
            *bit_buf >>= 64;
            *bit_cnt -= 64;
        }
    }
    let sign_fill = ((cv[W - 1] as i64) >> 63) as u64;
    let rbits = rem_bits as u32;
    for w in 0..W {
        let lo = if w + FW < W { cv[w + FW] } else { sign_fill };
        let hi = if w + FW + 1 < W { cv[w + FW + 1] } else { sign_fill };
        carry[w] = hi.funnel_shr(lo, rbits);
    }
}

#[inline(always)]
unsafe fn crt_recombine_chunk<const K: usize, const W: usize, const FW: usize>(
    v_u64: &[[u64; 64]; K],
    len: usize,
    pp: &[[u64; W]; K],
    p_tot: &[u64; W],
    signed: bool,
    top_half: u64,
    rem_bits: usize,
    rem_mask: u64,
    carry: &mut [u64; W],
    out_limbs: *mut u64,
    out_len: usize,
    bit_buf: &mut u128,
    bit_cnt: &mut usize,
    limb_idx: &mut usize,
) {
    // Column-wise `u128` accumulation: each `v_i < 2^50` and `pp[i][w] < 2^64`, so each term is
    // `< 2^114` and up to `K <= 18` terms plus incoming 55-bit carry sum strictly below `2^119`,
    // eliminating all inner-loop carry chains across primes `i = 1..K`.
    for k in 0..len {
        let mut cv = [0u64; W];
        let mut acc: u128 = v_u64[0][k] as u128;
        for i in 1..K {
            acc += (v_u64[i][k] as u128) * (pp[i][0] as u128);
        }
        cv[0] = acc as u64;
        acc >>= 64;
        for w in 1..W {
            let i_start = ((w * 64) / 53 + 1).min(K);
            for i in i_start..K {
                acc += (v_u64[i][k] as u128) * (pp[i][w] as u128);
            }
            cv[w] = acc as u64;
            acc >>= 64;
        }
        if signed && v_u64[K - 1][k] > top_half {
            let mut borrow = false;
            for w in 0..W {
                let (d, b) = cv[w].borrowing_sub(p_tot[w], borrow);
                cv[w] = d;
                borrow = b;
            }
        }
        let mut c_add = false;
        for w in 0..W {
            let (s, c) = cv[w].carrying_add(carry[w], c_add);
            cv[w] = s;
            c_add = c;
        }
        unsafe {
            crt_emit_and_shift_fw::<W, FW>(
                &cv, carry, rem_bits, rem_mask, out_limbs, out_len, bit_buf, bit_cnt, limb_idx,
            );
        }
    }
}

#[inline(never)]
unsafe fn ntt_crt_fixed<const K: usize, const W: usize>(
    out_limbs: *mut u64,
    residues: *const *const f64,
    cfg: *mut NttCrtCfg,
) -> u64 {
    const CHUNK: usize = 64;
    let c = unsafe { &mut *cfg };
    let count = c.count as usize;
    let b = c.coeff_bits as usize;
    let out_len = c.out_limbs as usize;

    let mut primes = [0.0f64; K];
    let mut inv_primes = [0.0f64; K];
    let mut garner_inv = [0.0f64; K];
    let mut garner_inv_p = [0.0f64; K];
    let mut res_ptrs = [std::ptr::null::<f64>(); K];
    for i in 0..K {
        primes[i] = unsafe { *c.primes.add(i) };
        inv_primes[i] = unsafe { *c.inv_primes.add(i) };
        garner_inv[i] = unsafe { *c.garner_inv.add(i) };
        garner_inv_p[i] = garner_inv[i] * inv_primes[i];
        res_ptrs[i] = unsafe { *residues.add(i) };
    }

    let mut p_mod = [[0.0f64; K]; K];
    let mut p_mod_p = [[0.0f64; K]; K];
    for i in 1..K {
        let pi = primes[i];
        let ip = inv_primes[i];
        for j in 0..i {
            let pj = primes[j];
            let pm = if pj >= pi { pj - pi } else { pj };
            p_mod[i][j] = pm;
            p_mod_p[i][j] = pm * ip;
        }
    }

    let mut pp = [[0u64; W]; K];
    let mut p_tot = [0u64; W];
    for i in 1..K {
        for w in 0..W {
            pp[i][w] = unsafe { *c.prefix_prods.add(i * W + w) };
        }
    }
    for w in 0..W {
        p_tot[w] = unsafe { *c.prefix_prods.add(K * W + w) };
    }

    let mut carry = [0u64; W];
    if !c.carry_limbs.is_null() {
        for w in 0..W {
            carry[w] = unsafe { *c.carry_limbs.add(w) };
        }
    }

    let signed = c.signed != 0;
    let top_half = f64_to_u64_52(primes[K - 1]) >> 1;
    let full_words = b >> 6;
    let rem_bits = b & 63;
    let rem_mask = if rem_bits == 0 { 0u64 } else { (1u64 << rem_bits) - 1 };

    let mut bit_buf: u128 = 0;
    let mut bit_cnt: usize = 0;
    let mut limb_idx: usize = 0;

    let mut v_f64 = [[0.0f64; CHUNK]; K];
    let mut v_u64 = [[0u64; CHUNK]; K];
    let mut acc = [0.0f64; CHUNK];

    let mut base = 0usize;
    while base < count {
        let len = (count - base).min(CHUNK);

        let r0 = unsafe { std::slice::from_raw_parts(res_ptrs[0].add(base), len) };
        for k in 0..len {
            let x = r0[k];
            v_f64[0][k] = x;
            v_u64[0][k] = f64_to_u64_52(x);
        }

        // Vectorized Garner across all `len` coefficients: outer loop over `j`, unit-stride inner
        // loop over `k`. Because `|fma_mul_shoup(acc, pm, pmp, pi)| < pi` for `|acc| < 2*pi` and
        // `0 <= vj_m < pi`, `acc` stays strictly in `(-pi, 2*pi)` with zero extra reductions.
        for i in 1..K {
            let pi = primes[i];
            let ip = inv_primes[i];
            let gi = garner_inv[i];
            let gip = garner_inv_p[i];
            let ri = unsafe { std::slice::from_raw_parts(res_ptrs[i].add(base), len) };
            let (prev_v, cur_v_all) = v_f64.split_at_mut(i);
            let cur_v = &mut cur_v_all[0];
            let cur_u = &mut v_u64[i];
            let pv_top = &prev_v[i - 1];
            if primes[i - 1] < pi {
                for k in 0..len {
                    acc[k] = pv_top[k];
                }
            } else {
                for k in 0..len {
                    let x = pv_top[k];
                    acc[k] = if x >= pi { x - pi } else { x };
                }
            }
            for j in (0..(i - 1)).rev() {
                let pm = p_mod[i][j];
                let pmp = p_mod_p[i][j];
                let pv = &prev_v[j];
                if primes[j] < pi {
                    for k in 0..len {
                        acc[k] = fma_mul_shoup(acc[k], pm, pmp, pi) + pv[k];
                    }
                } else {
                    for k in 0..len {
                        let vj = pv[k];
                        let vj_m = if vj >= pi { vj - pi } else { vj };
                        acc[k] = fma_mul_shoup(acc[k], pm, pmp, pi) + vj_m;
                    }
                }
            }
            for k in 0..len {
                let diff = fma_reduce_signed(ri[k] - acc[k], pi, ip);
                let vi = fma_fix_neg(fma_mul_shoup(diff, gi, gip, pi), pi);
                cur_v[k] = vi;
                cur_u[k] = f64_to_u64_52(vi);
            }
        }

        match full_words {
            0 => unsafe {
                crt_recombine_chunk::<K, W, 0>(
                    &v_u64, len, &pp, &p_tot, signed, top_half, rem_bits, rem_mask,
                    &mut carry, out_limbs, out_len, &mut bit_buf, &mut bit_cnt, &mut limb_idx,
                );
            },
            1 => unsafe {
                crt_recombine_chunk::<K, W, 1>(
                    &v_u64, len, &pp, &p_tot, signed, top_half, rem_bits, rem_mask,
                    &mut carry, out_limbs, out_len, &mut bit_buf, &mut bit_cnt, &mut limb_idx,
                );
            },
            2 => unsafe {
                crt_recombine_chunk::<K, W, 2>(
                    &v_u64, len, &pp, &p_tot, signed, top_half, rem_bits, rem_mask,
                    &mut carry, out_limbs, out_len, &mut bit_buf, &mut bit_cnt, &mut limb_idx,
                );
            },
            3 => unsafe {
                crt_recombine_chunk::<K, W, 3>(
                    &v_u64, len, &pp, &p_tot, signed, top_half, rem_bits, rem_mask,
                    &mut carry, out_limbs, out_len, &mut bit_buf, &mut bit_cnt, &mut limb_idx,
                );
            },
            4 => unsafe {
                crt_recombine_chunk::<K, W, 4>(
                    &v_u64, len, &pp, &p_tot, signed, top_half, rem_bits, rem_mask,
                    &mut carry, out_limbs, out_len, &mut bit_buf, &mut bit_cnt, &mut limb_idx,
                );
            },
            _ => {
                for k in 0..len {
                    let mut cv = [0u64; W];
                    cv[0] = v_u64[0][k];
                    for i in 1..K {
                        let mul = v_u64[i][k] as u128;
                        let max_w = (i * 53).div_ceil(64).min(W);
                        let mut cy = 0u128;
                        for w in 0..W {
                            if w < max_w {
                                let prod = (pp[i][w] as u128) * mul + (cv[w] as u128) + cy;
                                cv[w] = prod as u64;
                                cy = prod >> 64;
                            } else {
                                let s = (cv[w] as u128) + cy;
                                cv[w] = s as u64;
                                cy = s >> 64;
                            }
                        }
                    }
                    if signed && v_u64[K - 1][k] > top_half {
                        big_sub_assign(&mut cv, &p_tot);
                    }
                    big_add_signed(&mut cv, &carry);
                    for w in 0..full_words {
                        let word = cv[w];
                        if bit_cnt == 0 {
                            if limb_idx < out_len {
                                unsafe { *out_limbs.add(limb_idx) = word };
                            }
                            limb_idx += 1;
                        } else {
                            let combined = bit_buf | ((word as u128) << bit_cnt);
                            if limb_idx < out_len {
                                unsafe { *out_limbs.add(limb_idx) = combined as u64 };
                            }
                            limb_idx += 1;
                            bit_buf = (word as u128) >> (64 - bit_cnt);
                        }
                    }
                    if rem_bits > 0 {
                        let part = cv[full_words] & rem_mask;
                        bit_buf |= (part as u128) << bit_cnt;
                        bit_cnt += rem_bits;
                        if bit_cnt >= 64 {
                            if limb_idx < out_len {
                                unsafe { *out_limbs.add(limb_idx) = bit_buf as u64 };
                            }
                            limb_idx += 1;
                            bit_buf >>= 64;
                            bit_cnt -= 64;
                        }
                    }
                    big_ashr(&cv, &mut carry, b);
                }
            }
        }
        base += len;
    }

    let bit_pos = count * b;
    if bit_cnt > 0 && limb_idx < out_len {
        unsafe { *out_limbs.add(limb_idx) = bit_buf as u64 };
        limb_idx += 1;
    }
    if limb_idx < out_len {
        unsafe { std::ptr::write_bytes(out_limbs.add(limb_idx), 0, out_len - limb_idx) };
    }

    if !c.carry_limbs.is_null() {
        for w in 0..W {
            unsafe { *c.carry_limbs.add(w) = carry[w] };
        }
    } else if c.wrap_cyclic != 0 {
        fold_cyclic_carry(out_limbs, out_len, bit_pos, &carry);
    } else {
        let rem_out_bits = out_len.saturating_sub(bit_pos >> 6) * 64 + 64;
        let max_flush = rem_out_bits.min(W * 64);
        if max_flush > 0 && bit_pos < out_len * 64 {
            let width = (out_len * 64 - bit_pos).min(max_flush);
            write_bits_from_words(out_limbs, out_len, bit_pos, width, &carry);
        }
    }

    let mut dummy = [0u64; 3];
    unsafe { ref_check_n(out_limbs, c.out_limbs, &mut dummy, 0) }
}

unsafe fn ref_ntt_crt_one(
    out_limbs: *mut u64,
    residues: *const *const f64,
    cfg: *mut NttCrtCfg,
) -> u64 {
    let c = unsafe { &mut *cfg };
    let k_primes = c.k_primes as usize;
    let k_words = c.k_words as usize;
    debug_assert!(k_primes >= 1 && k_primes <= 18 && k_words >= 2 && k_words <= 18);

    match (k_primes, k_words) {
        (2, 2) => return unsafe { ntt_crt_fixed::<2, 2>(out_limbs, residues, cfg) },
        (2, 3) => return unsafe { ntt_crt_fixed::<2, 3>(out_limbs, residues, cfg) },
        (3, 3) => return unsafe { ntt_crt_fixed::<3, 3>(out_limbs, residues, cfg) },
        (3, 4) => return unsafe { ntt_crt_fixed::<3, 4>(out_limbs, residues, cfg) },
        (4, 4) => return unsafe { ntt_crt_fixed::<4, 4>(out_limbs, residues, cfg) },
        (4, 5) => return unsafe { ntt_crt_fixed::<4, 5>(out_limbs, residues, cfg) },
        (5, 4) => return unsafe { ntt_crt_fixed::<5, 4>(out_limbs, residues, cfg) },
        (5, 5) => return unsafe { ntt_crt_fixed::<5, 5>(out_limbs, residues, cfg) },
        (6, 5) => return unsafe { ntt_crt_fixed::<6, 5>(out_limbs, residues, cfg) },
        (6, 6) => return unsafe { ntt_crt_fixed::<6, 6>(out_limbs, residues, cfg) },
        (7, 6) => return unsafe { ntt_crt_fixed::<7, 6>(out_limbs, residues, cfg) },
        (8, 7) => return unsafe { ntt_crt_fixed::<8, 7>(out_limbs, residues, cfg) },
        (9, 8) => return unsafe { ntt_crt_fixed::<9, 8>(out_limbs, residues, cfg) },
        (10, 8) => return unsafe { ntt_crt_fixed::<10, 8>(out_limbs, residues, cfg) },
        (11, 9) => return unsafe { ntt_crt_fixed::<11, 9>(out_limbs, residues, cfg) },
        (12, 10) => return unsafe { ntt_crt_fixed::<12, 10>(out_limbs, residues, cfg) },
        _ => {}
    }

    let count = c.count as usize;
    let b = c.coeff_bits as usize;
    let out_len = c.out_limbs as usize;
    let primes = unsafe { std::slice::from_raw_parts(c.primes, k_primes) };
    let inv_primes = unsafe { std::slice::from_raw_parts(c.inv_primes, k_primes) };
    let garner_inv = unsafe { std::slice::from_raw_parts(c.garner_inv, k_primes) };
    let prefix_prods =
        unsafe { std::slice::from_raw_parts(c.prefix_prods, (k_primes + 1) * k_words) };
    let res_ptrs = unsafe { std::slice::from_raw_parts(residues, k_primes) };

    let mut p_mod = [[0.0f64; 18]; 18];
    let mut p_mod_p = [[0.0f64; 18]; 18];
    let mut garner_inv_p = [0.0f64; 18];
    for i in 1..k_primes {
        let pi = primes[i];
        let ip = inv_primes[i];
        garner_inv_p[i] = garner_inv[i] * ip;
        for j in 0..i {
            let pj = primes[j];
            let pm = if pj >= pi { pj - pi } else { pj };
            p_mod[i][j] = pm;
            p_mod_p[i][j] = pm * ip;
        }
    }
    let mut prod_active_w = [1usize; 18];
    for i in 1..k_primes {
        let sl = &prefix_prods[i * k_words..(i + 1) * k_words];
        let mut w = k_words;
        while w > 1 && sl[w - 1] == 0 {
            w -= 1;
        }
        prod_active_w[i] = w;
    }

    let mut carry = [0u64; 18];
    if !c.carry_limbs.is_null() {
        for w in 0..k_words {
            carry[w] = unsafe { *c.carry_limbs.add(w) };
        }
    }

    let mut coeff_val = [0u64; 18];
    let signed = c.signed != 0;
    let top_half = f64_to_u64_52(primes[k_primes - 1]) >> 1;
    let p_tot = &prefix_prods[(k_primes * k_words)..((k_primes + 1) * k_words)];
    let full_words = b >> 6;
    let rem_bits = b & 63;
    let rem_mask = if rem_bits == 0 { 0u64 } else { (1u64 << rem_bits) - 1 };

    let mut bit_buf: u128 = 0;
    let mut bit_cnt: usize = 0;
    let mut limb_idx: usize = 0;

    const CHUNK: usize = 32;
    let mut v_f64 = [[0.0f64; CHUNK]; 18];
    let mut v_u64 = [[0u64; CHUNK]; 18];

    let mut base = 0usize;
    while base < count {
        let len = (count - base).min(CHUNK);
        let r0 = unsafe { std::slice::from_raw_parts(res_ptrs[0].add(base), len) };
        for k in 0..len {
            let x = r0[k];
            v_f64[0][k] = x;
            v_u64[0][k] = f64_to_u64_52(x);
        }
        for i in 1..k_primes {
            let pi = primes[i];
            let ip = inv_primes[i];
            let gi = garner_inv[i];
            let gip = garner_inv_p[i];
            let ri = unsafe { std::slice::from_raw_parts(res_ptrs[i].add(base), len) };
            let mut acc = [0.0f64; CHUNK];
            for k in 0..len {
                let x = v_f64[i - 1][k];
                acc[k] = if x >= pi { x - pi } else { x };
            }
            for j in (0..(i - 1)).rev() {
                let pm = p_mod[i][j];
                let pmp = p_mod_p[i][j];
                let pv = &v_f64[j];
                if primes[j] < pi {
                    for k in 0..len {
                        acc[k] = fma_mul_shoup(acc[k], pm, pmp, pi) + pv[k];
                    }
                } else {
                    for k in 0..len {
                        let vj = pv[k];
                        let vj_m = if vj >= pi { vj - pi } else { vj };
                        acc[k] = fma_mul_shoup(acc[k], pm, pmp, pi) + vj_m;
                    }
                }
            }
            for k in 0..len {
                let diff = fma_reduce_signed(ri[k] - acc[k], pi, ip);
                let vi = fma_fix_neg(fma_mul_shoup(diff, gi, gip, pi), pi);
                v_f64[i][k] = vi;
                v_u64[i][k] = f64_to_u64_52(vi);
            }
        }
        for k in 0..len {
            coeff_val[0] = v_u64[0][k];
            for w in 1..k_words {
                coeff_val[w] = 0;
            }
            for i in 1..k_primes {
                let mul = v_u64[i][k] as u128;
                let prod_slice = &prefix_prods[(i * k_words)..((i + 1) * k_words)];
                let aw = prod_active_w[i];
                let mut cy = 0u128;
                for w in 0..aw {
                    let p = (prod_slice[w] as u128) * mul + (coeff_val[w] as u128) + cy;
                    coeff_val[w] = p as u64;
                    cy = p >> 64;
                }
                let mut w = aw;
                while cy != 0 && w < k_words {
                    let s = (coeff_val[w] as u128) + cy;
                    coeff_val[w] = s as u64;
                    cy = s >> 64;
                    w += 1;
                }
            }
            if signed && v_u64[k_primes - 1][k] > top_half {
                big_sub_assign(&mut coeff_val[..k_words], p_tot);
            }
            big_add_signed(&mut coeff_val[..k_words], &carry[..k_words]);

            for w in 0..full_words {
                let word = coeff_val[w];
                if bit_cnt == 0 {
                    if limb_idx < out_len {
                        unsafe { *out_limbs.add(limb_idx) = word };
                    }
                    limb_idx += 1;
                } else {
                    let combined = bit_buf | ((word as u128) << bit_cnt);
                    if limb_idx < out_len {
                        unsafe { *out_limbs.add(limb_idx) = combined as u64 };
                    }
                    limb_idx += 1;
                    bit_buf = (word as u128) >> (64 - bit_cnt);
                }
            }
            if rem_bits > 0 {
                let part = coeff_val[full_words] & rem_mask;
                bit_buf |= (part as u128) << bit_cnt;
                bit_cnt += rem_bits;
                if bit_cnt >= 64 {
                    if limb_idx < out_len {
                        unsafe { *out_limbs.add(limb_idx) = bit_buf as u64 };
                    }
                    limb_idx += 1;
                    bit_buf >>= 64;
                    bit_cnt -= 64;
                }
            }
            big_ashr(&coeff_val[..k_words], &mut carry[..k_words], b);
        }
        base += len;
    }

    let bit_pos = count * b;
    if bit_cnt > 0 && limb_idx < out_len {
        unsafe { *out_limbs.add(limb_idx) = bit_buf as u64 };
        limb_idx += 1;
    }
    if limb_idx < out_len {
        unsafe { std::ptr::write_bytes(out_limbs.add(limb_idx), 0, out_len - limb_idx) };
    }

    if !c.carry_limbs.is_null() {
        for w in 0..k_words {
            unsafe { *c.carry_limbs.add(w) = carry[w] };
        }
    } else if c.wrap_cyclic != 0 {
        fold_cyclic_carry(out_limbs, out_len, bit_pos, &carry[..k_words]);
    } else {
        let rem_out_bits = out_len.saturating_sub(bit_pos >> 6) * 64 + 64;
        let max_flush = rem_out_bits.min(k_words * 64);
        if max_flush > 0 && bit_pos < out_len * 64 {
            let width = (out_len * 64 - bit_pos).min(max_flush);
            write_bits_from_words(out_limbs, out_len, bit_pos, width, &carry[..k_words]);
        }
    }

    let mut dummy = [0u64; 3];
    unsafe { ref_check_n(out_limbs, c.out_limbs, &mut dummy, 0) }
}

#[inline]
fn write_bits_from_words(out_limbs: *mut u64, out_len: usize, bit_pos: usize, width: usize, src: &[u64]) {
    let mut written = 0usize;
    while written < width {
        let dst_bit = bit_pos + written;
        let dst_limb = dst_bit >> 6;
        if dst_limb >= out_len {
            break;
        }
        let dst_off = dst_bit & 63;
        let chunk = (width - written).min(64 - dst_off);
        let src_word = written >> 6;
        let src_off = (written & 63) as u32;
        let hi = if src_word + 1 < src.len() { src[src_word + 1] } else { 0 };
        let mut bits = hi.funnel_shr(src[src_word], src_off);
        if chunk < 64 {
            bits &= (1u64 << chunk) - 1;
        }
        unsafe {
            *out_limbs.add(dst_limb) |= bits << dst_off;
        }
        written += chunk;
    }
}

pub(crate) fn fold_cyclic_carry(out_limbs: *mut u64, out_len: usize, total_bits: usize, carry_words: &[u64]) {
    if out_len == 0 || total_bits == 0 {
        return;
    }
    let neg = (carry_words[carry_words.len() - 1] as i64) < 0;
    let mut mag = carry_words.to_vec();
    if neg {
        let mut b = 0u64;
        for w in &mut mag {
            let (d1, b1) = 0u64.overflowing_sub(*w);
            let (d2, b2) = d1.overflowing_sub(b);
            *w = d2;
            b = (b1 as u64) + (b2 as u64);
        }
    }
    if mag.iter().all(|&x| x == 0) {
        return;
    }

    let top_limb = (total_bits - 1) >> 6;
    let top_bits = total_bits - top_limb * 64;
    let top_mask = if top_bits == 64 { u64::MAX } else { (1u64 << top_bits) - 1 };

    if !neg {
        let mut c = 0u64;
        for i in 0..=top_limb.min(out_len - 1) {
            let addv = if i < mag.len() { mag[i] } else { 0 };
            let cur = unsafe { *out_limbs.add(i) };
            let (s1, c1) = cur.overflowing_add(addv);
            let (s2, c2) = s1.overflowing_add(c);
            if i == top_limb {
                unsafe { *out_limbs.add(i) = s2 & top_mask };
                c = if top_bits == 64 {
                    (c1 as u64) + (c2 as u64)
                } else {
                    (s2 >> top_bits) + (((c1 as u64) + (c2 as u64)) << (64 - top_bits))
                };
            } else {
                unsafe { *out_limbs.add(i) = s2 };
                c = (c1 as u64) + (c2 as u64);
            }
        }
        while c > 0 {
            let mut cc = c;
            c = 0;
            for i in 0..=top_limb.min(out_len - 1) {
                let cur = unsafe { *out_limbs.add(i) };
                let (s, ov) = cur.overflowing_add(cc);
                if i == top_limb {
                    let extra = if top_bits == 64 { ov as u64 } else { s >> top_bits };
                    unsafe { *out_limbs.add(i) = s & top_mask };
                    c = extra;
                } else {
                    unsafe { *out_limbs.add(i) = s };
                    cc = ov as u64;
                    if cc == 0 {
                        break;
                    }
                }
            }
        }
    } else {
        let mut b = 0u64;
        for i in 0..=top_limb.min(out_len - 1) {
            let subv = if i < mag.len() { mag[i] } else { 0 };
            let cur = unsafe { *out_limbs.add(i) };
            let (d1, b1) = cur.overflowing_sub(subv);
            let (d2, b2) = d1.overflowing_sub(b);
            if i == top_limb {
                let under = ((b1 as u64) + (b2 as u64) > 0) || (top_bits < 64 && (d2 >> top_bits) != 0);
                unsafe { *out_limbs.add(i) = d2 & top_mask };
                b = under as u64;
            } else {
                unsafe { *out_limbs.add(i) = d2 };
                b = (b1 as u64) + (b2 as u64);
            }
        }
        if b > 0 {
            // Borrowed below 0 modulo 2^L - 1 -> subtract 1 more!
            let mut bb = 1u64;
            for i in 0..=top_limb.min(out_len - 1) {
                let cur = unsafe { *out_limbs.add(i) };
                let (d, un) = cur.overflowing_sub(bb);
                unsafe { *out_limbs.add(i) = if i == top_limb { d & top_mask } else { d } };
                bb = un as u64;
                if bb == 0 {
                    break;
                }
            }
        }
    }

    // Canonicalize 2^L - 1 -> 0 so output is strictly in [0, 2^L - 1).
    if top_limb < out_len {
        let mut all_ones = true;
        for i in 0..=top_limb {
            let expected = if i == top_limb { top_mask } else { u64::MAX };
            if unsafe { *out_limbs.add(i) } != expected {
                all_ones = false;
                break;
            }
        }
        if all_ones {
            for i in 0..=top_limb {
                unsafe { *out_limbs.add(i) = 0 };
            }
        }
    }
}

// ============================================================================
// Family 4: Reference Movement Kernels (2), Strided & 50-Bit Packed Gather/Scatter
// ============================================================================

#[inline(always)]
pub fn pack_8_residues_50bit(src: &[f64; 8], dst: &mut [u8; 50]) {
    let r0 = f64_to_u64_52(src[0]);
    let r1 = f64_to_u64_52(src[1]);
    let r2 = f64_to_u64_52(src[2]);
    let r3 = f64_to_u64_52(src[3]);
    let r4 = f64_to_u64_52(src[4]);
    let r5 = f64_to_u64_52(src[5]);
    let r6 = f64_to_u64_52(src[6]);
    let r7 = f64_to_u64_52(src[7]);
    debug_assert!(
        r0 < (1u64 << 50)
            && r1 < (1u64 << 50)
            && r2 < (1u64 << 50)
            && r3 < (1u64 << 50)
            && r4 < (1u64 << 50)
            && r5 < (1u64 << 50)
            && r6 < (1u64 << 50)
            && r7 < (1u64 << 50)
    );
    let w0 = r0 | (r1 << 50);
    let w1 = (r1 >> 14) | (r2 << 36);
    let w2 = (r2 >> 28) | (r3 << 22);
    let w3 = (r3 >> 42) | (r4 << 8) | (r5 << 58);
    let w4 = (r5 >> 6) | (r6 << 44);
    let w5 = (r6 >> 20) | (r7 << 30);
    let w6 = (r7 >> 34) as u16;
    dst[0..8].copy_from_slice(&w0.to_le_bytes());
    dst[8..16].copy_from_slice(&w1.to_le_bytes());
    dst[16..24].copy_from_slice(&w2.to_le_bytes());
    dst[24..32].copy_from_slice(&w3.to_le_bytes());
    dst[32..40].copy_from_slice(&w4.to_le_bytes());
    dst[40..48].copy_from_slice(&w5.to_le_bytes());
    dst[48..50].copy_from_slice(&w6.to_le_bytes());
}

#[inline(always)]
pub fn unpack_8_residues_50bit(src: &[u8; 50], dst: &mut [f64; 8]) {
    const M: u64 = (1u64 << 50) - 1;
    let w0 = u64::from_le_bytes(src[0..8].try_into().unwrap());
    let w1 = u64::from_le_bytes(src[8..16].try_into().unwrap());
    let w2 = u64::from_le_bytes(src[16..24].try_into().unwrap());
    let w3 = u64::from_le_bytes(src[24..32].try_into().unwrap());
    let w4 = u64::from_le_bytes(src[32..40].try_into().unwrap());
    let w5 = u64::from_le_bytes(src[40..48].try_into().unwrap());
    let w6 = u16::from_le_bytes(src[48..50].try_into().unwrap()) as u64;
    dst[0] = u64_52_to_f64(w0 & M);
    dst[1] = u64_52_to_f64(((w0 >> 50) | (w1 << 14)) & M);
    dst[2] = u64_52_to_f64(((w1 >> 36) | (w2 << 28)) & M);
    dst[3] = u64_52_to_f64(((w2 >> 22) | (w3 << 42)) & M);
    dst[4] = u64_52_to_f64((w3 >> 8) & M);
    dst[5] = u64_52_to_f64(((w3 >> 58) | (w4 << 6)) & M);
    dst[6] = u64_52_to_f64(((w4 >> 44) | (w5 << 20)) & M);
    dst[7] = u64_52_to_f64(((w5 >> 30) | (w6 << 34)) & M);
}

pub unsafe extern "C" fn ref_gather(tile_dst: *mut f64, outer_src: *const u8, cfg: *const MoveCfg) {
    let c = unsafe { *cfg };
    let rows = c.rows as usize;
    let cols = c.cols as usize;
    let stride = c.outer_stride_bytes as usize;

    if c.packed == 0 {
        for r in 0..rows {
            let src_row = unsafe { outer_src.add(r * stride) as *const f64 };
            let dst_row = unsafe { tile_dst.add(r * cols) };
            unsafe { std::ptr::copy_nonoverlapping(src_row, dst_row, cols) };
        }
    } else {
        debug_assert!(cols % 8 == 0);
        let blocks = cols / 8;
        for r in 0..rows {
            let row_ptr = unsafe { outer_src.add(r * stride) };
            let dst_row = unsafe { tile_dst.add(r * cols) };
            for b in 0..blocks {
                let blk_bytes: &[u8; 50] =
                    unsafe { &*(row_ptr.add(b * 50) as *const [u8; 50]) };
                let dst_blk: &mut [f64; 8] =
                    unsafe { &mut *(dst_row.add(b * 8) as *mut [f64; 8]) };
                unpack_8_residues_50bit(blk_bytes, dst_blk);
            }
        }
    }
}

pub unsafe extern "C" fn ref_scatter(outer_dst: *mut u8, tile_src: *const f64, cfg: *const MoveCfg) {
    let c = unsafe { *cfg };
    let rows = c.rows as usize;
    let cols = c.cols as usize;
    let stride = c.outer_stride_bytes as usize;

    if (c.packed & 1) == 0 {
        let src_stride_bytes = if c.src_stride_bytes != 0 {
            c.src_stride_bytes as usize
        } else {
            cols * 8
        };
        let src_u8 = tile_src as *const u8;
        for r in 0..rows {
            let src_row = unsafe { src_u8.add(r * src_stride_bytes) as *const f64 };
            let dst_row = unsafe { outer_dst.add(r * stride) as *mut f64 };
            unsafe { std::ptr::copy_nonoverlapping(src_row, dst_row, cols) };
        }
    } else {
        debug_assert!(cols % 8 == 0);
        let blocks = cols / 8;
        for r in 0..rows {
            let src_row = unsafe { tile_src.add(r * cols) };
            let row_ptr = unsafe { outer_dst.add(r * stride) };
            for b in 0..blocks {
                let src_blk: &[f64; 8] =
                    unsafe { &*(src_row.add(b * 8) as *const [f64; 8]) };
                let dst_blk: &mut [u8; 50] =
                    unsafe { &mut *(row_ptr.add(b * 50) as *mut [u8; 50]) };
                pack_8_residues_50bit(src_blk, dst_blk);
            }
        }
    }
}

// ============================================================================
// Family 5: Reference Digits and Check-Word Kernels (2)
// ============================================================================

pub const POW10_19_MOD_W0: u64 = (10_000_000_000_000_000_000u128 % (MOD_W0 as u128)) as u64;

const DEC_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline(always)]
unsafe fn write_pair(dst: *mut u8, off: usize, v: usize) {
    unsafe {
        *dst.add(off) = DEC_PAIRS[2 * v];
        *dst.add(off + 1) = DEC_PAIRS[2 * v + 1];
    }
}

pub unsafe extern "C" fn ref_to_digits(
    out_buf: *mut u8,
    words_19dig: *const u64,
    n_words: u64,
    format_text: u64,
) -> u64 {
    let n = n_words as usize;
    let mut w0 = 0u64;
    if format_text != 0 {
        for i in 0..n {
            let val = unsafe { *words_19dig.add(i) };
            debug_assert!(val < 10_000_000_000_000_000_000);
            let v_mod = mod61_reduce(val as u128);
            w0 = mod61_add(mod61_mul(w0, POW10_19_MOD_W0), v_mod);

            let dst = unsafe { out_buf.add(i * 19) };
            let hi = (val / 10_000_000_000) as u32; // 9 digits
            let lo = val % 10_000_000_000; // 10 digits
            let mid = (lo / 100_000) as u32; // 5 digits
            let bot = (lo % 100_000) as u32; // 5 digits

            let d0 = (hi / 100_000_000) as u8;
            let hi8 = hi % 100_000_000;
            let hi_a = hi8 / 10_000;
            let hi_b = hi8 % 10_000;
            unsafe {
                *dst = b'0' + d0;
                write_pair(dst, 1, (hi_a / 100) as usize);
                write_pair(dst, 3, (hi_a % 100) as usize);
                write_pair(dst, 5, (hi_b / 100) as usize);
                write_pair(dst, 7, (hi_b % 100) as usize);

                let m0 = (mid / 10_000) as u8;
                let m4 = mid % 10_000;
                *dst.add(9) = b'0' + m0;
                write_pair(dst, 10, (m4 / 100) as usize);
                write_pair(dst, 12, (m4 % 100) as usize);

                let b0 = (bot / 10_000) as u8;
                let b4 = bot % 10_000;
                *dst.add(14) = b'0' + b0;
                write_pair(dst, 15, (b4 / 100) as usize);
                write_pair(dst, 17, (b4 % 100) as usize);
            }
        }
    } else {
        for i in 0..n {
            let val = unsafe { *words_19dig.add(i) };
            debug_assert!(val < 10_000_000_000_000_000_000);
            let v_mod = mod61_reduce(val as u128);
            w0 = mod61_add(mod61_mul(w0, POW10_19_MOD_W0), v_mod);
            let bytes = val.to_le_bytes();
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.add(i * 8), 8) };
        }
    }
    w0
}

pub unsafe extern "C" fn ref_check_n(
    limbs: *const u64,
    n: u64,
    out_words: *mut [u64; 3],
    all_three: u64,
) -> u64 {
    let len = n as usize;
    let sl = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(limbs, len) }
    };

    // Accumulate 20 limbs at a time in 4 parallel `u128` chains (`2^(20*64) = 2^1280 == 2^60`
    // mod `2^61 - 1`, total `< 2^124 << 2^128`), breaking the serial carry latency across 20 limbs.
    let mut w0 = 0u64;
    let rem20 = len % 20;
    for ch in sl[rem20..].chunks_exact(20).rev() {
        let s0 = ((ch[16] as u128) << 48)
            + ((ch[12] as u128) << 36)
            + ((ch[8] as u128) << 24)
            + ((ch[4] as u128) << 12)
            + (ch[0] as u128);
        let s1 = ((ch[17] as u128) << 48)
            + ((ch[13] as u128) << 36)
            + ((ch[9] as u128) << 24)
            + ((ch[5] as u128) << 12)
            + (ch[1] as u128);
        let s2 = ((ch[18] as u128) << 48)
            + ((ch[14] as u128) << 36)
            + ((ch[10] as u128) << 24)
            + ((ch[6] as u128) << 12)
            + (ch[2] as u128);
        let s3 = ((ch[19] as u128) << 48)
            + ((ch[15] as u128) << 36)
            + ((ch[11] as u128) << 24)
            + ((ch[7] as u128) << 12)
            + (ch[3] as u128);
        let block = s0 + (s1 << 3) + (s2 << 6) + (s3 << 9);
        w0 = mod61_reduce(((w0 as u128) << 60) + block);
    }
    if rem20 > 0 {
        let mut acc = w0 as u128;
        for &limb in sl[..rem20].iter().rev() {
            acc = (acc << 3) + (limb as u128);
        }
        w0 = mod61_reduce(acc);
    }

    if all_three == 0 {
        if !out_words.is_null() {
            unsafe { (*out_words)[0] = w0 };
        }
        return w0;
    }

    #[inline(never)]
    fn check_loc_prime(sl: &[u64], prime: u64) -> u64 {
        let p = prime as f64;
        let inv_p = 1.0 / p;
        let two32 = ((1u64 << 32) % prime) as f64;
        let two64 = ((1u128 << 64) % (prime as u128)) as f64;
        let two768 = mod_pow_u64(two64 as u64, 12, prime) as f64;
        let two768_p = two768 * inv_p;

        // Accumulate 12 independent parallel lanes (3x 4-wide / 6x 2-wide vectors) for low-32
        // and high-32 limb halves separately so FMA latency is completely hidden with zero spills.
        let mut alo = [0.0f64; 12];
        let mut ahi = [0.0f64; 12];
        let rem12 = sl.len() % 12;
        for ch in sl[rem12..].chunks_exact(12).rev() {
            let mut lo = [0.0f64; 12];
            let mut hi = [0.0f64; 12];
            for k in 0..12 {
                let limb = ch[11 - k];
                lo[k] = u64_52_to_f64(limb & 0xFFFF_FFFF);
                hi[k] = u64_52_to_f64(limb >> 32);
            }
            for k in 0..12 {
                alo[k] = fma_mul_shoup(alo[k], two768, two768_p, p) + lo[k];
                ahi[k] = fma_mul_shoup(ahi[k], two768, two768_p, p) + hi[k];
            }
        }
        let mut acc = 0.0f64;
        for k in 0..12 {
            let clo = fma_canon(alo[k], p, inv_p);
            let chi = fma_canon(ahi[k], p, inv_p);
            let lane = fma_add_mod(clo, fma_mul_mod(chi, two32, p, inv_p), p);
            acc = if k == 0 {
                lane
            } else {
                fma_add_mod(fma_mul_mod(acc, two64, p, inv_p), lane, p)
            };
        }
        for &limb in sl[..rem12].iter().rev() {
            let lo = u64_52_to_f64(limb & 0xFFFF_FFFF);
            let hi = u64_52_to_f64(limb >> 32);
            let v = fma_add_mod(lo, fma_mul_mod(hi, two32, p, inv_p), p);
            acc = fma_add_mod(fma_mul_mod(acc, two64, p, inv_p), v, p);
        }
        f64_to_u64_52(acc)
    }

    let w1 = check_loc_prime(sl, PRIME_LOC1);
    let w2 = check_loc_prime(sl, PRIME_LOC2);
    if !out_words.is_null() {
        unsafe { *out_words = [w0, w1, w2] };
    }
    w0
}

// ============================================================================
// Startup Self-Test Against Reference (Section 7 & Section 11)
// ============================================================================

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

pub fn build_fft_tables(n_complex: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    build_fft_tables_in(n_complex, std::alloc::Global)
}

#[allow(clippy::type_complexity)]
pub fn build_fft_tables_in<A: std::alloc::Allocator + Copy>(
    n_complex: usize,
    alloc: A,
) -> (Vec<f64, A>, Vec<f64, A>, Vec<f64, A>, Vec<f64, A>) {
    debug_assert!(n_complex.is_power_of_two());
    let mut weights = Vec::with_capacity_in(2 * n_complex, alloc);
    weights.resize(2 * n_complex, 0.0f64);
    let mut inv_weights = Vec::with_capacity_in(2 * n_complex, alloc);
    inv_weights.resize(2 * n_complex, 0.0f64);
    let step_w = std::f64::consts::PI / (2.0 * (n_complex as f64));
    for j in 0..n_complex {
        let ang = (j as f64) * step_w;
        let (s, c) = ang.sin_cos();
        weights[2 * j] = c;
        weights[2 * j + 1] = s;
        inv_weights[2 * j] = c;
        inv_weights[2 * j + 1] = -s;
    }

    let mut tw = Vec::with_capacity_in(2 * n_complex, alloc);
    tw.resize(2 * n_complex, 0.0f64);
    let mut inv_tw = Vec::with_capacity_in(2 * n_complex, alloc);
    inv_tw.resize(2 * n_complex, 0.0f64);
    let mut b_blocks = 1usize;
    let mut s_bits = 0u32;
    while b_blocks < n_complex {
        let idx_scale = (2 * n_complex) / b_blocks;
        for j in 0..b_blocks {
            let br = if s_bits == 0 {
                0
            } else {
                j.reverse_bits() >> (usize::BITS - s_bits)
            };
            let idx = br * idx_scale;
            let (cos_v, sin_v) = if idx < n_complex {
                (weights[2 * idx], -weights[2 * idx + 1])
            } else if idx == n_complex {
                (0.0, -1.0)
            } else {
                let m = idx - n_complex;
                (-weights[2 * m + 1], -weights[2 * m])
            };
            tw[2 * (b_blocks + j)] = cos_v;
            tw[2 * (b_blocks + j) + 1] = sin_v;
            inv_tw[2 * (b_blocks + j)] = cos_v;
            inv_tw[2 * (b_blocks + j) + 1] = -sin_v;
        }
        b_blocks <<= 1;
        s_bits += 1;
    }
    (weights, inv_weights, tw, inv_tw)
}

pub fn mod_pow_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    let m128 = m as u128;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = (((res as u128) * (base as u128)) % m128) as u64;
        }
        base = (((base as u128) * (base as u128)) % m128) as u64;
        exp >>= 1;
    }
    res
}

pub fn primitive_root_ntt(p: u64) -> u64 {
    // Factor p - 1 = c * 2^t where c < 1024 for all primes < 2^50 with t >= 40.
    let phi = p - 1;
    let tz = phi.trailing_zeros();
    let mut c = phi >> tz;
    let mut factors = vec![2u64];
    let mut d = 3u64;
    while d * d <= c {
        if c % d == 0 {
            factors.push(d);
            while c % d == 0 {
                c /= d;
            }
        }
        d += 2;
    }
    if c > 1 {
        factors.push(c);
    }
    let mut g = 2u64;
    loop {
        if factors.iter().all(|&f| mod_pow_u64(g, phi / f, p) != 1) {
            return g;
        }
        g += 1;
    }
}

pub fn build_ntt_tables(p: u64, n: usize, negacyclic: bool) -> (Vec<f64>, Vec<f64>) {
    build_ntt_tables_in(p, n, negacyclic, std::alloc::Global)
}

pub fn build_ntt_tables_in<A: std::alloc::Allocator + Copy>(
    p: u64,
    n: usize,
    negacyclic: bool,
    alloc: A,
) -> (Vec<f64, A>, Vec<f64, A>) {
    debug_assert!(n.is_power_of_two());
    let g = primitive_root_ntt(p);
    let len = n.max(1);
    let mut tw = Vec::with_capacity_in(len, alloc);
    tw.resize(len, 0.0f64);
    let mut inv_tw = Vec::with_capacity_in(len, alloc);
    inv_tw.resize(len, 0.0f64);
    if n <= 1 {
        return (tw, inv_tw);
    }
    let two_n = (2 * n) as u64;
    debug_assert_eq!((p - 1) % two_n, 0);
    let omega_2n = mod_pow_u64(g, (p - 1) / two_n, p);
    let omega_2n_inv = mod_pow_u64(omega_2n, p - 2, p);

    let p_f = p as f64;
    let inv_p_f = 1.0 / p_f;
    let log_n = n.ilog2() as usize;
    let mut pow2_fwd = [0.0f64; 64];
    let mut pow2_inv = [0.0f64; 64];
    pow2_fwd[0] = omega_2n as f64;
    pow2_inv[0] = omega_2n_inv as f64;
    for t in 1..log_n {
        pow2_fwd[t] = fma_mul_mod(pow2_fwd[t - 1], pow2_fwd[t - 1], p_f, inv_p_f);
        pow2_inv[t] = fma_mul_mod(pow2_inv[t - 1], pow2_inv[t - 1], p_f, inv_p_f);
    }

    for s_bits in 0..log_n {
        let b_blocks = 1usize << s_bits;
        let step_shift = log_n - 1 - s_bits;
        tw[b_blocks] = if negacyclic { pow2_fwd[step_shift] } else { 1.0 };
        inv_tw[b_blocks] = if negacyclic { pow2_inv[step_shift] } else { 1.0 };

        for q in 0..s_bits {
            let m_sub = 1usize << q;
            let mf = pow2_fwd[log_n - 1 - q];
            let mi = pow2_inv[log_n - 1 - q];
            for k in 0..m_sub {
                let src_f = tw[b_blocks + k];
                let src_i = inv_tw[b_blocks + k];
                tw[b_blocks + m_sub + k] = fma_mul_mod(src_f, mf, p_f, inv_p_f);
                inv_tw[b_blocks + m_sub + k] = fma_mul_mod(src_i, mi, p_f, inv_p_f);
            }
        }
    }
    (tw, inv_tw)
}

/// Tests the kernels of `bound` against their references, the FFT family as one, and returns those
/// that agree. The start waits for this, and no test needs the result of another: the two longest,
/// that of the FFT family and that of `ntt_inv`, run beside the others.
fn selftest_kernels(bound: u32, cand: &KernelTable, reference: &KernelTable) -> u32 {
    const FFT: u32 = 0b111111 << 6;
    const NTT_INV: usize = 14;
    let agrees = |idx: usize| {
        (bound & (1 << idx)) != 0 && selftest_single_kernel(idx, cand, reference)
    };
    std::thread::scope(|s| {
        let fft = s.spawn(|| (bound & FFT) == FFT && selftest_fft_chain(cand, reference));
        let inv = s.spawn(|| agrees(NTT_INV));
        let mut agreed = 0u32;
        for idx in (0..6).chain(12..NTT_INV).chain(NTT_INV + 1..24) {
            agreed |= u32::from(agrees(idx)) << idx;
        }
        agreed |= u32::from(inv.join().unwrap()) << NTT_INV;
        if fft.join().unwrap() {
            agreed |= FFT;
        }
        agreed
    })
}

fn selftest_fft_chain(cand: &KernelTable, reference: &KernelTable) -> bool {
    let mut rng = XorShift64(0x5A17_BEEF_CAFE_1234);
    for &(n_complex, coeff_bits, a_num, b_num, den) in &[
        (8usize, 16u64, 1u64, 1u64, 2u64),
        (8, 24, 1, 1, 2),
        (16, 16, 1, 1, 2),
        (32, 16, 1, 1, 2),
        (64, 16, 1, 1, 2),
        (64, 18, 9, 5, 8),
        (64, 18, 29, 1, 16),
        (64, 22, 1, 1, 2),
        (64, 24, 1, 1, 2),
        (256, 18, 1, 1, 2),
        (256, 20, 9, 5, 8),
        (256, 20, 29, 1, 16),
        (512, 16, 1, 1, 2),
        (2048, 14, 1, 1, 2),
    ] {
        let (w, iw, tw, itw) = build_fft_tables(n_complex);
        let a_limbs = (((n_complex as u64) * coeff_bits * a_num) / (64 * den)).max(1) as usize;
        let b_limbs = (((n_complex as u64) * coeff_bits * b_num) / (64 * den)).max(1) as usize;
        let full_direct_limbs = (((n_complex as u64) * coeff_bits) >> 5) as usize + 4;
        let out_limbs = (a_limbs + b_limbs + 2).max(if a_num == 1 && b_num == 1 {
            full_direct_limbs
        } else {
            0
        });
        let mut a = vec![0u64; a_limbs];
        let mut b = vec![0u64; b_limbs];
        let mut a2 = vec![0u64; a_limbs];
        let mut b2 = vec![0u64; b_limbs];
        for i in 0..a_limbs {
            a[i] = rng.next() | (1u64 << 62);
            a2[i] = rng.next() >> 3;
        }
        for i in 0..b_limbs {
            b[i] = rng.next() | (1u64 << 62);
            b2[i] = rng.next() >> 3;
        }
        let scfg_a = FftSplitCfg {
            in_limbs: a_limbs as u64,
            n_complex: n_complex as u64,
            coeff_bits,
        };
        let scfg_b = FftSplitCfg {
            in_limbs: b_limbs as u64,
            n_complex: n_complex as u64,
            coeff_bits,
        };

        let run_chain = |kt: &KernelTable, mode: u8, l1_sub_n: u64| -> (Vec<u64>, u64, f64) {
            let mut fa = vec![0.0f64; 2 * n_complex];
            let mut fb = vec![0.0f64; 2 * n_complex];
            let mut fc = vec![0.0f64; 2 * n_complex];
            let mut out = vec![0u64; out_limbs];
            let mut ccfg = FftCarryCfg {
                out_limbs: out_limbs as u64,
                n_complex: n_complex as u64,
                coeff_bits,
                top_carry: 0,
                max_err: 0.0,
                check_word: 0,
            };
            unsafe {
                (kt.fft_split)(fa.as_mut_ptr(), a.as_ptr(), w.as_ptr(), &scfg_a);
                (kt.fft_split)(fb.as_mut_ptr(), b.as_ptr(), w.as_ptr(), &scfg_b);
                (kt.fft_fwd)(fa.as_mut_ptr(), tw.as_ptr(), n_complex as u64, l1_sub_n);
                (kt.fft_fwd)(fb.as_mut_ptr(), tw.as_ptr(), n_complex as u64, l1_sub_n);
                if mode > 0 {
                    let mut fa2 = vec![0.0f64; 2 * n_complex];
                    let mut fb2 = vec![0.0f64; 2 * n_complex];
                    (kt.fft_split)(fa2.as_mut_ptr(), a2.as_ptr(), w.as_ptr(), &scfg_a);
                    (kt.fft_split)(fb2.as_mut_ptr(), b2.as_ptr(), w.as_ptr(), &scfg_b);
                    (kt.fft_fwd)(fa2.as_mut_ptr(), tw.as_ptr(), n_complex as u64, l1_sub_n);
                    (kt.fft_fwd)(fb2.as_mut_ptr(), tw.as_ptr(), n_complex as u64, l1_sub_n);
                    let ptrs = [fa.as_ptr(), fb.as_ptr(), fa2.as_ptr(), fb2.as_ptr()];
                    let sub_second = u64::from(mode == 2);
                    (kt.fft_pmuladd)(fc.as_mut_ptr(), &ptrs, n_complex as u64, sub_second);
                } else {
                    (kt.fft_pmul)(fc.as_mut_ptr(), fa.as_ptr(), fb.as_ptr(), n_complex as u64);
                }
                (kt.fft_inv)(fc.as_mut_ptr(), itw.as_ptr(), n_complex as u64, l1_sub_n);
                (kt.fft_carry)(out.as_mut_ptr(), fc.as_ptr(), iw.as_ptr(), &mut ccfg);
            }
            (out, ccfg.check_word, ccfg.max_err)
        };

        for mode in [0u8, 1, 2] {
            // The digits are exact, whatever the blocks, so the reference runs once.
            let (o_r, w_r, _) = run_chain(reference, mode, u64::MAX);
            for &l1_sub_n in &[u64::MAX, 64, 128, 256, 512, 1024] {
                let (o_c, w_c, e_c) = run_chain(cand, mode, l1_sub_n);
                if o_c != o_r || w_c != w_r || !(e_c < 0.25) {
                    return false;
                }
            }
        }
    }
    true
}

fn selftest_single_kernel(idx: usize, cand: &KernelTable, reference: &KernelTable) -> bool {
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15 ^ (idx as u64));
    match idx {
        0 => {
            for &n in &[0usize, 1, 3, 8, 17, 64, 67] {
                let a: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                let b: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                let mut dc = vec![0u64; n];
                let mut dr = vec![0u64; n];
                let cc = unsafe { (cand.add_n)(dc.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n as u64) };
                let cr = unsafe { (reference.add_n)(dr.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n as u64) };
                if dc != dr || cc != cr {
                    return false;
                }
            }
            true
        }
        1 => {
            for &n in &[0usize, 1, 3, 8, 17, 64, 67] {
                let a: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                let b: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                let mut dc = vec![0u64; n];
                let mut dr = vec![0u64; n];
                let cc = unsafe { (cand.sub_n)(dc.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n as u64) };
                let cr = unsafe { (reference.sub_n)(dr.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n as u64) };
                if dc != dr || cc != cr {
                    return false;
                }
            }
            true
        }
        2 => {
            for &n in &[0usize, 1, 4, 8, 19, 65] {
                let a: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                let m = rng.next();
                let mut dc = vec![0u64; n];
                let mut dr = vec![0u64; n];
                let cc = unsafe { (cand.mul_1)(dc.as_mut_ptr(), a.as_ptr(), n as u64, m) };
                let cr = unsafe { (reference.mul_1)(dr.as_mut_ptr(), a.as_ptr(), n as u64, m) };
                if dc != dr || cc != cr {
                    return false;
                }
            }
            true
        }
        3 => {
            for &n in &[0usize, 1, 4, 8, 19, 65] {
                let a: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                let init: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                let m = rng.next();
                let mut dc = init.clone();
                let mut dr = init;
                let cc = unsafe { (cand.addmul_1)(dc.as_mut_ptr(), a.as_ptr(), n as u64, m) };
                let cr = unsafe { (reference.addmul_1)(dr.as_mut_ptr(), a.as_ptr(), n as u64, m) };
                if dc != dr || cc != cr {
                    return false;
                }
            }
            true
        }
        4 => {
            // A kernel may have code of its own for each short length and for each place a long
            // row enters its loop: every length up to 24 limbs, then some long shapes.
            let mut shapes: Vec<(usize, usize)> = (1..=24usize).map(|na| (na, na.min(1 + na % 4))).collect();
            shapes.extend_from_slice(&[
                (8, 8),
                (17, 9),
                (33, 19),
                (45, 44),
                (64, 64),
                (65, 65),
                (70, 61),
                (96, 80),
                (130, 65),
                (140, 20),
                (160, 72),
                (140, 135),
            ]);
            for &(na, nb) in &shapes {
                let ones = na % 5 == 0;
                let a: Vec<u64> = (0..na).map(|_| if ones { u64::MAX } else { rng.next() }).collect();
                let b: Vec<u64> = (0..nb).map(|_| if ones { u64::MAX } else { rng.next() }).collect();
                let mut dc = vec![0u64; na + nb];
                let mut dr = vec![0u64; na + nb];
                for rows_max in [u64::MAX, 16, 8, 0] {
                    let lens = [na as u64, nb as u64, rows_max];
                    unsafe {
                        (cand.mul_base)(dc.as_mut_ptr(), a.as_ptr(), b.as_ptr(), &lens);
                        (reference.mul_base)(dr.as_mut_ptr(), a.as_ptr(), b.as_ptr(), &lens);
                    }
                    if dc != dr {
                        return false;
                    }
                }
            }
            true
        }
        5 => {
            for &n in &[1usize, 2, 4, 8, 12, 17, 33, 64, 68, 96, 135, 195] {
                let ones = n == 96;
                let a: Vec<u64> = (0..n).map(|_| if ones { u64::MAX } else { rng.next() }).collect();
                let mut dc = vec![0u64; 2 * n];
                let mut dr = vec![0u64; 2 * n];
                for rows_max in [u64::MAX, 16, 8, 0] {
                    unsafe {
                        (cand.sqr_base)(dc.as_mut_ptr(), a.as_ptr(), n as u64, rows_max);
                        (reference.sqr_base)(dr.as_mut_ptr(), a.as_ptr(), n as u64, rows_max);
                    }
                    if dc != dr {
                        return false;
                    }
                }
            }
            true
        }
        12 => {
            let p = PRIME_LOC1;
            let pr = NttPrime::new(p, 1);
            let limbs: Vec<u64> = (0..320).map(|_| rng.next()).collect();
            let count = 43usize; // 32 + 8 + 3
            for &b in &[27u64, 50, 60, 96, 124, 156, 188, 204, 300, 385, 413] {
                let cfg = NttSplitCfg {
                    in_limbs: limbs.len() as u64,
                    start_coeff: 3,
                    count: count as u64,
                    coeff_bits: b,
                    col_stride: 0,
                    cols_per_row: 0,
                    p: pr.p,
                    inv_p: pr.inv_p,
                    mode: NTT_SPLIT_MODE_DIRECT,
                };
                let mut dc = vec![0.0f64; count];
                let mut dr = vec![0.0f64; count];
                unsafe {
                    (cand.ntt_split)(dc.as_mut_ptr(), limbs.as_ptr(), &cfg);
                    (reference.ntt_split)(dr.as_mut_ptr(), limbs.as_ptr(), &cfg);
                }
                if dc != dr {
                    return false;
                }
            }
            // Strided 2D extraction + planar extract + planar Horner reduction (explicit mode).
            let cfg_2d = NttSplitCfg {
                in_limbs: limbs.len() as u64,
                start_coeff: 2,
                count: 32,
                coeff_bits: 75,
                col_stride: 12,
                cols_per_row: 8,
                p: pr.p,
                inv_p: pr.inv_p,
                mode: NTT_SPLIT_MODE_DIRECT,
            };
            let mut dc_2d = vec![0.0f64; 32];
            let mut dr_2d = vec![0.0f64; 32];
            unsafe {
                (cand.ntt_split)(dc_2d.as_mut_ptr(), limbs.as_ptr(), &cfg_2d);
                (reference.ntt_split)(dr_2d.as_mut_ptr(), limbs.as_ptr(), &cfg_2d);
            }
            if dc_2d != dr_2d {
                return false;
            }
            let big_limbs: Vec<u64> = (0..3800).map(|_| rng.next()).collect();
            // Rows of 64, as a tile takes them, with the end of the input inside the last.
            for &b in &[30u64, 46, 60, 90, 124, 156, 188, 204, 216, 413] {
                for mode in [NTT_SPLIT_MODE_DIRECT, NTT_SPLIT_MODE_EXTRACT_PLANAR] {
                    let cfg = NttSplitCfg {
                        in_limbs: 552 * b / 64,
                        start_coeff: 0,
                        count: 192,
                        coeff_bits: b,
                        col_stride: 256,
                        cols_per_row: 64,
                        p: pr.p,
                        inv_p: pr.inv_p,
                        mode,
                    };
                    let mut dc = vec![0.0f64; b.div_ceil(48) as usize * ntt_planar_stride(192)];
                    let mut dr = dc.clone();
                    unsafe {
                        (cand.ntt_split)(dc.as_mut_ptr(), big_limbs.as_ptr(), &cfg);
                        (reference.ntt_split)(dr.as_mut_ptr(), big_limbs.as_ptr(), &cfg);
                    }
                    if dc != dr {
                        return false;
                    }
                }
            }
            for &b_pl in &[60usize, 90, 124, 156, 188, 204, 413] {
                let chunks = b_pl.div_ceil(48);
                for &cnt in &[17usize, 33, 512] {
                    let stride_el = ntt_planar_stride(cnt);
                    let cfg_ext = NttSplitCfg {
                        in_limbs: big_limbs.len() as u64,
                        start_coeff: 1,
                        count: cnt as u64,
                        coeff_bits: b_pl as u64,
                        col_stride: 0,
                        cols_per_row: 0,
                        p: 0.0,
                        inv_p: 0.0,
                        mode: NTT_SPLIT_MODE_EXTRACT_PLANAR,
                    };
                    let mut pc = vec![0.0f64; chunks * stride_el];
                    let mut pr_buf = vec![0.0f64; chunks * stride_el];
                    unsafe {
                        (cand.ntt_split)(pc.as_mut_ptr(), big_limbs.as_ptr(), &cfg_ext);
                        (reference.ntt_split)(pr_buf.as_mut_ptr(), big_limbs.as_ptr(), &cfg_ext);
                    }
                    if pc != pr_buf {
                        return false;
                    }
                    let cfg_red = NttSplitCfg {
                        in_limbs: 0,
                        start_coeff: 0,
                        count: cnt as u64,
                        coeff_bits: b_pl as u64,
                        col_stride: 0,
                        cols_per_row: 0,
                        p: pr.p,
                        inv_p: pr.inv_p,
                        mode: NTT_SPLIT_MODE_REDUCE_PLANAR,
                    };
                    let mut rc = vec![0.0f64; cnt];
                    let mut rr = vec![0.0f64; cnt];
                    unsafe {
                        (cand.ntt_split)(rc.as_mut_ptr(), pc.as_ptr() as *const u64, &cfg_red);
                        (reference.ntt_split)(
                            rr.as_mut_ptr(),
                            pr_buf.as_ptr() as *const u64,
                            &cfg_red,
                        );
                    }
                    if rc != rr {
                        return false;
                    }
                    if cnt >= 256 {
                        let n_out = (cnt / 128) * 32;
                        let cfg_strided = NttSplitCfg {
                            in_limbs: cnt as u64,
                            start_coeff: 32,
                            count: n_out as u64,
                            coeff_bits: b_pl as u64,
                            col_stride: 128,
                            cols_per_row: 32,
                            p: pr.p,
                            inv_p: pr.inv_p,
                            mode: NTT_SPLIT_MODE_REDUCE_PLANAR,
                        };
                        let mut sc = vec![0.0f64; n_out];
                        let mut sr = vec![0.0f64; n_out];
                        unsafe {
                            (cand.ntt_split)(
                                sc.as_mut_ptr(),
                                pc.as_ptr() as *const u64,
                                &cfg_strided,
                            );
                            (reference.ntt_split)(
                                sr.as_mut_ptr(),
                                pr_buf.as_ptr() as *const u64,
                                &cfg_strided,
                            );
                        }
                        if sc != sr {
                            return false;
                        }
                    }
                }
            }
            true
        }
        13 | 14 => {
            let p = PRIME_LOC1;
            for &n in &[1usize, 2, 8, 16, 32, 64, 256, 512, 2048, 4096, 65536] {
                let (tw, itw) = build_ntt_tables(p, n, false);
                let inv_n = mod_pow_u64(n as u64, p - 2, p);
                let init: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                let b_vec: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                // The forms of the inverse: alone, after a factor, after a forward transform
                // and a factor, and of a square.
                let run = |kt: &KernelTable, d: &mut [f64], form, scale, l1_sub, l2_sub| {
                    d.copy_from_slice(&init);
                    let d = d.as_mut_ptr();
                    let mut pr = NttPrime::with_blocks(p, scale, l1_sub, l2_sub);
                    if form >= 1 {
                        pr.pmul_b = if form == 3 { d.cast_const() } else { b_vec.as_ptr() };
                    }
                    if form >= 2 {
                        pr.fwd_tw = tw.as_ptr();
                    }
                    unsafe {
                        if idx == 13 {
                            (kt.ntt_fwd)(d, tw.as_ptr(), n as u64, &pr);
                        } else {
                            (kt.ntt_inv)(d, itw.as_ptr(), n as u64, &pr);
                        }
                    }
                };
                let (mut want, mut got) = (init.clone(), init.clone());
                // A row that is a grid itself (`extra_sweeps`) leaves the scale to its columns.
                let scales: &[u64] = match (idx, n) {
                    (13, _) => &[1],
                    (_, 65536) => &[inv_n],
                    _ => &[inv_n, 1],
                };
                for &scale in scales {
                    for form in 0..if idx == 13 { 1 } else { 4 } {
                        // Residues are exact, whatever the blocks, so the reference runs once.
                        run(reference, &mut want, form, scale, u64::MAX, u64::MAX);
                        for &(l1_sub, l2_sub) in &[
                            (u64::MAX, u64::MAX),
                            (64, 256),
                            (128, 1024),
                            (2048, 32768),
                        ] {
                            run(cand, &mut got, form, scale, l1_sub, l2_sub);
                            if got != want {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        }
        15 | 16 => {
            let p = PRIME_LOC1;
            let mut scratch_vec = vec![0.0f64; 512 * 8 + 16];
            let sb_addr = scratch_vec.as_mut_ptr() as usize;
            let sb_aligned = ((sb_addr + 63) & !63usize) as *mut f64;
            for &(rows, cols) in &[
                (4usize, 8usize),
                (16, 8),
                (32, 16),
                (64, 8),
                (128, 8),
                (16, 11),
                (512, 8),
                (128, 33),
            ] {
                let (tw, itw) = build_ntt_tables(p, rows, false);
                let inv_r = mod_pow_u64(rows as u64, p - 2, p);
                let pr_fwd = NttPrime::new(p, 1);
                let init: Vec<f64> = (0..(rows * cols)).map(|_| (rng.next() % p) as f64).collect();
                for &(l1_r, l2_r, use_scr, scale) in &[
                    (u64::MAX, u64::MAX, true, inv_r),
                    (16, 64, true, inv_r),
                    (64, 256, false, inv_r),
                    (256, 4096, true, inv_r),
                    (u64::MAX, u64::MAX, true, 1),
                    (16, 64, true, 1),
                ] {
                    let pr_inv = NttPrime::new(p, scale);
                    let mut dc = init.clone();
                    let mut dr = init.clone();
                    let cfg = NttColsCfg::with_blocks(
                        rows,
                        cols,
                        l1_r,
                        l2_r,
                        if use_scr { sb_aligned } else { std::ptr::null_mut() },
                    );
                    unsafe {
                        if idx == 15 {
                            (cand.ntt_fwd_cols)(dc.as_mut_ptr(), tw.as_ptr(), &cfg, &pr_fwd);
                            (reference.ntt_fwd_cols)(dr.as_mut_ptr(), tw.as_ptr(), &cfg, &pr_fwd);
                        } else {
                            (cand.ntt_inv_cols)(dc.as_mut_ptr(), itw.as_ptr(), &cfg, &pr_inv);
                            (reference.ntt_inv_cols)(dr.as_mut_ptr(), itw.as_ptr(), &cfg, &pr_inv);
                        }
                    }
                    if dc != dr {
                        return false;
                    }
                }
            }
            true
        }
        17 => {
            let p = PRIME_LOC1;
            let pr = NttPrime::new(p, 1);
            for &n in &[0usize, 1, 8, 19, 64, 107] {
                let a: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                let b: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                let mut dc = vec![0.0f64; n];
                let mut dr = vec![0.0f64; n];
                let cfg = NttVecCfg {
                    n: n as u64,
                    p: pr.p,
                    inv_p: pr.inv_p,
                    sub_second: 0,
                };
                unsafe {
                    (cand.ntt_pmul)(dc.as_mut_ptr(), a.as_ptr(), b.as_ptr(), &cfg);
                    (reference.ntt_pmul)(dr.as_mut_ptr(), a.as_ptr(), b.as_ptr(), &cfg);
                }
                if dc != dr {
                    return false;
                }
            }
            // Also verify fused row-scale mode (`sub_second == cols > 0`).
            for &cols in &[16usize, 32, 64] {
                let rows = 4usize;
                let n = rows * cols;
                let a: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                let row_scales: Vec<f64> = (0..rows).map(|_| (rng.next() % p) as f64).collect();
                let init: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                let mut dc = init.clone();
                let mut dr = init;
                let cfg_rs = NttVecCfg {
                    n: n as u64,
                    p: pr.p,
                    inv_p: pr.inv_p,
                    sub_second: cols as u64,
                };
                unsafe {
                    (cand.ntt_pmul)(dc.as_mut_ptr(), a.as_ptr(), row_scales.as_ptr(), &cfg_rs);
                    (reference.ntt_pmul)(dr.as_mut_ptr(), a.as_ptr(), row_scales.as_ptr(), &cfg_rs);
                }
                if dc != dr {
                    return false;
                }
            }
            true
        }
        18 => {
            let p = PRIME_LOC1;
            let pr = NttPrime::new(p, 1);
            for &sub in &[0u64, 1] {
                for &null_b1 in &[false, true] {
                    let n = 107usize; // 64 + 32 + 8 + 3
                    let a1: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                    let b1: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                    let a2: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                    let b2: Vec<f64> = (0..n).map(|_| (rng.next() % p) as f64).collect();
                    let ptrs = [
                        a1.as_ptr(),
                        if null_b1 { std::ptr::null() } else { b1.as_ptr() },
                        a2.as_ptr(),
                        b2.as_ptr(),
                    ];
                    let cfg = NttVecCfg {
                        n: n as u64,
                        p: pr.p,
                        inv_p: pr.inv_p,
                        sub_second: sub,
                    };
                    let mut dc = vec![0.0f64; n];
                    let mut dr = vec![0.0f64; n];
                    unsafe {
                        (cand.ntt_pmuladd)(dc.as_mut_ptr(), &ptrs, &cfg);
                        (reference.ntt_pmuladd)(dr.as_mut_ptr(), &ptrs, &cfg);
                    }
                    if dc != dr {
                        return false;
                    }
                }
            }
            true
        }
        19 => {
            let all_ps = crate::ntt::largest_primes_for_two_adic(42, 18);
            let test_crt = |rng: &mut XorShift64,
                            k: usize,
                            b: u64,
                            count: usize,
                            signed: u64,
                            wrap_cyclic: u64,
                            segments: usize|
             -> bool {
                let ps = &all_ps[all_ps.len() - k..]; // the largest, as a plan takes them
                let total_bits: f64 = ps.iter().map(|&x| (x as f64).log2()).sum();
                let k_words = ((total_bits.ceil() as usize) + 6).div_ceil(64).max(2);
                let primes_f: Vec<f64> = ps.iter().map(|&x| x as f64).collect();
                let inv_f: Vec<f64> = ps.iter().map(|&x| 1.0 / (x as f64)).collect();
                let mut garner = vec![0.0f64; k];
                let mut prefix = vec![0u64; (k + 1) * k_words];
                prefix[0] = 1;
                for i in 0..k {
                    if i > 0 {
                        let mut m_mod = 1u64;
                        for &pj in &ps[..i] {
                            m_mod =
                                (((m_mod as u128) * ((pj % ps[i]) as u128)) % (ps[i] as u128))
                                    as u64;
                        }
                        garner[i] = mod_pow_u64(m_mod, ps[i] - 2, ps[i]) as f64;
                    }
                    let prev = prefix[(i * k_words)..((i + 1) * k_words)].to_vec();
                    let dst_s = &mut prefix[((i + 1) * k_words)..((i + 2) * k_words)];
                    let mut c = 0u128;
                    for w in 0..k_words {
                        let prd = (prev[w] as u128) * (ps[i] as u128) + c;
                        dst_s[w] = prd as u64;
                        c = prd >> 64;
                    }
                }
                let total_res = segments * count;
                let streams: Vec<Vec<f64>> = ps
                    .iter()
                    .map(|&pi| (0..total_res).map(|_| (rng.next() % pi) as f64).collect())
                    .collect();
                let r_ptrs: Vec<*const f64> = streams.iter().map(|v| v.as_ptr()).collect();
                // As in a run, streams of whole limbs have room for their digits and no more.
                let bits = (count as u64) * b;
                let room = if segments > 1 && bits % 64 == 0 { 0 } else { k_words + 2 };
                let out_per_seg = (bits.div_ceil(64) as usize) + room;
                let mut dc = vec![0u64; segments * out_per_seg];
                let mut dr = vec![0u64; segments * out_per_seg];
                if segments <= 1 {
                    let mut cfg_c = NttCrtCfg {
                        k_primes: k as u64,
                        count: count as u64,
                        coeff_bits: b,
                        out_limbs: out_per_seg as u64,
                        signed,
                        wrap_cyclic,
                        primes: primes_f.as_ptr(),
                        inv_primes: inv_f.as_ptr(),
                        garner_inv: garner.as_ptr(),
                        prefix_prods: prefix.as_ptr(),
                        k_words: k_words as u64,
                        carry_limbs: std::ptr::null_mut(),
                        segs: NttCrtSegs::ONE,
                    };
                    let mut cfg_r = cfg_c;
                    let wc = unsafe { (cand.ntt_crt)(dc.as_mut_ptr(), r_ptrs.as_ptr(), &mut cfg_c) };
                    let wr = unsafe {
                        (reference.ntt_crt)(dr.as_mut_ptr(), r_ptrs.as_ptr(), &mut cfg_r)
                    };
                    dc == dr && wc == wr
                } else {
                    let mut carry_c = vec![0u64; segments * k_words];
                    let mut carry_r = vec![0u64; segments * k_words];
                    let mut w0_c = vec![0u64; segments];
                    let mut w0_r = vec![0u64; segments];
                    let mut cfg_c = NttCrtCfg {
                        k_primes: k as u64,
                        count: count as u64,
                        coeff_bits: b,
                        out_limbs: out_per_seg as u64,
                        signed,
                        wrap_cyclic: 0,
                        primes: primes_f.as_ptr(),
                        inv_primes: inv_f.as_ptr(),
                        garner_inv: garner.as_ptr(),
                        prefix_prods: prefix.as_ptr(),
                        k_words: k_words as u64,
                        carry_limbs: carry_c.as_mut_ptr(),
                        segs: NttCrtSegs {
                            segments: segments as u64,
                            res_stride: count as u64,
                            out_stride: out_per_seg as u64,
                            carry_stride: k_words as u64,
                            w0: w0_c.as_mut_ptr(),
                            w0_stride: 1,
                        },
                    };
                    let mut cfg_r = NttCrtCfg {
                        carry_limbs: carry_r.as_mut_ptr(),
                        segs: NttCrtSegs {
                            w0: w0_r.as_mut_ptr(),
                            ..cfg_c.segs
                        },
                        ..cfg_c
                    };
                    unsafe {
                        (cand.ntt_crt)(dc.as_mut_ptr(), r_ptrs.as_ptr(), &mut cfg_c);
                        (reference.ntt_crt)(dr.as_mut_ptr(), r_ptrs.as_ptr(), &mut cfg_r);
                    }
                    dc == dr && carry_c == carry_r && w0_c == w0_r
                }
            };
            // Exercise 3..5-prime fast body (+ block path count >= 64, signed, wrap_cyclic),
            // 6..9-prime body, 10..18-prime general wide body (including 413-bit 18-prime!),
            // and multi-segment NttCrtSegs!
            test_crt(&mut rng, 3, 58, 33, 0, 0, 1)
                && test_crt(&mut rng, 4, 80, 65, 0, 1, 1)
                && test_crt(&mut rng, 5, 92, 69, 1, 0, 1)
                && test_crt(&mut rng, 8, 196, 65, 0, 0, 1)
                && test_crt(&mut rng, 12, 260, 33, 0, 0, 1)
                && test_crt(&mut rng, 18, 413, 35, 0, 0, 1)
                && test_crt(&mut rng, 18, 413, 33, 1, 0, 1)
                && test_crt(&mut rng, 18, 413, 32, 0, 0, 2)
                && test_crt(&mut rng, 4, 64, 32, 0, 0, 2)
                // Four primes and at most 64 bits a digit, past the last 32 coefficients.
                && test_crt(&mut rng, 4, 64, 37, 0, 0, 1)
                // The block path, which takes most coefficients of a run: one stream and many.
                && test_crt(&mut rng, 3, 52, 64, 0, 0, 3)
                && test_crt(&mut rng, 4, 90, 32, 0, 0, 3)
                && test_crt(&mut rng, 5, 108, 128, 0, 0, 1)
                && test_crt(&mut rng, 6, 128, 64, 0, 0, 3)
                && test_crt(&mut rng, 7, 164, 128, 0, 0, 1)
                && test_crt(&mut rng, 8, 190, 32, 0, 0, 3)
                && test_crt(&mut rng, 9, 216, 64, 0, 0, 3)
                && test_crt(&mut rng, 10, 238, 128, 0, 0, 1)
        }
        20 | 21 => {
            // Includes `cols = 256` (32 blocks of 8) to exercise register-direct and NT block bodies.
            for &cols in &[16usize, 32, 64, 256] {
                for &packed in &[0u64, 1] {
                    for &use_nt in &[0u64, 1] {
                        let rows = 4usize;
                        let stride_bytes = if packed == 0 {
                            (cols + 16) * 8
                        } else {
                            (cols / 4) * 50
                        };
                        let tile_in: Vec<f64> = (0..(rows * cols))
                            .map(|_| (rng.next() & ((1u64 << 50) - 1)) as f64)
                            .collect();
                        if idx == 21 {
                            let mut oc = vec![0u8; rows * stride_bytes];
                            let mut or = vec![0u8; rows * stride_bytes];
                            let cfg = MoveCfg {
                                rows: rows as u64,
                                cols: cols as u64,
                                outer_stride_bytes: stride_bytes as u64,
                                packed,
                                use_nt,
                                src_stride_bytes: 0,
                            };
                            unsafe {
                                (cand.scatter)(oc.as_mut_ptr(), tile_in.as_ptr(), &cfg);
                                (reference.scatter)(or.as_mut_ptr(), tile_in.as_ptr(), &cfg);
                            }
                            if oc != or {
                                return false;
                            }
                            if packed == 0 {
                                let src_stride_words = cols + 2;
                                let src_strided: Vec<f64> = (0..(rows * src_stride_words))
                                    .map(|_| (rng.next() & ((1u64 << 50) - 1)) as f64)
                                    .collect();
                                let mut oc_s = vec![0u8; rows * stride_bytes];
                                let mut or_s = vec![0u8; rows * stride_bytes];
                                let cfg_s = MoveCfg {
                                    rows: rows as u64,
                                    cols: cols as u64,
                                    outer_stride_bytes: stride_bytes as u64,
                                    packed: 0,
                                    use_nt,
                                    src_stride_bytes: (src_stride_words * 8) as u64,
                                };
                                unsafe {
                                    (cand.scatter)(oc_s.as_mut_ptr(), src_strided.as_ptr(), &cfg_s);
                                    (reference.scatter)(
                                        or_s.as_mut_ptr(),
                                        src_strided.as_ptr(),
                                        &cfg_s,
                                    );
                                }
                                if oc_s != or_s {
                                    return false;
                                }
                            }
                        } else {
                            let mut outer = vec![0u8; rows * stride_bytes];
                            let cfg = MoveCfg {
                                rows: rows as u64,
                                cols: cols as u64,
                                outer_stride_bytes: stride_bytes as u64,
                                packed,
                                use_nt,
                                src_stride_bytes: 0,
                            };
                            unsafe {
                                (reference.scatter)(outer.as_mut_ptr(), tile_in.as_ptr(), &cfg);
                            }
                            let mut tc = vec![0.0f64; rows * cols];
                            let mut tr = vec![0.0f64; rows * cols];
                            unsafe {
                                (cand.gather)(tc.as_mut_ptr(), outer.as_ptr(), &cfg);
                                (reference.gather)(tr.as_mut_ptr(), outer.as_ptr(), &cfg);
                            }
                            if tc != tr {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        }
        22 => {
            for &fmt in &[0u64, 1] {
                for &n in &[3usize, 19, 24] {
                    let words: Vec<u64> = (0..n)
                        .map(|_| rng.next() % 10_000_000_000_000_000_000u64)
                        .collect();
                    let b_len = if fmt != 0 { n * 19 } else { n * 8 };
                    let mut bc = vec![0u8; b_len];
                    let mut br = vec![0u8; b_len];
                    let wc =
                        unsafe { (cand.to_digits)(bc.as_mut_ptr(), words.as_ptr(), n as u64, fmt) };
                    let wr = unsafe {
                        (reference.to_digits)(br.as_mut_ptr(), words.as_ptr(), n as u64, fmt)
                    };
                    if bc != br || wc != wr {
                        return false;
                    }
                }
            }
            true
        }
        23 => {
            for &n in &[0usize, 1, 7, 8, 16, 61, 64, 130] {
                let limbs: Vec<u64> = (0..n).map(|_| rng.next()).collect();
                for &all_three in &[0u64, 1] {
                    let mut oc = [0u64; 3];
                    let mut or = [0u64; 3];
                    let wc = unsafe { (cand.check_n)(limbs.as_ptr(), n as u64, &mut oc, all_three) };
                    let wr = unsafe { (reference.check_n)(limbs.as_ptr(), n as u64, &mut or, all_three) };
                    if oc != or || wc != wr {
                        return false;
                    }
                }
            }
            true
        }
        _ => true,
    }
}

#[cfg(test)]
mod selftest_tests {
    use super::*;

    /// `ntt_inv` with a fault at the blocking `L1` only.
    unsafe extern "C" fn faulty_ntt_inv<const L1: u64>(
        buf: *mut f64,
        inv_twiddles: *const f64,
        n: u64,
        prime: *const NttPrime,
    ) {
        unsafe {
            ref_ntt_inv(buf, inv_twiddles, n, prime);
            if (*prime).l1_sub == L1 && n == 65_536 {
                *buf.add(40_000) += 1.0;
            }
        }
    }

    unsafe extern "C" fn bind_faulty<const L1: u64>(table: *mut usize, _abi: u64) {
        unsafe { *table.add(14) = faulty_ntt_inv::<L1> as *const () as usize };
    }

    /// A fault of a kernel at any one of its blockings is enough to give the kernel up.
    #[test]
    fn a_fault_at_one_blocking_is_found() {
        let faults: [BindFn; 4] = [
            bind_faulty::<{ u64::MAX }>,
            bind_faulty::<64>,
            bind_faulty::<128>,
            bind_faulty::<2048>,
        ];
        for bind in faults {
            let (kernels, report) = Kernels::bind_and_verify(bind);
            assert_eq!(report.mismatched, ["ntt_inv"]);
            assert_eq!((report.bound_mask, kernels.bound_mask), (0, 0));
            assert_eq!(kernels.active.as_raw_ptrs(), kernels.reference.as_raw_ptrs());
        }
        // One that is right at all of them stays.
        let (kernels, report) = Kernels::bind_and_verify(bind_faulty::<7>);
        assert_eq!((report.mismatched.len(), report.bound_mask), (0, 1 << 14));
        assert_ne!(kernels.active.as_raw_ptrs(), kernels.reference.as_raw_ptrs());
    }
}
