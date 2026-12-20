//! Contract:
//! - Inputs: `EngineConfig` (target `digits`, `OutputFormat`, `output_id`, `discard_records`,
//!   `Profile`, optional supplied `Calibration` and member rates, `PlanOverrides`, bound `Kernels`,
//!   `ExtentMember`s, `OutputSinkFactory`, optional `RegionMapper`, `ThreadPlacer`,
//!   `progress_reporter`, and optional Gate 2/3 hooks).
//! - Outputs: `(Shares, Calibration, Plan)` (for `plan_only`) or `RunReport` with verified digits
//!   written to the output sink, `Dec Hash` check word (`mod 2^61 - 1`), `digits_in_doubt`, exact
//!   kernel/sieve/store counters, what the arenas and the store held at their most, checkpoint
//!   serials, and telemetry reports at every checkpoint, return, and end of run. A run whose
//!   store runs out of room ends with a report of what was asked for and what the store held.
//!   Every entry point runs on a thread with a worker's stack (`Shares::worker_stack_bytes`).
//! - Data format: Standard library types only; dual-slot `CheckpointRecord`s in `[0..131072)` and
//!   dual-bank Section-10 rate-striped parity checkpoint pieces read back whole, the banks at the
//!   tail of the participating SSD members where those are bounded and of equal size, and below
//!   `store_base_offset` otherwise.
//! - Work & bytes moved: Orchestrates `tier` -> `Calibration` -> `Plan` -> `ArenaSet` ->
//!   `splitting` -> `newton` -> `radix`, climbing the 4-rung correctness ladder across products,
//!   quotients, stored pieces, checkpoints, timeouts, and device exclusions.

pub mod arena;
pub mod check;
pub mod fft;
pub mod limb;
pub mod mul;
pub mod newton;
pub mod ntt;
pub mod par;
pub mod plan;
pub mod radix;
pub mod refk;
pub mod splitting;
pub mod store;
pub mod tier;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::arena::{ArenaSet, MappingReport, RegionMapper};
use crate::check::{
    BumpOffsetMember, CheckpointManager, CheckpointWriterState, DEVICE_FAULT_LIMIT,
    DiscoveredCheckpoint, Ladder, LoadError, LoadIntoStore, LoadedResume, RECORD_FORMAT_VERSION,
    RadixCkptAdapter, Rung, SeriesCkptAdapter, StageRecord, Telemetry, clear_all_ssd_records,
    inspect_ssd_records, load_checkpoint_state, ssd_checkpoint_layout,
};
use crate::fft::{FFT_MAX_ERR_BOUND, FftTableCache};
use crate::mul::{MulCtx, MulError, MulFaultHook};
use crate::newton::{NewtonCheckpointSink, run_finish};
use crate::ntt::NttTableCache;
use crate::par::{Scheduler, ThreadPlacer};
use crate::plan::{Calibration, OutputFormat, Plan, PlanError, PlanOverrides};
use crate::radix::{
    DigitSink, LeafFaultHook, RadixCheckpointSink, run_conversion_owned, run_conversion_resumed,
};
use crate::refk::{Kernels, WorkSnapshot};
use crate::splitting::{SeriesCheckpointSink, run_series};
use crate::store::{ByteRange, ExtentMember, MemberKind, Store, form_stripes};
use crate::tier::{Profile, Shares};

pub use crate::check::{
    CKPT_PIECE_LIMBS, RECORD_REGION_BYTES, RECORD_SLOT_BYTES, select_checkpoint_ssds,
};

/// Factory opening or validating the output digit sink so `engine` stays decoupled from OS file APIs.
pub trait OutputSinkFactory: Send + Sync {
    /// Create/truncate output sink to exact `full_size_bytes` for a fresh run.
    fn create_full_size(&self, full_size_bytes: u64) -> Result<Box<dyn DigitSink>, String>;
    /// Open existing output sink for a resumed run, failing if missing or its byte length != `expected_bytes`.
    fn open_existing_exact(&self, expected_bytes: u64) -> Result<Box<dyn DigitSink>, String>;
    /// Report whether the output destination resides on the same filesystem/volume as any of the
    /// given SSD member IDs/paths (`None` when unknown, e.g. in-memory test sinks).
    fn shares_volume_with_any_member(&self, _member_ids: &[&str]) -> Option<bool> {
        None
    }
}

/// The output sink may hold this share of the RAM in the profile for digits that are not yet
/// written: a quarter of the sixteenth that the arenas leave, beside the threads' stacks, the
/// program itself and its tables.
const OUTPUT_ROOM_SHARE: u64 = 64;

/// Optional Gate-3 hook to halt cleanly after writing a specific checkpoint (or mid-record write).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopCondition {
    AfterAnyCheckpoint(u64),
    AfterStageCheckpoint(CheckpointStageKind),
    TruncateRecordWriteOnce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointStageKind {
    Series,
    Finish,
    Convert,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    Plan(PlanError),
    RecordMismatch {
        found_digits: u64,
        found_output: String,
        found_text: bool,
    },
    WrongRecordVersion(u32),
    NoWholeRecord,
    OutputFileSizeMismatch(String),
    CheckpointUnreadable(String),
    StoppedForTest {
        serial: u64,
        stage: CheckpointStageKind,
    },
    FatalStop(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::Plan(PlanError::InsufficientCapacity {
                needed_bytes,
                available_bytes,
                detail,
            }) => write!(
                f,
                "System cannot hold run (needed {needed_bytes} B, available {available_bytes} B): {detail}"
            ),
            EngineError::Plan(PlanError::OutputFileError(msg)) => {
                write!(f, "Output file preflight failed: {msg}")
            }
            EngineError::RecordMismatch {
                found_digits,
                found_output,
                found_text,
            } => write!(
                f,
                "Existing checkpoint record belongs to another run (digits={found_digits}, output={found_output}, text={found_text}); pass -discard to start fresh"
            ),
            EngineError::WrongRecordVersion(v) => write!(
                f,
                "Checkpoint record has incompatible format version {v} (expected {RECORD_FORMAT_VERSION})"
            ),
            EngineError::NoWholeRecord => write!(
                f,
                "SSD checkpoint records are damaged and none is whole; pass -discard to overwrite"
            ),
            EngineError::OutputFileSizeMismatch(msg) => {
                write!(f, "Resumed run output file invalid: {msg}")
            }
            EngineError::CheckpointUnreadable(msg) => {
                write!(f, "Checkpoint could not be read whole: {msg}")
            }
            EngineError::StoppedForTest { serial, stage } => {
                write!(f, "Stopped after checkpoint serial={serial} ({stage:?})")
            }
            EngineError::FatalStop(msg) => write!(f, "Fatal stop (Rung 4): {msg}"),
        }
    }
}

pub struct EngineConfig<'a> {
    pub digits: u64,
    pub format: OutputFormat,
    pub output_id: String,
    pub discard_records: bool,
    pub profile: Profile,
    pub supplied_calibration: Option<Calibration>,
    pub supplied_member_rates: Option<HashMap<String, f64>>,
    pub calibration_cache_path: Option<std::path::PathBuf>,
    pub build_id: u64,
    pub overrides: PlanOverrides,
    pub kernels: &'a Kernels,
    pub members: Vec<Arc<dyn ExtentMember>>,
    pub output_factory: &'a dyn OutputSinkFactory,
    pub region_mapper: Option<&'static dyn RegionMapper>,
    pub thread_placer: Option<&'static dyn ThreadPlacer>,
    pub fft_err_bound: f64,
    pub mul_fault_hook: Option<&'a dyn MulFaultHook>,
    pub leaf_fault_hook: Option<&'a dyn LeafFaultHook>,
    pub stop_condition: Option<StopCondition>,
    pub progress_reporter: Option<&'a (dyn Fn(&str) + Send + Sync)>,
}

impl<'a> EngineConfig<'a> {
    pub fn new(
        digits: u64,
        format: OutputFormat,
        output_id: impl Into<String>,
        profile: Profile,
        kernels: &'a Kernels,
        output_factory: &'a dyn OutputSinkFactory,
    ) -> Self {
        Self {
            digits,
            format,
            output_id: output_id.into(),
            discard_records: false,
            profile,
            supplied_calibration: None,
            supplied_member_rates: None,
            calibration_cache_path: None,
            build_id: 0,
            overrides: PlanOverrides::default(),
            kernels,
            members: Vec::new(),
            output_factory,
            region_mapper: None,
            thread_placer: None,
            fft_err_bound: FFT_MAX_ERR_BOUND,
            mul_fault_hook: None,
            leaf_fault_hook: None,
            stop_condition: None,
            progress_reporter: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RunReport {
    pub dec_hash_w0: u64,
    pub digits_in_doubt: bool,
    pub sieve_ops: u64,
    pub work_stats: WorkSnapshot,
    pub store_bytes_moved: u64,
    pub store_loader_batches: u64,
    pub store_tile_peak_bytes: u64,
    pub store_parked_peak_bytes: u64,
    pub store_parked_live_bytes: u64,
    /// The most the store held in extents.
    pub store_held_peak_bytes: u64,
    pub checkpoints_written: u64,
    pub resumed_from_serial: Option<u64>,
    pub rollbacks: u64,
    pub excluded_devices: Vec<String>,
    pub arena_report: MappingReport,
    pub arena_usage: crate::arena::ArenaUsageStats,
    pub calibration_reused: bool,
    pub telemetry_summary: String,
    pub event_reports: Vec<String>,
    pub calib_sec: f64,
    pub series_sec: f64,
    pub finish_sec: f64,
    pub convert_sec: f64,
    pub wall_sec: f64,
    pub plan: Plan,
}


fn rerank_shares(shares: &mut Shares, core_ntt: &[(u64, f64)]) -> bool {
    if core_ntt.is_empty() || shares.os_places_threads {
        return false;
    }
    // Skip re-ranking (and avoid tearing down / respawning the worker pool) when all physical
    // cores measure within 8% of each other (homogeneous topology within micro-benchmark jitter).
    let (mut min_r, mut max_r) = (f64::INFINITY, 0.0f64);
    for &(_, r) in core_ntt {
        if r.is_finite() && r > 0.0 {
            min_r = min_r.min(r);
            max_r = max_r.max(r);
        }
    }
    if min_r.is_finite() && max_r <= min_r * 1.08 {
        return false;
    }
    let before: Vec<(u64, u64)> = shares
        .workers
        .iter()
        .map(|w| (w.core_id, w.hw_thread))
        .collect();
    let mut tps = Vec::with_capacity(shares.workers.len());
    for w in &shares.workers {
        let rate = core_ntt
            .iter()
            .find(|&&(cid, _)| cid == w.core_id)
            .map_or(1.0, |&(_, r)| r);
        tps.push(rate);
    }
    shares.rank_by_throughput(&tps);
    shares
        .workers
        .iter()
        .map(|w| (w.core_id, w.hw_thread))
        .ne(before.into_iter())
}

/// Runs `f` as worker 0 on a thread with a worker's stack (`Shares::worker_stack_bytes`). The
/// caller's own stack is as large as the operating system made it, which may be less than one
/// kernel's frame under the profile's shares, so nothing that calls a kernel runs on it.
fn on_worker_stack<R: Send>(profile: &Profile, f: impl FnOnce() -> R + Send) -> R {
    let stack_bytes = Shares::from_profile(profile).worker_stack_bytes();
    std::thread::scope(|scope| {
        let worker0 = std::thread::Builder::new()
            .name("supi-w0".to_string())
            .stack_size(stack_bytes)
            .spawn_scoped(scope, f)
            .expect("spawn worker 0");
        match worker0.join() {
            Ok(r) => r,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    })
}

/// All of the memory that `profile` describes, in bytes.
fn ram_of(profile: &Profile) -> u64 {
    profile.ram.iter().map(|n| n.size).sum()
}

/// The most of a file without a stated size that the Store takes before its checkpoint banks: 12
/// banks of `bank_bytes`, and at least 32 MiB. With little memory more of a run's numbers and
/// transforms are on the Store, in pieces that fill as little as half of their slots: there it
/// is 24 banks, as far as these are no more than 2 GiB.
fn store_span_cap(bank_bytes: u64, ram_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let banks = bank_bytes.saturating_mul(12);
    let more = if ram_bytes < 256 * MIB {
        banks.saturating_mul(2).min(2048 * MIB)
    } else {
        0
    };
    banks.max(more).max(32 * MIB)
}

/// Compute SSD checkpoint bank layout (`bank_bytes`, `store_offset`, `store_tail_reserve`,
/// `bank_base`, `tail_banks`) shared identically by `plan_only` and `run`.
/// When `resume_bank_offset` is `Some(off)` from an existing checkpoint record, the layout keeps
/// the Store strictly clear of the live checkpoint bank (falling back to front banks if the
/// resumed checkpoint sits at `RECORD_REGION_BYTES`, or capping `store_span` below `off`).
fn ssd_store_layout(
    active_ssds: &[Arc<dyn ExtentMember>],
    digits: u64,
    ram_bytes: u64,
    resume_bank_offset: Option<u64>,
) -> (u64, u64, u64, u64, bool) {
    let min_ssd_cap = active_ssds
        .iter()
        .map(|s| s.capacity())
        .min()
        .unwrap_or(0);
    let (bank_bytes, store_base) = ssd_checkpoint_layout(min_ssd_cap, digits, active_ssds.len());
    // On equal-sized SSDs, place the Store right after the 128 KiB record header and place the
    // two checkpoint data banks after the Store span (`bank_base`). On bounded SSDs, `bank_base =
    // min_ssd_cap - 2 * bank_bytes`; on large unsized files (e.g., hundreds of GiB free), cap the
    // initial Store span below `bank_base` (`store_span_cap`: 48x pi-size, well above any Store
    // peak) so neither startup Store writes nor checkpoint writes ever force NTFS to synchronously
    // zero-fill multi-GiB holes!
    let align = 65_536u64;
    let resume_in_front = resume_bank_offset
        .is_some_and(|off| off < RECORD_REGION_BYTES + 2 * bank_bytes);
    let can_tail = !resume_in_front
        && bank_bytes > 0
        && !active_ssds.is_empty()
        && active_ssds.iter().all(|s| s.capacity() == min_ssd_cap)
        && min_ssd_cap >= RECORD_REGION_BYTES + 2 * bank_bytes + align;
    let (store_offset, store_tail_reserve, bank_base) = if can_tail {
        let cap_avail = min_ssd_cap - RECORD_REGION_BYTES - 2 * bank_bytes;
        let max_store_span = store_span_cap(bank_bytes, ram_bytes);
        let span_cap = if let Some(off) = resume_bank_offset {
            // Keep Store strictly below the resumed checkpoint bank (`off`).
            cap_avail.min(off.saturating_sub(RECORD_REGION_BYTES))
        } else {
            cap_avail.min(max_store_span)
        };
        let store_span = (span_cap / align) * align;
        if store_span >= align {
            let b_base = RECORD_REGION_BYTES + store_span;
            let tail_res = min_ssd_cap.saturating_sub(b_base);
            (RECORD_REGION_BYTES, tail_res, b_base)
        } else {
            (store_base, 0, RECORD_REGION_BYTES)
        }
    } else {
        (store_base, 0, RECORD_REGION_BYTES)
    };
    let tail_banks = store_offset == RECORD_REGION_BYTES && store_tail_reserve > 0;
    (bank_bytes, store_offset, store_tail_reserve, bank_base, tail_banks)
}

/// Deterministic `-plan_only` entry point. Mirrors `run`'s SSD layout carving, Store probe
/// (when Store members are attached and the run may spill out of core), and volume overrides so
/// `-plan_only` builds the exact same `Plan` (`out_of_core`, `store_piece_limbs`,
/// `peak_store_bytes`, grid shapes, and timings) that `run` executes.
pub fn plan_only(cfg: &EngineConfig<'_>) -> Result<(Shares, Calibration, Plan), EngineError> {
    on_worker_stack(&cfg.profile, || {
        if cfg.members.is_empty() {
            let (shares, cal) = shares_and_calibration(cfg);
            let plan = Plan::build(cfg.digits, cfg.format, &shares, &cal, cfg.overrides.clone())
                .map_err(EngineError::Plan)?;
            return Ok((shares, cal, plan));
        }

        let telemetry = Arc::new(Telemetry::default());
        let active_vram: Vec<Arc<dyn ExtentMember>> = cfg
            .members
            .iter()
            .filter(|m| m.kind() == MemberKind::Vram)
            .cloned()
            .collect();
        let active_ssds: Vec<Arc<dyn ExtentMember>> = cfg
            .members
            .iter()
            .filter(|m| m.kind() == MemberKind::Ssd)
            .cloned()
            .collect();
        let (_bank_bytes, store_offset, store_tail_reserve, _bank_base, tail_banks) =
            ssd_store_layout(&active_ssds, cfg.digits, ram_of(&cfg.profile), None);

        let mut cur_profile = cfg.profile.clone();
        let profile_ram = ram_of(&cur_profile);
        let est_out_bits =
            ((cfg.digits.saturating_add(1024) as f64) * plan::LOG2_10).ceil() as u64 + 4096;
        let may_use_store = profile_ram <= 512 * 1024 * 1024
            || (est_out_bits / 8).saturating_mul(24)
                > profile_ram.saturating_sub(profile_ram / 4);

        let mut store_members: Vec<(Arc<dyn ExtentMember>, f64)> = Vec::new();
        for v in &active_vram {
            let wrapped = Arc::new(BumpOffsetMember::new(
                Arc::clone(v),
                0,
                Arc::clone(&telemetry),
            ));
            if wrapped.capacity() >= 65_536 {
                let rate = cfg
                    .supplied_member_rates
                    .as_ref()
                    .and_then(|m| m.get(v.id()).copied())
                    .unwrap_or(24.0e9);
                store_members.push((wrapped, rate));
            }
        }
        let mut carved_ssd_cnt = 0u64;
        for s in &active_ssds {
            let carved = Arc::new(BumpOffsetMember::new_with_tail(
                Arc::clone(s),
                store_offset,
                store_tail_reserve,
                Arc::clone(&telemetry),
            ));
            if carved.capacity() >= 65_536 {
                carved_ssd_cnt += 1;
                let rate = cfg
                    .supplied_member_rates
                    .as_ref()
                    .and_then(|m| m.get(s.id()).copied())
                    .unwrap_or(5.0e9);
                store_members.push((carved, rate));
            }
        }
        for d in &mut cur_profile.ssd {
            d.size = d.size.saturating_sub(store_offset + store_tail_reserve);
        }

        let mut shares = Shares::from_profile(&cur_profile);
        cfg.kernels.configure_from_shares(&shares);
        let cal = if let Some(c) = &cfg.supplied_calibration {
            rerank_shares(&mut shares, &c.core_ntt_bf_per_sec);
            c.clone()
        } else {
            let sched = Scheduler::new(&shares, cfg.thread_placer);
            let mut store_opt = if may_use_store && !store_members.is_empty() {
                let initial_max_align = store_members
                    .iter()
                    .map(|(m, _)| m.alignment().max(4096))
                    .max()
                    .unwrap_or(4096);
                let initial_vram_cnt = store_members
                    .iter()
                    .filter(|(m, _)| m.kind() == MemberKind::Vram)
                    .count();
                let initial_ssd_cnt = store_members
                    .iter()
                    .filter(|(m, _)| m.kind() == MemberKind::Ssd)
                    .count();
                let initial_max_sw = initial_vram_cnt.max(initial_ssd_cnt).max(1);
                let initial_piece_limbs = crate::plan::choose_store_piece_limbs(
                    initial_max_align,
                    initial_max_sw,
                    0,
                    shares.min_l2_share,
                    ((shares.total_ram / 16).saturating_mul(9)).max(65_536),
                );
                let devices = form_stripes(store_members, initial_piece_limbs);
                if devices.is_empty() {
                    None
                } else {
                    Some(Store::new_with_placer(devices, cfg.thread_placer))
                }
            } else {
                None
            };
            let c = Calibration::measure_with_cache(
                cfg.kernels,
                &cur_profile,
                &shares,
                &sched,
                store_opt.as_mut(),
                cfg.calibration_cache_path.as_deref(),
                cfg.build_id,
            );
            drop(store_opt);
            crate::store::clear_tls_stage_buf();
            rerank_shares(&mut shares, &c.core_ntt_bf_per_sec);
            c
        };
        cfg.kernels.configure_from_shares(&shares);
        cfg.kernels
            .mul_base_rows_max
            .store(cal.mul_base_rows_max, std::sync::atomic::Ordering::Relaxed);
        cfg.kernels
            .sqr_base_rows_max
            .store(cal.sqr_base_rows_max, std::sync::atomic::Ordering::Relaxed);

        let mut overrides = cfg.overrides.clone();
        let active_ssd_ids: Vec<&str> = active_ssds.iter().map(|m| m.id()).collect();
        if let Some(shares_vol) = cfg
            .output_factory
            .shares_volume_with_any_member(&active_ssd_ids)
        {
            overrides.output_shares_ssd_volume = shares_vol;
        }
        overrides.reserved_ckpt_tail_bytes = if tail_banks && cfg.stop_condition.is_none() {
            store_tail_reserve.saturating_mul(carved_ssd_cnt)
        } else {
            0
        };

        let plan = Plan::build(cfg.digits, cfg.format, &shares, &cal, overrides)
            .map_err(EngineError::Plan)?;
        Ok((shares, cal, plan))
    })
}

/// The shares of the configuration's profile and its calibration figures, supplied or measured,
/// with the kernels set up for them: what a plan is made from.
fn shares_and_calibration(cfg: &EngineConfig<'_>) -> (Shares, Calibration) {
    let mut shares = Shares::from_profile(&cfg.profile);
    let cal = if let Some(c) = &cfg.supplied_calibration {
        rerank_shares(&mut shares, &c.core_ntt_bf_per_sec);
        c.clone()
    } else {
        let sched = Scheduler::new(&shares, cfg.thread_placer);
        let c = Calibration::measure_with_cache(
            cfg.kernels,
            &cfg.profile,
            &shares,
            &sched,
            None,
            cfg.calibration_cache_path.as_deref(),
            cfg.build_id,
        );
        rerank_shares(&mut shares, &c.core_ntt_bf_per_sec);
        c
    };
    cfg.kernels.configure_from_shares(&shares);
    cfg.kernels
        .mul_base_rows_max
        .store(cal.mul_base_rows_max, std::sync::atomic::Ordering::Relaxed);
    cfg.kernels
        .sqr_base_rows_max
        .store(cal.sqr_base_rows_max, std::sync::atomic::Ordering::Relaxed);
    (shares, cal)
}

/// The least memory with which the configuration's run is planned in memory on the profile's
/// other resources (`Plan::least_memory_admitted`): the figure a job asks its batch system for.
pub fn least_memory_for_run(cfg: &EngineConfig<'_>) -> Option<u64> {
    on_worker_stack(&cfg.profile, || {
        let (shares, cal) = shares_and_calibration(cfg);
        Plan::least_memory_admitted(cfg.digits, cfg.format, &shares, &cal, &cfg.overrides)
    })
}


/// Execute a full or resumed `suPiposition` calculation (Section 3, 10, 11).
pub fn run(cfg: &EngineConfig<'_>) -> Result<RunReport, EngineError> {
    on_worker_stack(&cfg.profile, || run_as_worker0(cfg))
}

fn run_as_worker0(cfg: &EngineConfig<'_>) -> Result<RunReport, EngineError> {
    let t_start = Instant::now();

    let all_ssds: Vec<Arc<dyn ExtentMember>> = cfg
        .members
        .iter()
        .filter(|m| m.kind() == MemberKind::Ssd)
        .cloned()
        .collect();

    if cfg.discard_records {
        clear_all_ssd_records(&all_ssds);
    }

    let telemetry = Arc::new(Telemetry::default());
    let ladder = Ladder::new(8);

    // 1. Inspect existing checkpoint records on SSDs before writing anything (Section 11 "Starting").
    let initial_disc = if cfg.discard_records {
        None
    } else {
        inspect_ssd_records(&all_ssds, cfg.kernels)?
    };

    let mut excluded_devices: Vec<String> = Vec::new();
    let mut resumed_from_serial: Option<u64> = None;
    let mut next_serial: u64 = 1;

    if let Some(disc) = &initial_disc {
        let rec = &disc.canonical;
        if rec.digits != cfg.digits
            || rec.output_path != cfg.output_id
            || rec.format_text != (cfg.format == OutputFormat::Text)
        {
            return Err(EngineError::RecordMismatch {
                found_digits: rec.digits,
                found_output: rec.output_path.clone(),
                found_text: rec.format_text,
            });
        }
        excluded_devices = rec.excluded_devices.clone();
        resumed_from_serial = Some(disc.serial);
        next_serial = disc.serial + 1;
    }

    let expected_out_bytes = cfg.format.file_bytes(cfg.digits).ok_or_else(|| {
        EngineError::Plan(PlanError::InsufficientCapacity {
            needed_bytes: u64::MAX,
            available_bytes: 0,
            detail: "Output file size overflows 64 bits".to_string(),
        })
    })?;

    // Validate existing output file on resume BEFORE touching anything!
    let mut digit_sink_opt: Option<Box<dyn DigitSink>> = if initial_disc.is_some() {
        let s = cfg
            .output_factory
            .open_existing_exact(expected_out_bytes)
            .map_err(EngineError::OutputFileSizeMismatch)?;
        Some(s)
    } else {
        None
    };

    // The record a start resumes from. The attempt that goes on from it loads its numbers, when
    // the memory and the store of the run exist, so that they are held where the run holds its
    // own (Sections 10 and 11). A record that cannot be read whole ends the start there.
    let mut current_resume: Option<DiscoveredCheckpoint> = initial_disc.clone();

    let mut rollbacks = 0u64;
    let mut total_checkpoints_written = 0u64;
    let mut all_event_reports: Vec<String> = Vec::new();

    loop {
        let mut cur_profile = cfg.profile.clone();
        cur_profile
            .vram
            .retain(|d| !excluded_devices.iter().any(|ex| ex == &d.id));
        cur_profile
            .ssd
            .retain(|d| !excluded_devices.iter().any(|ex| ex == &d.id));

        let active_ssds: Vec<Arc<dyn ExtentMember>> = all_ssds
            .iter()
            .filter(|m| !excluded_devices.iter().any(|ex| ex == m.id()))
            .cloned()
            .collect();
        let active_vram: Vec<Arc<dyn ExtentMember>> = cfg
            .members
            .iter()
            .filter(|m| {
                m.kind() == MemberKind::Vram && !excluded_devices.iter().any(|ex| ex == m.id())
            })
            .cloned()
            .collect();

        let resume_bank_offset = initial_disc.as_ref().map(|d| d.canonical.data_offset_bytes);
        let (bank_bytes, store_offset, store_tail_reserve, bank_base, tail_banks) =
            ssd_store_layout(&active_ssds, cfg.digits, ram_of(&cur_profile), resume_bank_offset);

        let profile_ram = ram_of(&cur_profile);
        let probe_member_idle = |member: &dyn ExtentMember, fallback: f64| -> f64 {
            if cfg.supplied_calibration.is_some() {
                return fallback;
            }
            let align = (member.alignment().max(4096) as usize).max(65_536);
            let cap = member.capacity() as usize;
            if cap < align {
                return fallback;
            }
            let raw_probe = if cfg!(debug_assertions) {
                (cap / 8).clamp(align, 1024 * 1024)
            } else if cap >= 2 * 1024 * 1024 * 1024 {
                if member.kind() == MemberKind::Vram {
                    64 * 1024 * 1024usize
                } else {
                    32 * 1024 * 1024usize
                }
            } else if cap >= 512 * 1024 * 1024 {
                32 * 1024 * 1024usize
            } else if cap >= 128 * 1024 * 1024 {
                16 * 1024 * 1024usize
            } else {
                (cap / 8).clamp(align, 8 * 1024 * 1024)
            };
            // (the profile's memory holds the probe and the copy that the system makes of it)
            let raw_probe = raw_probe.min((profile_ram / 8).try_into().unwrap_or(usize::MAX));
            let probe_len = ((raw_probe / align) * align).max(align).min((cap / align) * align);
            if probe_len == 0 {
                return fallback;
            }
            let Ok(dev_off) = member.allocate(probe_len as u64) else {
                return fallback;
            };
            let mut slot_buf = crate::store::AlignedSlotBuf::new_tracked(
                probe_len,
                align,
                Arc::new((
                    std::sync::atomic::AtomicU64::new(0),
                    std::sync::atomic::AtomicU64::new(0),
                )),
            );
            let warm_range = [ByteRange {
                device_offset: dev_off,
                host_offset: 0,
                len: align,
            }];
            let range = [ByteRange {
                device_offset: dev_off,
                host_offset: 0,
                len: probe_len,
            }];
            unsafe {
                let sl = &mut slot_buf.as_import_slice_mut()[..probe_len];
                sl.fill(0xA5);
                let _ = member
                    .write(&warm_range, sl)
                    .and_then(|()| member.read(&warm_range, sl));
            }
            let t0 = Instant::now();
            let ok = unsafe {
                let sl = &mut slot_buf.as_import_slice_mut()[..probe_len];
                member.write(&range, sl).is_ok() && member.read(&range, sl).is_ok()
            };
            let sec = t0.elapsed().as_secs_f64().max(1e-9);
            drop(slot_buf);
            member.free(dev_off, probe_len as u64);
            if ok {
                ((2 * probe_len) as f64 / sec).max(1.0e7)
            } else {
                fallback
            }
        };

        let est_out_bits =
            ((cfg.digits.saturating_add(1024) as f64) * plan::LOG2_10).ceil() as u64 + 4096;
        // Conservative upper bound (~10 GiB per 10^9 digits vs ~7.2 GiB admitted) so any run
        // that `Plan::build` may place out of core always probes its store members up front.
        let may_use_store = !cfg.members.is_empty()
            && (profile_ram <= 512 * 1024 * 1024
                || (est_out_bits / 8).saturating_mul(24)
                    > profile_ram.saturating_sub(profile_ram / 4));
        let may_probe_ssd = may_use_store
            || cfg.overrides.checkpoint_mult <= 0.0
            || cfg.digits >= 10_000_000;

        // `probe_member_idle` only ranks relative member speeds for `form_stripes` and checkpoint
        // SSD selection; when at most one store member is present, `form_stripes` produces the
        // sole trivial stripe and `Calibration::measure_with_cache` measures its exact rates.
        let need_member_ranking = active_vram.len() + active_ssds.len() > 1;
        let mut store_members: Vec<(Arc<dyn ExtentMember>, f64)> = Vec::new();
        for v in &active_vram {
            let wrapped = Arc::new(BumpOffsetMember::new(
                Arc::clone(v),
                0,
                Arc::clone(&telemetry),
            ));
            if wrapped.capacity() >= 65_536 {
                let rate = cfg
                    .supplied_member_rates
                    .as_ref()
                    .and_then(|m| m.get(v.id()).copied())
                    .unwrap_or_else(|| {
                        if may_use_store && need_member_ranking {
                            probe_member_idle(wrapped.as_ref(), 24.0e9)
                        } else {
                            24.0e9
                        }
                    });
                store_members.push((wrapped, rate));
            }
        }
        let mut ssd_with_rates: Vec<(Arc<dyn ExtentMember>, f64)> =
            Vec::with_capacity(active_ssds.len());
        let mut carved_ssds: Vec<Arc<BumpOffsetMember>> = Vec::with_capacity(active_ssds.len());
        for s in &active_ssds {
            let carved = Arc::new(BumpOffsetMember::new_with_tail(
                Arc::clone(s),
                store_offset,
                store_tail_reserve,
                Arc::clone(&telemetry),
            ));
            let rate = cfg
                .supplied_member_rates
                .as_ref()
                .and_then(|m| m.get(s.id()).copied())
                .unwrap_or_else(|| {
                    if may_probe_ssd && need_member_ranking && carved.capacity() >= 65_536 {
                        probe_member_idle(carved.as_ref(), 5.0e9)
                    } else {
                        5.0e9
                    }
                });
            ssd_with_rates.push((Arc::clone(s), rate));
            if carved.capacity() >= 65_536 {
                carved_ssds.push(Arc::clone(&carved));
                store_members.push((carved, rate));
            }
        }

        for d in &mut cur_profile.ssd {
            d.size = d.size.saturating_sub(store_offset + store_tail_reserve);
        }

        let mut shares = Shares::from_profile(&cur_profile);
        cfg.kernels.configure_from_shares(&shares);
        if let Some(c) = &cfg.supplied_calibration {
            rerank_shares(&mut shares, &c.core_ntt_bf_per_sec);
        }
        let mut sched = Scheduler::new(&shares, cfg.thread_placer);

        let initial_max_align = store_members
            .iter()
            .map(|(m, _)| m.alignment().max(4096))
            .max()
            .unwrap_or(4096);
        let initial_vram_cnt = store_members
            .iter()
            .filter(|(m, _)| m.kind() == MemberKind::Vram)
            .count();
        let initial_ssd_cnt = store_members
            .iter()
            .filter(|(m, _)| m.kind() == MemberKind::Ssd)
            .count();
        let initial_max_sw = initial_vram_cnt.max(initial_ssd_cnt).max(1);
        let initial_piece_limbs = crate::plan::choose_store_piece_limbs(
            initial_max_align,
            initial_max_sw,
            0,
            shares.min_l2_share,
            ((shares.total_ram / 16).saturating_mul(9)).max(65_536),
        );
        let devices = form_stripes(store_members, initial_piece_limbs);
        let mut store_opt = if devices.is_empty() {
            None
        } else {
            Some(Store::new_with_placer(devices, cfg.thread_placer))
        };

        let t_cal0 = Instant::now();
        let cal = if let Some(c) = &cfg.supplied_calibration {
            c.clone()
        } else {
            let c = Calibration::measure_with_cache(
                cfg.kernels,
                &cur_profile,
                &shares,
                &sched,
                if may_use_store {
                    store_opt.as_mut()
                } else {
                    None
                },
                cfg.calibration_cache_path.as_deref(),
                cfg.build_id,
            );
            // If any store member stopped answering during the startup probe, exclude it now!
            let _ = telemetry.take_rollback_device_gobacks();
            let mut calib_excluded = false;
            {
                let dev_faults = telemetry.device_faults.lock().unwrap();
                let mut rem_ssd_cnt = all_ssds
                    .iter()
                    .filter(|s| !excluded_devices.iter().any(|ex| ex == s.id()))
                    .count();
                for m in &cfg.members {
                    if excluded_devices.iter().any(|ex| ex == m.id()) {
                        continue;
                    }
                    let stopped = telemetry.is_device_stopped(m.id());
                    let faults = dev_faults.get(m.id()).copied().unwrap_or(0);
                    if m.kind() == MemberKind::Ssd && rem_ssd_cnt <= 1 && stopped {
                        return Err(EngineError::FatalStop(format!(
                            "Last SSD '{}' stopped answering during calibration",
                            m.id()
                        )));
                    }
                    if stopped || faults >= DEVICE_FAULT_LIMIT {
                        let can_exclude = match m.kind() {
                            MemberKind::Vram => true,
                            MemberKind::Ssd => {
                                if rem_ssd_cnt > 1 {
                                    rem_ssd_cnt -= 1;
                                    true
                                } else {
                                    false
                                }
                            }
                        };
                        if can_exclude {
                            excluded_devices.push(m.id().to_string());
                            calib_excluded = true;
                        }
                    }
                }
            }
            if calib_excluded {
                continue;
            }
            if rerank_shares(&mut shares, &c.core_ntt_bf_per_sec) {
                drop(sched);
                sched = Scheduler::new(&shares, cfg.thread_placer);
            }
            c
        };
        // The crossovers of `mul_base` and `sqr_base` go to the kernels with every call from here on.
        cfg.kernels
            .mul_base_rows_max
            .store(cal.mul_base_rows_max, std::sync::atomic::Ordering::Relaxed);
        cfg.kernels
            .sqr_base_rows_max
            .store(cal.sqr_base_rows_max, std::sync::atomic::Ordering::Relaxed);
        let calib_sec = t_cal0.elapsed().as_secs_f64();
        // The staging buffer of the probes was taken before the arenas exist, so it is not
        // theirs: it goes back to the system here.
        crate::store::clear_tls_stage_buf();

        let mut overrides = cfg.overrides.clone();
        if let Some(StageRecord::Series {
            term_count,
            leaf_len,
            dividing_mask,
            ..
        }) = current_resume.as_ref().map(|d| &d.canonical.stage)
        {
            overrides.force_series_shape = Some((*term_count, *leaf_len));
            // Section 11: keep the Series tree shape & which levels divide, while re-planning
            // each dividing level's `DivForm` under the resumed `Shares` and `Calibration`!
            if overrides.force_dividing_levels.is_none() && overrides.force_dividing_mask.is_none()
            {
                overrides.force_dividing_mask = Some(*dividing_mask);
            }
        }
        if let Some(StageRecord::Convert { leaf_digits, .. }) =
            current_resume.as_ref().map(|d| &d.canonical.stage)
        {
            overrides.force_conv_leaf_digits = Some(*leaf_digits as usize);
        }
        let active_ssd_ids: Vec<&str> = active_ssds.iter().map(|m| m.id()).collect();
        if let Some(shares_vol) = cfg
            .output_factory
            .shares_volume_with_any_member(&active_ssd_ids)
        {
            overrides.output_shares_ssd_volume = shares_vol;
        }
        overrides.reserved_ckpt_tail_bytes =
            if tail_banks && current_resume.is_none() && cfg.stop_condition.is_none() {
                store_tail_reserve.saturating_mul(carved_ssds.len() as u64)
            } else {
                0
            };

        let plan =
            Plan::build(cfg.digits, cfg.format, &shares, &cal, overrides).map_err(EngineError::Plan)?;
        let mut eff_bank_bytes = bank_bytes;
        if tail_banks
            && current_resume.is_none()
            && cfg.stop_condition.is_none()
            && plan.checkpoint_mult > 0.0
            && plan.planned_total_sec < plan.est_checkpoint_write_sec * plan.checkpoint_mult
        {
            for c in &carved_ssds {
                c.release_tail_reserve();
            }
            if let Some(st) = store_opt.as_mut() {
                st.expand_ssd_slices(store_tail_reserve);
            }
            eff_bank_bytes = 0;
        }
        if let Some(st) = store_opt.as_mut() {
            let _ = st.reconfigure_piece_limbs(plan.store_piece_limbs);
        }

        if digit_sink_opt.is_none() {
            let s = cfg
                .output_factory
                .create_full_size(plan.output_file_bytes)
                .map_err(|e| EngineError::Plan(PlanError::OutputFileError(e)))?;
            digit_sink_opt = Some(s);
        }
        let digit_sink = digit_sink_opt.as_deref().unwrap();
        digit_sink.hold_at_most(shares.total_ram / OUTPUT_ROOM_SHARE);

        let aw = shares.active_workers.max(1);
        let worker_specs: Vec<crate::arena::ArenaWorkerSpec> = (0..aw)
            .map(|wi| {
                let w = shares.workers.get(wi);
                crate::arena::ArenaWorkerSpec {
                    worker_idx: wi,
                    numa_node: w.map_or(0, |ws| ws.numa_node as usize),
                    cache_share_bytes: w.map_or(plan.ram_scratch_per_worker, |ws| {
                        ws.l2_share.max(plan.ram_scratch_per_worker)
                    }),
                }
            })
            .collect();
        // Always reserve the full profile RAM virtually at startup (Section 6) when an OS
        // virtual-memory `RegionMapper` is provided; only cap for synthetic `None` (system heap)
        // unit tests where `SystemRegionMapper` eagerly allocates physical heap memory.
        let (num_arena_allocation, trans_arena_allocation, usable_ram_cap) =
            if cfg.region_mapper.is_none() && !plan.out_of_core {
                let frac_bytes = plan.target_frac_bits / 8;
                let num_need = plan
                    .numbers_peak_bytes
                    .max(frac_bytes.saturating_mul(7))
                    .saturating_add(512 * 1024 * 1024);
                let trans_need = frac_bytes
                    .saturating_mul(9)
                    .max(plan.numbers_peak_bytes)
                    .saturating_add(512 * 1024 * 1024);
                let cap_need = num_need.saturating_add(trans_need);
                (
                    plan.ram_numbers_allocation.min(num_need),
                    plan.ram_transform_allocation.min(trans_need),
                    shares.total_ram.min(cap_need.saturating_mul(2)),
                )
            } else {
                (
                    plan.ram_numbers_allocation,
                    plan.ram_transform_allocation,
                    shares.total_ram,
                )
            };
        // Always enforce the soft cap (memory less what is left for the system, stacks, and
        // runtime metadata) across in-RAM, roomy, and out-of-core runs (Section 10).
        let soft_cap = shares.usable_ram().max(4 * 1024 * 1024).min(shares.total_ram);
        // Reserve headroom inside `ram_transform_allocation` for L3/worker scratch, staging
        // buffers, and twiddle tables directly from the profile (no fixed desktop cliffs).
        let worker_scratch_total: u64 = worker_specs.iter().map(|w| w.cache_share_bytes).sum();
        let l3_headroom = shares.effective_l3_bytes(1, aw);
        let ooc_tile_allocation = (plan
            .ram_transform_allocation
            .saturating_sub(l3_headroom.saturating_add(worker_scratch_total))
            / 2)
            .max(plan.ram_transform_allocation / 6);
        // Fixed large-page policy (Section 10):
        // - In-RAM runs reserve a bounded 2 MiB primary pool exclusively for `Transforms` sized to
        //   `min(mult * frac_bytes, ram_transform_allocation / 3, soft_cap / 5)` (only when
        //   >= 64 MiB), keeping >= 80% of `soft_cap` in decommittable mappings so the host never
        //   pages under peak commit while >= 32 MiB DRAM-streaming prime planes avoid STLB misses.
        // - Out-of-core runs on hosts with >= 1 GiB `soft_cap` reserve a bounded, releasable
        //   2 MiB `Transforms` primary pool sized to
        //   `min(4 * frac_bytes, ram_transform_allocation / 2, soft_cap / 3)` (still >= 67%
        //   decommittable; what nothing uses of it goes back to the OS when needed at `soft_cap`)
        //   so multi-GB NTT grids stay immune to 4 KiB STLB / nested page-table walk overhead
        //   while keeping `over_cap == 0` and zero paging.
        let frac_bytes = plan.target_frac_bits / 8;
        let large_page_policy = if !plan.out_of_core {
            let mult = if plan.roomy_run() { 14 } else { 4 };
            let target = frac_bytes
                .saturating_mul(mult)
                .min(plan.ram_transform_allocation / 3)
                .min(soft_cap / 5);
            if target >= 64 * 1024 * 1024 {
                crate::arena::LargePagePolicy::TransformsOnly {
                    target_bytes: target,
                    releasable: !plan.roomy_run(),
                }
            } else {
                crate::arena::LargePagePolicy::Disabled
            }
        } else if soft_cap >= 1024 * 1024 * 1024 {
            let target = frac_bytes
                .saturating_mul(4)
                .min(plan.ram_transform_allocation / 2)
                .min(soft_cap / 3);
            if target >= 64 * 1024 * 1024 {
                crate::arena::LargePagePolicy::TransformsOnly {
                    target_bytes: target,
                    releasable: true,
                }
            } else {
                crate::arena::LargePagePolicy::Disabled
            }
        } else {
            crate::arena::LargePagePolicy::Disabled
        };
        let arenas = Arc::new(ArenaSet::new_with_workers_ext(
            &worker_specs,
            num_arena_allocation,
            trans_arena_allocation,
            usable_ram_cap,
            soft_cap,
            large_page_policy,
            cfg.region_mapper,
        ));
        crate::arena::register_arena_set(&arenas);
        arenas.set_soft_cap(soft_cap as usize);

        let subtree_touch = if plan.digits >= 100_000 {
            256 * 1024
        } else {
            16 * 1024
        };
        let region_touch = if plan.digits >= 1_000_000 {
            2 * 1024 * 1024
        } else {
            64 * 1024
        };
        sched.bind_caller_as_worker0();
        sched.on_each_worker(|| {
            let wi = crate::par::current_worker_idx().min(aw - 1);
            crate::arena::bind_thread_arenas(Arc::clone(&arenas), wi);
            let scratch_touch =
                (worker_specs[wi].cache_share_bytes as usize).clamp(16 * 1024, 512 * 1024);
            arenas.first_touch_worker(wi, scratch_touch, subtree_touch, region_touch);
        });

        struct ArenaRunGuard<'s>(&'s Scheduler);
        impl Drop for ArenaRunGuard<'_> {
            fn drop(&mut self) {
                self.0.bind_caller_as_worker0();
                self.0.on_each_worker(|| {
                    limb::clear_tls_scratch();
                    splitting::clear_tls_scratch();
                    radix::clear_tls_scratch();
                    fft::clear_tls_fwd_pool();
                    ntt::clear_tls_bufs();
                    store::clear_tls_stage_buf();
                    crate::arena::unbind_thread_arenas();
                });
            }
        }
        let arena_guard = ArenaRunGuard(&sched);

        let fft_cache = FftTableCache::default();
        let ntt_cache = NttTableCache::default();
        let raw_l3_cap = (shares.effective_l3_bytes(1, aw) * 7) / 8;
        let eff_l3_cap = if plan.out_of_core {
            raw_l3_cap.min((shares.total_ram / 12).max(16 * 1024 * 1024))
        } else {
            raw_l3_cap
        };
        ntt_cache.set_l3_prime_cap_bytes(eff_l3_cap as usize);
        ntt_cache.set_ooc_tile_allocation(ooc_tile_allocation.max(65_536));
        ntt_cache.set_max_tw_bytes((plan.ram_transform_allocation / 24).max(65_536) as usize);
        // In a run that may need all the memory there is, no pair takes a work grid a prime: at
        // 5e9 digits in 48 GB even those of the small pairs, six levels below the top, moved the
        // top level's last block a gigabyte further out, to where the machine starts paging.
        ntt_cache.set_work_grid_room(if plan.roomy_run() {
            u64::MAX
        } else if plan.out_of_core {
            plan.ram_transform_allocation / 3
        } else {
            plan.ram_transform_allocation / 2
        });
        if !plan.out_of_core
            && current_resume.is_none()
            && plan.digits >= 1_000_000
        {
            let last_div = plan.dividing_levels.last().map(|d| d.level).unwrap_or(0);
            let root_bpt = if last_div == 0 {
                58.0 + 3.0 * ((plan.term_count.max(2) as f64) / std::f64::consts::E).log2()
            } else {
                68.5 + 3.0 * (plan.tree_height.saturating_sub(last_div) as f64)
            };
            let est_s_bits =
                ((((plan.term_count / 2).max(1) as f64) * root_bpt * 1.05) as u64) + 2048;
            let est_f_bits =
                (plan.target_frac_bits.saturating_mul(103) / 100).saturating_add(2048);
            let mut max_r = 0usize;
            let mut max_c = 0usize;
            let mut max_k = 0usize;
            for (b, fused) in [(est_s_bits, true), (est_f_bits, false)] {
                if let mul::MulMethod::Ntt(s) =
                    plan.select_mul_method(b, b, fused, false, aw, &shares, &cal)
                {
                    if !s.out_of_core && s.rows > 1 {
                        max_r = max_r.max(s.rows);
                        max_c = max_c.max(s.cols);
                        max_k = max_k.max(s.k_primes);
                    }
                }
            }
            if max_r > 1 && (!plan.roomy_run() || plan.digits >= 10_000_000) {
                let max_plane_words = (ntt_cache.l3_prime_cap_bytes() / aw / 8).max(65_536);
                ntt::prewarm_tls_scratch(
                    &sched,
                    max_r,
                    max_c,
                    max_k.max(12),
                    max_plane_words,
                    shares.total_ram / 4,
                );
            }
            if cfg.region_mapper.is_some() && plan.digits >= 10_000_000 {
                let target_b = (plan.target_frac_bits / 8).max(1024 * 1024) as usize;
                let max_num = (num_arena_allocation as usize).saturating_mul(7) / 8;
                let max_tr = (trans_arena_allocation as usize).saturating_mul(7) / 8;
                let num_low = ((target_b * 5) / 8).min(max_num / 4);
                let num_high = target_b.saturating_mul(6).min(max_num.saturating_sub(num_low));
                let tr_low = ((target_b * 3) / 8).min(max_tr / 4);
                let tr_high = target_b.saturating_mul(11).min(max_tr.saturating_sub(tr_low));
                let total_prewarm = num_low
                    .saturating_add(num_high)
                    .saturating_add(tr_low)
                    .saturating_add(tr_high) as u64;
                if plan.roomy_run() || total_prewarm <= (shares.total_ram / 4).saturating_mul(3) {
                    arenas.prewarm_working_set(&sched, num_low, num_high, tr_low, tr_high);
                }
            }
        }
        let sieve_ops_counter = AtomicU64::new(0);

        let ckpt_mgr = CheckpointManager {
            kernels: cfg.kernels,
            telemetry: &telemetry,
            digits: cfg.digits,
            format: cfg.format,
            output_id: cfg.output_id.clone(),
            digit_sink,
            est_write_sec: plan.est_checkpoint_write_sec,
            checkpoint_mult: plan.checkpoint_mult,
            stop_condition: cfg.stop_condition,
            progress_reporter: cfg.progress_reporter,
            state: Mutex::new(CheckpointWriterState {
                ssd_pool: ssd_with_rates,
                excluded_devices: excluded_devices.clone(),
                event_reports: Vec::new(),
                next_serial,
                bank_base,
                bank_bytes: eff_bank_bytes,
                checkpoints_written: total_checkpoints_written,
                truncated_once: false,
                stopped_stage: None,
            }),
        };

        let mut ctx = MulCtx::new(
            cfg.kernels,
            &fft_cache,
            &ntt_cache,
            &sched,
            store_opt.as_ref(),
            &ladder,
            &telemetry,
        );
        ctx.planner = Some((&shares, &cal, &plan));
        ctx.fft_err_bound = cfg.fft_err_bound;
        ctx.fault_hook = cfg.mul_fault_hook;

        let mut div_mask = 0u64;
        for d in &plan.dividing_levels {
            if d.level < 63 {
                div_mask |= 1u64 << d.level;
            }
        }
        let series_ckpt = SeriesCkptAdapter {
            mgr: &ckpt_mgr,
            term_count: plan.term_count,
            leaf_len: plan.leaf_len,
            dividing_mask: div_mask,
        };
        let radix_ckpt = RadixCkptAdapter {
            mgr: &ckpt_mgr,
            conv_leaf_digits: plan.conv_leaf_digits as u64,
        };

        let can_ckpt = plan.checkpoint_enabled && !active_ssds.is_empty();
        let s_ckpt_ref: Option<&dyn SeriesCheckpointSink> = if can_ckpt {
            Some(&series_ckpt)
        } else {
            None
        };
        let n_ckpt_ref: Option<&dyn NewtonCheckpointSink> = if can_ckpt {
            Some(&ckpt_mgr)
        } else {
            None
        };
        let r_ckpt_ref: Option<&dyn RadixCheckpointSink> = if can_ckpt {
            Some(&radix_ckpt)
        } else {
            None
        };

        let mut series_sec = 0.0f64;
        let mut finish_sec = 0.0f64;
        let mut convert_sec = 0.0f64;

        // The numbers of the record a resumed run goes on from are loaded here, where the run's
        // memory and store exist: into the store for an out-of-core run, as the run parks its
        // own, and into memory otherwise. The stage that goes on takes them over.
        let into_store = if plan.out_of_core {
            store_opt.as_ref().map(|st| LoadIntoStore {
                store: st,
                sched: &sched,
                workers: shares.active_workers.max(1),
                step_ram_bytes: shares.usable_ram() / 24,
            })
        } else {
            None
        };
        let loaded: Result<Option<LoadedResume<'_>>, MulError> = match &current_resume {
            Some(disc) => {
                match load_checkpoint_state(disc, cfg.kernels, &telemetry, into_store.as_ref()) {
                    Ok(state) => Ok(Some(state)),
                    Err(LoadError::Store) => Err(MulError::NeedRollback(0x0C00_0001)),
                    Err(LoadError::Record(e)) => return Err(e),
                }
            }
            None => Ok(None),
        };

        let attempt_res: Result<(u64, bool), MulError> = (|| match loaded {
            Err(e) => Err(e),
            Ok(Some(LoadedResume::Convert(state))) => {
                let tc = Instant::now();
                let conv = run_conversion_resumed(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    3,
                    digit_sink,
                    cfg.leaf_fault_hook,
                    state,
                    r_ckpt_ref,
                )?;
                convert_sec = tc.elapsed().as_secs_f64();
                Ok((conv.dec_hash_w0, conv.digits_in_doubt))
            }
            Ok(Some(LoadedResume::Finish {
                q_root: q,
                t_root: t,
                state,
            })) => {
                let tf = Instant::now();
                let (int_part, pi_frac, out_frac_limbs) = run_finish(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    q,
                    t,
                    Some(state),
                    n_ckpt_ref,
                )?;
                finish_sec = tf.elapsed().as_secs_f64();
                if plan.out_of_core {
                    ctx.clear_ooc_transient_caches();
                } else if !plan.roomy_run() {
                    crate::arena::trim_active_arenas_above(((shares.total_ram / 32).saturating_mul(31)) as usize);
                }
                let tc = Instant::now();
                let conv = run_conversion_owned(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    int_part,
                    pi_frac,
                    out_frac_limbs,
                    digit_sink,
                    cfg.leaf_fault_hook,
                    None,
                    r_ckpt_ref,
                )?;
                convert_sec = tc.elapsed().as_secs_f64();
                Ok((conv.dec_hash_w0, conv.digits_in_doubt))
            }
            Ok(Some(LoadedResume::Series(state))) => {
                let ts = Instant::now();
                let (q, t) = run_series(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    &sieve_ops_counter,
                    Some(&state),
                    s_ckpt_ref,
                )?;
                drop(state);
                series_sec = ts.elapsed().as_secs_f64();
                if plan.out_of_core {
                    ctx.clear_ooc_transient_caches();
                } else if !plan.roomy_run() {
                    crate::arena::trim_active_arenas_above(((shares.total_ram / 32).saturating_mul(31)) as usize);
                }
                let tf = Instant::now();
                let (int_part, pi_frac, out_frac_limbs) = run_finish(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    q,
                    t,
                    None,
                    n_ckpt_ref,
                )?;
                finish_sec = tf.elapsed().as_secs_f64();
                if plan.out_of_core {
                    ctx.clear_ooc_transient_caches();
                } else if !plan.roomy_run() {
                    crate::arena::trim_active_arenas_above(((shares.total_ram / 32).saturating_mul(31)) as usize);
                }
                let tc = Instant::now();
                let conv = run_conversion_owned(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    int_part,
                    pi_frac,
                    out_frac_limbs,
                    digit_sink,
                    cfg.leaf_fault_hook,
                    None,
                    r_ckpt_ref,
                )?;
                convert_sec = tc.elapsed().as_secs_f64();
                Ok((conv.dec_hash_w0, conv.digits_in_doubt))
            }
            Ok(None) => {
                let ts = Instant::now();
                let (q, t) = run_series(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    &sieve_ops_counter,
                    None,
                    s_ckpt_ref,
                )?;
                series_sec = ts.elapsed().as_secs_f64();
                if tail_banks
                    && eff_bank_bytes > 0
                    && cfg.stop_condition.is_none()
                    && plan.checkpoint_mult > 0.0
                    && plan.planned_finish_sec
                        < plan.est_checkpoint_write_sec * plan.checkpoint_mult
                    && plan.planned_convert_sec
                        < plan.est_checkpoint_write_sec * plan.checkpoint_mult
                {
                    let mut g = ckpt_mgr.state.lock().unwrap();
                    if g.checkpoints_written == 0 && g.bank_bytes > 0 {
                        g.bank_bytes = 0;
                        drop(g);
                        for c in &carved_ssds {
                            c.release_tail_reserve();
                        }
                        if let Some(st) = store_opt.as_ref() {
                            st.expand_ssd_slices(store_tail_reserve);
                        }
                    }
                }
                if plan.out_of_core {
                    ctx.clear_ooc_transient_caches();
                } else if !plan.roomy_run() {
                    crate::arena::trim_active_arenas_above(((shares.total_ram / 32).saturating_mul(31)) as usize);
                }
                let tf = Instant::now();
                let (int_part, pi_frac, out_frac_limbs) = run_finish(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    q,
                    t,
                    None,
                    n_ckpt_ref,
                )?;
                finish_sec = tf.elapsed().as_secs_f64();
                if plan.out_of_core {
                    ctx.clear_ooc_transient_caches();
                } else if !plan.roomy_run() {
                    crate::arena::trim_active_arenas_above(((shares.total_ram / 32).saturating_mul(31)) as usize);
                }
                let tc = Instant::now();
                let conv = run_conversion_owned(
                    &ctx,
                    &plan,
                    &shares,
                    &cal,
                    int_part,
                    pi_frac,
                    out_frac_limbs,
                    digit_sink,
                    cfg.leaf_fault_hook,
                    None,
                    r_ckpt_ref,
                )?;
                convert_sec = tc.elapsed().as_secs_f64();
                Ok((conv.dec_hash_w0, conv.digits_in_doubt))
            }
        })();

        // Release worker TLS scratch, caches, and the Store Loader thread before snapshotting
        // final arena live/peak counters or reloading any rollback resume state.
        let (
            store_bytes_moved,
            store_loader_batches,
            store_tile_peak_bytes,
            store_parked_peak_bytes,
            store_parked_live_bytes,
            store_held_peak_bytes,
        ) = store_opt.as_ref().map_or((0, 0, 0, 0, 0, 0), |st| {
            (
                st.total_bytes_moved(),
                st.total_loader_batches(),
                st.tile_peak_bytes(),
                st.parked_peak_bytes(),
                st.parked_live_bytes(),
                st.held_peak_bytes(),
            )
        });
        let store_refusal = store_opt.as_ref().and_then(Store::refusal);
        drop(ctx);
        drop(store_opt);
        drop(ntt_cache);
        drop(fft_cache);
        drop(arena_guard);

        let (mgr_excl, mgr_next_ser, mgr_written, mgr_stopped, mgr_events) = {
            let mut g = ckpt_mgr.state.lock().unwrap();
            (
                g.excluded_devices.clone(),
                g.next_serial,
                g.checkpoints_written,
                g.stopped_stage,
                std::mem::take(&mut g.event_reports),
            )
        };
        excluded_devices = mgr_excl;
        next_serial = mgr_next_ser;
        total_checkpoints_written = mgr_written;
        all_event_reports.extend(mgr_events);

        match attempt_res {
            Ok((dec_hash_w0, digits_in_doubt)) => {
                let t_fl = Instant::now();
                digit_sink.flush().map_err(EngineError::FatalStop)?;
                convert_sec += t_fl.elapsed().as_secs_f64();
                clear_all_ssd_records(&all_ssds);

                let final_tel = telemetry.summary_line();
                let end_report = format!(
                    "End digits={} rollbacks={rollbacks} excluded={excluded_devices:?} | {final_tel}",
                    cfg.digits
                );
                all_event_reports.push(end_report);
                let arena_report = arenas.combined_report();
                let arena_usage = arenas.usage_stats();

                return Ok(RunReport {
                    dec_hash_w0,
                    digits_in_doubt,
                    sieve_ops: sieve_ops_counter.load(Ordering::Relaxed),
                    work_stats: cfg.kernels.stats.snapshot(),
                    store_bytes_moved,
                    store_loader_batches,
                    store_tile_peak_bytes,
                    store_parked_peak_bytes,
                    store_parked_live_bytes,
                    store_held_peak_bytes,
                    checkpoints_written: total_checkpoints_written,
                    resumed_from_serial,
                    rollbacks,
                    excluded_devices,
                    arena_report,
                    arena_usage,
                    calibration_reused: cal.reused_static,
                    telemetry_summary: final_tel,
                    event_reports: all_event_reports,
                    calib_sec,
                    series_sec,
                    finish_sec,
                    convert_sec,
                    wall_sec: t_start.elapsed().as_secs_f64(),
                    plan,
                });
            }
            Err(MulError::FatalStop(msg)) if msg == "TEST_STOP" => {
                let (ser, st) = mgr_stopped.unwrap_or((0, CheckpointStageKind::Series));
                return Err(EngineError::StoppedForTest {
                    serial: ser,
                    stage: st,
                });
            }
            Err(MulError::NeedRollback(point_id)) => {
                // Section 10: a run that loses the room it requires ends with a report of what
                // is missing. Going back would ask the store for the same room again.
                if let Some((asked, held, room)) = store_refusal {
                    return Err(EngineError::Plan(PlanError::InsufficientCapacity {
                        needed_bytes: held.saturating_add(asked),
                        available_bytes: room,
                        detail: format!(
                            "Run for {} digits ran out of room in its store at point {point_id:#x}: the store held {held} bytes of the {room} it has room for beside its checkpoints when {asked} more were asked for",
                            cfg.digits,
                        ),
                    }));
                }
                let _ = telemetry.take_rollback_device_gobacks();
                let mut newly_excluded = false;
                {
                    let dev_faults = telemetry.device_faults.lock().unwrap();
                    let mut rem_ssd_cnt = all_ssds
                        .iter()
                        .filter(|s| !excluded_devices.iter().any(|ex| ex == s.id()))
                        .count();
                    for m in &cfg.members {
                        if excluded_devices.iter().any(|ex| ex == m.id()) {
                            continue;
                        }
                        let stopped = telemetry.is_device_stopped(m.id());
                        let cnt = dev_faults.get(m.id()).copied().unwrap_or(0);
                        let dev_gb = telemetry.device_goback_count(m.id());

                        if m.kind() == MemberKind::Ssd && rem_ssd_cnt <= 1 && stopped {
                            return Err(EngineError::FatalStop(format!(
                                "Last SSD '{}' stopped answering",
                                m.id()
                            )));
                        }

                        // Section 11: exclude a non-last SSD or any GPU when it stops answering,
                        // its failures pass a set count, or its piece sends the run back a 2nd time.
                        if stopped || cnt >= DEVICE_FAULT_LIMIT || dev_gb >= 2 {
                            let can_exclude = match m.kind() {
                                MemberKind::Vram => true,
                                MemberKind::Ssd => {
                                    if rem_ssd_cnt > 1 {
                                        rem_ssd_cnt -= 1;
                                        true
                                    } else {
                                        false
                                    }
                                }
                            };
                            if can_exclude {
                                excluded_devices.push(m.id().to_string());
                                newly_excluded = true;
                            }
                        }
                    }
                }

                ladder.reset_below_goback();

                if !newly_excluded {
                    rollbacks += 1;
                    let rung = ladder.record_goback(point_id);
                    if rung == Rung::Stop || rollbacks > ladder.max_gobacks {
                        return Err(EngineError::FatalStop(format!(
                            "Second rollback at point {point_id:#x} or exceeded rollback limit (rollbacks={rollbacks})"
                        )));
                    }
                }

                let ret_report = format!(
                    "Return point={point_id:#x} rollbacks={rollbacks} excluded={excluded_devices:?} | {}",
                    telemetry.summary_line()
                );
                all_event_reports.push(ret_report.clone());
                if let Some(cb) = cfg.progress_reporter {
                    cb(&ret_report);
                }

                let rem_ssds: Vec<Arc<dyn ExtentMember>> = all_ssds
                    .iter()
                    .filter(|s| !excluded_devices.iter().any(|ex| ex == s.id()))
                    .cloned()
                    .collect();
                if let Some(disc) = inspect_ssd_records(&rem_ssds, cfg.kernels)? {
                    resumed_from_serial = Some(disc.serial);
                    next_serial = disc.serial + 1;
                    current_resume = Some(disc);
                } else {
                    current_resume = None;
                }
            }
            Err(MulError::FatalStop(msg)) => {
                return Err(EngineError::FatalStop(msg));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::store_span_cap;

    /// The Store's part of a file without a stated size depends on the memory only where that is
    /// little, and there only as far as a hole of 2 GiB before the checkpoint banks.
    #[test]
    fn store_span_is_wider_in_little_memory() {
        const MIB: u64 = 1024 * 1024;
        for bank in [16_384, MIB, 8 * MIB, 24 * MIB, 80 * MIB, 160 * MIB, 2_000 * MIB] {
            let usual = (12 * bank).max(32 * MIB);
            for ram in [256 * MIB, 48 * 1024 * MIB] {
                assert_eq!(store_span_cap(bank, ram), usual);
            }
            for ram in [24 * MIB, 255 * MIB] {
                let span = store_span_cap(bank, ram);
                assert_eq!(span, usual.max((24 * bank).min(2048 * MIB)), "{bank} bytes a bank");
            }
        }
    }

    #[test]
    fn engine_never_names_arch_os_or_inline_asm() {
        let forbidden: &[&str] = &[
            concat!("x86", "_64"),
            concat!("aarch", "64"),
            concat!("arm", "64"),
            concat!("avx", "512"),
            concat!("ne", "on"),
            concat!("sv", "e2"),
            concat!("win", "dows"),
            concat!("lin", "ux"),
            concat!("mac", "os"),
            concat!("win", "32"),
            concat!("global", "_asm"),
            concat!("as", "m!"),
        ];

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut checked = 0usize;
        for entry in std::fs::read_dir(dir).expect("read engine dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            checked += 1;
            let src = std::fs::read_to_string(&path).expect("read rs source");
            let lower = src.to_ascii_lowercase();
            for &bad in forbidden {
                assert!(
                    !lower.contains(bad),
                    "Architectural/OS/ASM boundary violation: {:?} contains forbidden token '{}'",
                    path.file_name().unwrap(),
                    bad
                );
            }
        }
        assert_eq!(
            checked, 15,
            "engine must have exactly its 15 single-file modules"
        );
    }
}
