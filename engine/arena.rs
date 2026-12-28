//! Contract:
//! - Inputs: Memory backing provider (`RegionMapper`) or page-aligned fallback, worker topology
//!   (`(worker_idx, numa_node, cache_share_bytes)`), and capacity allocations from `Shares` and
//!   `Plan` for `numbers`, per-worker `scratch`, and shared `transforms`.
//! - Outputs: `ArenaSet` (`std::alloc::Allocator` arenas for `numbers`, each worker's `scratch`,
//!   and shared `transforms`, plus `Copy` allocator handles `NumbersAlloc`, `ScratchAlloc`, and
//!   `TransformsAlloc` for `Vec<T, A>` and `Box<T, A>`), NUMA-local worker first-touch, and
//!   combined `MappingReport` + `ArenaStats`. What the three arenas commit is counted together on
//!   one `CommitLedger` against the cap the run sets: free memory goes back before more is
//!   taken, whether it is free pages of a region, pages inside a slab's free blocks or the unused
//!   pieces of a large-page pool, and then what is kept only to spare work (`GiveUp`): the
//!   buffers that workers keep for their next use (`IdleBuffers`), and the tables that products
//!   share. Buffers go back only while they wait for that use, so a run whose data leaves no
//!   room for them has its workers keep none (`keeping_no_buffers`), and it learns what a piece
//!   of its work holds from one that it runs alone (`most_held_by`). So the arenas hold no more
//!   than the cap while the data in use fits it, and `ArenaUsageStats` reports the most they
//!   held and the most by which they stood over the cap.
//! - Data format: 64-byte cache-line aligned LIFO/coalescing sub-allocations in per-worker slabs
//!   and whole-page (4096-byte) best-fit coalescing blocks in plan-assigned NUMA `Region`s.
//! - Work & bytes moved: O(1) LIFO bump/pop in worker subtree and scratch regions; O(log blocks)
//!   best-fit neighbor-coalescing in plan-assigned `Region`s. A committed page faults once while
//!   the arenas are under their cap; at the cap, pages that are given back fault again when they
//!   are next taken, and pieces of a large-page pool that are given back do not come again.

use std::alloc::{AllocError, Allocator, GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappingReport {
    pub huge_pages_used: bool,
    pub huge_pages_refused: bool,
    pub pinned_used: bool,
    pub pin_refused: bool,
    /// The region's backing cannot be given back a part at a time: large pages that the system
    /// keeps whole and locked. Huge pages that the system hands out on request and takes back
    /// like any others leave this unset, and the arenas return what they free.
    pub backing_fixed: bool,
    /// Where a region's fixed backing was reserved in pieces that go back to the system one by
    /// one: the bytes of a piece. Zero where such a backing goes back whole or not at all.
    pub piece_bytes: usize,
}

impl MappingReport {
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.huge_pages_used |= other.huge_pages_used;
        self.huge_pages_refused |= other.huge_pages_refused;
        self.pinned_used |= other.pinned_used;
        self.pin_refused |= other.pin_refused;
        self.backing_fixed |= other.backing_fixed;
        self.piece_bytes = self.piece_bytes.max(other.piece_bytes);
    }
}

/// OS-agnostic trait handed in from `platform` so `engine` never names an OS.
pub trait RegionMapper: Send + Sync {
    /// Reserve `bytes` of virtual address space near `numa_node`.
    fn reserve_region(
        &self,
        bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)>;
    /// Reserve `bytes` of virtual address space near `numa_node` whose backing can be returned
    /// incrementally via `decommit_range` (never locking non-decommittable `MAP_HUGETLB` /
    /// `MEM_LARGE_PAGES` on overflow regions or worker slabs).
    fn reserve_decommittable_region(
        &self,
        bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        self.reserve_region(bytes, numa_node)
    }
    /// Reserve up to `max_bytes` (and at least `min_bytes`) of fixed large-page backing near
    /// `numa_node`, stepping down gracefully if OS large-page headroom is smaller than
    /// `max_bytes`. Returning `None` tells the caller to use `reserve_decommittable_region`
    /// instead. Returned regions must never exceed `max_bytes`.
    fn reserve_bounded_large_region(
        &self,
        max_bytes: usize,
        min_bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        let _ = (max_bytes, min_bytes, numa_node);
        None
    }
    /// The same for a region that the arenas may have to give back while a part of it is in use:
    /// reserved in pieces of `piece_bytes` (see `MappingReport`) that lie one after the other from
    /// its start to its end, each of which `release_pieces` can let go. A mapper whose large pages
    /// only go back together leaves `piece_bytes` at zero, as here.
    fn reserve_large_region_in_pieces(
        &self,
        max_bytes: usize,
        min_bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        self.reserve_bounded_large_region(max_bytes, min_bytes, numa_node)
    }
    /// Release `[ptr .. ptr + len)`, whole pieces of a region reserved in pieces of `piece_bytes`,
    /// the address range with the backing: the arenas do not come back to it.
    unsafe fn release_pieces(&self, ptr: *mut u8, len: usize, piece_bytes: usize) {
        let _ = piece_bytes;
        unsafe { self.release_region(ptr, len) };
    }
    /// Commit and optionally pin `[ptr .. ptr + len)` on `numa_node` when first needed.
    fn commit_range(
        &self,
        ptr: *mut u8,
        len: usize,
        numa_node: usize,
    ) -> Result<MappingReport, ()>;
    /// As `commit_range`, and the system is to back nothing beyond the range. One that answers
    /// the first touch with a large page takes all of it where only a part is committed, and the
    /// arenas do not count the rest.
    fn commit_range_exactly(
        &self,
        ptr: *mut u8,
        len: usize,
        numa_node: usize,
    ) -> Result<MappingReport, ()> {
        self.commit_range(ptr, len, numa_node)
    }
    /// Return physical backing for `[ptr .. ptr + len)` while keeping the virtual range reserved.
    unsafe fn decommit_range(&self, _ptr: *mut u8, _len: usize) {}
    /// Release a previously reserved region.
    unsafe fn release_region(&self, base: *mut u8, reserved_len: usize);
}

/// Fallback page-aligned mapper used when `EngineConfig.region_mapper` is `None` (e.g. synthetic
/// unit/gate tests), so all three `Allocator` arenas still run identically without OS hooks.
struct SystemRegionMapper;

impl RegionMapper for SystemRegionMapper {
    fn reserve_region(
        &self,
        bytes: usize,
        _numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        let len = bytes.div_ceil(REGION_PAGE) * REGION_PAGE;
        if len == 0 {
            return None;
        }
        let layout = Layout::from_size_align(len, REGION_PAGE).ok()?;
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        if p.is_null() {
            None
        } else {
            Some((
                p,
                len,
                MappingReport {
                    huge_pages_refused: true,
                    pin_refused: true,
                    ..MappingReport::default()
                },
            ))
        }
    }

    fn commit_range(
        &self,
        _ptr: *mut u8,
        _len: usize,
        _numa_node: usize,
    ) -> Result<MappingReport, ()> {
        Ok(MappingReport {
            huge_pages_refused: true,
            pin_refused: true,
            ..MappingReport::default()
        })
    }

    unsafe fn release_region(&self, base: *mut u8, reserved_len: usize) {
        if !base.is_null() && reserved_len > 0 {
            if let Ok(layout) = Layout::from_size_align(reserved_len, REGION_PAGE) {
                unsafe { std::alloc::dealloc(base, layout) };
            }
        }
    }
}

static SYSTEM_REGION_MAPPER: SystemRegionMapper = SystemRegionMapper;

/// Blocks of at least this many bytes in `Numbers` (above subtree depth) and `Transforms` come
/// from whole-page `Region`s; smaller blocks come from per-worker 64-byte LIFO/coalescing slabs.
pub const REGION_MIN_BLOCK: usize = 64 * 1024;

/// What a worker's scratch may ask for: eight times its cache share, for the tiles and rows
/// that a product's sweeps hold at once. The planner sets this much aside when it commits
/// memory, and the scratch slabs are given room for it (`scratch_reserve_bytes`), so what the
/// arenas may take and what the plan counts cannot drift apart.
pub fn scratch_demand_bytes(cache_share_bytes: u64) -> u64 {
    cache_share_bytes
        .max(REGION_MIN_BLOCK as u64)
        .saturating_mul(8)
}

/// The room a worker's scratch slab is given: what its scratch may ask for, within a quarter of
/// the memory shared out among the workers. Scratch beyond a slab's room comes from the system.
pub fn scratch_reserve_bytes(cache_share_bytes: u64, usable_ram_cap: u64, workers: usize) -> usize {
    let nw = workers.max(1);
    let max_scratch_total = if usable_ram_cap < 768 * 1024 * 1024 {
        usable_ram_cap / 12
    } else {
        usable_ram_cap / 4
    };
    let max_virt_pw = (max_scratch_total / (nw as u64)).max(REGION_MIN_BLOCK as u64) as usize;
    let cache_b = (cache_share_bytes as usize).clamp(REGION_MIN_BLOCK, max_virt_pw);
    (scratch_demand_bytes(cache_b as u64).min(usize::MAX as u64) as usize)
        .min(max_virt_pw.max(cache_b))
}
/// Blocks of at least this many bytes in a `Region` are cut from the high end downward, smaller
/// ones from its start upward so transient multi-megabyte workspaces never split smaller blocks.
pub const REGION_LARGE_BLOCK: usize = 8 * 1024 * 1024;
const REGION_PAGE: usize = 4096;
/// Unused middle of a `Region` is committed in steps of up to 64 MiB.
const REGION_COMMIT_PAGES: u64 = ((64 * 1024 * 1024) / REGION_PAGE) as u64;
/// Minimum alignment (one 64-byte cache line) for all arena allocations.
const ALIGN_FLOOR: usize = 64;
/// Per-worker `LifoSlab` commits backing memory in 2 MiB steps.
const LIFO_COMMIT_LINES: u64 = ((2 * 1024 * 1024) / ALIGN_FLOOR) as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaKind {
    Numbers,
    Scratch,
    Transforms,
}

/// Summary of peak and live byte usage across the three Section 10 arenas.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArenaUsageStats {
    pub numbers_live_bytes: u64,
    pub numbers_peak_bytes: u64,
    pub numbers_subtree_lifo_peak_bytes: u64,
    pub numbers_region_peak_bytes: u64,
    pub scratch_live_bytes: u64,
    pub scratch_peak_bytes: u64,
    pub transforms_live_bytes: u64,
    pub transforms_peak_bytes: u64,
    /// Number of allocations that fell back to `std::alloc::System` while an `ArenaSet` was bound.
    pub sys_fallback_allocs: u64,
    /// Total bytes served by `std::alloc::System` fallbacks while an `ArenaSet` was bound.
    pub sys_fallback_bytes: u64,
    /// Most the three arenas had committed together.
    pub committed_peak_bytes: u64,
    /// Most by which that stood over the cap the run set: zero in a run that kept within it.
    pub over_cap_peak_bytes: u64,
    /// The cap: the most the three arenas may commit together.
    pub cap_bytes: u64,
    /// Most that was in use from `std::alloc::System` at once while an `ArenaSet` was bound,
    /// counted an arena at a time.
    pub sys_fallback_peak_bytes: u64,
}

/// The free blocks of one zone, by address (for joining neighbours) and by size (for best fit),
/// indexed by 64-bit unit counts so regions and slabs scale to the full 2^64 reference machine.
#[derive(Default)]
struct FreeList {
    /// First unit -> unit count. No two blocks are adjacent.
    by_addr: BTreeMap<u64, u64>,
    /// The same blocks as `(unit count, first unit)`.
    by_size: BTreeSet<(u64, u64)>,
}

impl FreeList {
    fn insert(&mut self, start: u64, len: u64) {
        self.by_addr.insert(start, len);
        self.by_size.insert((len, start));
    }

    fn remove(&mut self, start: u64, len: u64) {
        self.by_addr.remove(&start);
        self.by_size.remove(&(len, start));
    }

    /// Take `need` units from the smallest block that has them; the rest of it stays free.
    fn take_best_fit(&mut self, need: u64) -> Option<u64> {
        let &(len, start) = self.by_size.range((need, 0)..).next()?;
        self.remove(start, len);
        if len > need {
            self.insert(start + need, len - need);
        }
        Some(start)
    }

    /// Take `need` pages from the smallest block that has a backed `[start, start + need)` head
    /// or `[start + len - need, start + len)` tail.
    fn take_best_fit_backed(&mut self, need: u64, unbacked: &BTreeMap<u64, u64>) -> Option<u64> {
        for &(len, st) in self.by_size.range((need, 0)..) {
            if !Region::has_unbacked(unbacked, st, st + need) {
                self.remove(st, len);
                if len > need {
                    self.insert(st + need, len - need);
                }
                return Some(st);
            }
            if len > need && !Region::has_unbacked(unbacked, st + len - need, st + len) {
                self.remove(st, len);
                self.insert(st, len - need);
                return Some(st + len - need);
            }
        }
        None
    }

    /// Join `[start, start + len)` with the free blocks touching it, which leave the list, and
    /// return the joined stretch.
    fn join(&mut self, mut start: u64, mut len: u64, with_below: bool) -> (u64, u64) {
        if with_below {
            if let Some((&prev, &prev_len)) = self.by_addr.range(..start).next_back() {
                if prev + prev_len == start {
                    self.remove(prev, prev_len);
                    start = prev;
                    len += prev_len;
                }
            }
        }
        if let Some(&next_len) = self.by_addr.get(&(start + len)) {
            self.remove(start + len, next_len);
            len += next_len;
        }
        (start, len)
    }

    /// Return units that were taken out of this list and not used, joined with the free blocks
    /// that they touch.
    fn put_back(&mut self, start: u64, len: u64) {
        let (start, len) = self.join(start, len, true);
        self.insert(start, len);
    }

    /// Extend a live block ending at `end` by `extra` units out of the free block starting there.
    fn take_at(&mut self, end: u64, extra: u64) -> bool {
        match self.by_addr.get(&end).copied() {
            Some(next_len) if next_len >= extra => {
                self.remove(end, next_len);
                if next_len > extra {
                    self.insert(end + extra, next_len - extra);
                }
                true
            }
            _ => false,
        }
    }
}

/// Enters `[from, to)` in a map of page intervals (`first page -> pages`, no two of which
/// touch), joined with those it touches.
fn add_gap(gaps: &mut BTreeMap<u64, u64>, from: u64, to: u64) {
    if from >= to {
        return;
    }
    let (mut lo, mut hi) = (from, to);
    while let Some((&start, &len)) = gaps.range(..=hi).next_back() {
        if start + len < lo {
            break;
        }
        gaps.remove(&start);
        lo = lo.min(start);
        hi = hi.max(start + len);
    }
    gaps.insert(lo, hi - lo);
}

/// The parts of `[from, to)` that lie in the intervals, in their order.
fn gaps_within(gaps: &BTreeMap<u64, u64>, from: u64, to: u64) -> Vec<(u64, u64)> {
    if from >= to {
        return Vec::new();
    }
    let first = gaps
        .range(..=from)
        .next_back()
        .filter(|&(&start, &len)| start + len > from);
    first
        .into_iter()
        .chain(gaps.range((from + 1)..to))
        .map(|(&start, &len)| (start.max(from), (start + len).min(to)))
        .collect()
}

/// The parts of `[from, to)` that lie outside the intervals, in their order.
fn outside_gaps(gaps: &BTreeMap<u64, u64>, from: u64, to: u64) -> Vec<(u64, u64)> {
    let mut rest = Vec::new();
    let mut cur = from;
    for (start, end) in gaps_within(gaps, from, to) {
        if cur < start {
            rest.push((cur, start));
        }
        cur = end;
    }
    if cur < to {
        rest.push((cur, to));
    }
    rest
}

/// Takes `[from, to)` out of the intervals and returns the parts of it that were in them.
fn cut_gaps(gaps: &mut BTreeMap<u64, u64>, from: u64, to: u64) -> Vec<(u64, u64)> {
    let cut = gaps_within(gaps, from, to);
    for &(a, b) in &cut {
        let (start, len) = gaps
            .range(..=a)
            .next_back()
            .map(|(&start, &len)| (start, len))
            .expect("a part of an interval lies in it");
        gaps.remove(&start);
        if start < a {
            gaps.insert(start, a - start);
        }
        if b < start + len {
            gaps.insert(b, start + len - b);
        }
    }
    cut
}

/// Lines of a slab in one page.
const PAGE_LINES: u64 = (REGION_PAGE / ALIGN_FLOOR) as u64;

/// Per-worker 64-byte cache-line LIFO slab with O(1) bump/pop on LIFO discipline and neighbor
/// coalescing when a recursive merge allocates its parent before dropping its two children.
struct LifoSlab {
    base: usize,
    total_lines: u64,
    /// Pages `[0, committed_pages)` are committed, all but those in `holes`.
    committed_pages: u64,
    /// Pages that went back to the system from inside free blocks, `first page -> pages`: they
    /// are committed again when a block next takes them.
    holes: BTreeMap<u64, u64>,
    head_lines: u64,
    touched_lines: u64,
    numa_node: usize,
    mapper: &'static dyn RegionMapper,
    free: FreeList,
    live_lines: u64,
    peak_live_lines: u64,
    report: MappingReport,
    ledger: Option<Arc<CommitLedger>>,
}

impl LifoSlab {
    fn new(mapper: &'static dyn RegionMapper, bytes: usize, numa_node: usize) -> Option<Self> {
        if bytes < REGION_PAGE {
            return None;
        }
        let (ptr, len, report) = mapper.reserve_decommittable_region(bytes, numa_node)?;
        if ptr.is_null() || !(ptr as usize).is_multiple_of(ALIGN_FLOOR) {
            if !ptr.is_null() {
                unsafe { mapper.release_region(ptr, len) };
            }
            return None;
        }
        let total_lines = (len / ALIGN_FLOOR) as u64;
        let committed_pages = if report.backing_fixed {
            total_lines.div_ceil(PAGE_LINES)
        } else {
            0
        };
        Some(Self {
            base: ptr as usize,
            total_lines,
            committed_pages,
            holes: BTreeMap::new(),
            head_lines: 0,
            touched_lines: 0,
            numa_node,
            mapper,
            free: FreeList::default(),
            live_lines: 0,
            peak_live_lines: 0,
            report,
            ledger: None,
        })
    }

    #[inline]
    fn owns(&self, ptr: *const u8) -> bool {
        let a = ptr as usize;
        self.base != 0
            && self.total_lines > 0
            && a >= self.base
            && a - self.base < (self.total_lines as usize) * ALIGN_FLOOR
    }

    /// Counts what this slab commits on `ledger`.
    fn on_ledger(mut self, ledger: &Arc<CommitLedger>) -> Self {
        if self.committed_pages > 0 {
            ledger.add(self.committed_pages);
        }
        self.ledger = Some(Arc::clone(ledger));
        self
    }

    #[inline]
    fn page_ptr(&self, page: u64) -> *mut u8 {
        (self.base + (page as usize) * REGION_PAGE) as *mut u8
    }

    /// Takes room for `pages` on the ledger and has free memory given back until it is there:
    /// what the other slabs and the regions hold, and then the pages inside this slab's own free
    /// blocks. False where live data leaves no room and the request may not pass the cap.
    fn take_room(&mut self, pages: u64) -> bool {
        let Some(ledger) = self.ledger.clone() else {
            return true;
        };
        let min_batch = ledger.min_reclaim_batch_pages();
        while !ledger.try_reserve(pages) {
            let must = ledger.shortfall(pages);
            let mut got =
                ledger.reclaim_elsewhere(std::ptr::null(), &raw const *self, must, must.max(min_batch));
            if got < must {
                got += self.give_back_holes(must - got);
            }
            if got == 0 {
                return ledger.pass_cap(pages);
            }
        }
        true
    }

    /// Commits the lines up to `needed_lines` that lie above what the slab has committed.
    fn ensure_committed(&mut self, needed_lines: u64) -> bool {
        if needed_lines <= self.committed_pages * PAGE_LINES {
            return true;
        }
        if needed_lines > self.total_lines {
            return false;
        }
        // Scale commit granularity proportionally to slab size (`64 KiB`..`2 MiB`) so small
        // tight-RAM profiles do not pre-commit 96 MiB of empty tail across 48 worker slabs while
        // large slabs keep full 2 MiB steps.
        let min_step = 16u64; // 64 KiB
        let total_pages = self.total_lines.div_ceil(PAGE_LINES);
        let step = (LIFO_COMMIT_LINES / PAGE_LINES).min(total_pages.div_ceil(8).max(min_step));
        let needed = needed_lines.div_ceil(PAGE_LINES);
        let mut target = needed.div_ceil(step).saturating_mul(step).min(total_pages);
        if let Some(ledger) = &self.ledger
            && !ledger.try_reserve(target - self.committed_pages)
        {
            // When the 2 MiB growth step would cross the cap, fall back to exact-page commit so
            // 16 worker slabs never accumulate 32 MiB of unused committed tail on tight OOC caps!
            target = needed;
            if !self.take_room(target - self.committed_pages) {
                return false;
            }
        }
        let ptr = self.page_ptr(self.committed_pages);
        let end_bytes = ((target as usize) * REGION_PAGE).min((self.total_lines as usize) * ALIGN_FLOOR);
        let commit_bytes = end_bytes - (self.committed_pages as usize) * REGION_PAGE;
        match commit_counted(self.mapper, self.ledger.as_ref(), ptr, commit_bytes, self.numa_node) {
            Ok(rep) => {
                self.report.merge(rep);
                self.committed_pages = target;
                true
            }
            Err(()) => {
                if let Some(ledger) = &self.ledger {
                    ledger.sub(target - self.committed_pages);
                }
                false
            }
        }
    }

    /// Commits again the pages of lines `[from, to)` that went back, and tells whether there were
    /// any: `None` where the system refuses them, or the ledger.
    fn fill_holes(&mut self, from: u64, to: u64) -> Option<bool> {
        if self.holes.is_empty() {
            return Some(false);
        }
        let (first, end) = (from / PAGE_LINES, to.div_ceil(PAGE_LINES));
        let pages: u64 = gaps_within(&self.holes, first, end)
            .iter()
            .map(|&(a, b)| b - a)
            .sum();
        if pages == 0 {
            return Some(false);
        }
        if !self.take_room(pages) {
            return None;
        }
        let parts = cut_gaps(&mut self.holes, first, end);
        for (i, &(a, b)) in parts.iter().enumerate() {
            let len = ((b - a) as usize) * REGION_PAGE;
            match commit_counted(
                self.mapper,
                self.ledger.as_ref(),
                self.page_ptr(a),
                len,
                self.numa_node,
            ) {
                Ok(rep) => self.report.merge(rep),
                Err(()) => {
                    // What was not committed stays away, and the room taken for it goes back.
                    for &(a, b) in &parts[i..] {
                        add_gap(&mut self.holes, a, b);
                        if let Some(ledger) = &self.ledger {
                            ledger.sub(b - a);
                        }
                    }
                    return None;
                }
            }
        }
        Some(true)
    }

    /// Gives back up to `want_pages` of the pages above what the slab has in use: it commits
    /// them again when it grows that far.
    fn give_back_idle(&mut self, want_pages: u64) -> u64 {
        if self.report.backing_fixed {
            return 0;
        }
        let in_use = self.head_lines.div_ceil(PAGE_LINES);
        let mut got = 0u64;
        while got < want_pages && self.committed_pages > in_use {
            // Pages that went back before are not given back twice.
            let held = outside_gaps(&self.holes, in_use, self.committed_pages);
            let Some(&(a, b)) = held.last() else {
                cut_gaps(&mut self.holes, in_use, self.committed_pages);
                self.committed_pages = in_use;
                break;
            };
            let keep = a.max(b.saturating_sub(want_pages - got));
            unsafe {
                self.mapper
                    .decommit_range(self.page_ptr(keep), ((b - keep) as usize) * REGION_PAGE);
            }
            cut_gaps(&mut self.holes, b, self.committed_pages);
            self.committed_pages = keep;
            got += b - keep;
        }
        self.touched_lines = self.touched_lines.min(self.committed_pages * PAGE_LINES);
        if let Some(ledger) = &self.ledger {
            ledger.sub(got);
        }
        got
    }

    /// Gives back up to `want_pages` of the whole pages that lie inside this slab's free blocks,
    /// those of the largest blocks first. Children that are freed under the parent merged from
    /// them leave such blocks, and what they held would otherwise stay committed until the parent
    /// is freed too.
    fn give_back_holes(&mut self, want_pages: u64) -> u64 {
        if self.report.backing_fixed {
            return 0;
        }
        let mut left = want_pages;
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for &(len, start) in self.free.by_size.iter().rev() {
            if left == 0 || len < PAGE_LINES {
                break;
            }
            let (first, end) = (start.div_ceil(PAGE_LINES), (start + len) / PAGE_LINES);
            for (a, b) in outside_gaps(&self.holes, first, end) {
                let b = b.min(a + left);
                if a < b {
                    spans.push((a, b));
                    left -= b - a;
                }
            }
        }
        for &(a, b) in &spans {
            unsafe {
                self.mapper
                    .decommit_range(self.page_ptr(a), ((b - a) as usize) * REGION_PAGE);
            }
            add_gap(&mut self.holes, a, b);
        }
        let got = want_pages - left;
        if let Some(ledger) = &self.ledger {
            ledger.sub(got);
        }
        got
    }

    /// Commit and write-touch `[0 .. touch_bytes)` on the calling worker thread so physical pages
    /// are faulted onto that worker's local NUMA node before compute begins.
    fn first_touch(&mut self, touch_bytes: usize) {
        let want_lines = (touch_bytes.div_ceil(ALIGN_FLOOR) as u64).min(self.total_lines);
        if want_lines == 0
            || self.fill_holes(0, want_lines).is_none()
            || !self.ensure_committed(want_lines)
        {
            return;
        }
        let end_bytes = (want_lines as usize) * ALIGN_FLOOR;
        let mut off = (self.touched_lines as usize) * ALIGN_FLOOR;
        while off < end_bytes {
            unsafe {
                std::ptr::write_volatile((self.base + off) as *mut u8, 0);
            }
            off += REGION_PAGE;
        }
        self.touched_lines = self.touched_lines.max(want_lines);
    }

    /// Takes `need` lines from a free block, one whose pages are all there if there is one, and
    /// tells whether pages had to be committed for them.
    fn take_free(&mut self, need: u64) -> Option<(u64, bool)> {
        if self.holes.is_empty() {
            return self.free.take_best_fit(need).map(|start| (start, false));
        }
        let held = self.free.by_size.range((need, 0)..).find_map(|&(len, start)| {
            [start, start + len - need]
                .into_iter()
                .find(|&at| {
                    let (first, end) = (at / PAGE_LINES, (at + need).div_ceil(PAGE_LINES));
                    !Region::has_unbacked(&self.holes, first, end)
                })
                .map(|at| (start, len, at))
        });
        if let Some((start, len, at)) = held {
            self.free.remove(start, len);
            if at > start {
                self.free.insert(start, at - start);
            }
            if at + need < start + len {
                self.free.insert(at + need, start + len - at - need);
            }
            return Some((at, false));
        }
        let start = self.free.take_best_fit(need)?;
        match self.fill_holes(start, start + need) {
            Some(filled) => Some((start, filled)),
            None => {
                self.free.put_back(start, need);
                None
            }
        }
    }

    /// Allocate at least `bytes` (aligned to `align <= 4096`), returning `(ptr, cap_bytes, virgin)`.
    fn take(&mut self, bytes: usize, align: usize) -> Option<(*mut u8, usize, bool)> {
        if bytes == 0 || align > REGION_PAGE {
            return None;
        }
        let need = bytes.div_ceil(ALIGN_FLOOR) as u64;
        if need == 0 || need > self.total_lines {
            return None;
        }
        if align <= ALIGN_FLOOR {
            if let Some((start, filled)) = self.take_free(need) {
                self.live_lines += need;
                self.peak_live_lines = self.peak_live_lines.max(self.live_lines);
                let ptr = (self.base + (start as usize) * ALIGN_FLOOR) as *mut u8;
                return Some((ptr, (need as usize) * ALIGN_FLOOR, filled));
            }
        }
        let align_lines = (align.max(ALIGN_FLOOR) / ALIGN_FLOOR) as u64;
        let aligned_start = if align_lines <= 1 {
            self.head_lines
        } else {
            self.head_lines.div_ceil(align_lines) * align_lines
        };
        let new_head = aligned_start.checked_add(need)?;
        if new_head > self.total_lines {
            return None;
        }
        let filled = self.fill_holes(aligned_start, new_head)?;
        if !self.ensure_committed(new_head) {
            return None;
        }
        if aligned_start > self.head_lines {
            self.free
                .put_back(self.head_lines, aligned_start - self.head_lines);
        }
        let virgin = filled || aligned_start >= self.touched_lines;
        self.head_lines = new_head;
        self.touched_lines = self.touched_lines.max(new_head);
        self.live_lines += need;
        self.peak_live_lines = self.peak_live_lines.max(self.live_lines);
        let ptr = (self.base + (aligned_start as usize) * ALIGN_FLOOR) as *mut u8;
        Some((ptr, (need as usize) * ALIGN_FLOOR, virgin))
    }

    unsafe fn give(&mut self, ptr: *mut u8, bytes: usize) {
        let start = ((ptr as usize - self.base) / ALIGN_FLOOR) as u64;
        let len = bytes.div_ceil(ALIGN_FLOOR) as u64;
        self.live_lines = self.live_lines.saturating_sub(len);
        let (j_start, j_len) = self.free.join(start, len, true);
        if j_start + j_len == self.head_lines {
            self.head_lines = j_start;
        } else {
            self.free.insert(j_start, j_len);
        }
    }

    unsafe fn resize(&mut self, ptr: *mut u8, old_bytes: usize, new_bytes: usize) -> Option<usize> {
        let start = ((ptr as usize - self.base) / ALIGN_FLOOR) as u64;
        let old_l = old_bytes.div_ceil(ALIGN_FLOOR) as u64;
        let new_l = new_bytes.div_ceil(ALIGN_FLOOR) as u64;
        if new_l == 0 || new_l > self.total_lines {
            return None;
        }
        if new_l == old_l {
            return Some((new_l as usize) * ALIGN_FLOOR);
        }
        if new_l < old_l {
            let rem = old_l - new_l;
            self.live_lines = self.live_lines.saturating_sub(rem);
            let (js, jl) = self.free.join(start + new_l, rem, false);
            if js + jl == self.head_lines {
                self.head_lines = js;
            } else {
                self.free.insert(js, jl);
            }
            return Some((new_l as usize) * ALIGN_FLOOR);
        }
        let extra = new_l - old_l;
        let end = start + old_l;
        if end == self.head_lines {
            let new_head = end.checked_add(extra)?;
            if new_head > self.total_lines {
                return None;
            }
            self.fill_holes(end, new_head)?;
            if !self.ensure_committed(new_head) {
                return None;
            }
            self.head_lines = new_head;
            self.touched_lines = self.touched_lines.max(new_head);
            self.live_lines += extra;
            self.peak_live_lines = self.peak_live_lines.max(self.live_lines);
            Some((new_l as usize) * ALIGN_FLOOR)
        } else if self.free.take_at(end, extra) {
            if self.fill_holes(end, end + extra).is_none() {
                self.free.put_back(end, extra);
                return None;
            }
            self.live_lines += extra;
            self.peak_live_lines = self.peak_live_lines.max(self.live_lines);
            Some((new_l as usize) * ALIGN_FLOOR)
        } else {
            None
        }
    }
}

impl Drop for LifoSlab {
    fn drop(&mut self) {
        if let Some(ledger) = &self.ledger {
            ledger.sub(self.committed_pages - self.holes.values().sum::<u64>());
        }
        if self.base != 0 && self.total_lines > 0 {
            unsafe {
                self.mapper.release_region(
                    self.base as *mut u8,
                    (self.total_lines as usize) * ALIGN_FLOOR,
                );
            }
            self.base = 0;
            self.total_lines = 0;
        }
    }
}

// ---- What the arenas have committed together -------------------------------------------------

/// The pages that the arenas of one run have committed together, against the most they may: the
/// RAM in the profile less the share left to the system (Section 10). A region or a slab takes
/// room on the ledger before it commits pages. Where the room is not there, free memory is given
/// back first: the region's own free pages, then those of the other regions, then the pages that
/// the workers' slabs hold above what they have in use, and then a large-page pool that is idle.
/// Where that is not enough for the data at hand, the pages inside the slabs' free blocks follow,
/// and the free pieces of a large-page pool in use, then the buffers that workers keep for their
/// next use, and last the tables that no product is using (`ask_for_room`). Nothing the arenas
/// hold and do not use is then kept from the data that needs it, and the three together hold no
/// more than the plan committed while the data in use fits it; data in use beyond it is committed
/// all the same, and the most by which it stood over the cap is kept for the run's report.
pub struct CommitLedger {
    backed_pages: AtomicU64,
    cap_pages: AtomicU64,
    peak_pages: AtomicU64,
    /// Most by which the committed pages stood over the cap: live data that no giving back
    /// could make room for. Zero in a run that kept within its plan.
    over_cap_peak_pages: AtomicU64,
    /// The cap is low: what is committed is backed exactly (`EXACT_BELOW_CAP_PER_WORKER`).
    exact: AtomicBool,
    regions: Mutex<Vec<Weak<Region>>>,
    slabs: Mutex<Vec<Weak<Mutex<Option<LifoSlab>>>>>,
}

/// Below this cap for each worker the arenas have the system back their ranges exactly
/// (`RegionMapper::commit_range_exactly`). A large page of which only a part is committed lies at
/// the end of nearly every worker's slab and of many a block: with sixteen workers they held up
/// to 15 MiB in 400 MiB of memory, and up to 55 MiB from 1 GiB on, that the ledger did not show,
/// nearly all that such runs leave beside their arenas. With more memory they hold no more than
/// that, and a run leaves more.
const EXACT_BELOW_CAP_PER_WORKER: u64 = 96 * 1024 * 1024;

/// Commits a range that is counted on `ledger`, if there is one.
fn commit_counted(
    mapper: &dyn RegionMapper,
    ledger: Option<&Arc<CommitLedger>>,
    ptr: *mut u8,
    len: usize,
    numa_node: usize,
) -> Result<MappingReport, ()> {
    if ledger.is_some_and(|l| l.exact.load(Ordering::Relaxed)) {
        mapper.commit_range_exactly(ptr, len, numa_node)
    } else {
        mapper.commit_range(ptr, len, numa_node)
    }
}

impl CommitLedger {
    fn new() -> Self {
        Self {
            backed_pages: AtomicU64::new(0),
            cap_pages: AtomicU64::new(u64::MAX),
            peak_pages: AtomicU64::new(0),
            over_cap_peak_pages: AtomicU64::new(0),
            exact: AtomicBool::new(false),
            regions: Mutex::new(Vec::new()),
            slabs: Mutex::new(Vec::new()),
        }
    }

    fn register_slab(&self, slab: &Arc<Mutex<Option<LifoSlab>>>) {
        let mut g = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        g.retain(|w| w.strong_count() > 0);
        g.push(Arc::downgrade(slab));
    }

    fn register(&self, region: &Arc<Region>) {
        let mut g = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        g.retain(|w| w.strong_count() > 0);
        g.push(Arc::downgrade(region));
    }

    fn add(&self, pages: u64) {
        let now = self.backed_pages.fetch_add(pages, Ordering::Relaxed) + pages;
        self.peak_pages.fetch_max(now, Ordering::Relaxed);
        let cap = self.cap_pages.load(Ordering::Relaxed);
        if now > cap {
            self.over_cap_peak_pages.fetch_max(now - cap, Ordering::Relaxed);
        }
    }

    /// Counts `pages` that no giving back could make room for, over the cap, where the request
    /// at hand may have them (`ask_for_room`), and refuses them otherwise.
    fn pass_cap(&self, pages: u64) -> bool {
        AT_CAP.with(|c| {
            if c.get() == AtCap::Pass {
                self.add(pages);
                return true;
            }
            c.set(AtCap::Refused);
            false
        })
    }

    fn sub(&self, pages: u64) {
        let _ = self
            .backed_pages
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(pages)));
    }

    /// Takes `pages` of the room that is left under the cap, and tells whether it was there.
    /// The pages are counted from this moment, before they are committed, so two threads never
    /// take the same room.
    fn try_reserve(&self, pages: u64) -> bool {
        let cap = self.cap_pages.load(Ordering::Relaxed);
        match self
            .backed_pages
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                v.checked_add(pages).filter(|&now| now <= cap)
            }) {
            Ok(before) => {
                self.peak_pages.fetch_max(before + pages, Ordering::Relaxed);
                true
            }
            Err(_) => false,
        }
    }

    /// Pages that can be committed before the arenas stand at the cap.
    fn room(&self) -> u64 {
        let cap = self.cap_pages.load(Ordering::Relaxed);
        cap.saturating_sub(self.backed_pages.load(Ordering::Relaxed))
    }

    /// Pages by which committing `more` would pass the cap.
    fn shortfall(&self, more: u64) -> u64 {
        self.backed_pages
            .load(Ordering::Relaxed)
            .saturating_add(more)
            .saturating_sub(self.cap_pages.load(Ordering::Relaxed))
    }

    /// Minimum batch of pages to decommit when reclaiming at the cap, preventing 16-core
    /// `MEM_DECOMMIT` TLB-shootdown storms on small allocations while preserving ~90% of warm pages.
    fn min_reclaim_batch_pages(&self) -> u64 {
        let cap = self.cap_pages.load(Ordering::Relaxed);
        if cap == u64::MAX {
            0
        } else {
            (cap / 16).clamp(1024, 8192)
        }
    }

    /// Has the regions other than `asker` give back free pages, and then the workers' slabs other
    /// than `own_slab` the pages above what they have in use, until `want` have come back or none
    /// is left. Where those do not bring the `must` that the data at hand needs, what costs more
    /// to give back follows: the pages inside the slabs' free blocks, which fault again, and the
    /// free pieces of a large-page pool in use, which do not come again.
    ///
    /// The asker holds its own lock meanwhile, so whom it may wait for follows an order: a slab
    /// comes before every region, and the regions stand in the order of their addresses. The
    /// asker waits for a region that comes after it, and passes over one that comes before it,
    /// or a slab, where another thread is working in it. No two then wait for each other. What
    /// is passed over is busy for an instant only, so the round is made several times. A
    /// large-page pool asks for nothing itself, so it can always be waited for.
    fn reclaim_elsewhere(
        &self,
        asker: *const Region,
        own_slab: *const LifoSlab,
        must: u64,
        want: u64,
    ) -> u64 {
        let regions: Vec<Arc<Region>> = {
            let g = self.regions.lock().unwrap_or_else(|e| e.into_inner());
            g.iter().filter_map(Weak::upgrade).collect()
        };
        let slabs: Vec<Arc<Mutex<Option<LifoSlab>>>> = {
            let g = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            g.iter()
                .filter_map(Weak::upgrade)
                .filter(|slot| {
                    let from = Arc::as_ptr(slot) as usize;
                    let own = own_slab as usize;
                    !(from..from + size_of::<Mutex<Option<LifoSlab>>>()).contains(&own)
                })
                .collect()
        };
        // What a slab gives back, or `None` where another thread is working in it.
        let from_slab = |slot: &Mutex<Option<LifoSlab>>, give: fn(&mut LifoSlab, u64) -> u64, n| {
            let mut g = match slot.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return None,
            };
            Some(g.as_mut().map_or(0, |slab| give(slab, n)))
        };
        let mut got = 0u64;
        for round in 0..32 {
            if round > 0 {
                std::thread::yield_now();
            }
            let mut busy = false;
            for r in &regions {
                if got >= want {
                    return got;
                }
                if std::ptr::eq(Arc::as_ptr(r), asker) {
                    continue;
                }
                let comes_after = (Arc::as_ptr(r) as usize) > (asker as usize);
                let (freed, was_busy) = r.give_back(want - got, comes_after);
                got += freed;
                busy |= was_busy;
            }
            for slot in &slabs {
                if got >= want {
                    return got;
                }
                match from_slab(slot, LifoSlab::give_back_idle, want - got) {
                    Some(freed) => got += freed,
                    None => busy = true,
                }
            }
            if !busy || got >= want {
                break;
            }
        }
        // Pass 2: only after every decommittable region and worker slab has been exhausted,
        // release any idle (`live_pages == 0`) `releasable_fixed` large-page region back to the
        // OS so phase transitions (e.g. `series` -> `finish`/`convert` in OOC or tight in-RAM)
        // never cross `soft_cap`.
        for r in &regions {
            if got >= want {
                return got;
            }
            got += r.release_fixed(0);
        }
        // Pass 3: the data at hand is still short of room. Free blocks inside the slabs hold
        // pages that nobody uses...
        for round in 0..32 {
            if round > 0 {
                std::thread::yield_now();
            }
            let mut busy = false;
            for slot in &slabs {
                if got >= must {
                    return got;
                }
                match from_slab(slot, LifoSlab::give_back_holes, must - got) {
                    Some(freed) => got += freed,
                    None => busy = true,
                }
            }
            if !busy {
                break;
            }
        }
        // ...and so does the part of a large-page pool that the blocks in it leave over.
        for r in &regions {
            if got >= must {
                break;
            }
            got += r.release_fixed(must - got);
        }
        got
    }
}

// ---- Requests at the cap, and the buffers that workers keep ------------------------------------

/// How a request of this thread fares where the cap leaves no room and nothing free is left to
/// give back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AtCap {
    /// The ledger refuses it.
    Refuse,
    /// It did.
    Refused,
    /// What it needs is counted over the cap.
    Pass,
}

thread_local! {
    static AT_CAP: Cell<AtCap> = const { Cell::new(AtCap::Refuse) };
    /// What this thread asks for only spares work (`only_if_room`).
    static ONLY_IF_ROOM: Cell<bool> = const { Cell::new(false) };
}

/// Makes the requests of `ask`, which are for memory that only spares work. Where the cap leaves
/// no room for one of them beside the data in use, that one fails: it never passes the cap.
pub fn only_if_room<R>(ask: impl FnOnce() -> R) -> R {
    let before = ONLY_IF_ROOM.replace(true);
    let got = ask();
    ONLY_IF_ROOM.set(before);
    got
}

/// How often a request that the cap refused is made again before it may pass the cap.
const TRIES_AT_CAP: u32 = 4;

/// The least bytes of a block with which the arenas count what they hold for `most_held_by`.
/// Smaller blocks are many and change it little.
const WATCHED_BLOCK: usize = 16 * 1024;

/// Makes the request `ask` of `arenas`, which gives `None` where it found no memory. Where the cap
/// was why, what is kept only to spare work goes back and it is made again, and in the end it may
/// pass the cap: what it needs is data in use, and there is nothing left that is not. One made
/// `only_if_room` gets nothing then.
///
/// The caller holds no lock of an arena: what goes back returns to theirs.
#[inline]
fn ask_for_room<R>(arenas: *const ArenaSet, ask: impl Fn() -> Option<R>) -> Option<R> {
    AT_CAP.set(AtCap::Refuse);
    let got = ask();
    if got.is_some() || AT_CAP.get() != AtCap::Refused {
        return got;
    }
    ask_again(arenas, &ask)
}

#[cold]
fn ask_again<R>(arenas: *const ArenaSet, ask: &impl Fn() -> Option<R>) -> Option<R> {
    for round in 0..TRIES_AT_CAP {
        give_up_kept(&IDLE_BUFFERS, arenas);
        // Tables take work to make again: they follow where the buffers were not enough, and not
        // for memory that only spares work itself.
        if round > 0 && !ONLY_IF_ROOM.get() {
            give_up_kept(&SHARED_TABLES, arenas);
        }
        AT_CAP.set(AtCap::Refuse);
        let got = ask();
        if got.is_some() || AT_CAP.get() != AtCap::Refused {
            return got;
        }
        // A slab is passed over while its worker waits for a lock that this request held. It is
        // free now, so the worker can go on, and what its slab can spare is found the next time.
        std::thread::yield_now();
    }
    if ONLY_IF_ROOM.get() {
        return None;
    }
    AT_CAP.set(AtCap::Pass);
    let got = ask();
    AT_CAP.set(AtCap::Refuse);
    got
}

/// What is kept only to spare work, for any thread to free when data in use needs the room.
pub(crate) trait GiveUp: Send + Sync {
    /// Frees what nobody is using now, if it came from `arenas`.
    fn give_up(&self, arenas: *const ArenaSet);
}

/// The buffers, and the address of the arenas they came from.
type Kept<T> = Mutex<(usize, Option<T>)>;

impl<T: Send> GiveUp for Kept<T> {
    fn give_up(&self, arenas: *const ArenaSet) {
        let kept = match self.try_lock() {
            Ok(mut slot) if slot.0 == arenas as usize => slot.1.take(),
            _ => None,
        };
        drop(kept);
    }
}

type KeptByAll = Mutex<Vec<Weak<dyn GiveUp>>>;

static IDLE_BUFFERS: KeptByAll = Mutex::new(Vec::new());
static SHARED_TABLES: KeptByAll = Mutex::new(Vec::new());

/// Lists `kept` among what any thread may free, for as long as it exists.
fn list_kept(list: &KeptByAll, kept: Weak<dyn GiveUp>) {
    let mut all = list.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|w| w.strong_count() > 0);
    all.push(kept);
}

/// Has the `tables` that products share go back, those that none is using, where data in use
/// needs the room and the buffers that workers keep were not enough.
pub(crate) fn give_up_tables_at_cap(tables: Weak<dyn GiveUp>) {
    list_kept(&SHARED_TABLES, tables);
}

/// The address of the arenas this thread takes memory from, or zero.
pub(crate) fn active_arenas_address() -> usize {
    with_active_arenas(|a, _, _| std::ptr::from_ref(a) as usize).unwrap_or(0)
}

/// Runs `f` while the workers of this thread's arenas keep no buffers from one use to the next:
/// every use frees its own when it ends. A worker has the buffers it kept for the whole of their
/// next use, whatever that use needs of them, and nothing frees them then. So a run whose data
/// in use leaves no room for that says so here.
pub fn keeping_no_buffers<R>(f: impl FnOnce() -> R) -> R {
    let set = |keeps: bool| {
        with_active_arenas(|a, _, _| a.keeps_buffers.swap(keeps, Ordering::Relaxed))
    };
    let before = set(false);
    let got = f();
    if let Some(keeps) = before {
        set(keeps);
    }
    got
}

/// Buffers that a worker leaves here between two uses, so that the next use finds them warm. Only
/// their own thread uses them, but any thread can free them: nothing needs them now, and they go
/// back as soon as the data in use would not fit under the cap beside them.
pub struct IdleBuffers<T: Send + 'static>(Arc<Kept<T>>);

impl<T: Send + 'static> IdleBuffers<T> {
    pub fn new() -> Self {
        let kept: Arc<Kept<T>> = Arc::new(Mutex::new((0, None)));
        list_kept(&IDLE_BUFFERS, Arc::<Kept<T>>::downgrade(&kept));
        Self(kept)
    }

    /// Takes the buffers for a use, if they are still there.
    #[inline]
    pub fn take(&self) -> Option<T> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).1.take()
    }

    /// Leaves `buffers` here for the next use, in place of what is here. Where the workers keep
    /// none now (`keeping_no_buffers`), they are freed instead.
    #[inline]
    pub fn keep(&self, buffers: T) {
        let arenas = TLS_ARENA_PTR.try_with(|c| c.get()).unwrap_or(std::ptr::null());
        // SAFETY: the arenas bound to this thread outlive the binding, as in `with_active_arenas`.
        let keeps =
            unsafe { arenas.as_ref() }.is_none_or(|a| a.keeps_buffers.load(Ordering::Relaxed));
        let before = std::mem::replace(
            &mut *self.0.lock().unwrap_or_else(|e| e.into_inner()),
            (arenas as usize, keeps.then_some(buffers)),
        );
        drop(before);
    }

    /// Runs `f` with the buffers that are here, or else with those of `make`, and leaves them here.
    #[inline]
    pub fn lend<R>(&self, make: impl FnOnce() -> T, f: impl FnOnce(&mut T) -> R) -> R {
        let mut buffers = self.take().unwrap_or_else(make);
        let got = f(&mut buffers);
        self.keep(buffers);
        got
    }
}

impl<T: Send + 'static> Default for IdleBuffers<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Frees what `list` has from `arenas` and nobody is using.
#[cold]
fn give_up_kept(list: &KeptByAll, arenas: *const ArenaSet) {
    if arenas.is_null() {
        return;
    }
    let all: Vec<Arc<dyn GiveUp>> = {
        let g = list.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().filter_map(Weak::upgrade).collect()
    };
    for kept in all {
        kept.give_up(arenas);
    }
}

// ---- Whole-page best-fit coalescing Region ---------------------------------------------------

struct RegionState {
    /// End of the low zone, where the small blocks are: pages `[0, top)` are live or in `low`.
    top: u64,
    /// Highest `top` reached. Pages at or above it were never in the low zone.
    touched: u64,
    low: FreeList,
    /// Start of the high zone, where the large blocks are: pages `[bottom, pages)` are live or
    /// in `high`.
    bottom: u64,
    /// Lowest `bottom` reached.
    touched_from: u64,
    high: FreeList,
    /// Disjoint unbacked page intervals `start -> len` (initially `0 -> pages`).
    unbacked: BTreeMap<u64, u64>,
    /// Exact count of backed pages (`pages - sum(unbacked)`).
    backed_pages: u64,
    /// Soft ceiling on `backed_pages`.
    soft_cap_pages: u64,
    had_decommit: bool,
    live_pages: u64,
    peak_live_pages: u64,
    /// Requests the range could not serve.
    refused: u64,
    report: MappingReport,
}

/// Counters of a region, in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct RegionStats {
    pub reserved: usize,
    pub soft_cap: usize,
    pub committed: usize,
    pub touched: usize,
    pub live: usize,
    pub peak_live: usize,
    pub free_blocks: usize,
    pub refused: u64,
    pub report: MappingReport,
}

/// One reserved range of whole pages on a specific `numa_node` with two zones that grow toward
/// each other: small blocks from the start, large blocks from the end.
pub struct Region {
    base: AtomicUsize,
    pages: AtomicU64,
    large_pages: u64,
    numa_node: usize,
    releasable_fixed: bool,
    /// Pages of one piece where a fixed backing goes back in pieces (`MappingReport`), or zero.
    piece_pages: u64,
    /// One bit for each piece that went back. Its addresses may belong to another mapping by
    /// then, so `owns` looks here before it claims a pointer.
    gone_pieces: Box<[AtomicU64]>,
    mapper: &'static dyn RegionMapper,
    ledger: Option<Arc<CommitLedger>>,
    state: Mutex<RegionState>,
}

impl Region {
    /// Reserve `bytes` through `mapper` on NUMA node `0`.
    pub fn new(mapper: &'static dyn RegionMapper, bytes: usize) -> Option<Self> {
        Self::with_large_block(mapper, bytes, REGION_LARGE_BLOCK)
    }

    /// As `new`, with the size from which a block counts as large.
    pub fn with_large_block(
        mapper: &'static dyn RegionMapper,
        bytes: usize,
        large_block: usize,
    ) -> Option<Self> {
        Self::with_large_block_on_node(mapper, bytes, large_block, 0, None)
    }

    /// Reserve `bytes` on `numa_node`, optionally counting what it commits on a ledger that the
    /// arenas share.
    pub fn with_large_block_on_node(
        mapper: &'static dyn RegionMapper,
        bytes: usize,
        large_block: usize,
        numa_node: usize,
        ledger: Option<Arc<CommitLedger>>,
    ) -> Option<Self> {
        Self::with_large_block_on_node_ext(mapper, bytes, large_block, numa_node, ledger, false)
    }

    fn with_large_block_on_node_ext(
        mapper: &'static dyn RegionMapper,
        bytes: usize,
        large_block: usize,
        numa_node: usize,
        ledger: Option<Arc<CommitLedger>>,
        decommittable: bool,
    ) -> Option<Self> {
        if bytes < REGION_MIN_BLOCK {
            return None;
        }
        let (base, len, report) = if decommittable {
            mapper.reserve_decommittable_region(bytes, numa_node)?
        } else {
            mapper.reserve_region(bytes, numa_node)?
        };
        Self::from_reserved(mapper, base, len, report, large_block, numa_node, ledger, false)
    }

    fn with_bounded_large_on_node(
        mapper: &'static dyn RegionMapper,
        max_bytes: usize,
        min_bytes: usize,
        large_block: usize,
        numa_node: usize,
        ledger: Option<Arc<CommitLedger>>,
        releasable_fixed: bool,
    ) -> Option<Self> {
        if max_bytes < REGION_MIN_BLOCK || min_bytes > max_bytes {
            return None;
        }
        let (base, len, report) = if releasable_fixed {
            mapper.reserve_large_region_in_pieces(max_bytes, min_bytes, numa_node)?
        } else {
            mapper.reserve_bounded_large_region(max_bytes, min_bytes, numa_node)?
        };
        if base.is_null() || len < min_bytes || len > max_bytes {
            if !base.is_null() {
                unsafe { Self::hand_back(mapper, base, len, report.piece_bytes) };
            }
            return None;
        }
        Self::from_reserved(
            mapper,
            base,
            len,
            report,
            large_block,
            numa_node,
            ledger,
            releasable_fixed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_reserved(
        mapper: &'static dyn RegionMapper,
        base: *mut u8,
        len: usize,
        report: MappingReport,
        large_block: usize,
        numa_node: usize,
        ledger: Option<Arc<CommitLedger>>,
        releasable_fixed: bool,
    ) -> Option<Self> {
        let piece_bytes = report.piece_bytes;
        if base.is_null()
            || !(base as usize).is_multiple_of(REGION_PAGE)
            || len < REGION_PAGE
            || !piece_bytes.is_multiple_of(REGION_PAGE)
            || (piece_bytes > 0 && !len.is_multiple_of(piece_bytes))
        {
            if !base.is_null() {
                unsafe { Self::hand_back(mapper, base, len, piece_bytes) };
            }
            return None;
        }
        let pages = (len / REGION_PAGE) as u64;
        let pieces = len.checked_div(piece_bytes).unwrap_or(0);
        let mut unbacked = BTreeMap::new();
        let backed_pages = if report.backing_fixed {
            if let Some(ref l) = ledger {
                l.add(pages);
            }
            pages
        } else {
            if pages > 0 {
                unbacked.insert(0, pages);
            }
            0
        };
        Some(Self {
            base: AtomicUsize::new(base as usize),
            pages: AtomicU64::new(pages),
            large_pages: (Self::pages_for(large_block) as u64).max(1),
            numa_node,
            releasable_fixed: releasable_fixed && report.backing_fixed,
            piece_pages: (piece_bytes / REGION_PAGE) as u64,
            gone_pieces: (0..pieces.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            mapper,
            ledger,
            state: Mutex::new(RegionState {
                top: 0,
                touched: 0,
                low: FreeList::default(),
                bottom: pages,
                touched_from: pages,
                high: FreeList::default(),
                unbacked,
                backed_pages,
                soft_cap_pages: pages,
                had_decommit: false,
                live_pages: 0,
                peak_live_pages: 0,
                refused: 0,
                report,
            }),
        })
    }

    #[inline]
    fn lock(&self) -> MutexGuard<'_, RegionState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    pub fn owns(&self, ptr: *const u8) -> bool {
        let pages = self.pages.load(Ordering::Acquire);
        if pages == 0 {
            return false;
        }
        let base = self.base.load(Ordering::Acquire);
        let a = ptr as usize;
        base != 0
            && a >= base
            && a - base < (pages as usize) * REGION_PAGE
            && !self.piece_is_gone(((a - base) / REGION_PAGE) as u64)
    }

    /// Whether the piece that `page` lies in went back to the system.
    #[inline]
    fn piece_is_gone(&self, page: u64) -> bool {
        let Some(piece) = page.checked_div(self.piece_pages) else {
            return false;
        };
        let bits = self.gone_pieces[(piece / 64) as usize].load(Ordering::Acquire);
        bits >> (piece % 64) & 1 == 1
    }

    /// Hands a stretch of a mapping back to the system: whole pieces of one reserved in pieces,
    /// and otherwise the whole of it.
    unsafe fn hand_back(mapper: &dyn RegionMapper, base: *mut u8, len: usize, piece_bytes: usize) {
        if piece_bytes > 0 {
            unsafe { mapper.release_pieces(base, len, piece_bytes) };
        } else {
            unsafe { mapper.release_region(base, len) };
        }
    }

    /// Hands back what is left of the whole mapping of `pages` pages at `base`, `gone` being what
    /// went before.
    unsafe fn hand_back_rest(&self, base: usize, pages: u64, gone: &BTreeMap<u64, u64>) {
        let rest = if self.piece_pages > 0 {
            outside_gaps(gone, 0, pages)
        } else {
            vec![(0, pages)]
        };
        for (a, b) in rest {
            let at = (base + (a as usize) * REGION_PAGE) as *mut u8;
            let len = ((b - a) as usize) * REGION_PAGE;
            let piece_bytes = (self.piece_pages as usize) * REGION_PAGE;
            unsafe { Self::hand_back(self.mapper, at, len, piece_bytes) };
        }
    }

    #[inline]
    fn page_of(&self, ptr: *const u8) -> u64 {
        ((ptr as usize - self.base.load(Ordering::Relaxed)) / REGION_PAGE) as u64
    }

    #[inline]
    fn pages_for(bytes: usize) -> usize {
        bytes.div_ceil(REGION_PAGE)
    }

    /// Pages this region can commit before it, or the arenas together, stand at the cap.
    fn room(&self, s: &RegionState) -> u64 {
        let own = s.soft_cap_pages.saturating_sub(s.backed_pages);
        self.ledger.as_ref().map_or(own, |l| own.min(l.room()))
    }

    /// Most pages of this region that may be touched before anything asks for them: all that a
    /// fixed backing holds, and otherwise no more than fit without taking any from another arena.
    fn room_ahead(&self, s: &RegionState) -> u64 {
        if s.report.backing_fixed {
            s.bottom - s.top
        } else {
            self.room(s).min(s.bottom - s.top)
        }
    }

    /// Commit and first-touch up to `touch_bytes` from the low end of this `Region` on the
    /// calling worker thread so pages fault onto `self.numa_node`.
    pub fn first_touch_initial(&self, touch_bytes: usize) {
        let mut s = self.lock();
        let base = self.base.load(Ordering::Relaxed);
        let want_pages = (Self::pages_for(touch_bytes) as u64).min(self.room_ahead(&s));
        if want_pages == 0
            || base == 0
            || self.commit_unbacked_in(&mut s, 0, want_pages).is_err()
        {
            return;
        }
        s.touched = s.touched.max(want_pages);
        // Nothing holds these pages yet, and free pages go back when another arena needs the
        // room, so they are touched before the lock is given up.
        for p in 0..want_pages as usize {
            unsafe {
                std::ptr::write_volatile((base + p * REGION_PAGE) as *mut u8, 0);
            }
        }
    }

    /// Commits pages at both ends of the free middle of this region before anything asks for
    /// them, up to `low_bytes` and `high_bytes` from the ends of the region, and returns their
    /// `(addr, byte_len)` spans for the workers on `self.numa_node` to touch.
    ///
    /// The spans end where the cap does: no other arena gives memory back for pages that nobody
    /// needs yet. Until `end_parallel_touch` they count as taken, since a free page may go back
    /// at any time, and one that went back cannot be touched.
    pub fn prepare_parallel_touch(
        &self,
        low_bytes: usize,
        high_bytes: usize,
    ) -> [(usize, usize); 2] {
        let mut s = self.lock();
        let pages = self.pages.load(Ordering::Relaxed);
        let base = self.base.load(Ordering::Relaxed);
        let mut spans = [(0usize, 0usize); 2];
        if pages == 0 || base == 0 {
            return spans;
        }
        let span = |from: u64, to: u64| {
            (
                base + (from as usize) * REGION_PAGE,
                ((to - from) as usize) * REGION_PAGE,
            )
        };
        let top = s.top;
        let low_end = (Self::pages_for(low_bytes) as u64)
            .min(top + self.room_ahead(&s))
            .max(top);
        if low_end > top && self.commit_unbacked_in(&mut s, top, low_end).is_ok() {
            s.top = low_end;
            s.touched = s.touched.max(low_end);
            spans[0] = span(top, low_end);
        }
        let bottom = s.bottom;
        let high_from = pages
            .saturating_sub(Self::pages_for(high_bytes) as u64)
            .max(bottom - self.room_ahead(&s))
            .min(bottom);
        if high_from < bottom && self.commit_unbacked_in(&mut s, high_from, bottom).is_ok() {
            s.bottom = high_from;
            s.touched_from = s.touched_from.min(high_from);
            spans[1] = span(high_from, bottom);
        }
        spans
    }

    /// Ends the hold of `prepare_parallel_touch` on a span of pages: they stay committed, and free.
    pub fn end_parallel_touch(&self, (addr, len): (usize, usize)) {
        if len > 0 {
            let mut s = self.lock();
            let start = self.page_of(addr as *const u8);
            self.release(&mut s, start, (len / REGION_PAGE) as u64, true);
        }
    }

    /// Commit pages `[from, to)` on `self.numa_node`; false when the mapper refuses.
    fn commit(&self, s: &mut RegionState, from: u64, to: u64) -> bool {
        let base = self.base.load(Ordering::Relaxed);
        if base == 0 {
            return false;
        }
        let ptr = (base + (from as usize) * REGION_PAGE) as *mut u8;
        match commit_counted(
            self.mapper,
            self.ledger.as_ref(),
            ptr,
            ((to - from) as usize) * REGION_PAGE,
            self.numa_node,
        ) {
            Ok(rep) => {
                s.report.merge(rep);
                true
            }
            Err(()) => false,
        }
    }

    #[inline]
    fn has_unbacked(unbacked: &BTreeMap<u64, u64>, from: u64, to: u64) -> bool {
        if from >= to {
            return false;
        }
        if let Some((&u_s, &u_l)) = unbacked.range(..=from).next_back()
            && u_s + u_l > from
        {
            return true;
        }
        unbacked.range((from + 1)..to).next().is_some()
    }

    fn decommit_span_at_most(&self, s: &mut RegionState, from: u64, to: u64, max_pages: u64) {
        if from >= to || max_pages == 0 || s.report.backing_fixed {
            return;
        }
        let mut overlaps: Vec<(u64, u64)> = Vec::new();
        if let Some((&u_s, &u_l)) = s.unbacked.range(..=from).next_back()
            && u_s + u_l >= from
        {
            overlaps.push((u_s, u_l));
        }
        for (&u_s, &u_l) in s.unbacked.range((from + 1)..=to) {
            overlaps.push((u_s, u_l));
        }
        let base = self.base.load(Ordering::Relaxed);
        let mut cur = from;
        let mut freed_total = 0u64;
        let mut stop_end = from;
        for &(u_s, u_l) in &overlaps {
            if u_s > cur {
                let gap_end = u_s.min(to);
                let take = (gap_end - cur).min(max_pages - freed_total);
                if take > 0 {
                    let ptr = (base + (cur as usize) * REGION_PAGE) as *mut u8;
                    unsafe {
                        self.mapper
                            .decommit_range(ptr, (take as usize) * REGION_PAGE);
                    }
                    s.backed_pages = s.backed_pages.saturating_sub(take);
                    freed_total += take;
                    s.had_decommit = true;
                    stop_end = cur + take;
                    if freed_total >= max_pages {
                        break;
                    }
                }
            }
            cur = cur.max(u_s + u_l);
            if cur >= to {
                break;
            }
        }
        if freed_total < max_pages && cur < to {
            let take = (to - cur).min(max_pages - freed_total);
            if take > 0 {
                let ptr = (base + (cur as usize) * REGION_PAGE) as *mut u8;
                unsafe {
                    self.mapper
                        .decommit_range(ptr, (take as usize) * REGION_PAGE);
                }
                s.backed_pages = s.backed_pages.saturating_sub(take);
                freed_total += take;
                s.had_decommit = true;
                stop_end = cur + take;
            }
        }
        if freed_total == 0 {
            return;
        }
        if let Some(ledger) = &self.ledger {
            ledger.sub(freed_total);
        }
        let mut merged_from = from;
        let mut merged_to = stop_end;
        for &(u_s, u_l) in &overlaps {
            if u_s <= stop_end && u_s + u_l >= from {
                s.unbacked.remove(&u_s);
                merged_from = merged_from.min(u_s);
                merged_to = merged_to.max(u_s + u_l);
            }
        }
        s.unbacked.insert(merged_from, merged_to - merged_from);
    }

    fn reclaim_free_to_cap(
        &self,
        s: &mut RegionState,
        target_cap: u64,
        prot_from: u64,
        prot_to: u64,
    ) {
        if s.backed_pages <= target_cap || s.report.backing_fixed {
            return;
        }
        let decommit_avoiding_prot = |s: &mut RegionState, a: u64, b: u64| {
            let want = s.backed_pages.saturating_sub(target_cap);
            if a >= b || want == 0 {
                return;
            }
            if prot_from >= prot_to || b <= prot_from || a >= prot_to {
                self.decommit_span_at_most(s, a, b, want);
            } else {
                if a < prot_from {
                    self.decommit_span_at_most(s, a, prot_from, want);
                }
                let rem = s.backed_pages.saturating_sub(target_cap);
                if prot_to < b && rem > 0 {
                    self.decommit_span_at_most(s, prot_to, b, rem);
                }
            }
        };
        if s.top < s.bottom {
            let (top, bottom) = (s.top, s.bottom);
            decommit_avoiding_prot(s, top, bottom);
        }
        if s.backed_pages <= target_cap {
            return;
        }
        let mut cands: Vec<(u64, u64)> = s
            .low
            .by_size
            .iter()
            .rev()
            .chain(s.high.by_size.iter().rev())
            .filter(|&&(len, _)| len >= 64)
            .map(|&(len, st)| (st, st + len))
            .collect();
        cands.sort_by(|x, y| (y.1 - y.0).cmp(&(x.1 - x.0)));
        for (a, b) in cands {
            if s.backed_pages <= target_cap {
                break;
            }
            decommit_avoiding_prot(s, a, b);
        }
        if s.backed_pages > target_cap {
            let mut small_cands: Vec<(u64, u64)> = s
                .low
                .by_size
                .iter()
                .rev()
                .chain(s.high.by_size.iter().rev())
                .filter(|&&(len, _)| len > 0 && len < 64)
                .map(|&(len, st)| (st, st + len))
                .collect();
            small_cands.sort_by(|x, y| (y.1 - y.0).cmp(&(x.1 - x.0)));
            for (a, b) in small_cands {
                if s.backed_pages <= target_cap {
                    break;
                }
                decommit_avoiding_prot(s, a, b);
            }
        }
    }

    fn commit_unbacked_in(
        &self,
        s: &mut RegionState,
        from: u64,
        to: u64,
    ) -> Result<bool, ()> {
        if from >= to {
            return Ok(false);
        }
        let mut pieces: Vec<(u64, u64, u64, u64)> = Vec::new();
        if let Some((&u_s, &u_l)) = s.unbacked.range(..=from).next_back()
            && u_s + u_l > from
        {
            pieces.push((u_s, u_l, from, (u_s + u_l).min(to)));
        }
        for (&u_s, &u_l) in s.unbacked.range((from + 1)..to) {
            pieces.push((u_s, u_l, u_s, (u_s + u_l).min(to)));
        }
        if pieces.is_empty() {
            return Ok(false);
        }
        if self.piece_pages > 0 {
            // What a large-page pool gave back does not come again.
            return Err(());
        }
        let need_new: u64 = pieces.iter().map(|&(_, _, c_s, c_e)| c_e - c_s).sum();
        let mut gave_back = false;
        if self.ledger.is_none() {
            let cap = s.soft_cap_pages;
            if s.backed_pages + need_new > cap {
                self.reclaim_free_to_cap(s, cap.saturating_sub(need_new), from, to);
                gave_back = true;
            }
        }
        if let Some(ledger) = &self.ledger
            && !ledger.try_reserve(need_new)
        {
            if AT_CAP.get() == AtCap::Refused {
                // This request was refused room elsewhere a moment ago.
                return Err(());
            }
            // The arenas together stand at what they may commit: free pages go back before new
            // ones are taken, this region's first and then the other regions' and the slabs'.
            // Decommit in at least `min_batch` chunks to avoid 16-core TLB-shootdown storms, and
            // retry across concurrent workers before ever declaring `over_cap`.
            let min_batch = ledger.min_reclaim_batch_pages();
            let short = ledger.shortfall(need_new).max(min_batch);
            let keep = s.backed_pages.saturating_sub(short);
            self.reclaim_free_to_cap(s, keep, from, to);
            gave_back = true;
            let mut reserved = ledger.try_reserve(need_new);
            while !reserved {
                let must = ledger.shortfall(need_new);
                let want = must.max(min_batch);
                if ledger.reclaim_elsewhere(self, std::ptr::null(), must, want) == 0 {
                    break;
                }
                reserved = ledger.try_reserve(need_new);
            }
            if !reserved && !ledger.pass_cap(need_new) {
                return Err(());
            }
        }
        if gave_back {
            // `reclaim_free_to_cap` may decommit ranges immediately adjacent to `[from, to)` and
            // merge them into existing `s.unbacked` entries; re-scan `s.unbacked` so splitting
            // `(u_s, u_l)` around `[c_s, c_e)` preserves every newly decommitted neighbor page.
            pieces.clear();
            if let Some((&u_s, &u_l)) = s.unbacked.range(..=from).next_back()
                && u_s + u_l > from
            {
                pieces.push((u_s, u_l, from, (u_s + u_l).min(to)));
            }
            for (&u_s, &u_l) in s.unbacked.range((from + 1)..to) {
                pieces.push((u_s, u_l, u_s, (u_s + u_l).min(to)));
            }
        }
        let mut uncommitted = need_new;
        for (u_s, u_l, c_s, c_e) in pieces {
            if !self.commit(s, c_s, c_e) {
                // The room taken for the pages that were not committed goes back.
                if let Some(ledger) = &self.ledger {
                    ledger.sub(uncommitted);
                }
                return Err(());
            }
            s.unbacked.remove(&u_s);
            let u_e = u_s + u_l;
            if u_s < c_s {
                s.unbacked.insert(u_s, c_s - u_s);
            }
            if c_e < u_e {
                s.unbacked.insert(c_e, u_e - c_e);
            }
            let delta = c_e - c_s;
            s.backed_pages += delta;
            uncommitted = uncommitted.saturating_sub(delta);
        }
        Ok(true)
    }

    /// Gives back up to `want_pages` of this region's free pages for another region or a slab,
    /// returning `(pages_freed, was_busy)`. Where a thread is working in this region now, the
    /// caller waits for it if it may (`wait`), and gets `(0, true)` otherwise.
    fn give_back(&self, want_pages: u64, wait: bool) -> (u64, bool) {
        let mut s = if wait {
            self.lock()
        } else {
            match self.state.try_lock() {
                Ok(s) => s,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return (0, true),
            }
        };
        let before = s.backed_pages;
        self.reclaim_free_to_cap(&mut s, before.saturating_sub(want_pages), 0, 0);
        (before - s.backed_pages, false)
    }

    /// Gives back large pages that hold no live block, for another region or a slab: the entire
    /// `releasable_fixed` mapping where nothing in it is live, and otherwise as many of its free
    /// pieces as bring `must_pages`, if it was reserved in pieces. The memory is in the hands of
    /// the OS before it is subtracted from `CommitLedger`, and it does not come back.
    ///
    /// A region whose backing is fixed commits nothing, so whoever holds its lock waits for no
    /// other: any caller may wait for it, and a pool that a worker is taking a block from at this
    /// moment is not passed over.
    fn release_fixed(&self, must_pages: u64) -> u64 {
        if !self.releasable_fixed {
            return 0;
        }
        let (base, pages, gone, freed) = {
            let mut s = self.lock();
            let pages = self.pages.load(Ordering::Relaxed);
            let base = self.base.load(Ordering::Relaxed);
            if !s.report.backing_fixed || s.backed_pages == 0 || pages == 0 || base == 0 {
                return 0;
            }
            if s.live_pages != 0 {
                return self.release_free_pieces(&mut s, base, must_pages);
            }
            let freed = s.backed_pages;
            self.pages.store(0, Ordering::Release);
            self.base.store(0, Ordering::Relaxed);
            s.backed_pages = 0;
            s.top = 0;
            s.touched = 0;
            s.bottom = 0;
            s.touched_from = 0;
            s.low = FreeList::default();
            s.high = FreeList::default();
            s.had_decommit = true;
            (base, pages, std::mem::take(&mut s.unbacked), freed)
        };
        unsafe { self.hand_back_rest(base, pages, &gone) };
        if let Some(ledger) = &self.ledger {
            ledger.sub(freed);
        }
        freed
    }

    /// Gives back free pieces until `must_pages` have gone or none is left: those of the unused
    /// middle first, from the end away from the blocks in use, and then those between the blocks.
    fn release_free_pieces(&self, s: &mut RegionState, base: usize, must_pages: u64) -> u64 {
        let piece = self.piece_pages;
        if piece == 0 {
            return 0;
        }
        let free = s.low.by_addr.iter().chain(s.high.by_addr.iter());
        let spans: Vec<(u64, u64)> = std::iter::once((s.top, s.bottom))
            .chain(free.map(|(&start, &len)| (start, start + len)))
            .collect();
        let mut freed = 0u64;
        for (from, to) in spans {
            // (pieces that went before stay out of it, and they are whole pieces too)
            let (first, end) = (from.div_ceil(piece) * piece, to / piece * piece);
            for (a, b) in outside_gaps(&s.unbacked, first, end) {
                let left = must_pages.saturating_sub(freed);
                if left == 0 {
                    break;
                }
                let b = b.min(a + left.div_ceil(piece) * piece);
                for i in (a / piece)..(b / piece) {
                    self.gone_pieces[(i / 64) as usize].fetch_or(1 << (i % 64), Ordering::Release);
                }
                add_gap(&mut s.unbacked, a, b);
                unsafe {
                    self.mapper.release_pieces(
                        (base + (a as usize) * REGION_PAGE) as *mut u8,
                        ((b - a) as usize) * REGION_PAGE,
                        (piece as usize) * REGION_PAGE,
                    );
                }
                freed += b - a;
            }
        }
        s.backed_pages = s.backed_pages.saturating_sub(freed);
        if let Some(ledger) = &self.ledger {
            ledger.sub(freed);
        }
        freed
    }

    fn raise_top(&self, s: &mut RegionState, new_top: u64) -> Option<bool> {
        if new_top > s.bottom {
            return None;
        }
        let need = new_top.saturating_sub(s.top);
        let step_end = if self.piece_pages == 0
            && self.room(s) >= need.saturating_add(REGION_COMMIT_PAGES)
        {
            new_top
                .div_ceil(REGION_COMMIT_PAGES)
                .saturating_mul(REGION_COMMIT_PAGES)
                .min(s.bottom)
        } else {
            new_top
        };
        let committed = self.commit_unbacked_in(s, s.top, step_end).ok()?;
        s.top = new_top;
        if new_top > s.touched {
            s.touched = new_top;
        }
        Some(committed)
    }

    fn lower_bottom(&self, s: &mut RegionState, new_bottom: u64) -> Option<bool> {
        if new_bottom < s.top {
            return None;
        }
        let need = s.bottom.saturating_sub(new_bottom);
        let step_start = if self.piece_pages == 0
            && self.room(s) >= need.saturating_add(REGION_COMMIT_PAGES)
        {
            (new_bottom / REGION_COMMIT_PAGES)
                .saturating_mul(REGION_COMMIT_PAGES)
                .max(s.top)
        } else {
            new_bottom
        };
        let committed = self.commit_unbacked_in(s, step_start, s.bottom).ok()?;
        s.bottom = new_bottom;
        if new_bottom < s.touched_from {
            s.touched_from = new_bottom;
        }
        Some(committed)
    }

    /// Take a block of at least `bytes` bytes (`(*mut u8, is_os_zero, needs_fault)`).
    pub fn take_ext(&self, bytes: usize) -> Option<(*mut u8, bool, bool)> {
        let need = Self::pages_for(bytes) as u64;
        if need == 0 {
            return None;
        }
        let mut s = self.lock();
        let pages = self.pages.load(Ordering::Relaxed);
        let base = self.base.load(Ordering::Relaxed);
        if pages == 0 || base == 0 || need > pages {
            s.refused += 1;
            return None;
        }
        let had_decomm = s.had_decommit;
        let found = if need >= self.large_pages {
            {
                let sr = &mut *s;
                sr.high
                    .take_best_fit_backed(need, &sr.unbacked)
                    .map(|start| (start, false, false))
            }
            .or_else(|| {
                let sr = &mut *s;
                sr.low
                    .take_best_fit_backed(need, &sr.unbacked)
                    .map(|start| (start, false, false))
            })
            .or_else(|| {
                let new_bottom = s.bottom.checked_sub(need)?;
                if new_bottom >= s.top
                    && new_bottom >= s.touched_from
                    && !Self::has_unbacked(&s.unbacked, new_bottom, s.bottom)
                {
                    s.bottom = new_bottom;
                    Some((new_bottom, false, false))
                } else {
                    None
                }
            })
            .or_else(|| {
                let start = s.top;
                let new_top = start.checked_add(need)?;
                if new_top <= s.touched
                    && new_top <= s.bottom
                    && !Self::has_unbacked(&s.unbacked, start, new_top)
                {
                    s.top = new_top;
                    Some((start, false, false))
                } else {
                    None
                }
            })
            .or_else(|| {
                let start = s.high.take_best_fit(need)?;
                match self.commit_unbacked_in(&mut s, start, start + need) {
                    Ok(fault) => Some((start, false, fault)),
                    Err(()) => {
                        s.high.put_back(start, need);
                        None
                    }
                }
            })
            .or_else(|| {
                let start = s.low.take_best_fit(need)?;
                match self.commit_unbacked_in(&mut s, start, start + need) {
                    Ok(fault) => Some((start, false, fault)),
                    Err(()) => {
                        s.low.put_back(start, need);
                        None
                    }
                }
            })
            .or_else(|| {
                let new_bottom = s.bottom.checked_sub(need)?;
                if new_bottom >= s.top && new_bottom >= s.touched_from {
                    let fault = self.lower_bottom(&mut s, new_bottom)?;
                    Some((new_bottom, false, fault))
                } else {
                    None
                }
            })
            .or_else(|| {
                let end = s.bottom;
                let new_bottom = end.checked_sub(need)?;
                let zero = !had_decomm && end <= s.touched_from && new_bottom >= s.touched;
                let fault = self.lower_bottom(&mut s, new_bottom)?;
                Some((new_bottom, zero, fault || zero))
            })
        } else {
            {
                let sr = &mut *s;
                sr.low
                    .take_best_fit_backed(need, &sr.unbacked)
                    .map(|start| (start, false, false))
            }
            .or_else(|| {
                let start = s.top;
                let new_top = start.checked_add(need)?;
                if new_top <= s.touched
                    && new_top <= s.bottom
                    && !Self::has_unbacked(&s.unbacked, start, new_top)
                {
                    s.top = new_top;
                    Some((start, false, false))
                } else {
                    None
                }
            })
            .or_else(|| {
                let start = s.low.take_best_fit(need)?;
                match self.commit_unbacked_in(&mut s, start, start + need) {
                    Ok(fault) => Some((start, false, fault)),
                    Err(()) => {
                        s.low.put_back(start, need);
                        None
                    }
                }
            })
            .or_else(|| {
                let start = s.top;
                let new_top = start.checked_add(need)?;
                let zero = !had_decomm && start >= s.touched && new_top <= s.touched_from;
                let fault = self.raise_top(&mut s, new_top)?;
                Some((start, zero, fault || zero))
            })
            .or_else(|| {
                let sr = &mut *s;
                sr.high
                    .take_best_fit_backed(need, &sr.unbacked)
                    .map(|start| (start, false, false))
            })
            .or_else(|| {
                let start = s.high.take_best_fit(need)?;
                match self.commit_unbacked_in(&mut s, start, start + need) {
                    Ok(fault) => Some((start, false, fault)),
                    Err(()) => {
                        s.high.put_back(start, need);
                        None
                    }
                }
            })
        };
        let Some((start, zero, needs_fault)) = found else {
            s.refused += 1;
            return None;
        };
        s.live_pages += need;
        s.peak_live_pages = s.peak_live_pages.max(s.live_pages);
        Some((
            (base + (start as usize) * REGION_PAGE) as *mut u8,
            zero,
            needs_fault,
        ))
    }

    #[inline]
    pub fn take(&self, bytes: usize) -> Option<(*mut u8, bool)> {
        self.take_ext(bytes).map(|(p, z, _)| (p, z))
    }

    fn release(&self, s: &mut RegionState, start: u64, len: u64, with_below: bool) {
        if start >= s.bottom {
            let (start, len) = s.high.join(start, len, with_below);
            if start == s.bottom {
                s.bottom = start + len;
            } else {
                s.high.insert(start, len);
            }
        } else {
            let (start, len) = s.low.join(start, len, with_below);
            if start + len == s.top {
                s.top = start;
            } else {
                s.low.insert(start, len);
            }
        }
    }

    pub unsafe fn give(&self, ptr: *mut u8, bytes: usize) {
        let start = self.page_of(ptr);
        let len = Self::pages_for(bytes) as u64;
        let mut s = self.lock();
        s.live_pages = s.live_pages.saturating_sub(len);
        self.release(&mut s, start, len, true);
    }

    pub unsafe fn resize(&self, ptr: *mut u8, old: usize, new: usize) -> bool {
        let old_p = Self::pages_for(old) as u64;
        let new_p = Self::pages_for(new) as u64;
        let mut s = self.lock();
        let pages = self.pages.load(Ordering::Relaxed);
        if new_p == 0 || new_p > pages {
            return false;
        }
        if new_p == old_p {
            return true;
        }
        let start = self.page_of(ptr);
        if new_p < old_p {
            s.live_pages = s.live_pages.saturating_sub(old_p - new_p);
            self.release(&mut s, start + new_p, old_p - new_p, false);
            return true;
        }
        let extra = new_p - old_p;
        let end = start + old_p;
        let grown = if start >= s.bottom {
            if s.high.take_at(end, extra) {
                if self.commit_unbacked_in(&mut s, end, end + extra).is_err() {
                    s.high.put_back(end, extra);
                    false
                } else {
                    true
                }
            } else {
                false
            }
        } else if end == s.top {
            end.checked_add(extra)
                .is_some_and(|t| self.raise_top(&mut s, t).is_some())
        } else if s.low.take_at(end, extra) {
            if self.commit_unbacked_in(&mut s, end, end + extra).is_err() {
                s.low.put_back(end, extra);
                false
            } else {
                true
            }
        } else {
            false
        };
        if grown {
            s.live_pages += extra;
            s.peak_live_pages = s.peak_live_pages.max(s.live_pages);
        }
        grown
    }

    pub fn set_soft_cap(&self, cap_bytes: usize) {
        let mut s = self.lock();
        let pages = self.pages.load(Ordering::Relaxed);
        if pages == 0 {
            s.soft_cap_pages = 0;
            return;
        }
        let cap_p = ((cap_bytes / REGION_PAGE) as u64).clamp(1, pages);
        s.soft_cap_pages = cap_p;
        self.reclaim_free_to_cap(&mut s, cap_p, 0, 0);
    }

    pub fn trim_excess_above(&self, keep_committed_bytes: usize) {
        let mut s = self.lock();
        let pages = self.pages.load(Ordering::Relaxed);
        let keep_pages = ((keep_committed_bytes / REGION_PAGE) as u64).min(pages);
        self.reclaim_free_to_cap(&mut s, keep_pages, 0, 0);
    }

    pub fn stats(&self) -> RegionStats {
        let s = self.lock();
        let pages = self.pages.load(Ordering::Relaxed);
        let bytes = |p: u64| (p as usize) * REGION_PAGE;
        RegionStats {
            reserved: bytes(pages),
            soft_cap: bytes(s.soft_cap_pages),
            committed: (s.backed_pages as usize) * REGION_PAGE,
            touched: bytes(s.touched.min(s.touched_from)) + bytes(pages.saturating_sub(s.touched_from)),
            live: (s.live_pages as usize) * REGION_PAGE,
            peak_live: (s.peak_live_pages as usize) * REGION_PAGE,
            free_blocks: s.low.by_addr.len() + s.high.by_addr.len(),
            refused: s.refused,
            report: s.report,
        }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        let (backed, gone) = {
            let mut s = self.lock();
            (s.backed_pages, std::mem::take(&mut s.unbacked))
        };
        let pages = self.pages.load(Ordering::Relaxed);
        let base = self.base.load(Ordering::Relaxed);
        if let Some(ledger) = &self.ledger
            && backed > 0
        {
            ledger.sub(backed);
        }
        if pages > 0 && base != 0 {
            unsafe { self.hand_back_rest(base, pages, &gone) };
        }
    }
}

// ---- Section 10 Three Standard-Allocator Arenas ---------------------------------------------

/// Address space of an overflow region under a mapper of the operating system, in multiples of the
/// room it serves. Blocks of many sizes that come and go leave gaps between them, and a range no
/// larger than the memory can have the room for a block in all and in no one place: the block
/// would then come from the system heap, beside what the arenas hold. Address space costs nothing
/// until it is committed, and the ledger counts what is.
const OVERFLOW_SPREAD: usize = 4;

struct NodeRegionSlot {
    numa_node: usize,
    primary: Option<Arc<Region>>,
    /// Minimum allocation size eligible for `primary` (`0` = any size). Set to
    /// `REGION_LARGE_BLOCK` (or larger) on `releasable_fixed` `TransformsOnly` primaries so small
    /// long-lived twiddle tables go to decommittable `overflow` and never pin `live_pages > 0`.
    primary_min_bytes: usize,
    /// Room of the overflow region, which is reserved when a block first needs it.
    overflow_bytes: usize,
    /// How many times that room the region is given in address space (`OVERFLOW_SPREAD`).
    overflow_spread: usize,
    soft_cap_bytes: AtomicUsize,
    live_bytes: AtomicUsize,
    peak_live_bytes: AtomicUsize,
    mapper: &'static dyn RegionMapper,
    ledger: Option<Arc<CommitLedger>>,
    overflow: Mutex<Option<Arc<Region>>>,
}

impl NodeRegionSlot {
    fn new(
        numa_node: usize,
        primary_bytes: usize,
        overflow_bytes: usize,
        overflow_spread: usize,
        mapper: &'static dyn RegionMapper,
        ledger: Option<Arc<CommitLedger>>,
        primary_decommittable: bool,
    ) -> Self {
        let primary = Region::with_large_block_on_node_ext(
            mapper,
            primary_bytes,
            REGION_LARGE_BLOCK,
            numa_node,
            ledger.clone(),
            primary_decommittable,
        )
        .map(Arc::new);
        if let (Some(l), Some(r)) = (&ledger, &primary) {
            l.register(r);
        }
        Self {
            numa_node,
            primary,
            primary_min_bytes: 0,
            overflow_bytes,
            overflow_spread,
            soft_cap_bytes: AtomicUsize::new(usize::MAX),
            live_bytes: AtomicUsize::new(0),
            peak_live_bytes: AtomicUsize::new(0),
            mapper,
            ledger,
            overflow: Mutex::new(None),
        }
    }

    #[inline]
    fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    fn peak_live_bytes(&self) -> usize {
        self.peak_live_bytes.load(Ordering::Relaxed)
    }

    fn owns(&self, ptr: *const u8) -> bool {
        if self.primary.as_ref().is_some_and(|r| r.owns(ptr)) {
            return true;
        }
        let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        ov.as_ref().is_some_and(|r| r.owns(ptr))
    }

    fn take_ext(&self, bytes: usize) -> Option<(*mut u8, usize, bool, bool)> {
        let cap_bytes = bytes.div_ceil(REGION_PAGE) * REGION_PAGE;
        if bytes >= self.primary_min_bytes
            && let Some(r) = &self.primary
            && let Some((p, z, nf)) = r.take_ext(bytes)
        {
            let now = self.live_bytes.fetch_add(cap_bytes, Ordering::Relaxed) + cap_bytes;
            self.peak_live_bytes.fetch_max(now, Ordering::Relaxed);
            return Some((p, cap_bytes, z, nf));
        }
        if self.overflow_bytes >= REGION_MIN_BLOCK {
            let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
            if ov.is_none() {
                let room = self.overflow_bytes.max(cap_bytes.saturating_mul(2));
                let mut spread = self.overflow_spread.max(1);
                let r = loop {
                    let reserved = Region::with_large_block_on_node_ext(
                        self.mapper,
                        room.saturating_mul(spread),
                        REGION_LARGE_BLOCK,
                        self.numa_node,
                        self.ledger.clone(),
                        true,
                    );
                    // (a system that does not grant as much address space is asked for less)
                    if reserved.is_some() || spread == 1 {
                        break reserved.map(Arc::new);
                    }
                    spread /= 2;
                };
                if let (Some(l), Some(reg)) = (&self.ledger, &r) {
                    l.register(reg);
                }
                let cap = self.soft_cap_bytes.load(Ordering::Relaxed);
                if cap != usize::MAX
                    && let Some(ref reg) = r
                {
                    reg.set_soft_cap(cap);
                }
                *ov = r;
            }
            if let Some(r) = ov.as_ref()
                && let Some((p, z, nf)) = r.take_ext(bytes)
            {
                let now = self.live_bytes.fetch_add(cap_bytes, Ordering::Relaxed) + cap_bytes;
                self.peak_live_bytes.fetch_max(now, Ordering::Relaxed);
                return Some((p, cap_bytes, z, nf));
            }
        }
        None
    }

    unsafe fn give(&self, ptr: *mut u8, bytes: usize) -> bool {
        let cap_bytes = bytes.div_ceil(REGION_PAGE) * REGION_PAGE;
        if let Some(r) = &self.primary
            && r.owns(ptr)
        {
            unsafe { r.give(ptr, bytes) };
            let _ = self.live_bytes.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |cur| Some(cur.saturating_sub(cap_bytes)),
            );
            return true;
        }
        let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = ov.as_ref()
            && r.owns(ptr)
        {
            unsafe { r.give(ptr, bytes) };
            let _ = self.live_bytes.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |cur| Some(cur.saturating_sub(cap_bytes)),
            );
            return true;
        }
        false
    }

    unsafe fn resize(&self, ptr: *mut u8, old_bytes: usize, new_bytes: usize) -> Option<usize> {
        let old_cap = old_bytes.div_ceil(REGION_PAGE) * REGION_PAGE;
        let new_cap = new_bytes.div_ceil(REGION_PAGE) * REGION_PAGE;
        let ok = if let Some(r) = &self.primary
            && r.owns(ptr)
        {
            unsafe { r.resize(ptr, old_bytes, new_bytes) }
        } else {
            let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(r) = ov.as_ref()
                && r.owns(ptr)
            {
                unsafe { r.resize(ptr, old_bytes, new_bytes) }
            } else {
                false
            }
        };
        if !ok {
            return None;
        }
        if new_cap > old_cap {
            let delta = new_cap - old_cap;
            let now = self.live_bytes.fetch_add(delta, Ordering::Relaxed) + delta;
            self.peak_live_bytes.fetch_max(now, Ordering::Relaxed);
        } else if old_cap > new_cap {
            let delta = old_cap - new_cap;
            let _ = self.live_bytes.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |cur| Some(cur.saturating_sub(delta)),
            );
        }
        Some(new_cap)
    }

    fn first_touch_initial(&self, bytes: usize) {
        if let Some(r) = &self.primary {
            r.first_touch_initial(bytes);
        }
    }

    fn prepare_parallel_touch(&self, low_bytes: usize, high_bytes: usize) -> [(usize, usize); 2] {
        match &self.primary {
            Some(r) => r.prepare_parallel_touch(low_bytes, high_bytes),
            None => [(0, 0); 2],
        }
    }

    fn end_parallel_touch(&self, spans: &[(usize, usize)]) {
        if let Some(r) = &self.primary {
            for &span in spans {
                r.end_parallel_touch(span);
            }
        }
    }

    fn set_soft_cap(&self, cap_bytes: usize) {
        self.soft_cap_bytes.store(cap_bytes, Ordering::Relaxed);
        if let Some(r) = &self.primary {
            r.set_soft_cap(cap_bytes);
        }
        let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = ov.as_ref() {
            r.set_soft_cap(cap_bytes);
        }
    }

    fn trim_excess_above(&self, keep_bytes: usize) {
        if let Some(r) = &self.primary {
            r.trim_excess_above(keep_bytes);
        }
        let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = ov.as_ref() {
            r.trim_excess_above(0);
        }
    }

    fn report(&self) -> MappingReport {
        let mut rep = MappingReport::default();
        if let Some(r) = &self.primary {
            rep.merge(r.stats().report);
        }
        let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = ov.as_ref() {
            rep.merge(r.stats().report);
        }
        rep
    }

    fn stats_sum(&self) -> RegionStats {
        let mut acc = RegionStats::default();
        let add = |acc: &mut RegionStats, st: RegionStats| {
            acc.reserved = acc.reserved.saturating_add(st.reserved);
            acc.soft_cap = acc.soft_cap.saturating_add(st.soft_cap);
            acc.committed = acc.committed.saturating_add(st.committed);
            acc.touched = acc.touched.saturating_add(st.touched);
            acc.live = acc.live.saturating_add(st.live);
            acc.peak_live = acc.peak_live.saturating_add(st.peak_live);
            acc.free_blocks = acc.free_blocks.saturating_add(st.free_blocks);
            acc.refused = acc.refused.saturating_add(st.refused);
            acc.report.merge(st.report);
        };
        if let Some(r) = &self.primary {
            add(&mut acc, r.stats());
        }
        let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = ov.as_ref() {
            // (what the region is given beyond its room only keeps its blocks apart)
            let mut st = r.stats();
            st.reserved /= (st.reserved / self.overflow_bytes.max(1)).clamp(1, self.overflow_spread.max(1));
            add(&mut acc, st);
        } else if self.overflow_bytes >= REGION_MIN_BLOCK {
            acc.reserved = acc.reserved.saturating_add(self.overflow_bytes);
        }
        acc
    }
}

#[repr(align(64))]
struct WorkerSlabSlot {
    base: usize,
    cap_bytes: usize,
    /// Shared with the ledger the slab is on, which has it give back its idle pages when
    /// another arena needs the room.
    slab: Arc<Mutex<Option<LifoSlab>>>,
}

impl WorkerSlabSlot {
    fn new(slab: Option<LifoSlab>) -> Self {
        let (base, cap_bytes) = match &slab {
            Some(s) => (s.base, (s.total_lines as usize) * ALIGN_FLOOR),
            None => (0, 0),
        };
        let ledger = slab.as_ref().and_then(|s| s.ledger.clone());
        let slab = Arc::new(Mutex::new(slab));
        if let Some(ledger) = ledger {
            ledger.register_slab(&slab);
        }
        Self {
            base,
            cap_bytes,
            slab,
        }
    }

    #[inline]
    fn owns(&self, ptr: *const u8) -> bool {
        let a = ptr as usize;
        self.base != 0 && self.cap_bytes > 0 && a >= self.base && a - self.base < self.cap_bytes
    }

    fn take(&self, size: usize, align: usize) -> Option<(*mut u8, usize, bool)> {
        let mut g = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut()?.take(size, align)
    }

    fn first_touch(&self, touch_bytes: usize) {
        let mut g = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slab) = g.as_mut() {
            slab.first_touch(touch_bytes);
        }
    }

    unsafe fn give_if_owned(&self, ptr: *mut u8, cap: usize) -> bool {
        if !self.owns(ptr) {
            return false;
        }
        let mut g = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slab) = g.as_mut()
            && slab.owns(ptr)
        {
            unsafe { slab.give(ptr, cap) };
            return true;
        }
        false
    }

    unsafe fn resize_if_owned(
        &self,
        ptr: *mut u8,
        old_cap: usize,
        new_size: usize,
    ) -> Option<Option<usize>> {
        if !self.owns(ptr) {
            return None;
        }
        let mut g = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slab) = g.as_mut()
            && slab.owns(ptr)
        {
            return Some(unsafe { slab.resize(ptr, old_cap, new_size) });
        }
        None
    }
}

/// One of the three Section 10 arenas (`numbers`, a worker's `scratch`, or shared `transforms`),
/// implementing `std::alloc::Allocator` directly for `Vec<T, &Arena>` and `Box<T, &Arena>`.
pub struct Arena {
    pub kind: ArenaKind,
    /// Cache-line-isolated per-worker LIFO slabs with lock-free `(base, cap_bytes)` bounds.
    worker_slabs: Vec<WorkerSlabSlot>,
    /// Plan-assigned NUMA-node `Region`s (`Numbers` above subtree depth, `Transforms` shared grids).
    node_regions: Vec<NodeRegionSlot>,
    /// Worker index -> index in `node_regions`.
    worker_node_slot: Vec<usize>,
    sys_bytes_in_use: AtomicUsize,
    sys_peak_bytes: AtomicUsize,
    sys_fallback_allocs: AtomicU64,
    sys_fallback_bytes: AtomicU64,
}

unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    /// Construct a standalone single-node `Arena` (also supports direct unit tests).
    pub fn new(
        kind: ArenaKind,
        reserve_bytes: usize,
        numa_node: usize,
        mapper: Option<&'static dyn RegionMapper>,
    ) -> Self {
        let m = mapper.unwrap_or(&SYSTEM_REGION_MAPPER);
        match kind {
            ArenaKind::Scratch => {
                let slab = LifoSlab::new(m, reserve_bytes.max(REGION_MIN_BLOCK), numa_node);
                Self {
                    kind,
                    worker_slabs: vec![WorkerSlabSlot::new(slab)],
                    node_regions: Vec::new(),
                    worker_node_slot: vec![0],
                    sys_bytes_in_use: AtomicUsize::new(0),
                    sys_peak_bytes: AtomicUsize::new(0),
                    sys_fallback_allocs: AtomicU64::new(0),
                    sys_fallback_bytes: AtomicU64::new(0),
                }
            }
            ArenaKind::Numbers | ArenaKind::Transforms => {
                let lifo_bytes = (reserve_bytes / 8).max(REGION_MIN_BLOCK);
                let reg_bytes = reserve_bytes.saturating_sub(lifo_bytes).max(REGION_MIN_BLOCK);
                let slab = LifoSlab::new(m, lifo_bytes, numa_node);
                let slot = NodeRegionSlot::new(numa_node, reg_bytes, reg_bytes, 1, m, None, false);
                Self {
                    kind,
                    worker_slabs: vec![WorkerSlabSlot::new(slab)],
                    node_regions: vec![slot],
                    worker_node_slot: vec![0],
                    sys_bytes_in_use: AtomicUsize::new(0),
                    sys_peak_bytes: AtomicUsize::new(0),
                    sys_fallback_allocs: AtomicU64::new(0),
                    sys_fallback_bytes: AtomicU64::new(0),
                }
            }
        }
    }

    pub fn current_bytes(&self) -> usize {
        let mut sum = self.sys_bytes_in_use.load(Ordering::Relaxed);
        for ws in &self.worker_slabs {
            let g = ws.slab.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = g.as_ref() {
                sum = sum.saturating_add((s.live_lines as usize) * ALIGN_FLOOR);
            }
        }
        for nr in &self.node_regions {
            sum = sum.saturating_add(nr.live_bytes());
        }
        sum
    }

    pub fn peak_bytes(&self) -> usize {
        let mut sum = self.sys_peak_bytes.load(Ordering::Relaxed);
        sum = sum.saturating_add(self.worker_lifo_peak_bytes() as usize);
        sum = sum.saturating_add(self.region_peak_bytes() as usize);
        sum
    }

    pub fn worker_lifo_peak_bytes(&self) -> u64 {
        let mut sum = 0u64;
        for ws in &self.worker_slabs {
            let g = ws.slab.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = g.as_ref() {
                sum = sum.saturating_add(s.peak_live_lines * (ALIGN_FLOOR as u64));
            }
        }
        sum
    }

    pub fn region_peak_bytes(&self) -> u64 {
        let mut sum = 0u64;
        for nr in &self.node_regions {
            sum = sum.saturating_add(nr.peak_live_bytes() as u64);
        }
        sum
    }

    pub fn report(&self) -> MappingReport {
        let mut rep = MappingReport::default();
        for ws in &self.worker_slabs {
            let g = ws.slab.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = g.as_ref() {
                rep.merge(s.report);
            }
        }
        for nr in &self.node_regions {
            rep.merge(nr.report());
        }
        rep
    }

    pub fn alloc_vec<T>(&self, capacity: usize) -> Vec<T, &Arena> {
        let mut v = Vec::new_in(self);
        if capacity > 0 {
            v.reserve_exact(capacity);
        }
        v
    }

    pub fn alloc_box<T>(&self, value: T) -> Box<T, &Arena> {
        Box::new_in(value, self)
    }

    #[inline]
    pub fn owns(&self, ptr: *const u8) -> bool {
        self.worker_slabs.iter().any(|ws| ws.owns(ptr))
            || self.node_regions.iter().any(|nr| nr.owns(ptr))
    }

    /// Core allocation returning `(NonNull<[u8]>, is_zero, needs_touch)`.
    #[inline]
    fn allocate_detailed(
        &self,
        layout: Layout,
        worker_hint: usize,
        in_subtree: bool,
    ) -> Result<(NonNull<[u8]>, bool, bool), AllocError> {
        ask_for_room(std::ptr::null(), || {
            self.allocate_in_arena(layout, worker_hint, in_subtree).transpose()
        })
        .unwrap_or_else(|| self.allocate_from_system(layout))
    }

    /// The same from the system heap: only where both worker slab and region are exhausted (or
    /// align > 4096).
    #[cold]
    fn allocate_from_system(
        &self,
        layout: Layout,
    ) -> Result<(NonNull<[u8]>, bool, bool), AllocError> {
        let align = layout.align().max(ALIGN_FLOOR);
        let size = layout
            .size()
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or(AllocError)?;
        let sys_layout = Layout::from_size_align(size, align).map_err(|_| AllocError)?;
        let raw = unsafe { std::alloc::alloc(sys_layout) };
        let Some(nn) = NonNull::new(raw) else {
            end_for_lost_room(self.kind, size);
        };
        let used = self.sys_bytes_in_use.fetch_add(size, Ordering::Relaxed) + size;
        self.sys_peak_bytes.fetch_max(used, Ordering::Relaxed);
        self.sys_fallback_allocs.fetch_add(1, Ordering::Relaxed);
        self.sys_fallback_bytes
            .fetch_add(size as u64, Ordering::Relaxed);
        Ok((NonNull::slice_from_raw_parts(nn, size), false, true))
    }

    /// The same from this arena's own slabs and regions alone: `None` where they have no room.
    #[inline]
    fn allocate_in_arena(
        &self,
        layout: Layout,
        worker_hint: usize,
        in_subtree: bool,
    ) -> Result<Option<(NonNull<[u8]>, bool, bool)>, AllocError> {
        if layout.size() == 0 {
            let align = layout.align().max(ALIGN_FLOOR);
            let dangling = NonNull::new(align as *mut u8).ok_or(AllocError)?;
            return Ok(Some((NonNull::slice_from_raw_parts(dangling, 0), true, false)));
        }
        let align = layout.align().max(ALIGN_FLOOR);
        let size = layout
            .size()
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or(AllocError)?;

        let slab_idx = if self.worker_slabs.is_empty() {
            0
        } else {
            worker_hint.min(self.worker_slabs.len() - 1)
        };
        let prefer_slab = match self.kind {
            ArenaKind::Scratch => true,
            ArenaKind::Numbers => {
                align <= REGION_PAGE
                    && (in_subtree || size < REGION_PAGE || self.node_regions.is_empty())
            }
            ArenaKind::Transforms => {
                align <= REGION_PAGE && (size < REGION_PAGE || self.node_regions.is_empty())
            }
        };

        if prefer_slab && slab_idx < self.worker_slabs.len() && size <= self.worker_slabs[slab_idx].cap_bytes {
            if let Some((ptr, cap, virgin)) = self.worker_slabs[slab_idx].take(size, align) {
                let nn = NonNull::new(ptr).ok_or(AllocError)?;
                return Ok(Some((NonNull::slice_from_raw_parts(nn, cap), false, virgin)));
            }
        }

        if align <= REGION_PAGE && !self.node_regions.is_empty() {
            let pref_slot = self
                .worker_node_slot
                .get(worker_hint)
                .copied()
                .unwrap_or(0)
                .min(self.node_regions.len() - 1);
            for off in 0..self.node_regions.len() {
                let slot_i = (pref_slot + off) % self.node_regions.len();
                if let Some((ptr, cap, is_zero, needs_touch)) =
                    self.node_regions[slot_i].take_ext(size)
                {
                    let nn = NonNull::new(ptr).ok_or(AllocError)?;
                    return Ok(Some((NonNull::slice_from_raw_parts(nn, cap), is_zero, needs_touch)));
                }
            }
        }
        Ok(None)
    }

    #[inline]
    unsafe fn deallocate_inner(&self, ptr: NonNull<u8>, layout: Layout, worker_hint: usize) -> bool {
        if layout.size() == 0 {
            return true;
        }
        let align = layout.align().max(ALIGN_FLOOR);
        let size = (layout.size() + align - 1) & !(align - 1);
        let p = ptr.as_ptr();

        let n_slabs = self.worker_slabs.len();
        if n_slabs > 0 {
            let cap = size.div_ceil(ALIGN_FLOOR) * ALIGN_FLOOR;
            let first = worker_hint.min(n_slabs - 1);
            if unsafe { self.worker_slabs[first].give_if_owned(p, cap) } {
                return true;
            }
            for (idx, ws) in self.worker_slabs.iter().enumerate() {
                if idx != first && unsafe { ws.give_if_owned(p, cap) } {
                    return true;
                }
            }
        }
        for nr in &self.node_regions {
            if nr.owns(p) && unsafe { nr.give(p, size) } {
                return true;
            }
        }
        false
    }

    #[inline]
    unsafe fn resize_in_place_inner(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
        worker_hint: usize,
    ) -> Option<NonNull<[u8]>> {
        let old_align = old_layout.align().max(ALIGN_FLOOR);
        let new_align = new_layout.align().max(ALIGN_FLOOR);
        if new_align > old_align && !(ptr.as_ptr() as usize).is_multiple_of(new_align) {
            return None;
        }
        let old_size = (old_layout.size() + old_align - 1) & !(old_align - 1);
        let new_size = (new_layout.size() + new_align - 1) & !(new_align - 1);
        let p = ptr.as_ptr();

        let n_slabs = self.worker_slabs.len();
        if n_slabs > 0 {
            let old_cap = old_size.div_ceil(ALIGN_FLOOR) * ALIGN_FLOOR;
            let first = worker_hint.min(n_slabs - 1);
            if let Some(res) = unsafe { self.worker_slabs[first].resize_if_owned(p, old_cap, new_size) } {
                return res.map(|new_cap| NonNull::slice_from_raw_parts(ptr, new_cap));
            }
            for (idx, ws) in self.worker_slabs.iter().enumerate() {
                if idx != first
                    && let Some(res) = unsafe { ws.resize_if_owned(p, old_cap, new_size) }
                {
                    return res.map(|new_cap| NonNull::slice_from_raw_parts(ptr, new_cap));
                }
            }
        }
        for nr in &self.node_regions {
            if nr.owns(p) {
                let old_cap = old_size.div_ceil(REGION_PAGE) * REGION_PAGE;
                let new_cap = unsafe { nr.resize(p, old_cap, new_size) }?;
                return Some(NonNull::slice_from_raw_parts(ptr, new_cap));
            }
        }
        None
    }
}

/// Ends the run where the system has no room for a block: a run that loses the room it requires
/// ends with a report of what is missing (Section 10).
#[cold]
fn end_for_lost_room(kind: ArenaKind, size: usize) -> ! {
    let held = with_active_arenas(|a, _, _| {
        (
            a.ledger.backed_pages.load(Ordering::Relaxed).saturating_mul(REGION_PAGE as u64),
            a.soft_cap_bytes.load(Ordering::Relaxed) as u64,
        )
    });
    // A report that cannot be written is lost; the exit code still tells how the run ended.
    let mut err = std::io::stderr();
    let _ = match held {
        Some((backed, cap)) => writeln!(
            err,
            "suPiposition failed: the system has no room for {size} more bytes of {kind:?}: the arenas hold {backed} of the {cap} bytes the plan committed, and the system refused the rest"
        ),
        None => writeln!(
            err,
            "suPiposition failed: the system has no room for {size} more bytes of {kind:?}"
        ),
    };
    std::process::exit(1);
}

unsafe impl Allocator for Arena {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let (wi, sub) = tls_worker_and_subtree();
        self.allocate_detailed(layout, wi, sub).map(|(s, _, _)| s)
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let (wi, sub) = tls_worker_and_subtree();
        let (slice, is_zero, _) = self.allocate_detailed(layout, wi, sub)?;
        if !is_zero && slice.len() > 0 {
            unsafe {
                std::ptr::write_bytes(slice.as_ptr() as *mut u8, 0, slice.len());
            }
        }
        Ok(slice)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        let wi = TLS_WORKER_IDX.try_with(|c| c.get()).unwrap_or(0);
        if unsafe { self.deallocate_inner(ptr, layout, wi) } {
            return;
        }
        let align = layout.align().max(ALIGN_FLOOR);
        let size = (layout.size() + align - 1) & !(align - 1);
        if let Ok(sys_layout) = Layout::from_size_align(size, align) {
            self.sys_bytes_in_use.fetch_sub(size, Ordering::Relaxed);
            unsafe { std::alloc::dealloc(ptr.as_ptr(), sys_layout) };
        }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() >= old_layout.size());
        if old_layout.size() == 0 {
            return self.allocate(new_layout);
        }
        let wi = TLS_WORKER_IDX.try_with(|c| c.get()).unwrap_or(0);
        if let Some(grown) = unsafe { self.resize_in_place_inner(ptr, old_layout, new_layout, wi) } {
            return Ok(grown);
        }
        let fresh = self.allocate(new_layout)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                fresh.as_ptr() as *mut u8,
                old_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(fresh)
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() >= old_layout.size());
        if old_layout.size() == 0 {
            return self.allocate_zeroed(new_layout);
        }
        let wi = TLS_WORKER_IDX.try_with(|c| c.get()).unwrap_or(0);
        if let Some(grown) = unsafe { self.resize_in_place_inner(ptr, old_layout, new_layout, wi) } {
            let tail = grown.len().saturating_sub(old_layout.size());
            if tail > 0 {
                unsafe {
                    std::ptr::write_bytes(
                        (grown.as_ptr() as *mut u8).add(old_layout.size()),
                        0,
                        tail,
                    );
                }
            }
            return Ok(grown);
        }
        let fresh = self.allocate_zeroed(new_layout)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                fresh.as_ptr() as *mut u8,
                old_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(fresh)
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() <= old_layout.size());
        if new_layout.size() == 0 {
            unsafe { self.deallocate(ptr, old_layout) };
            let align = new_layout.align().max(ALIGN_FLOOR);
            let dangling = NonNull::new(align as *mut u8).ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(dangling, 0));
        }
        let wi = TLS_WORKER_IDX.try_with(|c| c.get()).unwrap_or(0);
        if let Some(shrunk) = unsafe { self.resize_in_place_inner(ptr, old_layout, new_layout, wi) } {
            return Ok(shrunk);
        }
        let fresh = self.allocate(new_layout)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                fresh.as_ptr() as *mut u8,
                new_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(fresh)
    }
}

/// Worker topology descriptor passed when building NUMA-aware, worker-first-touched `ArenaSet`.
#[derive(Clone, Copy, Debug)]
pub struct ArenaWorkerSpec {
    pub worker_idx: usize,
    pub numa_node: usize,
    pub cache_share_bytes: u64,
}

/// Strategy for reserving bounded fixed large-page pools (`MEM_LARGE_PAGES` / `MAP_HUGETLB`)
/// per NUMA node while staying strictly within `soft_cap_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LargePagePolicy {
    /// Disable fixed non-decommittable large-page reservations (use decommittable mappings).
    Disabled,
    /// Reserve a bounded 2 MiB primary pool per NUMA node exclusively for `Transforms` (up to
    /// `target_bytes <= soft_cap`), while keeping sequential `Numbers` and per-worker slabs
    /// independently lock-free and decommittable. When `releasable` is `true` (tight in-RAM and
    /// out-of-core runs), small long-lived twiddle tables route to decommittable overflow so
    /// `CommitLedger` can release the 2 MiB pool back to the OS if `Numbers` needs that RAM: all
    /// of it while it is idle, and otherwise the pieces that nothing uses.
    TransformsOnly { target_bytes: u64, releasable: bool },
}

/// The three arenas of Section 10: `numbers` (per-worker LIFO regions for subtrees + plan-assigned
/// NUMA regions above that depth), per-worker `scratch` (sized to each worker's cache shares), and
/// shared `transforms`.
pub struct ArenaSet {
    pub numbers: Arena,
    pub scratch: Vec<Arena>,
    pub transforms: Arena,
    transforms_allocation: usize,
    ledger: Arc<CommitLedger>,
    soft_cap_bytes: AtomicUsize,
    /// Whether a worker keeps buffers for their next use (`keeping_no_buffers`).
    keeps_buffers: AtomicBool,
    /// The most bytes that the arenas held since a run asked (`most_held_by`), or zero.
    most_live: AtomicU64,
}

impl ArenaSet {
    /// Simple constructor (single NUMA node 0, without worker pool first-touch).
    pub fn new(
        num_workers: usize,
        total_ram_allocation: u64,
        scratch_per_worker: u64,
        mapper: Option<&'static dyn RegionMapper>,
    ) -> Self {
        let workers: Vec<ArenaWorkerSpec> = (0..num_workers.max(1))
            .map(|wi| ArenaWorkerSpec {
                worker_idx: wi,
                numa_node: 0,
                cache_share_bytes: scratch_per_worker,
            })
            .collect();
        let scratch_total = scratch_per_worker.saturating_mul(workers.len() as u64);
        let rem = total_ram_allocation.saturating_sub(scratch_total);
        let num_b = (rem / 8) * 3;
        let trans_b = rem.saturating_sub(num_b);
        Self::new_with_workers(&workers, num_b, trans_b, total_ram_allocation, mapper)
    }

    /// Build the three NUMA-aware Section 10 arenas sized to the profile/plan RAM allocations.
    pub fn new_with_workers(
        workers: &[ArenaWorkerSpec],
        numbers_allocation: u64,
        transforms_allocation: u64,
        usable_ram_cap: u64,
        mapper: Option<&'static dyn RegionMapper>,
    ) -> Self {
        Self::new_with_workers_ext(
            workers,
            numbers_allocation,
            transforms_allocation,
            usable_ram_cap,
            usable_ram_cap,
            LargePagePolicy::TransformsOnly {
                target_bytes: transforms_allocation.min(usable_ram_cap),
                releasable: false,
            },
            mapper,
        )
    }

    /// Build the three NUMA-aware arenas according to `large_page_policy`:
    ///
    /// - `LargePagePolicy::TransformsOnly { target_bytes, releasable }`: reserves a bounded 2 MiB
    ///   primary pool per NUMA node exclusively for `Transforms` (`<= min(target_bytes, soft_cap)`),
    ///   keeping `Numbers` and worker slabs independently lock-free and decommittable. When
    ///   `releasable` is `true`, small cached twiddle tables route to decommittable overflow so
    ///   `CommitLedger` can release an idle (`live == 0`) 2 MiB pool if `Numbers` needs that RAM,
    ///   and the mapper is asked for the pool in pieces, so that the part which the grids in it
    ///   leave over can go as well.
    /// - `LargePagePolicy::Disabled` (or when fixed large pages are unavailable): uses separate
    ///   decommittable primary regions everywhere.
    pub fn new_with_workers_ext(
        workers: &[ArenaWorkerSpec],
        numbers_allocation: u64,
        transforms_allocation: u64,
        usable_ram_cap: u64,
        soft_cap_bytes: u64,
        large_page_policy: LargePagePolicy,
        mapper: Option<&'static dyn RegionMapper>,
    ) -> Self {
        let m = mapper.unwrap_or(&SYSTEM_REGION_MAPPER);
        let is_sys_fallback = mapper.is_none();
        let nw = workers.len().max(1);
        let ledger = Arc::new(CommitLedger::new());
        let cap_for_ledger = soft_cap_bytes.min(usable_ram_cap).max(REGION_MIN_BLOCK as u64);
        ledger
            .cap_pages
            .store(cap_for_ledger / (REGION_PAGE as u64), Ordering::Relaxed);
        ledger.exact.store(
            cap_for_ledger / (nw as u64) < EXACT_BELOW_CAP_PER_WORKER,
            Ordering::Relaxed,
        );

        // Discover distinct NUMA nodes in worker rank order.
        let mut nodes: Vec<(usize, usize)> = Vec::new(); // (numa_node, worker_count)
        let mut worker_node_slot = Vec::with_capacity(nw);
        for w in workers {
            if let Some(pos) = nodes.iter().position(|&(n, _)| n == w.numa_node) {
                nodes[pos].1 += 1;
                worker_node_slot.push(pos);
            } else {
                let pos = nodes.len();
                nodes.push((w.numa_node, 1));
                worker_node_slot.push(pos);
            }
        }
        if nodes.is_empty() {
            nodes.push((0, 1));
            worker_node_slot.push(0);
        }

        // 1. Reserve bounded fixed 2 MiB large-page `Transforms` pools per NUMA node when requested.
        let cap_u = usable_ram_cap as usize;
        let soft_cap_u = cap_for_ledger as usize;
        let mut node_transforms_large: Vec<Option<(Arc<Region>, bool)>> =
            Vec::with_capacity(nodes.len());
        match (is_sys_fallback, large_page_policy) {
            (
                false,
                LargePagePolicy::TransformsOnly {
                    target_bytes,
                    releasable,
                },
            ) if target_bytes >= 2 * 1024 * 1024 => {
                let trans_large_total =
                    (target_bytes.min(usize::MAX as u64) as usize).min(soft_cap_u);
                for &(numa_node, w_cnt) in &nodes {
                    let node_large_max =
                        ((trans_large_total as u128 * w_cnt as u128) / (nw as u128)) as usize;
                    let node_large_min = (node_large_max / 2)
                        .max(2 * 1024 * 1024)
                        .min(node_large_max);
                    let tr_large = if node_large_max >= 2 * 1024 * 1024 {
                        Region::with_bounded_large_on_node(
                            m,
                            node_large_max,
                            node_large_min,
                            REGION_LARGE_BLOCK,
                            numa_node,
                            Some(Arc::clone(&ledger)),
                            releasable,
                        )
                        .map(Arc::new)
                    } else {
                        None
                    };
                    if let Some(ref tr) = tr_large {
                        ledger.register(tr);
                    }
                    node_transforms_large.push(tr_large.map(|tr| (tr, releasable)));
                }
            }
            _ => {
                for _ in 0..nodes.len() {
                    node_transforms_large.push(None);
                }
            }
        }

        // 2. Per-worker `scratch` arenas sized to each worker's cache shares.
        let mut scratch = Vec::with_capacity(nw);
        let mut scratch_allocation = 0usize;
        let max_virt_pw = ((usable_ram_cap / 4) / (nw as u64)).max(REGION_MIN_BLOCK as u64) as usize;
        for w in workers {
            let cache_b = (w.cache_share_bytes as usize).clamp(REGION_MIN_BLOCK, max_virt_pw);
            scratch_allocation = scratch_allocation.saturating_add(cache_b);
            let reserve_b = if is_sys_fallback {
                cache_b.min(max_virt_pw)
            } else {
                scratch_reserve_bytes(w.cache_share_bytes, usable_ram_cap, nw)
            };
            let slab = LifoSlab::new(m, reserve_b, w.numa_node).map(|s| s.on_ledger(&ledger));
            scratch.push(Arena {
                kind: ArenaKind::Scratch,
                worker_slabs: vec![WorkerSlabSlot::new(slab)],
                node_regions: Vec::new(),
                worker_node_slot: vec![0],
                sys_bytes_in_use: AtomicUsize::new(0),
                sys_peak_bytes: AtomicUsize::new(0),
                sys_fallback_allocs: AtomicU64::new(0),
                sys_fallback_bytes: AtomicU64::new(0),
            });
        }

        // Overflow room beyond each allocation. Under a mapper of the operating system room is
        // address space, which costs nothing until it is committed, and what the arenas commit
        // together is held to the cap by the ledger: each of `numbers` and `transforms` may then
        // overflow into the whole pool, so neither turns to the system while the other has room,
        // and each has several times that in addresses, so the blocks it holds cannot leave it
        // without a place for the next. The system mapper backs what it reserves at once, so
        // there the room is shared out.
        let overflow_spread = if is_sys_fallback { 1 } else { OVERFLOW_SPREAD };
        let pool_ov_cap = cap_u.saturating_sub(scratch_allocation.min(cap_u / 4));
        let nb_w = (numbers_allocation as usize).max(1);
        let tb_w = (transforms_allocation as usize).max(1);
        let sum_w = (nb_w as u128) + (tb_w as u128);
        let (num_ov_total, trans_ov_total) = if is_sys_fallback {
            let num_ov = ((pool_ov_cap as u128 * (nb_w as u128)) / sum_w) as usize;
            (num_ov, pool_ov_cap.saturating_sub(num_ov))
        } else {
            (pool_ov_cap, pool_ov_cap)
        };

        // Per-worker decommittable LIFO slabs for `transforms` and `numbers`.
        let trans_total = (transforms_allocation as usize).max(REGION_MIN_BLOCK * nw);
        let trans_small_each = (trans_total / nw / 8).clamp(REGION_MIN_BLOCK, 8 * 1024 * 1024);
        let trans_worker_slabs: Vec<WorkerSlabSlot> = workers
            .iter()
            .map(|w| {
                WorkerSlabSlot::new(
                    LifoSlab::new(m, trans_small_each, w.numa_node).map(|s| s.on_ledger(&ledger)),
                )
            })
            .collect();
        let trans_region_total = trans_total
            .saturating_sub(trans_small_each.saturating_mul(nw) / 2)
            .max(REGION_MIN_BLOCK * nodes.len());

        let num_total = (numbers_allocation as usize).max(REGION_MIN_BLOCK * nw);
        let num_lifo_each = (num_total / nw / 4).clamp(REGION_MIN_BLOCK, 32 * 1024 * 1024);
        let num_worker_slabs: Vec<WorkerSlabSlot> = workers
            .iter()
            .map(|w| {
                WorkerSlabSlot::new(
                    LifoSlab::new(m, num_lifo_each, w.numa_node).map(|s| s.on_ledger(&ledger)),
                )
            })
            .collect();
        let num_region_total = num_total
            .saturating_sub(num_lifo_each.saturating_mul(nw) / 2)
            .max(REGION_MIN_BLOCK * nodes.len());

        // 3. Build NUMA-node regions for `transforms` and `numbers`.
        let mut trans_node_regions = Vec::with_capacity(nodes.len());
        let mut num_node_regions = Vec::with_capacity(nodes.len());
        for (slot_idx, &(numa_node, w_cnt)) in nodes.iter().enumerate() {
            let trans_share = ((trans_region_total as u128 * w_cnt as u128) / (nw as u128)) as usize;
            let trans_primary_b = trans_share.max(REGION_MIN_BLOCK);
            let trans_node_ov = ((trans_ov_total as u128 * w_cnt as u128) / (nw as u128)) as usize;
            let trans_overflow_b = if is_sys_fallback {
                trans_primary_b
            } else {
                trans_node_ov.max(trans_primary_b)
            };

            let num_share = ((num_region_total as u128 * w_cnt as u128) / (nw as u128)) as usize;
            let num_primary_b = num_share.max(REGION_MIN_BLOCK);
            let num_node_ov = ((num_ov_total as u128 * w_cnt as u128) / (nw as u128)) as usize;
            let num_overflow_b = if is_sys_fallback {
                num_primary_b
            } else {
                num_node_ov.max(num_primary_b)
            };

            if let Some((ref tr_large, releasable)) = node_transforms_large[slot_idx] {
                let min_b = if soft_cap_u >= 1024 * 1024 * 1024 {
                    // Keep L3-resident small planes (<= 32 MiB) on 4 KiB overflow pages so
                    // OS page coloring spreads them evenly across L3 sets, while > 32 MiB
                    // DRAM-streaming planes use 2 MiB large pages to avoid STLB misses.
                    32 * 1024 * 1024 + REGION_PAGE
                } else if !releasable {
                    0
                } else {
                    REGION_LARGE_BLOCK
                };
                trans_node_regions.push(NodeRegionSlot {
                    numa_node,
                    primary: Some(Arc::clone(tr_large)),
                    primary_min_bytes: min_b,
                    overflow_bytes: trans_overflow_b,
                    overflow_spread,
                    soft_cap_bytes: AtomicUsize::new(usize::MAX),
                    live_bytes: AtomicUsize::new(0),
                    peak_live_bytes: AtomicUsize::new(0),
                    mapper: m,
                    ledger: Some(Arc::clone(&ledger)),
                    overflow: Mutex::new(None),
                });
            } else {
                trans_node_regions.push(NodeRegionSlot::new(
                    numa_node,
                    trans_primary_b,
                    trans_overflow_b,
                    overflow_spread,
                    m,
                    Some(Arc::clone(&ledger)),
                    true,
                ));
            }
            num_node_regions.push(NodeRegionSlot::new(
                numa_node,
                num_primary_b,
                num_overflow_b,
                overflow_spread,
                m,
                Some(Arc::clone(&ledger)),
                true,
            ));
        }
        let transforms = Arena {
            kind: ArenaKind::Transforms,
            worker_slabs: trans_worker_slabs,
            node_regions: trans_node_regions,
            worker_node_slot: worker_node_slot.clone(),
            sys_bytes_in_use: AtomicUsize::new(0),
            sys_peak_bytes: AtomicUsize::new(0),
            sys_fallback_allocs: AtomicU64::new(0),
            sys_fallback_bytes: AtomicU64::new(0),
        };
        let numbers = Arena {
            kind: ArenaKind::Numbers,
            worker_slabs: num_worker_slabs,
            node_regions: num_node_regions,
            worker_node_slot,
            sys_bytes_in_use: AtomicUsize::new(0),
            sys_peak_bytes: AtomicUsize::new(0),
            sys_fallback_allocs: AtomicU64::new(0),
            sys_fallback_bytes: AtomicU64::new(0),
        };

        Self {
            numbers,
            scratch,
            transforms,
            transforms_allocation: transforms_allocation as usize,
            ledger,
            soft_cap_bytes: AtomicUsize::new(soft_cap_u),
            keeps_buffers: AtomicBool::new(true),
            most_live: AtomicU64::new(0),
        }
    }

    /// First-touch worker `wi`'s local `scratch[wi]`, `numbers` subtree LIFO slab, `transforms`
    /// small slab, and (for the lead worker on each NUMA node) the initial pages of `numbers` and
    /// `transforms` plan-assigned `Region`s on that worker's NUMA node (Section 10).
    pub fn first_touch_worker(
        &self,
        wi: usize,
        scratch_touch_bytes: usize,
        subtree_touch_bytes: usize,
        region_touch_bytes: usize,
    ) {
        if let Some(sc) = self.scratch.get(wi)
            && let Some(ws) = sc.worker_slabs.first()
        {
            ws.first_touch(scratch_touch_bytes);
        }
        if let Some(ws) = self.numbers.worker_slabs.get(wi) {
            ws.first_touch(subtree_touch_bytes);
        }
        if let Some(ws) = self.transforms.worker_slabs.get(wi) {
            ws.first_touch(subtree_touch_bytes / 2);
        }
        if region_touch_bytes > 0
            && let Some(&slot_idx) = self.numbers.worker_node_slot.get(wi)
        {
            // Only the first worker mapped to `slot_idx` touches the node's shared region header.
            let is_node_lead = self
                .numbers
                .worker_node_slot
                .iter()
                .position(|&s| s == slot_idx)
                == Some(wi);
            if is_node_lead {
                if let Some(nr) = self.numbers.node_regions.get(slot_idx) {
                    nr.first_touch_initial(region_touch_bytes);
                }
                if let Some(tr) = self.transforms.node_regions.get(slot_idx) {
                    tr.first_touch_initial(region_touch_bytes);
                }
            }
        }
    }

    /// Pre-commit and parallel-touch the working low/high spans of `numbers` and `transforms`
    /// across all workers on their respective NUMA nodes before the computation begins.
    pub fn prewarm_working_set(
        &self,
        sched: &crate::par::Scheduler,
        num_low_bytes: usize,
        num_high_bytes: usize,
        trans_low_bytes: usize,
        trans_high_bytes: usize,
    ) {
        let nw = self.numbers.worker_node_slot.len().max(1);
        let n_slots = self.numbers.node_regions.len();
        if n_slots == 0 {
            return;
        }
        let mut slot_spans: Vec<[(usize, usize); 4]> = Vec::with_capacity(n_slots);
        let mut slot_w_cnt: Vec<usize> = Vec::with_capacity(n_slots);
        let mut any_pages = false;
        for slot_idx in 0..n_slots {
            let w_cnt = self
                .numbers
                .worker_node_slot
                .iter()
                .filter(|&&s| s == slot_idx)
                .count()
                .max(1);
            let scale = |b: usize| ((b as u128 * w_cnt as u128) / (nw as u128)) as usize;
            let nr_spans = self
                .numbers
                .node_regions
                .get(slot_idx)
                .map_or([(0, 0); 2], |nr| {
                    nr.prepare_parallel_touch(scale(num_low_bytes), scale(num_high_bytes))
                });
            let tr_spans = self
                .transforms
                .node_regions
                .get(slot_idx)
                .map_or([(0, 0); 2], |tr| {
                    tr.prepare_parallel_touch(scale(trans_low_bytes), scale(trans_high_bytes))
                });
            let spans = [nr_spans[0], nr_spans[1], tr_spans[0], tr_spans[1]];
            if spans.iter().any(|&(_, len)| len > 0) {
                any_pages = true;
            }
            slot_spans.push(spans);
            slot_w_cnt.push(w_cnt);
        }
        if !any_pages {
            return;
        }
        sched.on_each_worker(|| {
            let wi = crate::par::current_worker_idx().min(nw - 1);
            let Some(&slot_idx) = self.numbers.worker_node_slot.get(wi) else {
                return;
            };
            let w_cnt = slot_w_cnt[slot_idx].max(1);
            let rank = self.numbers.worker_node_slot[..wi]
                .iter()
                .filter(|&&s| s == slot_idx)
                .count();
            for &(base, len) in &slot_spans[slot_idx] {
                if len == 0 {
                    continue;
                }
                let pages = len / REGION_PAGE;
                let p0 = (pages * rank) / w_cnt;
                let p1 = (pages * (rank + 1)) / w_cnt;
                for p in p0..p1 {
                    unsafe {
                        std::ptr::write_volatile((base + p * REGION_PAGE) as *mut u8, 0);
                    }
                }
            }
        });
        for (slot_idx, spans) in slot_spans.iter().enumerate() {
            if let Some(nr) = self.numbers.node_regions.get(slot_idx) {
                nr.end_parallel_touch(&spans[..2]);
            }
            if let Some(tr) = self.transforms.node_regions.get(slot_idx) {
                tr.end_parallel_touch(&spans[2..]);
            }
        }
    }

    #[inline]
    pub fn owns(&self, ptr: *const u8) -> bool {
        self.numbers.owns(ptr)
            || self.transforms.owns(ptr)
            || self.scratch.iter().any(|s| s.owns(ptr))
    }

    #[inline]
    pub fn transforms_allocation_bytes(&self) -> usize {
        self.transforms_allocation
    }

    #[inline]
    pub fn would_exceed_cap(&self, extra_bytes: usize) -> bool {
        let cap = self.ledger.cap_pages.load(Ordering::Relaxed);
        if cap == u64::MAX {
            return false;
        }
        let backed = self.ledger.backed_pages.load(Ordering::Relaxed);
        backed.saturating_add(extra_bytes.div_ceil(REGION_PAGE) as u64) > cap
    }

    pub fn set_soft_cap(&self, cap_bytes: usize) {
        self.soft_cap_bytes.store(cap_bytes, Ordering::Relaxed);
        self.ledger
            .cap_pages
            .store((cap_bytes / REGION_PAGE) as u64, Ordering::Relaxed);
        let n_nodes = self.numbers.node_regions.len().max(1);
        let per_node_cap = (cap_bytes / n_nodes).max(REGION_MIN_BLOCK);
        for nr in &self.numbers.node_regions {
            nr.set_soft_cap(per_node_cap);
        }
        for tr in &self.transforms.node_regions {
            tr.set_soft_cap(per_node_cap);
        }
    }

    pub fn trim_above(&self, keep_bytes: usize) {
        let cur_backed = (self.ledger.backed_pages.load(Ordering::Relaxed) as usize) * REGION_PAGE;
        if cur_backed <= keep_bytes {
            return;
        }
        let half = keep_bytes / 2;
        let n_nodes = self.numbers.node_regions.len().max(1);
        for nr in &self.numbers.node_regions {
            nr.trim_excess_above(half / n_nodes);
        }
        for tr in &self.transforms.node_regions {
            tr.trim_excess_above(half / n_nodes);
        }
        let after = (self.ledger.backed_pages.load(Ordering::Relaxed) as usize) * REGION_PAGE;
        if after > keep_bytes {
            let want_pages = ((after - keep_bytes).div_ceil(REGION_PAGE)) as u64;
            self.ledger
                .reclaim_elsewhere(std::ptr::null(), std::ptr::null(), want_pages, want_pages);
        }
    }

    pub fn combined_report(&self) -> MappingReport {
        let mut r = self.numbers.report();
        r.merge(self.transforms.report());
        for s in &self.scratch {
            r.merge(s.report());
        }
        r
    }

    pub fn usage_stats(&self) -> ArenaUsageStats {
        let mut sc_live = 0u64;
        let mut sc_peak = 0u64;
        let mut fb_allocs = self
            .numbers
            .sys_fallback_allocs
            .load(Ordering::Relaxed)
            .saturating_add(self.transforms.sys_fallback_allocs.load(Ordering::Relaxed));
        let mut fb_bytes = self
            .numbers
            .sys_fallback_bytes
            .load(Ordering::Relaxed)
            .saturating_add(self.transforms.sys_fallback_bytes.load(Ordering::Relaxed));
        let mut fb_peak = (self.numbers.sys_peak_bytes.load(Ordering::Relaxed) as u64)
            .saturating_add(self.transforms.sys_peak_bytes.load(Ordering::Relaxed) as u64);
        for s in &self.scratch {
            sc_live = sc_live.saturating_add(s.current_bytes() as u64);
            sc_peak = sc_peak.saturating_add(s.peak_bytes() as u64);
            fb_allocs = fb_allocs.saturating_add(s.sys_fallback_allocs.load(Ordering::Relaxed));
            fb_bytes = fb_bytes.saturating_add(s.sys_fallback_bytes.load(Ordering::Relaxed));
            fb_peak = fb_peak.saturating_add(s.sys_peak_bytes.load(Ordering::Relaxed) as u64);
        }
        ArenaUsageStats {
            numbers_live_bytes: self.numbers.current_bytes() as u64,
            numbers_peak_bytes: self.numbers.peak_bytes() as u64,
            numbers_subtree_lifo_peak_bytes: self.numbers.worker_lifo_peak_bytes(),
            numbers_region_peak_bytes: self.numbers.region_peak_bytes(),
            scratch_live_bytes: sc_live,
            scratch_peak_bytes: sc_peak,
            transforms_live_bytes: self.transforms.current_bytes() as u64,
            transforms_peak_bytes: self.transforms.peak_bytes() as u64,
            sys_fallback_allocs: fb_allocs,
            sys_fallback_bytes: fb_bytes,
            committed_peak_bytes: self
                .ledger
                .peak_pages
                .load(Ordering::Relaxed)
                .saturating_mul(REGION_PAGE as u64),
            over_cap_peak_bytes: self
                .ledger
                .over_cap_peak_pages
                .load(Ordering::Relaxed)
                .saturating_mul(REGION_PAGE as u64),
            cap_bytes: self.soft_cap_bytes.load(Ordering::Relaxed) as u64,
            sys_fallback_peak_bytes: fb_peak,
        }
    }

    pub fn transforms_region_stats(&self) -> RegionStats {
        let mut acc = RegionStats::default();
        for tr in &self.transforms.node_regions {
            let st = tr.stats_sum();
            acc.reserved = acc.reserved.saturating_add(st.reserved);
            acc.soft_cap = acc.soft_cap.saturating_add(st.soft_cap);
            acc.committed = acc.committed.saturating_add(st.committed);
            acc.touched = acc.touched.saturating_add(st.touched);
            acc.live = acc.live.saturating_add(st.live);
            acc.peak_live = acc.peak_live.saturating_add(st.peak_live);
            acc.free_blocks = acc.free_blocks.saturating_add(st.free_blocks);
            acc.refused = acc.refused.saturating_add(st.refused);
            acc.report.merge(st.report);
        }
        acc.soft_cap = self.soft_cap_bytes.load(Ordering::Relaxed);
        acc.live = self
            .numbers
            .current_bytes()
            .saturating_add(self.transforms.current_bytes());
        acc
    }
}

// ---- Thread-bound ArenaSet installation & `Copy` Allocator Handles ---------------------------

static LIVE_ARENA_SETS: RwLock<Vec<Weak<ArenaSet>>> = RwLock::new(Vec::new());

thread_local! {
    static TLS_ARENA: std::cell::RefCell<Option<Arc<ArenaSet>>> = const {
        std::cell::RefCell::new(None)
    };
    static TLS_ARENA_PTR: Cell<*const ArenaSet> = const { Cell::new(std::ptr::null()) };
    static TLS_WORKER_IDX: Cell<usize> = const { Cell::new(0) };
    static TLS_SUBTREE_DEPTH: Cell<u32> = const { Cell::new(0) };
    static TLS_BYPASS_DEPTH: Cell<u32> = const { Cell::new(0) };
}

#[inline]
fn tls_worker_and_subtree() -> (usize, bool) {
    let wi = TLS_WORKER_IDX.try_with(|c| c.get()).unwrap_or(0);
    let sub = TLS_SUBTREE_DEPTH.try_with(|c| c.get() > 0).unwrap_or(false);
    (wi, sub)
}

#[inline]
fn arena_bypassed() -> bool {
    TLS_BYPASS_DEPTH.try_with(|c| c.get() > 0).unwrap_or(false)
}

#[inline]
fn with_active_arenas<R>(f: impl FnOnce(&ArenaSet, usize, bool) -> R) -> Option<R> {
    if arena_bypassed() {
        return None;
    }
    let raw = TLS_ARENA_PTR.try_with(|c| c.get()).unwrap_or(std::ptr::null());
    if raw.is_null() {
        return None;
    }
    let (wi, sub) = tls_worker_and_subtree();
    // SAFETY: `TLS_ARENA_PTR` is set alongside `TLS_ARENA = Some(arc)` and cleared before dropping `arc`.
    Some(f(unsafe { &*raw }, wi, sub))
}

#[inline]
fn with_owner_arenas<R>(ptr: *const u8, mut f: impl FnMut(&ArenaSet, usize) -> Option<R>) -> Option<R> {
    let wi = TLS_WORKER_IDX.try_with(|c| c.get()).unwrap_or(0);
    let raw = TLS_ARENA_PTR.try_with(|c| c.get()).unwrap_or(std::ptr::null());
    if !raw.is_null() {
        let local = unsafe { &*raw };
        if let Some(r) = f(local, wi) {
            return Some(r);
        }
    }
    let reg = LIVE_ARENA_SETS.read().unwrap_or_else(|e| e.into_inner());
    for w in reg.iter() {
        if let Some(a) = w.upgrade()
            && !std::ptr::eq(Arc::as_ptr(&a), raw)
            && a.owns(ptr)
        {
            return f(&a, wi);
        }
    }
    None
}

/// Bind `arenas` onto the calling thread with worker index `worker_idx`.
pub fn bind_thread_arenas(arenas: Arc<ArenaSet>, worker_idx: usize) {
    let raw = Arc::as_ptr(&arenas);
    let _ = TLS_WORKER_IDX.try_with(|c| c.set(worker_idx));
    let _ = TLS_SUBTREE_DEPTH.try_with(|c| c.set(0));
    let _ = TLS_ARENA.try_with(|cell| {
        *cell.borrow_mut() = Some(arenas);
    });
    let _ = TLS_ARENA_PTR.try_with(|c| c.set(raw));
}

/// Unbind any `ArenaSet` from the calling thread.
pub fn unbind_thread_arenas() {
    let _ = TLS_ARENA_PTR.try_with(|c| c.set(std::ptr::null()));
    let _ = TLS_SUBTREE_DEPTH.try_with(|c| c.set(0));
    let _ = TLS_ARENA.try_with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// Return a strong reference to the `ArenaSet` currently bound on this thread, if any (used to pin
/// arena-backed DMA buffers that may be transferred to the `Loader` thread).
pub fn current_thread_arena_set() -> Option<Arc<ArenaSet>> {
    if arena_bypassed() {
        return None;
    }
    TLS_ARENA.try_with(|cell| cell.borrow().clone()).ok().flatten()
}

/// True iff `arena` is the `ArenaSet` currently bound on the calling thread.
#[inline]
pub fn is_current_thread_arena(arena: &Arc<ArenaSet>) -> bool {
    let raw = TLS_ARENA_PTR.try_with(|c| c.get()).unwrap_or(std::ptr::null());
    !raw.is_null() && std::ptr::eq(raw, Arc::as_ptr(arena))
}

/// Deallocate a `TransformsAlloc` buffer that carried an explicit `ArenaSet` pin (e.g. an
/// `AlignedSlotBuf` moved onto the `Loader` thread), accurately accounting for both region/slab
/// returns and `sys_bytes_in_use` fallback decrements even when the calling thread has no bound
/// thread-local arena.
#[inline]
pub unsafe fn dealloc_transforms_pinned(
    pin: Option<&Arc<ArenaSet>>,
    ptr: NonNull<u8>,
    layout: Layout,
) {
    if layout.size() == 0 {
        return;
    }
    let wi = TLS_WORKER_IDX.try_with(|c| c.get()).unwrap_or(0);
    if let Some(a) = pin {
        if unsafe { a.dealloc_by_kind(ArenaKind::Transforms, ptr, layout, wi) } {
            return;
        }
        let align = layout.align().max(ALIGN_FLOOR);
        let size = (layout.size() + align - 1) & !(align - 1);
        let _ = a.transforms.sys_bytes_in_use.try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |cur| Some(cur.saturating_sub(size)),
        );
        unsafe { sys_dealloc(ptr, layout) };
        return;
    }
    unsafe { TransformsAlloc.deallocate(ptr, layout) };
}

/// Register an `ArenaSet` in the live-owner registry for the duration of a run.
pub fn register_arena_set(arenas: &Arc<ArenaSet>) {
    let mut reg = LIVE_ARENA_SETS.write().unwrap_or_else(|e| e.into_inner());
    reg.retain(|w| w.strong_count() > 0);
    reg.push(Arc::downgrade(arenas));
}

/// RAII scope marking that the current worker is running a subtree alone so `NumbersAlloc`
/// routes allocations to this worker's LIFO region (Section 10).
pub struct SubtreeLifoScope {
    prev: u32,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl SubtreeLifoScope {
    #[inline]
    pub fn enter() -> Self {
        let prev = TLS_SUBTREE_DEPTH
            .try_with(|c| {
                let p = c.get();
                c.set(p.saturating_add(1));
                p
            })
            .unwrap_or(0);
        Self {
            prev,
            _not_send: std::marker::PhantomData,
        }
    }

    /// Temporarily step out of subtree LIFO mode so an escaping frontier result allocates in the
    /// plan-assigned `Numbers` region above the subtree depth.
    #[inline]
    pub fn pause() -> Self {
        let prev = TLS_SUBTREE_DEPTH.try_with(|c| c.replace(0)).unwrap_or(0);
        Self {
            prev,
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Drop for SubtreeLifoScope {
    #[inline]
    fn drop(&mut self) {
        let _ = TLS_SUBTREE_DEPTH.try_with(|c| c.set(self.prev));
    }
}

struct SystemAllocGuard;

impl Drop for SystemAllocGuard {
    #[inline]
    fn drop(&mut self) {
        let _ = TLS_BYPASS_DEPTH.try_with(|c| c.set(c.get().saturating_sub(1)));
    }
}

/// Run `f` routing allocations on the current thread to the system allocator (e.g. permanent
/// static twiddle tables).
#[inline]
pub fn with_system_alloc<R>(f: impl FnOnce() -> R) -> R {
    let _ = TLS_BYPASS_DEPTH.try_with(|c| c.set(c.get() + 1));
    let _guard = SystemAllocGuard;
    f()
}

#[inline]
fn sys_alloc(layout: Layout, zeroed: bool) -> Result<NonNull<[u8]>, AllocError> {
    if layout.size() == 0 {
        let align = layout.align().max(ALIGN_FLOOR);
        let dangling = NonNull::new(align as *mut u8).ok_or(AllocError)?;
        return Ok(NonNull::slice_from_raw_parts(dangling, 0));
    }
    let align = layout.align().max(ALIGN_FLOOR);
    let size = layout
        .size()
        .checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or(AllocError)?;
    let al = Layout::from_size_align(size, align).map_err(|_| AllocError)?;
    let p = unsafe {
        if zeroed {
            System.alloc_zeroed(al)
        } else {
            System.alloc(al)
        }
    };
    let nn = NonNull::new(p).ok_or(AllocError)?;
    Ok(NonNull::slice_from_raw_parts(nn, size))
}

#[inline]
unsafe fn sys_dealloc(ptr: NonNull<u8>, layout: Layout) {
    if layout.size() == 0 {
        return;
    }
    let align = layout.align().max(ALIGN_FLOOR);
    let size = (layout.size() + align - 1) & !(align - 1);
    if let Ok(al) = Layout::from_size_align(size, align) {
        unsafe { System.dealloc(ptr.as_ptr(), al) };
    }
}

impl ArenaSet {
    #[inline]
    fn select_arena(&self, kind: ArenaKind, wi: usize) -> &Arena {
        match kind {
            ArenaKind::Numbers => &self.numbers,
            ArenaKind::Scratch => &self.scratch[wi.min(self.scratch.len() - 1)],
            ArenaKind::Transforms => &self.transforms,
        }
    }

    /// The arena that counts the blocks of `kind` from the system heap: the same one for every
    /// worker, because one worker may free what another took (`IdleBuffers`).
    #[inline]
    fn counts_system_blocks(&self, kind: ArenaKind) -> &Arena {
        self.select_arena(kind, 0)
    }

    /// A block for `kind`. What a worker's scratch slab has no room for comes from the regions of
    /// `transforms`, which are on the ledger with everything else: scratch beyond a slab is then
    /// counted against the cap, and goes back to the regions when it is freed. Only where none of
    /// them has room in its addresses does a block come from the system heap.
    #[inline]
    fn allocate_for(
        &self,
        kind: ArenaKind,
        layout: Layout,
        wi: usize,
        sub: bool,
    ) -> Result<(NonNull<[u8]>, bool, bool), AllocError> {
        if crate::store::stage_pool_has_entries() && self.would_exceed_cap(layout.size()) {
            crate::store::evict_stage_pool_for_arena_ptr(self as *const ArenaSet);
        }
        let arena = self.select_arena(kind, wi);
        let got = ask_for_room(self, || {
            let own = arena.allocate_in_arena(layout, wi, sub).transpose();
            if own.is_some() || kind != ArenaKind::Scratch {
                return own;
            }
            self.transforms.allocate_in_arena(layout, wi, false).transpose()
        });
        let got = match got {
            Some(got) => got,
            None if ONLY_IF_ROOM.get() => Err(AllocError),
            None => self.counts_system_blocks(kind).allocate_from_system(layout),
        };
        self.note_live(layout.size());
        got
    }

    /// What the three arenas hold now, in bytes.
    fn live_bytes(&self) -> u64 {
        let scratch: usize = self.scratch.iter().map(Arena::current_bytes).sum();
        (self.numbers.current_bytes() + self.transforms.current_bytes() + scratch) as u64
    }

    /// Counts what the arenas hold, where a run asks (`most_held_by`) and a block of `bytes` has
    /// just come: they hold their most when a block of some size has.
    #[inline]
    fn note_live(&self, bytes: usize) {
        if bytes >= WATCHED_BLOCK && self.most_live.load(Ordering::Relaxed) != 0 {
            self.most_live.fetch_max(self.live_bytes(), Ordering::Relaxed);
        }
    }

    #[inline]
    unsafe fn dealloc_by_kind(
        &self,
        kind: ArenaKind,
        ptr: NonNull<u8>,
        layout: Layout,
        wi: usize,
    ) -> bool {
        match kind {
            ArenaKind::Numbers => unsafe { self.numbers.deallocate_inner(ptr, layout, wi) },
            ArenaKind::Scratch => {
                let first = wi.min(self.scratch.len().saturating_sub(1));
                if let Some(sc) = self.scratch.get(first)
                    && unsafe { sc.deallocate_inner(ptr, layout, 0) }
                {
                    return true;
                }
                for (idx, sc) in self.scratch.iter().enumerate() {
                    if idx != first && unsafe { sc.deallocate_inner(ptr, layout, 0) } {
                        return true;
                    }
                }
                // Scratch that a slab had no room for (`allocate_for`).
                unsafe { self.transforms.deallocate_inner(ptr, layout, wi) }
            }
            ArenaKind::Transforms => unsafe { self.transforms.deallocate_inner(ptr, layout, wi) },
        }
    }

    #[inline]
    unsafe fn resize_by_kind(
        &self,
        kind: ArenaKind,
        ptr: NonNull<u8>,
        old_l: Layout,
        new_l: Layout,
        wi: usize,
    ) -> Option<NonNull<[u8]>> {
        let got =
            ask_for_room(self, || unsafe { self.resize_in_arena(kind, ptr, old_l, new_l, wi) });
        self.note_live(new_l.size());
        got
    }

    #[inline]
    unsafe fn resize_in_arena(
        &self,
        kind: ArenaKind,
        ptr: NonNull<u8>,
        old_l: Layout,
        new_l: Layout,
        wi: usize,
    ) -> Option<NonNull<[u8]>> {
        match kind {
            ArenaKind::Numbers => unsafe {
                self.numbers.resize_in_place_inner(ptr, old_l, new_l, wi)
            },
            ArenaKind::Scratch => {
                let first = wi.min(self.scratch.len().saturating_sub(1));
                if let Some(sc) = self.scratch.get(first)
                    && sc.owns(ptr.as_ptr())
                {
                    return unsafe { sc.resize_in_place_inner(ptr, old_l, new_l, 0) };
                }
                for (idx, sc) in self.scratch.iter().enumerate() {
                    if idx != first && sc.owns(ptr.as_ptr()) {
                        return unsafe { sc.resize_in_place_inner(ptr, old_l, new_l, 0) };
                    }
                }
                unsafe { self.transforms.resize_in_place_inner(ptr, old_l, new_l, wi) }
            }
            ArenaKind::Transforms => unsafe {
                self.transforms.resize_in_place_inner(ptr, old_l, new_l, wi)
            },
        }
    }
}

macro_rules! impl_arena_handle {
    ($name:ident, $kind:expr) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;

        unsafe impl Allocator for $name {
            #[inline]
            fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                if let Some(res) = with_active_arenas(|a, wi, sub| {
                    a.allocate_for($kind, layout, wi, sub).map(|(s, _, _)| s)
                }) {
                    return res;
                }
                sys_alloc(layout, false)
            }

            #[inline]
            fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                if let Some(res) = with_active_arenas(|a, wi, sub| {
                    let (slice, is_zero, _) = a.allocate_for($kind, layout, wi, sub)?;
                    if !is_zero && slice.len() > 0 {
                        unsafe {
                            std::ptr::write_bytes(slice.as_ptr() as *mut u8, 0, slice.len());
                        }
                    }
                    Ok(slice)
                }) {
                    return res;
                }
                sys_alloc(layout, true)
            }

            #[inline]
            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                if layout.size() == 0 {
                    return;
                }
                if with_owner_arenas(ptr.as_ptr(), |owner, wi| {
                    unsafe { owner.dealloc_by_kind($kind, ptr, layout, wi) }.then_some(())
                })
                .is_some()
                {
                    return;
                }
                let align = layout.align().max(ALIGN_FLOOR);
                let size = (layout.size() + align - 1) & !(align - 1);
                with_active_arenas(|a, _, _| {
                    let _ = a.counts_system_blocks($kind).sys_bytes_in_use.try_update(
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                        |cur| Some(cur.saturating_sub(size)),
                    );
                });
                unsafe { sys_dealloc(ptr, layout) };
            }

            unsafe fn grow(
                &self,
                ptr: NonNull<u8>,
                old_layout: Layout,
                new_layout: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                debug_assert!(new_layout.size() >= old_layout.size());
                if old_layout.size() == 0 {
                    return self.allocate(new_layout);
                }
                if let Some(grown) = with_owner_arenas(ptr.as_ptr(), |owner, wi| unsafe {
                    owner.resize_by_kind($kind, ptr, old_layout, new_layout, wi)
                }) {
                    return Ok(grown);
                }
                let fresh = self.allocate(new_layout)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ptr.as_ptr(),
                        fresh.as_ptr() as *mut u8,
                        old_layout.size(),
                    );
                    self.deallocate(ptr, old_layout);
                }
                Ok(fresh)
            }

            unsafe fn grow_zeroed(
                &self,
                ptr: NonNull<u8>,
                old_layout: Layout,
                new_layout: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                debug_assert!(new_layout.size() >= old_layout.size());
                if old_layout.size() == 0 {
                    return self.allocate_zeroed(new_layout);
                }
                if let Some(grown) = with_owner_arenas(ptr.as_ptr(), |owner, wi| unsafe {
                    owner.resize_by_kind($kind, ptr, old_layout, new_layout, wi)
                }) {
                    let tail = grown.len().saturating_sub(old_layout.size());
                    if tail > 0 {
                        unsafe {
                            std::ptr::write_bytes(
                                (grown.as_ptr() as *mut u8).add(old_layout.size()),
                                0,
                                tail,
                            );
                        }
                    }
                    return Ok(grown);
                }
                let fresh = self.allocate_zeroed(new_layout)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ptr.as_ptr(),
                        fresh.as_ptr() as *mut u8,
                        old_layout.size(),
                    );
                    self.deallocate(ptr, old_layout);
                }
                Ok(fresh)
            }

            unsafe fn shrink(
                &self,
                ptr: NonNull<u8>,
                old_layout: Layout,
                new_layout: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                debug_assert!(new_layout.size() <= old_layout.size());
                if new_layout.size() == 0 {
                    unsafe { self.deallocate(ptr, old_layout) };
                    let align = new_layout.align().max(ALIGN_FLOOR);
                    let dangling = NonNull::new(align as *mut u8).ok_or(AllocError)?;
                    return Ok(NonNull::slice_from_raw_parts(dangling, 0));
                }
                if let Some(shrunk) = with_owner_arenas(ptr.as_ptr(), |owner, wi| unsafe {
                    owner.resize_by_kind($kind, ptr, old_layout, new_layout, wi)
                }) {
                    return Ok(shrunk);
                }
                let fresh = self.allocate(new_layout)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ptr.as_ptr(),
                        fresh.as_ptr() as *mut u8,
                        new_layout.size(),
                    );
                    self.deallocate(ptr, old_layout);
                }
                Ok(fresh)
            }
        }
    };
}

impl_arena_handle!(NumbersAlloc, ArenaKind::Numbers);
impl_arena_handle!(ScratchAlloc, ArenaKind::Scratch);
impl_arena_handle!(TransformsAlloc, ArenaKind::Transforms);

/// Allocate an uninitialized `Vec<u64, NumbersAlloc>` of capacity `>= min_cap`, returning
/// `(vec, needs_touch)` so callers know whether the backing pages are already faulted.
#[inline]
pub fn alloc_numbers_u64_uninit(min_cap: usize) -> (Vec<u64, NumbersAlloc>, bool) {
    if min_cap == 0 {
        return (Vec::new_in(NumbersAlloc), false);
    }
    let layout = Layout::array::<u64>(min_cap).expect("numbers u64 layout overflow");
    if let Some(Ok((slice, _, needs_touch))) =
        with_active_arenas(|a, wi, sub| a.allocate_for(ArenaKind::Numbers, layout, wi, sub))
    {
        let cap_u64 = slice.len() / 8;
        let v = unsafe { Vec::from_raw_parts_in(slice.as_ptr() as *mut u64, 0, cap_u64, NumbersAlloc) };
        return (v, needs_touch);
    }
    let slice = sys_alloc(layout, false).unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
    let cap_u64 = slice.len() / 8;
    let v = unsafe { Vec::from_raw_parts_in(slice.as_ptr() as *mut u64, 0, cap_u64, NumbersAlloc) };
    (v, true)
}

/// Allocate a zero-initialized `Vec<u64, NumbersAlloc>` of length `len`, skipping `write_bytes`
/// when `Numbers` hands out OS-zeroed virgin pages.
#[inline]
pub fn alloc_numbers_u64_zeroed(len: usize) -> Vec<u64, NumbersAlloc> {
    if len == 0 {
        return Vec::new_in(NumbersAlloc);
    }
    let layout = Layout::array::<u64>(len).expect("numbers u64 layout overflow");
    let slice = NumbersAlloc
        .allocate_zeroed(layout)
        .unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
    let cap_u64 = slice.len() / 8;
    unsafe { Vec::from_raw_parts_in(slice.as_ptr() as *mut u64, len, cap_u64, NumbersAlloc) }
}

/// Allocate a 64-byte cache-line aligned `Vec<u8, TransformsAlloc>` of capacity `>= byte_cap`,
/// returning `(vec, needs_touch)`.
#[inline]
pub fn alloc_transforms_bytes_uninit(byte_cap: usize) -> (Vec<u8, TransformsAlloc>, bool) {
    if byte_cap == 0 {
        return (Vec::new_in(TransformsAlloc), false);
    }
    let layout = Layout::from_size_align(byte_cap, ALIGN_FLOOR).expect("transforms byte layout");
    if let Some(Ok((slice, _, needs_touch))) =
        with_active_arenas(|a, wi, sub| a.allocate_for(ArenaKind::Transforms, layout, wi, sub))
    {
        let v = unsafe {
            Vec::from_raw_parts_in(slice.as_ptr() as *mut u8, 0, slice.len(), TransformsAlloc)
        };
        return (v, needs_touch);
    }
    let slice = sys_alloc(layout, false).unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
    let v = unsafe {
        Vec::from_raw_parts_in(slice.as_ptr() as *mut u8, 0, slice.len(), TransformsAlloc)
    };
    (v, true)
}

/// Counters of the active thread's `ArenaSet` (for work-grid headroom checks and trace output).
pub fn active_arenas_stats() -> Option<RegionStats> {
    with_active_arenas(|a, _, _| a.transforms_region_stats())
}

/// Live bytes currently held in the active `ArenaSet`'s `numbers` arena (`0` if unbound).
pub fn active_numbers_live_bytes() -> u64 {
    with_active_arenas(|a, _, _| a.numbers.current_bytes() as u64).unwrap_or(0)
}

/// Soft-cap bytes of the active thread's `ArenaSet` (`0` if unbound), lock-free.
#[inline]
pub fn active_arenas_cap_bytes() -> u64 {
    with_active_arenas(|a, _, _| a.soft_cap_bytes.load(Ordering::Relaxed) as u64).unwrap_or(0)
}

/// Returns `(live_bytes, backed_bytes, soft_cap_bytes)` across all three arenas of the active
/// `ArenaSet` (`(0, 0, 0)` if unbound), summing currently live allocations across `numbers`,
/// `transforms`, and per-worker `scratch` slabs (idle scratch pages reclaim via `give_back_idle`).
pub fn active_arenas_live_and_cap() -> (u64, u64, u64) {
    with_active_arenas(|a, _, _| {
        let mut live = (a.numbers.current_bytes() as u64)
            .saturating_add(a.transforms.current_bytes() as u64);
        for s in &a.scratch {
            live = live.saturating_add(s.current_bytes() as u64);
        }
        let backed = a
            .ledger
            .backed_pages
            .load(Ordering::Relaxed)
            .saturating_mul(REGION_PAGE as u64);
        let cap = a.soft_cap_bytes.load(Ordering::Relaxed) as u64;
        (live, backed, cap)
    })
    .unwrap_or((0, 0, 0))
}

/// Trim unused physical backing across the active `ArenaSet` above `keep_bytes`.
pub fn trim_active_arenas_above(keep_bytes: usize) {
    let _ = with_active_arenas(|a, _, _| {
        a.trim_above(keep_bytes);
    });
}

/// What this thread's arenas can still take under their cap, in bytes, once the buffers that their
/// workers keep for a next use have gone back: they go now. Without arenas there is no limit.
pub fn room_under_cap() -> u64 {
    with_active_arenas(|a, _, _| give_up_kept(&IDLE_BUFFERS, a));
    match active_arenas_live_and_cap() {
        (_, _, 0) => u64::MAX,
        (live, _, cap) => cap.saturating_sub(live),
    }
}

/// Runs `f` and tells the most that this thread's arenas held while it ran beyond what they held
/// when it began, in bytes, for a run that needs to know what so many of `f` hold at once. They
/// count it whenever a block of `WATCHED_BLOCK` bytes or more comes, whichever thread takes it.
/// Nothing but `f` takes memory from them or frees it meanwhile. Without arenas it is zero.
pub fn most_held_by<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = with_active_arenas(|a, _, _| {
        let live = a.live_bytes().max(1);
        a.most_live.store(live, Ordering::Relaxed);
        live
    });
    let got = f();
    let most = with_active_arenas(|a, _, _| a.most_live.swap(0, Ordering::Relaxed));
    (got, most.zip(before).map_or(0, |(most, before)| most.saturating_sub(before)))
}

#[cfg(test)]
pub(crate) mod region_tests {
    use super::*;

    struct HeapMapper;

    impl RegionMapper for HeapMapper {
        fn reserve_region(
            &self,
            bytes: usize,
            _node: usize,
        ) -> Option<(*mut u8, usize, MappingReport)> {
            let layout = Layout::from_size_align(bytes, REGION_PAGE).ok()?;
            let p = unsafe { System.alloc_zeroed(layout) };
            (!p.is_null()).then_some((p, bytes, MappingReport::default()))
        }

        fn commit_range(
            &self,
            _ptr: *mut u8,
            _len: usize,
            _node: usize,
        ) -> Result<MappingReport, ()> {
            Ok(MappingReport::default())
        }

        unsafe fn release_region(&self, base: *mut u8, reserved_len: usize) {
            let layout = Layout::from_size_align(reserved_len, REGION_PAGE).unwrap();
            unsafe { System.dealloc(base, layout) };
        }
    }

    static HEAP_MAPPER: HeapMapper = HeapMapper;
    const PG: usize = REGION_PAGE;

    fn region(pages: usize) -> Region {
        Region::with_large_block(&HEAP_MAPPER, pages * PG, 16 * PG).unwrap()
    }

    fn check_list(list: &FreeList, lo: u64, hi: u64) -> u64 {
        assert_eq!(list.by_addr.len(), list.by_size.len());
        let mut prev_end = None;
        let mut free_pages = 0u64;
        for (&start, &len) in &list.by_addr {
            assert!(len > 0);
            assert!(list.by_size.contains(&(len, start)));
            assert!(
                start > lo || (start == lo && lo == 0),
                "a free block may not touch the middle"
            );
            assert!(start >= lo && start + len <= hi);
            if let Some(pe) = prev_end {
                assert!(start > pe, "free blocks may not touch or overlap");
            }
            prev_end = Some(start + len);
            free_pages += len as u64;
        }
        free_pages
    }

    fn check_invariants(r: &Region) {
        let s = r.lock();
        let pages = r.pages.load(Ordering::Relaxed);
        assert!(s.top <= s.bottom && s.bottom <= pages);
        assert!(s.top <= s.touched && s.touched_from <= s.bottom);
        for (&start, &len) in &s.low.by_addr {
            assert!(start + len < s.top);
        }
        let free_low = check_list(&s.low, 0, s.top);
        let free_high = check_list(&s.high, s.bottom, pages);
        let in_zones = s.top + (pages - s.bottom);
        assert_eq!(free_low + free_high + s.live_pages, in_zones);
    }

    #[test]
    fn large_blocks_are_reused_and_neighbours_join() {
        let r = region(256);
        let (a, za) = r.take(16 * PG).unwrap();
        let (b, _) = r.take(16 * PG).unwrap();
        let (c, _) = r.take(16 * PG).unwrap();
        assert!(za);
        assert_eq!(a as usize, r.base.load(Ordering::Relaxed) + 240 * PG);
        assert_eq!(a as usize - b as usize, 16 * PG);
        unsafe {
            r.give(a, 16 * PG);
            check_invariants(&r);
            r.give(b, 16 * PG);
        }
        check_invariants(&r);
        let (d, zd) = r.take(32 * PG).unwrap();
        assert_eq!(d, b);
        assert!(!zd);
        unsafe {
            r.give(c, 16 * PG);
            r.give(d, 32 * PG);
        }
        check_invariants(&r);
        let st = r.stats();
        assert_eq!((st.live, st.free_blocks), (0, 0));
        assert_eq!(st.touched, 48 * PG);
        assert!(r.take(257 * PG).is_none());
        assert_eq!(r.stats().refused, 1);
    }

    #[test]
    fn small_blocks_come_from_the_start_and_leave_large_ones_whole() {
        let r = region(256);
        let base = r.base.load(Ordering::Relaxed);
        let (big1, _) = r.take(40 * PG).unwrap();
        let (s1, z1) = r.take(4 * PG).unwrap();
        let (big2, _) = r.take(40 * PG).unwrap();
        let (s2, _) = r.take(4 * PG).unwrap();
        assert!(z1);
        assert_eq!(big1 as usize, base + 216 * PG);
        assert_eq!(big2 as usize, base + 176 * PG);
        assert_eq!(s1 as usize, base);
        assert_eq!(s2 as usize, base + 4 * PG);
        unsafe {
            r.give(big1, 40 * PG);
            r.give(big2, 40 * PG);
        }
        check_invariants(&r);
        let (big3, _) = r.take(80 * PG).unwrap();
        assert_eq!(big3 as usize, base + 176 * PG);
        unsafe {
            r.give(s1, 4 * PG);
            check_invariants(&r);
            r.give(s2, 4 * PG);
            r.give(big3, 80 * PG);
        }
        check_invariants(&r);
        let st = r.stats();
        assert_eq!((st.live, st.free_blocks), (0, 0));
        assert_eq!(st.touched, (80 + 8) * PG);
    }

    #[test]
    fn a_large_block_reuses_freed_space_among_the_small_ones() {
        let r = region(256);
        let smalls: Vec<*mut u8> = (0..8).map(|_| r.take(8 * PG).unwrap().0).collect();
        unsafe {
            for &p in &smalls[1..5] {
                r.give(p, 8 * PG);
            }
        }
        check_invariants(&r);
        let (big, zero) = r.take(24 * PG).unwrap();
        assert_eq!(big as usize, r.base.load(Ordering::Relaxed) + 8 * PG);
        assert!(!zero);
        assert_eq!(r.stats().touched, 64 * PG);
        unsafe {
            r.give(big, 24 * PG);
            for &p in smalls[..1].iter().chain(&smalls[5..]) {
                r.give(p, 8 * PG);
            }
        }
        check_invariants(&r);
        assert_eq!((r.stats().live, r.stats().free_blocks), (0, 0));
    }

    #[test]
    fn a_small_block_goes_among_the_large_ones_only_when_the_middle_is_used_up() {
        let r = region(64);
        let (big1, _) = r.take(16 * PG).unwrap();
        let (big2, _) = r.take(16 * PG).unwrap();
        let (big3, _) = r.take(16 * PG).unwrap();
        let (s1, _) = r.take(15 * PG).unwrap();
        assert!(r.take(4 * PG).is_none());
        unsafe { r.give(big2, 16 * PG) };
        let (s2, _) = r.take(4 * PG).unwrap();
        assert_eq!(s2, big2);
        check_invariants(&r);
        unsafe {
            r.give(s2, 4 * PG);
            r.give(big1, 16 * PG);
            r.give(big3, 16 * PG);
            r.give(s1, 15 * PG);
        }
        check_invariants(&r);
        assert_eq!((r.stats().live, r.stats().free_blocks), (0, 0));
    }

    #[test]
    fn resize_in_place_grows_and_shrinks() {
        for unit in [1usize, 16] {
            let r = region(1024);
            let (a, _) = r.take(4 * unit * PG).unwrap();
            unsafe {
                if unit == 16 {
                    assert!(!r.resize(a, 4 * unit * PG, 10 * unit * PG));
                    r.give(a, 4 * unit * PG);
                    let (pad, _) = r.take(6 * unit * PG).unwrap();
                    let (a2, _) = r.take(4 * unit * PG).unwrap();
                    assert_eq!(a2, a.sub(6 * unit * PG));
                    r.give(pad, 6 * unit * PG);
                    assert!(r.resize(a2, 4 * unit * PG, 10 * unit * PG));
                    check_invariants(&r);
                    r.give(a2, 10 * unit * PG);
                    check_invariants(&r);
                    assert_eq!(r.stats().live, 0);
                    continue;
                }
                assert!(r.resize(a, 4 * PG, 10 * PG));
                let (b, _) = r.take(4 * PG).unwrap();
                assert_eq!(b as usize - a as usize, 10 * PG);
                assert!(!r.resize(a, 10 * PG, 11 * PG));
                assert!(r.resize(a, 10 * PG, 3 * PG));
                check_invariants(&r);
                assert!(r.resize(a, 3 * PG, 9 * PG));
                assert!(!r.resize(a, 9 * PG, 11 * PG));
                check_invariants(&r);
                r.give(b, 4 * PG);
                r.give(a, 9 * PG);
            }
            check_invariants(&r);
            assert_eq!(r.stats().live, 0);
        }
    }

    #[test]
    fn random_traffic_never_overlaps_or_loses_pages() {
        let r = region(4096);
        let mut live: Vec<(*mut u8, usize, u8)> = Vec::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for step in 0..30_000u32 {
            let roll = next() % 100;
            if roll < 45 || live.is_empty() {
                let bytes = 1 + (next() as usize % (96 * PG));
                if let Some((p, zero)) = r.take(bytes) {
                    let tag = (step % 251) as u8 + 1;
                    unsafe {
                        if zero {
                            let sl = std::slice::from_raw_parts(p, bytes);
                            assert!(sl.iter().all(|&b| b == 0), "a block reported zero is not");
                        }
                        std::ptr::write_bytes(p, tag, bytes);
                    }
                    live.push((p, bytes, tag));
                }
            } else if roll < 85 {
                let i = next() as usize % live.len();
                let (p, bytes, tag) = live.swap_remove(i);
                unsafe {
                    let sl = std::slice::from_raw_parts(p, bytes);
                    assert!(sl.iter().all(|&b| b == tag), "a live block was overwritten");
                    r.give(p, bytes);
                }
            } else {
                let i = next() as usize % live.len();
                let (p, bytes, tag) = live[i];
                let new_bytes = 1 + (next() as usize % (96 * PG));
                if unsafe { r.resize(p, bytes, new_bytes) } {
                    unsafe {
                        let keep = bytes.min(new_bytes);
                        let sl = std::slice::from_raw_parts(p, keep);
                        assert!(sl.iter().all(|&b| b == tag), "resize changed kept bytes");
                        std::ptr::write_bytes(p, tag, new_bytes);
                    }
                    live[i].1 = new_bytes;
                }
            }
            if step % 499 == 0 {
                check_invariants(&r);
            }
        }
        for (p, bytes, tag) in live.drain(..) {
            unsafe {
                let sl = std::slice::from_raw_parts(p, bytes);
                assert!(sl.iter().all(|&b| b == tag));
                r.give(p, bytes);
            }
        }
        check_invariants(&r);
        let st = r.stats();
        assert_eq!((st.live, st.free_blocks), (0, 0));
    }

    #[test]
    fn three_arenas_back_standard_vec_and_box_and_coalesce_lifo() {
        let specs = [
            ArenaWorkerSpec {
                worker_idx: 0,
                numa_node: 0,
                cache_share_bytes: 1024 * 1024,
            },
            ArenaWorkerSpec {
                worker_idx: 1,
                numa_node: 1,
                cache_share_bytes: 1024 * 1024,
            },
        ];
        let arenas = Arc::new(ArenaSet::new_with_workers(
            &specs,
            16 * 1024 * 1024,
            16 * 1024 * 1024,
            64 * 1024 * 1024,
            Some(&HEAP_MAPPER),
        ));
        register_arena_set(&arenas);
        arenas.first_touch_worker(0, 64 * 1024, 64 * 1024, 64 * 1024);
        bind_thread_arenas(Arc::clone(&arenas), 0);

        // Direct `&Arena` Vec and Box:
        let mut direct_v = arenas.numbers.alloc_vec::<u64>(512);
        direct_v.extend(0..512);
        let direct_b = arenas.scratch[0].alloc_box([42u64; 16]);
        assert_eq!(direct_b[15], 42);
        drop(direct_b);
        drop(direct_v);

        // Subtree LIFO merge pattern (`left`, `right`, `parent` allocated before `left`/`right` drop):
        {
            let _sub = SubtreeLifoScope::enter();
            let left: Vec<u64, NumbersAlloc> = {
                let mut v = Vec::with_capacity_in(4096, NumbersAlloc);
                v.resize(4096, 11);
                v
            };
            let right: Vec<u64, NumbersAlloc> = {
                let mut v = Vec::with_capacity_in(4096, NumbersAlloc);
                v.resize(4096, 22);
                v
            };
            let parent: Vec<u64, NumbersAlloc> = {
                let mut v = Vec::with_capacity_in(8192, NumbersAlloc);
                v.resize(8192, 33);
                v
            };
            drop(left);
            drop(right);
            assert_eq!(parent[8191], 33);
            drop(parent);
        }
        assert_eq!(arenas.numbers.current_bytes(), 0);
        assert!(arenas.numbers.worker_lifo_peak_bytes() > 0);

        // Plan-assigned region above subtree depth + transform & scratch handles:
        let mut upper_num: Vec<u64, NumbersAlloc> = Vec::with_capacity_in(32_768, NumbersAlloc);
        upper_num.resize(32_768, 7);
        let mut grid: Vec<u8, TransformsAlloc> = Vec::with_capacity_in(262_144, TransformsAlloc);
        grid.resize(262_144, 9);
        let sc_box: Box<[f64; 128], ScratchAlloc> = Box::new_in([1.5; 128], ScratchAlloc);
        assert_eq!(sc_box[0], 1.5);
        assert!(arenas.numbers.region_peak_bytes() >= 262_144);
        assert!(arenas.transforms.peak_bytes() >= 262_144);
        assert!(arenas.scratch[0].peak_bytes() >= 1024);
        drop(sc_box);
        drop(grid);
        drop(upper_num);
        assert_eq!(arenas.numbers.current_bytes(), 0);
        assert_eq!(arenas.transforms.current_bytes(), 0);
        assert_eq!(arenas.scratch[0].current_bytes(), 0);
        unbind_thread_arenas();
    }

    #[test]
    fn region_and_freelist_index_beyond_16_tib_u32_page_limit() {
        // Synthetic virtual mapper returning a 32 TiB (> u32::MAX * 4 KiB = 16 TiB) address span
        // without touching host RAM so 64-bit page indexing in `Region` and `FreeList` is verified.
        struct Virtual32TiBMapper;
        impl RegionMapper for Virtual32TiBMapper {
            fn reserve_region(
                &self,
                bytes: usize,
                _numa_node: usize,
            ) -> Option<(*mut u8, usize, MappingReport)> {
                Some((0x1000_0000usize as *mut u8, bytes, MappingReport::default()))
            }
            fn commit_range(
                &self,
                _ptr: *mut u8,
                _len: usize,
                _numa_node: usize,
            ) -> Result<MappingReport, ()> {
                Ok(MappingReport::default())
            }
            unsafe fn release_region(&self, _base: *mut u8, _reserved_len: usize) {}
        }
        static V32T: Virtual32TiBMapper = Virtual32TiBMapper;

        let span_32_tib: usize = 32 * 1024 * 1024 * 1024 * 1024;
        let r = Region::new(&V32T, span_32_tib).expect("32 TiB region");
        assert!(r.pages.load(Ordering::Relaxed) > u32::MAX as u64);
        assert_eq!(r.stats().reserved, span_32_tib);

        // Large allocation cut from the high end (`start > u32::MAX` pages):
        let big_bytes = 64 * 1024 * 1024;
        let (hi_ptr, _) = r.take(big_bytes).expect("high-zone block above 16 TiB");
        assert_eq!(hi_ptr as usize, 0x1000_0000usize + span_32_tib - big_bytes);
        assert!(r.owns(hi_ptr));
        unsafe { r.give(hi_ptr, big_bytes) };
        check_invariants(&r);
        assert_eq!(r.stats().live, 0);
    }

    #[test]
    fn backing_fixed_shared_large_pool_respects_cap_and_splits_ends() {
        struct FixedHugeMapper {
            fixed_calls: AtomicUsize,
            bounded_calls: AtomicUsize,
            decomm_calls: AtomicUsize,
            bounded_ceiling: AtomicUsize,
        }
        impl RegionMapper for FixedHugeMapper {
            fn reserve_region(
                &self,
                bytes: usize,
                _numa_node: usize,
            ) -> Option<(*mut u8, usize, MappingReport)> {
                self.fixed_calls.fetch_add(1, Ordering::Relaxed);
                let len = bytes.div_ceil(REGION_PAGE) * REGION_PAGE;
                let layout = Layout::from_size_align(len, REGION_PAGE).ok()?;
                let p = unsafe { std::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    return None;
                }
                Some((
                    p,
                    len,
                    MappingReport {
                        huge_pages_used: true,
                        backing_fixed: true,
                        pinned_used: true,
                        ..MappingReport::default()
                    },
                ))
            }
            fn reserve_decommittable_region(
                &self,
                bytes: usize,
                _numa_node: usize,
            ) -> Option<(*mut u8, usize, MappingReport)> {
                self.decomm_calls.fetch_add(1, Ordering::Relaxed);
                let len = bytes.div_ceil(REGION_PAGE) * REGION_PAGE;
                let layout = Layout::from_size_align(len, REGION_PAGE).ok()?;
                let p = unsafe { std::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    return None;
                }
                Some((
                    p,
                    len,
                    MappingReport {
                        huge_pages_used: false,
                        huge_pages_refused: true,
                        backing_fixed: false,
                        ..MappingReport::default()
                    },
                ))
            }
            fn reserve_bounded_large_region(
                &self,
                max_bytes: usize,
                min_bytes: usize,
                _numa_node: usize,
            ) -> Option<(*mut u8, usize, MappingReport)> {
                self.bounded_calls.fetch_add(1, Ordering::Relaxed);
                let cap = self.bounded_ceiling.load(Ordering::Relaxed);
                let lp = 2 * 1024 * 1024;
                let granted = (max_bytes.min(cap) / lp) * lp;
                if granted < min_bytes || granted == 0 {
                    return None;
                }
                let layout = Layout::from_size_align(granted, REGION_PAGE).ok()?;
                let p = unsafe { std::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    return None;
                }
                Some((
                    p,
                    granted,
                    MappingReport {
                        huge_pages_used: true,
                        backing_fixed: true,
                        pinned_used: true,
                        ..MappingReport::default()
                    },
                ))
            }
            fn commit_range(
                &self,
                _ptr: *mut u8,
                _len: usize,
                _numa_node: usize,
            ) -> Result<MappingReport, ()> {
                Ok(MappingReport::default())
            }
            unsafe fn release_region(&self, base: *mut u8, reserved_len: usize) {
                if !base.is_null() && reserved_len > 0 {
                    if let Ok(layout) = Layout::from_size_align(reserved_len, REGION_PAGE) {
                        unsafe { std::alloc::dealloc(base, layout) };
                    }
                }
            }
        }
        static MAPPER: FixedHugeMapper = FixedHugeMapper {
            fixed_calls: AtomicUsize::new(0),
            bounded_calls: AtomicUsize::new(0),
            decomm_calls: AtomicUsize::new(0),
            bounded_ceiling: AtomicUsize::new(usize::MAX),
        };

        // 1. A `backing_fixed` Region immediately accounts all pages on `CommitLedger` and
        // releases them cleanly on Drop.
        let ledger = Arc::new(CommitLedger::new());
        {
            let r = Region::with_large_block_on_node(
                &MAPPER,
                2 * 1024 * 1024,
                REGION_LARGE_BLOCK,
                0,
                Some(Arc::clone(&ledger)),
            )
            .expect("fixed region");
            let expected_pages = ((2 * 1024 * 1024) / REGION_PAGE) as u64;
            assert_eq!(ledger.backed_pages.load(Ordering::Relaxed), expected_pages);
            assert_eq!(r.lock().backed_pages, expected_pages);
            assert!(r.lock().unbacked.is_empty());
        }
        assert_eq!(ledger.backed_pages.load(Ordering::Relaxed), 0);

        // 2. Roomy `TransformsOnly { releasable: false }` grants a bounded 2 MiB primary pool for
        // all `Transforms` region allocations while keeping `Numbers` and worker slabs independent
        // and decommittable, reporting full primary+overflow virtual range in `transforms_region_stats`.
        let workers = [ArenaWorkerSpec {
            worker_idx: 0,
            numa_node: 0,
            cache_share_bytes: 512 * 1024,
        }];
        let soft_cap = 20 * 1024 * 1024u64;
        MAPPER.bounded_ceiling.store(8 * 1024 * 1024, Ordering::Relaxed);
        let bounded_before = MAPPER.bounded_calls.load(Ordering::Relaxed);
        let arenas = ArenaSet::new_with_workers_ext(
            &workers,
            8 * 1024 * 1024,
            10 * 1024 * 1024,
            soft_cap,
            soft_cap,
            LargePagePolicy::TransformsOnly {
                target_bytes: 10 * 1024 * 1024,
                releasable: false,
            },
            Some(&MAPPER),
        );
        assert_eq!(MAPPER.bounded_calls.load(Ordering::Relaxed), bounded_before + 1);
        assert!(arenas.transforms.report().huge_pages_used);
        assert!(arenas.transforms.report().backing_fixed);
        assert!(!arenas.numbers.report().backing_fixed);
        // `transforms_region_stats().reserved` includes lazy overflow address space so
        // multi-prime work-grid checks never under-estimate available virtual range.
        assert!(arenas.transforms_region_stats().reserved >= soft_cap as usize);

        let lay_6m = Layout::from_size_align(6 * 1024 * 1024, 64).unwrap();
        let lay_4m = Layout::from_size_align(4 * 1024 * 1024, 64).unwrap();
        let n_blk = arenas.numbers.allocate(lay_6m).expect("numbers 6 MiB");
        let t_blk = arenas.transforms.allocate(lay_6m).expect("transforms 6 MiB");
        assert_eq!(arenas.numbers.current_bytes(), 6 * 1024 * 1024);
        assert_eq!(arenas.transforms.current_bytes(), 6 * 1024 * 1024);

        // Spill 4 MiB into decommittable overflow while staying strictly below soft_cap.
        let t_ov = arenas.transforms.allocate(lay_4m).expect("transforms 4 MiB overflow");
        assert_eq!(arenas.transforms.current_bytes(), 10 * 1024 * 1024);
        assert_eq!(arenas.numbers.current_bytes(), 6 * 1024 * 1024);
        let usage = arenas.usage_stats();
        assert_eq!(usage.over_cap_peak_bytes, 0);
        assert!(usage.committed_peak_bytes <= soft_cap);

        unsafe {
            arenas.transforms.deallocate(t_ov.cast(), lay_4m);
            arenas.transforms.deallocate(t_blk.cast(), lay_6m);
            arenas.numbers.deallocate(n_blk.cast(), lay_6m);
        }
        assert_eq!(arenas.numbers.current_bytes(), 0);
        assert_eq!(arenas.transforms.current_bytes(), 0);

        // 3. When OS large-page headroom falls below half the requested pool (severely fragmented
        // host), `ArenaSet` falls back cleanly to decommittable regions.
        MAPPER.bounded_ceiling.store(2 * 1024 * 1024, Ordering::Relaxed);
        let arenas_frag = ArenaSet::new_with_workers_ext(
            &workers,
            8 * 1024 * 1024,
            10 * 1024 * 1024,
            soft_cap,
            soft_cap,
            LargePagePolicy::TransformsOnly {
                target_bytes: 10 * 1024 * 1024,
                releasable: true,
            },
            Some(&MAPPER),
        );
        assert!(!arenas_frag.combined_report().backing_fixed);
        MAPPER.bounded_ceiling.store(usize::MAX, Ordering::Relaxed);

        // 4. `TransformsOnly { releasable: true }` gives `Transforms` a bounded releasable 2 MiB
        // primary for large transient grids while keeping `Numbers` decommittable; when `Numbers`
        // later needs the full `soft_cap` while `Transforms` primary is idle (`live == 0`),
        // `CommitLedger` releases the idle 2 MiB primary cleanly with `over_cap_peak_bytes == 0`.
        let arenas_tr = ArenaSet::new_with_workers_ext(
            &workers,
            16 * 1024 * 1024,
            10 * 1024 * 1024,
            soft_cap,
            soft_cap,
            LargePagePolicy::TransformsOnly {
                target_bytes: 8 * 1024 * 1024,
                releasable: true,
            },
            Some(&MAPPER),
        );
        assert!(arenas_tr.transforms.report().backing_fixed);
        assert!(!arenas_tr.numbers.report().backing_fixed);
        let lay_14m = Layout::from_size_align(14 * 1024 * 1024, 64).unwrap();
        let n_big = arenas_tr.numbers.allocate(lay_14m).expect("numbers 14 MiB forces idle release");
        assert_eq!(arenas_tr.usage_stats().over_cap_peak_bytes, 0);
        assert!(arenas_tr.usage_stats().committed_peak_bytes <= soft_cap);
        unsafe { arenas_tr.numbers.deallocate(n_big.cast(), lay_14m) };

        // 5. When `LargePagePolicy::Disabled`, zero fixed large-page reservations are made.
        let bounded_before2 = MAPPER.bounded_calls.load(Ordering::Relaxed);
        let arenas_no_lp = ArenaSet::new_with_workers_ext(
            &workers,
            4 * 1024 * 1024,
            4 * 1024 * 1024,
            10 * 1024 * 1024,
            10 * 1024 * 1024,
            LargePagePolicy::Disabled,
            Some(&MAPPER),
        );
        assert_eq!(MAPPER.bounded_calls.load(Ordering::Relaxed), bounded_before2);
        assert!(!arenas_no_lp.combined_report().backing_fixed);
    }

    // ---- What the arenas hold at the cap -----------------------------------------------------

    const MB: usize = 1024 * 1024;

    /// A mapping of `BookMapper`.
    struct Mapped {
        bytes: usize,
        /// For each page whether it is committed.
        committed: Vec<bool>,
        /// Bytes of a piece, or zero where the mapping goes back whole.
        piece: usize,
        fixed: bool,
    }

    /// A mapper that keeps the books of a system. Pages are committed and given back exactly once
    /// each time, what was in a page is lost when it goes back, and a page is zero when it comes.
    #[derive(Default)]
    pub(crate) struct BookMapper {
        maps: Mutex<BTreeMap<usize, Mapped>>,
        /// Bytes of large pages that the system has, handed out in pieces of `MB`.
        large_bytes: usize,
        pieces_released: AtomicUsize,
        /// Ranges committed, and those of them that were to be backed exactly.
        commits: AtomicUsize,
        exact_commits: AtomicUsize,
    }

    impl BookMapper {
        pub(crate) fn new(large_bytes: usize) -> &'static Self {
            Box::leak(Box::new(Self {
                large_bytes,
                ..Self::default()
            }))
        }

        fn maps(&self) -> MutexGuard<'_, BTreeMap<usize, Mapped>> {
            self.maps.lock().unwrap_or_else(|e| e.into_inner())
        }

        fn map(&self, bytes: usize, piece: usize, fixed: bool) -> Option<*mut u8> {
            let layout = Layout::from_size_align(bytes, MB).ok()?;
            let p = unsafe { System.alloc_zeroed(layout) };
            if p.is_null() {
                return None;
            }
            let committed = vec![fixed; bytes / PG];
            let mapped = Mapped {
                bytes,
                committed,
                piece,
                fixed,
            };
            self.maps().insert(p as usize, mapped);
            Some(p)
        }

        /// Calls `f` with the mapping that `[ptr, ptr + len)` lies in and its pages there.
        fn with<R>(
            &self,
            ptr: *const u8,
            len: usize,
            f: impl FnOnce(&mut Mapped, std::ops::Range<usize>) -> R,
        ) -> R {
            let mut maps = self.maps();
            let (&base, m) = maps
                .range_mut(..=ptr as usize)
                .next_back()
                .expect("no mapping here");
            let at = ptr as usize - base;
            assert!(len > 0 && at + len <= m.bytes, "past the end of a mapping");
            f(m, at / PG..(at + len).div_ceil(PG))
        }

        /// Whether every page of `[ptr, ptr + len)` is committed.
        fn holds(&self, ptr: *const u8, len: usize) -> bool {
            self.with(ptr, len, |m, pages| m.committed[pages].iter().all(|&c| c))
        }

        fn committed_bytes(&self) -> usize {
            let maps = self.maps();
            let pages = maps.values().flat_map(|m| &m.committed).filter(|&&c| c);
            pages.count() * PG
        }

        fn mappings(&self) -> usize {
            self.maps().len()
        }
    }

    impl RegionMapper for BookMapper {
        fn reserve_region(
            &self,
            bytes: usize,
            _node: usize,
        ) -> Option<(*mut u8, usize, MappingReport)> {
            let len = bytes.div_ceil(PG) * PG;
            Some((self.map(len, 0, false)?, len, MappingReport::default()))
        }

        fn reserve_large_region_in_pieces(
            &self,
            max_bytes: usize,
            min_bytes: usize,
            _node: usize,
        ) -> Option<(*mut u8, usize, MappingReport)> {
            let len = max_bytes.min(self.large_bytes) / MB * MB;
            if len < min_bytes || len == 0 {
                return None;
            }
            let report = MappingReport {
                huge_pages_used: true,
                pinned_used: true,
                backing_fixed: true,
                piece_bytes: MB,
                ..MappingReport::default()
            };
            Some((self.map(len, MB, true)?, len, report))
        }

        unsafe fn release_pieces(&self, ptr: *mut u8, len: usize, piece_bytes: usize) {
            assert!(piece_bytes == MB && len.is_multiple_of(MB), "not whole pieces");
            let all_gone = self.with(ptr, len, |m, pages| {
                assert!(m.piece == MB && pages.start.is_multiple_of(MB / PG));
                for c in &mut m.committed[pages] {
                    assert!(std::mem::take(c), "a piece was released twice");
                }
                m.committed.iter().all(|&c| !c)
            });
            unsafe { std::ptr::write_bytes(ptr, 0xDD, len) };
            self.pieces_released.fetch_add(len / MB, Ordering::Relaxed);
            if all_gone {
                let mut maps = self.maps();
                let (&base, _) = maps.range(..=ptr as usize).next_back().unwrap();
                let m = maps.remove(&base).unwrap();
                let layout = Layout::from_size_align(m.bytes, MB).unwrap();
                unsafe { System.dealloc(base as *mut u8, layout) };
            }
        }

        fn commit_range(
            &self,
            ptr: *mut u8,
            len: usize,
            _node: usize,
        ) -> Result<MappingReport, ()> {
            self.with(ptr, len, |m, pages| {
                assert!(!m.fixed, "a fixed backing is committed as it is");
                for c in &mut m.committed[pages] {
                    assert!(!std::mem::replace(c, true), "a page was committed twice");
                }
            });
            unsafe { std::ptr::write_bytes(ptr, 0, len) };
            self.commits.fetch_add(1, Ordering::Relaxed);
            Ok(MappingReport::default())
        }

        fn commit_range_exactly(
            &self,
            ptr: *mut u8,
            len: usize,
            node: usize,
        ) -> Result<MappingReport, ()> {
            self.exact_commits.fetch_add(1, Ordering::Relaxed);
            self.commit_range(ptr, len, node)
        }

        unsafe fn decommit_range(&self, ptr: *mut u8, len: usize) {
            self.with(ptr, len, |m, pages| {
                assert!(!m.fixed, "a fixed backing goes back in pieces or whole");
                for c in &mut m.committed[pages] {
                    assert!(std::mem::take(c), "a page went back twice");
                }
            });
            unsafe { std::ptr::write_bytes(ptr, 0xDD, len) };
        }

        unsafe fn release_region(&self, base: *mut u8, reserved_len: usize) {
            let m = self.maps().remove(&(base as usize));
            let m = m.expect("a mapping goes back from its start");
            assert!(m.bytes == reserved_len && m.piece == 0);
            let layout = Layout::from_size_align(m.bytes, MB).unwrap();
            unsafe { System.dealloc(base, layout) };
        }
    }

    fn cap_specs(workers: usize) -> Vec<ArenaWorkerSpec> {
        (0..workers)
            .map(|worker_idx| ArenaWorkerSpec {
                worker_idx,
                numa_node: 0,
                cache_share_bytes: 512 * 1024,
            })
            .collect()
    }

    /// Arenas of `workers` workers on `books` that may hold `cap` bytes, with a large-page pool of
    /// `pool` bytes that can go back.
    pub(crate) fn capped(
        books: &'static BookMapper,
        workers: usize,
        cap: usize,
        pool: usize,
    ) -> ArenaSet {
        ArenaSet::new_with_workers_ext(
            &cap_specs(workers),
            (cap / 8 * 3) as u64,
            (cap / 8 * 5) as u64,
            cap as u64,
            cap as u64,
            if pool > 0 {
                LargePagePolicy::TransformsOnly {
                    target_bytes: pool as u64,
                    releasable: true,
                }
            } else {
                LargePagePolicy::Disabled
            },
            Some(books),
        )
    }

    /// Counts `bytes` as committed that are not, so that little memory stands for much.
    pub(crate) fn count_beside(arenas: &ArenaSet, bytes: usize) {
        arenas.ledger.add((bytes / PG) as u64);
    }

    fn bytes(n: usize) -> Layout {
        Layout::from_size_align(n, ALIGN_FLOOR).unwrap()
    }

    /// Whether a block still holds `tag`, looked at in places closer together than a page.
    fn filled(p: NonNull<u8>, len: usize, tag: u8) -> bool {
        let at = unsafe { std::slice::from_raw_parts(p.as_ptr(), len) };
        at.iter().step_by(1021).chain(at.last()).all(|&b| b == tag)
    }

    /// Everything that is live kept within the cap, came from the arenas, and the ledger agrees
    /// with the books.
    fn assert_within_cap(arenas: &ArenaSet, books: &BookMapper) {
        let u = arenas.usage_stats();
        assert_eq!((u.over_cap_peak_bytes, u.sys_fallback_allocs), (0, 0), "{u:?}");
        assert!(u.committed_peak_bytes <= u.cap_bytes);
        let on_ledger = arenas.ledger.backed_pages.load(Ordering::Relaxed) as usize * PG;
        assert_eq!(on_ledger, books.committed_bytes());
    }

    #[test]
    fn unused_pieces_of_a_large_page_pool_in_use_go_back_at_the_cap() {
        let books = BookMapper::new(16 * MB);
        let arenas = capped(books, 1, 32 * MB, 16 * MB);
        let pool = arenas.transforms.report();
        assert!(pool.backing_fixed && pool.piece_bytes == MB);

        // A grid keeps the pool in use, and the numbers need more than lies beside the pool.
        let grid = arenas.transforms.allocate(bytes(8 * MB)).unwrap().cast::<u8>();
        unsafe { std::ptr::write_bytes(grid.as_ptr(), 0xA5, 8 * MB) };
        let numbers = arenas.numbers.allocate(bytes(22 * MB)).unwrap().cast::<u8>();
        assert!(books.holds(numbers.as_ptr(), 22 * MB) && books.holds(grid.as_ptr(), 8 * MB));
        assert_within_cap(&arenas, books);
        let gone = books.pieces_released.load(Ordering::Relaxed);
        assert!((6..=8).contains(&gone), "{gone} pieces went back");

        // The addresses of what went back are not the pool's any more.
        let region = arenas.transforms.node_regions[0].primary.as_ref().unwrap();
        let start = region.base.load(Ordering::Relaxed);
        let owned = (0..16).filter(|i| region.owns((start + i * MB) as *const u8)).count();
        assert_eq!(owned, 16 - gone);

        // What is left of the pool serves no grid that does not fit it.
        unsafe { arenas.numbers.deallocate(numbers, bytes(22 * MB)) };
        let second = arenas.transforms.allocate(bytes(9 * MB)).unwrap().cast::<u8>();
        assert!(books.holds(second.as_ptr(), 9 * MB));
        assert!(filled(grid, 8 * MB, 0xA5));
        unsafe {
            arenas.transforms.deallocate(grid, bytes(8 * MB));
            arenas.transforms.deallocate(second, bytes(9 * MB));
        }
        assert_within_cap(&arenas, books);
        // With nothing in it, the rest of the pool goes back whole.
        let numbers = arenas.numbers.allocate(bytes(31 * MB)).unwrap().cast::<u8>();
        assert_within_cap(&arenas, books);
        unsafe { arenas.numbers.deallocate(numbers, bytes(31 * MB)) };
        drop(arenas);
        assert_eq!(books.mappings(), 0);
    }

    #[test]
    fn pages_in_a_slab_s_free_blocks_go_back_at_the_cap_and_come_again() {
        let books = BookMapper::new(0);
        let ledger = Arc::new(CommitLedger::new());
        ledger.cap_pages.store((16 * MB / PG) as u64, Ordering::Relaxed);
        let slab = LifoSlab::new(books, 16 * MB, 0).unwrap().on_ledger(&ledger);
        let slab = WorkerSlabSlot::new(Some(slab));
        let region =
            Region::with_large_block_on_node(books, 32 * MB, 8 * MB, 0, Some(Arc::clone(&ledger)));
        let region = Arc::new(region.unwrap());
        ledger.register(&region);
        let over = || ledger.over_cap_peak_pages.load(Ordering::Relaxed);

        // Two children are freed under the parent made from them.
        let (left, _, _) = slab.take(4 * MB, ALIGN_FLOOR).unwrap();
        let (right, _, _) = slab.take(4 * MB, ALIGN_FLOOR).unwrap();
        let (parent, _, _) = slab.take(2 * MB, ALIGN_FLOOR).unwrap();
        unsafe {
            std::ptr::write_bytes(parent, 0x5A, 2 * MB);
            assert!(slab.give_if_owned(left, 4 * MB) && slab.give_if_owned(right, 4 * MB));
        }
        let parent_is_whole = || filled(NonNull::new(parent).unwrap(), 2 * MB, 0x5A);

        // All the rest of the cap is there for the region.
        let (block, _) = region.take(14 * MB).unwrap();
        assert!(books.holds(block, 14 * MB) && books.holds(parent, 2 * MB));
        assert!(!books.holds(left, 4 * MB) && parent_is_whole());
        assert_eq!((over(), books.committed_bytes()), (0, 16 * MB));

        // More than the cap has room for is refused, and leaves no trace.
        AT_CAP.set(AtCap::Refuse);
        assert!(slab.take(MB, ALIGN_FLOOR).is_none() && region.take(MB).is_none());
        assert!(AT_CAP.replace(AtCap::Refuse) == AtCap::Refused);
        assert_eq!((over(), books.committed_bytes()), (0, 16 * MB));

        // The free blocks serve again, with their pages committed anew.
        unsafe { region.give(block, 14 * MB) };
        let (again, _, faults) = slab.take(7 * MB, ALIGN_FLOOR).unwrap();
        assert!(again == left && faults && books.holds(again, 7 * MB) && parent_is_whole());
        let backed = ledger.backed_pages.load(Ordering::Relaxed) as usize * PG;
        assert_eq!((over(), backed), (0, books.committed_bytes()));
        drop((slab, region));
        assert_eq!((books.mappings(), ledger.backed_pages.load(Ordering::Relaxed)), (0, 0));
    }

    #[test]
    fn a_block_that_no_gap_holds_still_comes_from_the_arenas() {
        // Blocks too small for the pool fill a range as large as the cap, and every other one is
        // freed: half of the cap is free, in gaps of 1 MiB.
        let books = BookMapper::new(8 * MB);
        let arenas = capped(books, 1, 32 * MB, 8 * MB);
        let mut live = Vec::new();
        while live.len() < 30 {
            live.push(arenas.transforms.allocate(bytes(MB)).unwrap().cast::<u8>());
        }
        for (i, p) in std::mem::take(&mut live).into_iter().enumerate() {
            if i % 2 == 0 {
                unsafe { arenas.transforms.deallocate(p, bytes(MB)) };
            } else {
                live.push(p);
            }
        }
        for n in [4 * MB, 7 * MB, 4 * MB] {
            let p = arenas.transforms.allocate(bytes(n)).unwrap().cast::<u8>();
            assert_within_cap(&arenas, books);
            assert!(books.holds(p.as_ptr(), n));
        }
    }

    #[test]
    fn pages_prepared_for_a_parallel_touch_do_not_go_back_before_it() {
        let books = BookMapper::new(0);
        let (allocation, cap) = ((12 * MB) as u64, (16 * MB) as u64);
        let arenas = ArenaSet::new_with_workers_ext(
            &cap_specs(1),
            allocation,
            allocation,
            cap,
            cap,
            LargePagePolicy::Disabled,
            Some(books),
        );
        let (numbers, transforms) =
            (&arenas.numbers.node_regions[0], &arenas.transforms.node_regions[0]);
        let first = numbers.prepare_parallel_touch(MB, 8 * MB);
        // The second arena finds the cap near and takes what is left, not what is prepared.
        let second = transforms.prepare_parallel_touch(2 * MB, 64 * MB);
        assert_eq!(arenas.ledger.room(), 0);
        let wanted = (4 * MB / PG) as u64;
        let went = arenas
            .ledger
            .reclaim_elsewhere(std::ptr::null(), std::ptr::null(), wanted, wanted);
        assert_eq!(went, 0, "prepared pages went back before they were touched");
        for (addr, len) in first.into_iter().chain(second) {
            assert!(len > 0 && books.holds(addr as *const u8, len));
        }
        assert_within_cap(&arenas, books);
        numbers.end_parallel_touch(&first);
        transforms.end_parallel_touch(&second);
        // After it they are free like any others.
        let p = arenas.transforms.allocate(bytes(14 * MB)).unwrap().cast::<u8>();
        assert!(books.holds(p.as_ptr(), 14 * MB));
        assert_within_cap(&arenas, books);
    }

    #[test]
    fn buffers_kept_for_the_next_use_go_back_when_data_needs_their_room() {
        let books = BookMapper::new(0);
        let arenas = Arc::new(capped(books, 2, 16 * MB, 0));
        let others = Arc::new(capped(books, 2, 16 * MB, 0));
        register_arena_set(&arenas);
        register_arena_set(&others);
        let keep = |of: &Arc<ArenaSet>, idle: &IdleBuffers<Vec<u8, TransformsAlloc>>| {
            bind_thread_arenas(Arc::clone(of), 1);
            idle.keep(Vec::with_capacity_in(6 * MB, TransformsAlloc));
            unbind_thread_arenas();
        };
        let (idle, idle_of_others) = (IdleBuffers::new(), IdleBuffers::new());
        std::thread::scope(|s| {
            s.spawn(|| {
                keep(&arenas, &idle);
                keep(&others, &idle_of_others);
            });
        });
        let kept = |idle: &IdleBuffers<Vec<u8, TransformsAlloc>>| {
            idle.take().map(|v| {
                let at = v.as_ptr();
                bind_thread_arenas(Arc::clone(&arenas), 0);
                idle.keep(v);
                at
            })
        };
        bind_thread_arenas(Arc::clone(&arenas), 0);

        // They stay while there is room beside them...
        let a: Vec<u8, NumbersAlloc> = Vec::with_capacity_in(8 * MB, NumbersAlloc);
        let at = kept(&idle).expect("there was room beside the buffers");
        assert!(books.holds(at, 6 * MB));
        // ...and go where there is not.
        let b: Vec<u8, NumbersAlloc> = Vec::with_capacity_in(6 * MB, NumbersAlloc);
        assert!(idle.take().is_none());
        let u = arenas.usage_stats();
        assert_eq!((u.over_cap_peak_bytes, u.sys_fallback_allocs), (0, 0));

        // Data in use has its room over the cap as well, and the run hears of it.
        let c = Vec::<u8, TransformsAlloc>::with_capacity_in(4 * MB, TransformsAlloc);
        assert!(books.holds(c.as_ptr(), 4 * MB));
        assert_eq!(arenas.usage_stats().over_cap_peak_bytes, 2 * MB as u64);

        // What belongs to another run is not touched.
        assert!(idle_of_others.take().is_some());
        drop((a, b, c));
        unbind_thread_arenas();
    }

    /// A worker has the buffers it kept through the whole of their next use, and nothing frees
    /// them then: data that needs their room passes the cap. Sixteen workers that computed a
    /// subtree each once held some 25 MiB so, in buffers that their products did not use, and
    /// the arenas stood up to 10 MiB over a cap of 92 MiB.
    #[test]
    fn workers_that_keep_no_buffers_free_them_after_their_use() {
        let books = BookMapper::new(0);
        let arenas = Arc::new(capped(books, 2, 16 * MB, 0));
        register_arena_set(&arenas);
        bind_thread_arenas(Arc::clone(&arenas), 0);
        let idle: IdleBuffers<Vec<u8, TransformsAlloc>> = IdleBuffers::new();
        let buffers =
            |room: usize| Vec::<u8, TransformsAlloc>::with_capacity_in(room, TransformsAlloc);
        let data = |room: usize| Vec::<u8, NumbersAlloc>::with_capacity_in(room, NumbersAlloc);

        keeping_no_buffers(|| {
            // What a use leaves is freed, so the next one takes what it needs, and no more.
            idle.keep(buffers(6 * MB));
            assert!(idle.take().is_none());
            let (in_use, numbers) = (buffers(4 * MB), data(12 * MB));
            assert_within_cap(&arenas, books);
            drop((in_use, numbers));
        });

        // Otherwise the next use has all that the last one left, and the data does not fit.
        idle.keep(buffers(6 * MB));
        assert_eq!(room_under_cap(), 16 * MB as u64);
        idle.keep(buffers(6 * MB));
        let in_use = idle.take().expect("the workers keep their buffers again");
        let numbers = data(12 * MB);
        assert_eq!(arenas.usage_stats().over_cap_peak_bytes, 2 * MB as u64);
        drop((in_use, numbers));
        unbind_thread_arenas();
    }

    /// What a piece of work held at most shows where it ran alone, whatever the run left
    /// committed before it and whatever it keeps of its own.
    #[test]
    fn the_most_that_work_held_shows_where_it_ran_alone() {
        let books = BookMapper::new(0);
        let arenas = Arc::new(capped(books, 2, 16 * MB, 0));
        register_arena_set(&arenas);
        bind_thread_arenas(Arc::clone(&arenas), 0);
        let buffers =
            |room: usize| Vec::<u8, TransformsAlloc>::with_capacity_in(room, TransformsAlloc);
        let data = |room: usize| Vec::<u8, NumbersAlloc>::with_capacity_in(room, NumbersAlloc);

        drop((data(6 * MB), buffers(3 * MB)));
        let stays = data(2 * MB);
        let (result, held) = most_held_by(|| {
            drop((data(3 * MB), buffers(2 * MB)));
            drop(buffers(4 * MB));
            data(MB)
        });
        assert_eq!(held, 5 * MB as u64);
        assert_eq!(room_under_cap(), 13 * MB as u64);
        // Small blocks count when a large one comes, and nothing is counted once the work ends.
        let (small, held) = most_held_by(|| {
            let small: Vec<_> = (0..64).map(|_| data(WATCHED_BLOCK / 2)).collect();
            drop(data(MB));
            small
        });
        assert_eq!(held, (MB + 32 * WATCHED_BLOCK) as u64);
        drop(data(8 * MB));
        assert_eq!(arenas.most_live.load(Ordering::Relaxed), 0);
        assert_within_cap(&arenas, books);
        drop((stays, result, small));
        unbind_thread_arenas();
    }

    #[test]
    fn what_only_spares_work_is_refused_where_the_cap_has_no_room() {
        let books = BookMapper::new(0);
        let arenas = Arc::new(capped(books, 2, 16 * MB, 0));
        register_arena_set(&arenas);
        bind_thread_arenas(Arc::clone(&arenas), 0);
        let data: Vec<u8, NumbersAlloc> = Vec::with_capacity_in(10 * MB, NumbersAlloc);
        let mut spare: Vec<u8, ScratchAlloc> = Vec::new_in(ScratchAlloc);
        assert!(only_if_room(|| spare.try_reserve_exact(8 * MB)).is_err());
        assert!(only_if_room(|| spare.try_reserve_exact(5 * MB)).is_ok());
        assert!(books.holds(spare.as_ptr(), 5 * MB));
        // It grows no further than that either, and keeps what it has.
        assert!(only_if_room(|| spare.try_reserve_exact(8 * MB)).is_err());
        assert!(spare.capacity() >= 5 * MB && books.holds(spare.as_ptr(), 5 * MB));
        assert_within_cap(&arenas, books);
        // What is needed is had all the same, then and afterwards.
        let more: Vec<u8, NumbersAlloc> = Vec::with_capacity_in(3 * MB, NumbersAlloc);
        let u = arenas.usage_stats();
        assert_eq!((u.over_cap_peak_bytes, u.sys_fallback_allocs), (2 * MB as u64, 0));
        drop((data, spare, more));
        unbind_thread_arenas();
    }

    #[test]
    fn a_block_from_the_system_heap_is_counted_back_by_any_worker() {
        let arenas = Arc::new(capped(BookMapper::new(0), 2, 16 * MB, 0));
        register_arena_set(&arenas);
        // No region aligns a block to more than its pages, and the slabs are smaller than this.
        let layout = Layout::from_size_align(8 * MB, 2 * PG).unwrap();
        bind_thread_arenas(Arc::clone(&arenas), 1);
        let block = ScratchAlloc.allocate(layout).unwrap();
        let u = arenas.usage_stats();
        assert_eq!((u.scratch_live_bytes, u.sys_fallback_allocs), (8 * MB as u64, 1));
        bind_thread_arenas(Arc::clone(&arenas), 0);
        unsafe { ScratchAlloc.deallocate(block.cast(), layout) };
        assert_eq!(arenas.usage_stats().scratch_live_bytes, 0);
        unbind_thread_arenas();
    }

    #[test]
    fn little_memory_is_backed_exactly() {
        // Two workers, with less memory for each than makes large pages worth their rest, and
        // with more.
        let limit = 2 * EXACT_BELOW_CAP_PER_WORKER as usize;
        for (cap, exact) in [(limit - MB, true), (limit, false)] {
            let books = BookMapper::new(0);
            let arenas = capped(books, 2, cap, 0);
            let in_slab = arenas.allocate_for(ArenaKind::Numbers, bytes(3 * MB), 1, true).unwrap().0;
            let in_region = arenas.allocate_for(ArenaKind::Numbers, bytes(20 * MB), 0, false).unwrap().0;
            for (p, size, wi) in [(in_slab, 3 * MB, 1), (in_region, 20 * MB, 0)] {
                assert!(books.holds(p.as_ptr().cast(), size));
                assert!(unsafe { arenas.dealloc_by_kind(ArenaKind::Numbers, p.cast(), bytes(size), wi) });
            }
            let (all, exactly) = (books.commits.load(Ordering::Relaxed), books.exact_commits.load(Ordering::Relaxed));
            assert!(all >= 2, "{all} ranges committed for two blocks");
            assert_eq!(exactly, if exact { all } else { 0 }, "of {all} with a cap of {cap}");
        }
    }

    #[test]
    fn arenas_at_the_cap_keep_to_it_under_random_traffic() {
        // Live data of up to three quarters of the cap, from workers that all ask at once.
        const WORKERS: usize = 8;
        const CAP: usize = 64 * MB;
        let books = BookMapper::new(16 * MB);
        let arenas = Arc::new(capped(books, WORKERS, CAP, 16 * MB));
        register_arena_set(&arenas);
        let seen_full = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for wi in 0..WORKERS {
                let (arenas, seen_full) = (&arenas, &seen_full);
                s.spawn(move || {
                    bind_thread_arenas(Arc::clone(arenas), wi);
                    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (wi as u64 + 1).wrapping_mul(0x1234_5678_9ABC_DEF1);
                    let mut next = |n: usize| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x % n as u64) as usize
                    };
                    let kinds = [ArenaKind::Numbers, ArenaKind::Scratch, ArenaKind::Transforms];
                    let mut live: Vec<(ArenaKind, NonNull<u8>, usize, u8)> = Vec::new();
                    let mut held = 0usize;
                    for step in 0..6_000usize {
                        // Small blocks often, large ones now and then, and phases that take
                        // blocks of one size only, so that the gaps fit nothing that follows.
                        let size = match next(16) {
                            0..9 => 64 + next(64 * 1024),
                            9..15 => 64 * 1024 + next(MB),
                            _ => MB + next(3 * MB),
                        };
                        if held + size <= CAP / WORKERS / 4 * 3 && next(100) < 60 {
                            let kind = kinds[next(3)];
                            let tag = (step % 251) as u8 + 1;
                            let (p, zero, _) = arenas
                                .allocate_for(kind, bytes(size), wi, next(2) == 0)
                                .unwrap();
                            let p = p.cast::<u8>();
                            assert!(!zero || filled(p, size, 0), "a block reported zero is not");
                            unsafe { std::ptr::write_bytes(p.as_ptr(), tag, size) };
                            live.push((kind, p, size, tag));
                            held += size;
                        } else if !live.is_empty() {
                            let (kind, p, size, tag) = live.swap_remove(next(live.len()));
                            assert!(filled(p, size, tag), "live data was lost");
                            assert!(unsafe { arenas.dealloc_by_kind(kind, p, bytes(size), wi) });
                            held -= size;
                        }
                        if step % 64 == 0 && arenas.ledger.room() < (2 * MB / PG) as u64 {
                            seen_full.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    for (kind, p, size, tag) in live {
                        assert!(filled(p, size, tag), "live data was lost");
                        assert!(unsafe { arenas.dealloc_by_kind(kind, p, bytes(size), wi) });
                    }
                    unbind_thread_arenas();
                });
            }
        });
        assert!(seen_full.load(Ordering::Relaxed) > 0, "the arenas never stood at the cap");
        assert_within_cap(&arenas, books);
        let u = arenas.usage_stats();
        assert_eq!((u.numbers_live_bytes, u.scratch_live_bytes, u.transforms_live_bytes), (0, 0, 0));
        drop(arenas);
        // Another test that looks for the owner of a block holds every registered set for a
        // moment (`with_owner_arenas`); this one is then given back when that hold ends.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while books.mappings() > 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(books.mappings(), 0);
    }
}
