//! Contract:
//! - Inputs: `ExtentMember` implementations (SSD files/devices, discrete GPU VRAM, or synthetic
//!   fault-injecting `TestMember`s), measured member transfer rates, piece size in limbs, and
//!   `Kernels`, `Scheduler`, + `Telemetry` references.
//! - Outputs: Ranked striped `ExtentDevice`s formed by the Section 10 rule (splitting larger
//!   members' remainders back into the pool and dealing all five member calls directly to stripe
//!   members), extents dealt in equal pieces with all 3 check words `(w0, w1, w2)` verified and
//!   Rung-1 repaired + written back on access, 64 KiB-aligned `AlignedSlotBuf` buffers for direct
//!   host-memory DMA import (idle ones kept for reuse up to an eighth of the transforms' memory),
//!   and a single async `Loader` thread for overlapped transfers, which keeps the batches that
//!   move the same way under way together (`Store::hand_read`, `Store::hand_write`), with a
//!   backlog bounded in bytes for work that many workers hand in (`LoaderBacklog`). The store
//!   counts the bytes of the extents it holds, and keeps the request it last had no room for
//!   (`Store::refusal`).
//! - Data format: Each stored piece on a member is `piece_limbs * 8` data bytes followed by 24
//!   bytes of little-endian `[w0, w1, w2]`, rounded up to member alignment.
//! - Work & bytes moved: One `ExtentMember::read`/`write` batch call per active stripe member per
//!   batch (coalescing contiguous slots up to 64 MiB), worker-executed `check_n` piece check words
//!   (inline in row sweeps or counted as column-sweep traffic), plus Rung-1 write-back when a
//!   single-limb piece error is repaired; exact byte counts tracked at the seam.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::check::{CorrectionOutcome, Telemetry, compute_limbs_all3, try_correct_single_limb};
use crate::par::Scheduler;
use crate::refk::Kernels;

pub const HOST_IMPORT_ALIGN: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    OutOfSpace,
    IoFailed,
    DeviceLost,
    IntegrityBeyondRepair,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberKind {
    Vram,
    Ssd,
}

#[derive(Clone, Copy, Debug)]
pub struct ByteRange {
    pub device_offset: u64,
    pub host_offset: usize,
    pub len: usize,
}

/// Coalescing best-fit span allocator shared by every `ExtentMember` implementation so `free`
/// genuinely reclaims and coalesces device space for subsequent allocations.
#[derive(Default, Debug)]
pub struct MemberSpanAlloc {
    next_alloc: u64,
    free_spans: Vec<(u64, u64)>,
    live_bytes: u64,
}

impl MemberSpanAlloc {
    pub const fn new() -> Self {
        Self {
            next_alloc: 0,
            free_spans: Vec::new(),
            live_bytes: 0,
        }
    }

    #[inline]
    pub fn next_alloc(&self) -> u64 {
        self.next_alloc
    }

    #[inline]
    pub fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    pub fn allocate(&mut self, bytes: u64, align: u64, cap: u64) -> Result<u64, StoreError> {
        let a = align.max(1);
        let al = bytes
            .checked_add(a - 1)
            .ok_or(StoreError::OutOfSpace)?
            / a
            * a;
        if al == 0 {
            return Ok(0);
        }
        let mut best: Option<(usize, u64)> = None;
        for (i, &(_, sz)) in self.free_spans.iter().enumerate() {
            if sz >= al && best.is_none_or(|(_, bsz)| sz < bsz) {
                best = Some((i, sz));
            }
        }
        if let Some((pos, sz)) = best {
            let off = self.free_spans[pos].0;
            if sz > al {
                self.free_spans[pos] = (off + al, sz - al);
            } else {
                self.free_spans.remove(pos);
            }
            self.live_bytes = self.live_bytes.saturating_add(al);
            return Ok(off);
        }
        let end = self
            .next_alloc
            .checked_add(al)
            .ok_or(StoreError::OutOfSpace)?;
        if end > cap {
            return Err(StoreError::OutOfSpace);
        }
        let off = self.next_alloc;
        self.next_alloc = end;
        self.live_bytes = self.live_bytes.saturating_add(al);
        Ok(off)
    }

    pub fn free(&mut self, offset: u64, bytes: u64, align: u64) {
        let a = align.max(1);
        let Some(al) = bytes.checked_add(a - 1).map(|v| v / a * a) else {
            return;
        };
        if al == 0 || offset.saturating_add(al) > self.next_alloc {
            return;
        }
        let idx = self.free_spans.partition_point(|&(o, _)| o < offset);
        if idx > 0 {
            let (po, pl) = self.free_spans[idx - 1];
            if po + pl > offset {
                return;
            }
        }
        if idx < self.free_spans.len() && offset + al > self.free_spans[idx].0 {
            return;
        }
        self.live_bytes = self.live_bytes.saturating_sub(al);
        self.free_spans.insert(idx, (offset, al));
        if idx + 1 < self.free_spans.len()
            && self.free_spans[idx].0 + self.free_spans[idx].1 == self.free_spans[idx + 1].0
        {
            self.free_spans[idx].1 += self.free_spans[idx + 1].1;
            self.free_spans.remove(idx + 1);
        }
        if idx > 0
            && self.free_spans[idx - 1].0 + self.free_spans[idx - 1].1 == self.free_spans[idx].0
        {
            self.free_spans[idx - 1].1 += self.free_spans[idx].1;
            self.free_spans.remove(idx);
        }
        while let Some(&(last_off, last_sz)) = self.free_spans.last() {
            if last_off + last_sz == self.next_alloc {
                self.next_alloc = last_off;
                self.free_spans.pop();
            } else {
                break;
            }
        }
    }

    pub fn is_range_completely_free(&self, start: u64, len: u64) -> bool {
        if len == 0 || start >= self.next_alloc {
            return true;
        }
        let end = start.saturating_add(len).min(self.next_alloc);
        for &(fo, fl) in &self.free_spans {
            if fo <= start && fo + fl >= end {
                return true;
            }
        }
        false
    }
}

/// Handle returned by an asynchronous `ExtentMember::submit_read`/`submit_write` call; invoking it
/// waits for the hardware/OS DMA transfer to complete (zero extra OS threads per batch). It must be
/// invoked, on any thread, before the buffer is used again or dropped.
pub type PendingIo<'a> = Box<dyn FnOnce() -> Result<(), StoreError> + Send + 'a>;

/// The five-call interface shared by every member (VRAM or SSD) and every extent device (Section 10),
/// plus optional non-blocking batch submission so a single `Loader` thread drives every member of a
/// multi-device stripe concurrently without spawning per-batch OS threads.
pub trait ExtentMember: Send + Sync {
    fn id(&self) -> &str;
    fn kind(&self) -> MemberKind;
    fn alignment(&self) -> u64;

    /// Call 1: usable byte capacity of this member.
    fn capacity(&self) -> u64;
    /// Call 2: allocate a contiguous span of `bytes` on this member, returning `device_offset`.
    fn allocate(&self, bytes: u64) -> Result<u64, StoreError>;
    /// Call 3: read a batch of `ranges` into `host_buf` in one submission.
    fn read(&self, ranges: &[ByteRange], host_buf: &mut [u8]) -> Result<(), StoreError>;
    /// Call 4: write a batch of `ranges` from `host_buf` in one submission.
    fn write(&self, ranges: &[ByteRange], host_buf: &[u8]) -> Result<(), StoreError>;
    /// Call 5: free a previously allocated span.
    fn free(&self, device_offset: u64, bytes: u64);

    /// Submit a read batch without waiting; calling the returned closure awaits completion.
    fn submit_read<'a>(
        &'a self,
        ranges: &[ByteRange],
        host_buf: &'a mut [u8],
    ) -> Result<PendingIo<'a>, StoreError> {
        self.read(ranges, host_buf)?;
        Ok(Box::new(|| Ok(())))
    }

    /// Submit a write batch without waiting; calling the returned closure awaits completion.
    fn submit_write<'a>(
        &'a self,
        ranges: &[ByteRange],
        host_buf: &'a [u8],
    ) -> Result<PendingIo<'a>, StoreError> {
        self.write(ranges, host_buf)?;
        Ok(Box::new(|| Ok(())))
    }
}

struct MemberSlice {
    member: Arc<dyn ExtentMember>,
    raw_slice_bytes: AtomicU64,
    quota_bytes: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtentHandle {
    pub device_idx: usize,
    pub extent_id: u64,
    pub round_offset_bytes: u64,
    pub num_pieces: u64,
    pub payload_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ExtentRange {
    pub piece_start: u64,
    pub piece_count: u64,
    pub host_limb_offset: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SlotPieceEntry {
    pub piece_id: u64,
    pub buf_byte_off: usize,
    pub host_limb_offset: usize,
}

#[derive(Clone, Debug)]
pub struct MemberTransferPlan {
    pub m_idx: usize,
    pub buf_base: usize,
    pub buf_cap: usize,
    pub ranges: Vec<ByteRange>,
    pub total_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct SlotBatchPlan {
    pub extent: ExtentHandle,
    pub piece_limbs: usize,
    pub piece_slot_bytes: usize,
    pub required_buf_bytes: usize,
    pub pieces: Vec<SlotPieceEntry>,
    pub member_transfers: Vec<MemberTransferPlan>,
}

pub struct ExtentDevice {
    pub name: String,
    slices: Vec<MemberSlice>,
    pub piece_limbs: usize,
    pub piece_slot_bytes: u64,
    pub idle_rate_bps: f64,
    pub beside_sweep_rate_bps: f64,
    pub sweep_step_beside_sec: f64,
    pub min_batch_range_bytes: u64,
    next_extent_id: AtomicU64,
    extents: Mutex<(u64, Vec<(u64, Vec<u64>, Vec<u64>)>)>, // (used_member_bytes, [(extent_id, per_member_bases, per_piece_w0)])
}

impl ExtentDevice {
    pub fn new(
        name: String,
        slices: Vec<(Arc<dyn ExtentMember>, u64)>,
        piece_limbs: usize,
        idle_rate_bps: f64,
    ) -> Self {
        debug_assert!(!slices.is_empty() && piece_limbs > 0);
        let max_align = slices
            .iter()
            .map(|(m, _)| m.alignment().max(4096))
            .max()
            .unwrap_or(4096);
        let raw_slot = (piece_limbs as u64) * 8 + 24; // limbs + (w0, w1, w2)
        let piece_slot_bytes = raw_slot.div_ceil(max_align) * max_align;

        let mapped = slices
            .into_iter()
            .map(|(member, slice_bytes)| MemberSlice {
                member,
                raw_slice_bytes: AtomicU64::new(slice_bytes),
                quota_bytes: AtomicU64::new((slice_bytes / piece_slot_bytes) * piece_slot_bytes),
            })
            .collect();

        Self {
            name,
            slices: mapped,
            piece_limbs,
            piece_slot_bytes,
            idle_rate_bps,
            beside_sweep_rate_bps: idle_rate_bps * 0.85,
            sweep_step_beside_sec: 0.0,
            min_batch_range_bytes: piece_slot_bytes,
            next_extent_id: AtomicU64::new(1),
            extents: Mutex::new((0, Vec::new())),
        }
    }

    /// Reconfigure the device's piece size (in 64-bit limbs) after startup planning while zero
    /// extents are allocated, matching planner-selected range multiples and stripe balance
    /// (Section 10).
    pub fn reconfigure_piece_limbs(&mut self, piece_limbs: usize) -> bool {
        if piece_limbs == 0 || piece_limbs == self.piece_limbs {
            return true;
        }
        {
            let g = self.extents.lock().unwrap();
            if !g.1.is_empty() {
                return false;
            }
        }
        let max_align = self
            .slices
            .iter()
            .map(|s| s.member.alignment().max(4096))
            .max()
            .unwrap_or(4096);
        let raw_slot = (piece_limbs as u64) * 8 + 24;
        let piece_slot_bytes = raw_slot.div_ceil(max_align) * max_align;
        for sl in &self.slices {
            let raw = sl.raw_slice_bytes.load(Ordering::Acquire);
            sl.quota_bytes
                .store((raw / piece_slot_bytes) * piece_slot_bytes, Ordering::Release);
        }
        self.piece_limbs = piece_limbs;
        self.piece_slot_bytes = piece_slot_bytes;
        self.min_batch_range_bytes = self
            .min_batch_range_bytes
            .max(piece_slot_bytes)
            .div_ceil(piece_slot_bytes)
            .saturating_mul(piece_slot_bytes);
        true
    }

    /// Whether this extent device is backed by GPU VRAM members.
    #[inline]
    pub fn is_vram(&self) -> bool {
        self.slices
            .first()
            .is_some_and(|s| s.member.kind() == MemberKind::Vram)
    }

    #[inline]
    pub fn stripe_width(&self) -> usize {
        self.slices.len()
    }

    #[inline]
    pub fn has_ssd(&self) -> bool {
        self.slices
            .iter()
            .any(|s| s.member.kind() == MemberKind::Ssd)
    }

    /// Expand an all-SSD stripe's slice quotas when unused tail checkpoint banks are released to
    /// the Store. Safe even if earlier extents are already allocated below the tail region.
    pub fn expand_ssd_slices(&self, extra_bytes: u64) {
        if extra_bytes == 0 || !self.slices.iter().all(|s| s.member.kind() == MemberKind::Ssd) {
            return;
        }
        let _g = self.extents.lock().unwrap();
        for sl in &self.slices {
            let cap = sl.member.capacity();
            let new_raw = sl
                .raw_slice_bytes
                .load(Ordering::Acquire)
                .saturating_add(extra_bytes)
                .min(cap);
            sl.raw_slice_bytes.store(new_raw, Ordering::Release);
            sl.quota_bytes.store(
                (new_raw / self.piece_slot_bytes) * self.piece_slot_bytes,
                Ordering::Release,
            );
        }
    }

    #[inline]
    pub fn required_host_align(&self) -> usize {
        if self.slices.iter().any(|s| s.member.kind() == MemberKind::Vram) {
            HOST_IMPORT_ALIGN
        } else {
            self.slices
                .iter()
                .map(|s| (s.member.alignment() as usize).max(4096))
                .max()
                .unwrap_or(4096)
        }
    }

    #[inline]
    pub fn upper_slot_buf_bytes(&self, num_pieces: usize) -> usize {
        let align = self.required_host_align();
        let slot = self.piece_slot_bytes as usize;
        if num_pieces == 0 {
            return align;
        }
        let active_w = self.slices.len().max(1).min(num_pieces);
        let per_m = num_pieces.div_ceil(active_w);
        active_w * ((per_m * slot).div_ceil(align) * align)
    }

    pub fn member_ids(&self) -> Vec<String> {
        self.slices.iter().map(|s| s.member.id().to_string()).collect()
    }

    /// Usable data payload capacity in bytes (excluding check-word/alignment slot overhead).
    pub fn capacity(&self) -> u64 {
        let rounds = self.slices[0].quota_bytes.load(Ordering::Acquire) / self.piece_slot_bytes;
        rounds * (self.slices.len() as u64) * (self.piece_limbs as u64) * 8
    }

    /// Allocate an extent by dealing `allocate(member_span)` to every member of the stripe.
    pub fn allocate(&self, device_idx: usize, payload_bytes: u64) -> Result<ExtentHandle, StoreError> {
        let piece_data_bytes = (self.piece_limbs as u64) * 8;
        let num_pieces = payload_bytes.div_ceil(piece_data_bytes).max(1);
        let width = self.slices.len() as u64;
        let rounds_needed = num_pieces.div_ceil(width);
        let member_span = rounds_needed * self.piece_slot_bytes;

        let mut g = self.extents.lock().unwrap();
        if g.0.saturating_add(member_span) > self.slices[0].quota_bytes.load(Ordering::Acquire) {
            return Err(StoreError::OutOfSpace);
        }

        let mut bases: Vec<u64> = Vec::with_capacity(self.slices.len());
        for sl in &self.slices {
            match sl.member.allocate(member_span) {
                Ok(off) => bases.push(off),
                Err(e) => {
                    for (done_sl, &done_off) in self.slices.iter().zip(bases.iter()) {
                        done_sl.member.free(done_off, member_span);
                    }
                    return Err(e);
                }
            }
        }

        let extent_id = self.next_extent_id.fetch_add(1, Ordering::Relaxed);
        let round_offset_bytes = bases[0];
        g.0 += member_span;
        let pos = g.1.partition_point(|e| e.0 < extent_id);
        let w0_len = if num_pieces <= 2_000_000 {
            num_pieces as usize
        } else {
            0
        };
        g.1.insert(pos, (extent_id, bases, vec![u64::MAX; w0_len]));

        Ok(ExtentHandle {
            device_idx,
            extent_id,
            round_offset_bytes,
            num_pieces,
            payload_bytes,
        })
    }

    /// Free an extent by dealing `free(base, member_span)` to every member of the stripe.
    pub fn free(&self, ext: ExtentHandle) {
        let width = self.slices.len() as u64;
        let rounds = ext.num_pieces.div_ceil(width);
        let member_span = rounds * self.piece_slot_bytes;
        let bases_opt = {
            let mut g = self.extents.lock().unwrap();
            if let Ok(pos) = g.1.binary_search_by_key(&ext.extent_id, |e| e.0) {
                g.0 = g.0.saturating_sub(member_span);
                Some(g.1.remove(pos).1)
            } else {
                None
            }
        };
        if let Some(bases) = bases_opt {
            for (sl, &base_off) in self.slices.iter().zip(bases.iter()) {
                sl.member.free(base_off, member_span);
            }
        }
    }

    fn lookup_member_bases(&self, extent_id: u64) -> Result<Vec<u64>, StoreError> {
        let g = self.extents.lock().unwrap();
        let pos = g
            .1
            .binary_search_by_key(&extent_id, |e| e.0)
            .map_err(|_| StoreError::IoFailed)?;
        Ok(g.1[pos].1.clone())
    }

    fn record_written_piece_w0s(&self, extent_id: u64, plan: &SlotBatchPlan, full: &[u8]) {
        if plan.pieces.is_empty() {
            return;
        }
        let w0_rel = plan.piece_limbs.saturating_mul(8);
        let mut g = self.extents.lock().unwrap();
        let Ok(pos) = g.1.binary_search_by_key(&extent_id, |e| e.0) else {
            return;
        };
        let w0s = &mut g.1[pos].2;
        if w0s.is_empty() {
            return;
        }
        for entry in &plan.pieces {
            let pid = entry.piece_id as usize;
            let off = entry.buf_byte_off.saturating_add(w0_rel);
            if pid < w0s.len() && off + 8 <= full.len() {
                let w0 = u64::from_le_bytes(full[off..(off + 8)].try_into().unwrap());
                if w0 <= ((1u64 << 61) - 1) {
                    w0s[pid] = w0;
                }
            }
        }
    }

    /// Combine cached per-piece `w0` (`mod 2^61 - 1`) values for full pieces `[piece_start..piece_end)`
    /// relative to limb `piece_start * self.piece_limbs`, returning `None` if any piece in the range
    /// has no cached `w0`.
    pub fn extent_piece_w0s_sum(
        &self,
        ext: &ExtentHandle,
        piece_start: usize,
        piece_end: usize,
    ) -> Option<u64> {
        if piece_start >= piece_end {
            return Some(0);
        }
        let g = self.extents.lock().unwrap();
        let pos = g.1.binary_search_by_key(&ext.extent_id, |e| e.0).ok()?;
        let w0s = &g.1[pos].2;
        if piece_end > w0s.len() {
            return None;
        }
        let step_sh = crate::refk::mod61_pow2((self.piece_limbs as u64).saturating_mul(3));
        let mut acc = 0u64;
        let mut sh = 1u64;
        for &w0 in &w0s[piece_start..piece_end] {
            if w0 == u64::MAX {
                return None;
            }
            let wm = if w0 == ((1u64 << 61) - 1) { 0 } else { w0 };
            acc = crate::refk::mod61_add(acc, crate::refk::mod61_mul(wm, sh));
            sh = crate::refk::mod61_mul(sh, step_sh);
        }
        Some(acc)
    }

    /// Build a zero-copy `SlotBatchPlan` partitioning `ranges` across stripe members so every
    /// member's slice in `AlignedSlotBuf` is 64 KiB-aligned and 64 KiB-multiple sized for direct
    /// DMA / `VK_EXT_external_memory_host` caller-buffer import.
    pub fn plan_slot_batch(
        &self,
        ext: &ExtentHandle,
        ranges: &[ExtentRange],
    ) -> Result<SlotBatchPlan, StoreError> {
        let width = self.slices.len();
        let slot = self.piece_slot_bytes as usize;
        let p_limbs = self.piece_limbs;
        let member_bases = self.lookup_member_bases(ext.extent_id)?;

        let total_pieces: usize = ranges.iter().map(|r| r.piece_count as usize).sum();
        let align = self.required_host_align();
        if total_pieces == 0 {
            return Ok(SlotBatchPlan {
                extent: *ext,
                piece_limbs: p_limbs,
                piece_slot_bytes: slot,
                required_buf_bytes: align,
                pieces: Vec::new(),
                member_transfers: Vec::new(),
            });
        }

        let mut member_counts = vec![0usize; width];
        for r in ranges {
            for p_off in 0..(r.piece_count as usize) {
                let piece_id = r.piece_start + (p_off as u64);
                if piece_id >= ext.num_pieces {
                    return Err(StoreError::IoFailed);
                }
                member_counts[(piece_id as usize) % width] += 1;
            }
        }

        let mut member_buf_base = vec![0usize; width];
        let mut member_buf_cap = vec![0usize; width];
        let mut cur_byte_off = 0usize;
        for m in 0..width {
            member_buf_base[m] = cur_byte_off;
            if member_counts[m] > 0 {
                let raw = member_counts[m] * slot;
                let cap = raw.div_ceil(align) * align;
                member_buf_cap[m] = cap;
                cur_byte_off += cap;
            }
        }

        let mut member_cur = vec![0usize; width];
        let mut per_member: Vec<Vec<ByteRange>> = (0..width).map(|_| Vec::new()).collect();
        let mut per_member_bytes = vec![0u64; width];
        let mut pieces = Vec::with_capacity(total_pieces);

        for r in ranges {
            for p_off in 0..(r.piece_count as usize) {
                let piece_id = r.piece_start + (p_off as u64);
                let limb_start = r.host_limb_offset + p_off * p_limbs;
                let m_idx = (piece_id as usize) % width;
                let local_idx = member_cur[m_idx];
                member_cur[m_idx] = local_idx + 1;

                let rel_host_off = local_idx * slot;
                let abs_buf_off = member_buf_base[m_idx] + rel_host_off;
                pieces.push(SlotPieceEntry {
                    piece_id,
                    buf_byte_off: abs_buf_off,
                    host_limb_offset: limb_start,
                });

                let round_idx = piece_id / (width as u64);
                let dev_off = member_bases[m_idx] + round_idx * self.piece_slot_bytes;
                push_coalesced_range(&mut per_member[m_idx], dev_off, rel_host_off, slot);
                per_member_bytes[m_idx] += slot as u64;
            }
        }

        let mut member_transfers = Vec::with_capacity(width);
        for m_idx in 0..width {
            if !per_member[m_idx].is_empty() {
                member_transfers.push(MemberTransferPlan {
                    m_idx,
                    buf_base: member_buf_base[m_idx],
                    buf_cap: member_buf_cap[m_idx],
                    ranges: std::mem::take(&mut per_member[m_idx]),
                    total_bytes: per_member_bytes[m_idx],
                });
            }
        }

        Ok(SlotBatchPlan {
            extent: *ext,
            piece_limbs: p_limbs,
            piece_slot_bytes: slot,
            required_buf_bytes: cur_byte_off.max(align),
            pieces,
            member_transfers,
        })
    }

    /// Issue a pure-DMA write batch for pre-checked slots in `slot_buf` (callable on `Loader` thread
    /// with zero compute and zero `memcpy`).
    pub fn write_planned_slots(
        &self,
        plan: &SlotBatchPlan,
        slot_buf: &AlignedSlotBuf,
        bytes_counter: &AtomicU64,
    ) -> Result<(), StoreError> {
        self.start_write(plan, slot_buf, bytes_counter)()
    }

    /// The same without waiting: the batch is under way on every stripe member at once, with no
    /// thread per batch, and what this returns waits for all of them.
    fn start_write<'a>(
        &'a self,
        plan: &SlotBatchPlan,
        slot_buf: &'a AlignedSlotBuf,
        bytes_counter: &'a AtomicU64,
    ) -> PendingIo<'a> {
        std::sync::atomic::fence(Ordering::SeqCst);
        let full = unsafe { slot_buf.as_import_slice() };
        let mut pending: Vec<(u64, PendingIo<'a>)> = Vec::with_capacity(plan.member_transfers.len());
        let mut first_err: Option<StoreError> = None;
        for mt in &plan.member_transfers {
            let sub = &full[mt.buf_base..(mt.buf_base + mt.buf_cap)];
            match self.slices[mt.m_idx].member.submit_write(&mt.ranges, sub) {
                Ok(waiter) => pending.push((mt.total_bytes, waiter)),
                Err(e) => {
                    first_err = Some(e);
                    break;
                }
            }
        }
        if !plan.member_transfers.is_empty() {
            self.record_written_piece_w0s(plan.extent.extent_id, plan, full);
        }
        Box::new(move || {
            for (total_bytes, waiter) in pending {
                match waiter() {
                    Ok(()) => {
                        bytes_counter.fetch_add(total_bytes, Ordering::Relaxed);
                    }
                    Err(e) => {
                        first_err.get_or_insert(e);
                    }
                }
            }
            first_err.map_or(Ok(()), Err)
        })
    }

    /// Issue a pure-DMA read batch into `slot_buf` (callable on `Loader` thread with zero compute
    /// and zero `memcpy`; workers then scrub check words inline or in a `check_n` pass).
    pub fn read_planned_slots(
        &self,
        plan: &SlotBatchPlan,
        slot_buf: &mut AlignedSlotBuf,
        telemetry: &Telemetry,
        bytes_counter: &AtomicU64,
    ) -> Result<(), StoreError> {
        self.start_read(plan, slot_buf, telemetry, bytes_counter)()
    }

    /// The same without waiting, as `start_write`.
    fn start_read<'a>(
        &'a self,
        plan: &SlotBatchPlan,
        slot_buf: &'a mut AlignedSlotBuf,
        telemetry: &'a Telemetry,
        bytes_counter: &'a AtomicU64,
    ) -> PendingIo<'a> {
        slot_buf.ensure_capacity(plan.required_buf_bytes);
        std::sync::atomic::fence(Ordering::SeqCst);
        let cur_core = crate::par::current_core_id();

        // Split `slot_buf` into disjoint mutable member slices in ascending `buf_base` order:
        let full = unsafe { slot_buf.as_import_slice_mut() };
        let mut rem = full;
        let mut prev_end = 0usize;
        let mut member_subs: Vec<(&MemberTransferPlan, &mut [u8])> =
            Vec::with_capacity(plan.member_transfers.len());
        for mt in &plan.member_transfers {
            let skip = mt.buf_base - prev_end;
            let (_, after_skip) = rem.split_at_mut(skip);
            let (sub, after_sub) = after_skip.split_at_mut(mt.buf_cap);
            prev_end = mt.buf_base + mt.buf_cap;
            rem = after_sub;
            member_subs.push((mt, sub));
        }

        let mut pending: Vec<(usize, u64, usize, Result<PendingIo<'a>, StoreError>)> =
            Vec::with_capacity(member_subs.len());
        for (mt, sub) in member_subs {
            let sub_page = (sub.as_ptr() as usize) & !4095usize;
            let submitted = self.slices[mt.m_idx].member.submit_read(&mt.ranges, sub);
            let refused = submitted.is_err();
            pending.push((mt.m_idx, mt.total_bytes, sub_page, submitted));
            if refused {
                break;
            }
        }
        Box::new(move || {
            let mut first_err: Option<StoreError> = None;
            for (m_idx, total_bytes, sub_page, submitted) in pending {
                match submitted.and_then(|waiter| waiter()) {
                    Ok(()) => {
                        bytes_counter.fetch_add(total_bytes, Ordering::Relaxed);
                    }
                    Err(e) => {
                        let mid = self.slices[m_idx].member.id();
                        if e == StoreError::DeviceLost {
                            telemetry.mark_device_stopped(mid);
                        }
                        telemetry.record_failure(cur_core, sub_page, Some(mid));
                        first_err.get_or_insert(e);
                    }
                }
            }
            first_err.map_or(Ok(()), Err)
        })
    }

    /// Write back a single repaired piece slot to its stripe member (Section 11: "A piece that is
    /// put right is written back").
    pub fn write_single_piece_slot(
        &self,
        ext: &ExtentHandle,
        piece_id: u64,
        slot_bytes: &[u8],
        telemetry: &Telemetry,
        bytes_counter: &AtomicU64,
    ) -> Result<(), StoreError> {
        let slot = self.piece_slot_bytes as usize;
        debug_assert!(slot_bytes.len() >= slot);
        let member_bases = self.lookup_member_bases(ext.extent_id)?;
        let width = self.slices.len();
        let m_idx = (piece_id as usize) % width;
        let round_idx = piece_id / (width as u64);
        let dev_off = member_bases[m_idx] + round_idx * self.piece_slot_bytes;
        let mut wb_stage = AlignedSlotBuf::new_uninit(slot);
        unsafe {
            let dst = wb_stage.as_import_slice_mut();
            dst[..slot].copy_from_slice(&slot_bytes[..slot]);
        }
        let wb = [ByteRange {
            device_offset: dev_off,
            host_offset: 0,
            len: slot,
        }];
        let dev_id = self.slices[m_idx].member.id();
        if let Err(e) = self.slices[m_idx]
            .member
            .write(&wb, unsafe { wb_stage.as_import_slice() })
        {
            telemetry.mark_device_stopped(dev_id);
            telemetry.record_failure(0, 0, Some(dev_id));
            return Err(e);
        }
        bytes_counter.fetch_add(slot as u64, Ordering::Relaxed);
        let w0_rel = self.piece_limbs.saturating_mul(8);
        if w0_rel + 8 <= slot_bytes.len() {
            let w0 = u64::from_le_bytes(slot_bytes[w0_rel..(w0_rel + 8)].try_into().unwrap());
            if w0 <= ((1u64 << 61) - 1) {
                let mut g = self.extents.lock().unwrap();
                if let Ok(pos) = g.1.binary_search_by_key(&ext.extent_id, |e| e.0) {
                    let pid = piece_id as usize;
                    if pid < g.1[pos].2.len() {
                        g.1[pos].2[pid] = w0;
                    }
                }
            }
        }
        Ok(())
    }

    /// Compute and append `[w0, w1, w2]` in place for a slot whose data bytes `[0 .. piece_limbs*8)`
    /// are already populated in `slot_bytes` (e.g. inline in Sweep 2 while hot in cache, or during
    /// a Sweep 1 `check_n` pass). When `count_as_traffic` is true, charges `piece_limbs * 8` bytes
    /// to `kernels.stats.bytes_moved` (Section 11 column-sweep `check_n` pass).
    #[inline]
    pub fn compute_slot_check_in_place(
        &self,
        slot_bytes: &mut [u8],
        kernels: &Kernels,
        count_as_traffic: bool,
    ) {
        let slot = self.piece_slot_bytes as usize;
        let p_limbs = self.piece_limbs;
        let p_bytes = p_limbs * 8;
        debug_assert!(slot_bytes.len() >= slot && (slot_bytes.as_ptr() as usize).is_multiple_of(8));
        if count_as_traffic && kernels.count_work {
            kernels
                .stats
                .bytes_moved
                .fetch_add(p_bytes as u64, Ordering::Relaxed);
        }
        let words3 = {
            #[cfg(target_endian = "little")]
            {
                let limb_slice =
                    unsafe { std::slice::from_raw_parts(slot_bytes.as_ptr() as *const u64, p_limbs) };
                compute_limbs_all3(kernels, limb_slice)
            }
            #[cfg(not(target_endian = "little"))]
            {
                let mut tmp = vec![0u64; p_limbs];
                copy_le_bytes_to_u64(&slot_bytes[..p_bytes], &mut tmp);
                compute_limbs_all3(kernels, &tmp)
            }
        };
        slot_bytes[p_bytes..(p_bytes + 8)].copy_from_slice(&words3[0].to_le_bytes());
        slot_bytes[(p_bytes + 8)..(p_bytes + 16)].copy_from_slice(&words3[1].to_le_bytes());
        slot_bytes[(p_bytes + 16)..(p_bytes + 24)].copy_from_slice(&words3[2].to_le_bytes());
        if p_bytes + 24 < slot {
            slot_bytes[(p_bytes + 24)..slot].fill(0);
        }
    }

    /// Scrub `[0 .. piece_limbs*8)` against `[w0, w1, w2]` in place, repairing single-limb errors
    /// via Rung 1 and writing the repaired piece back to `Store` (Section 11).
    pub fn scrub_or_repair_slot_in_place(
        &self,
        ext: &ExtentHandle,
        piece_id: u64,
        slot_bytes: &mut [u8],
        kernels: &Kernels,
        telemetry: &Telemetry,
        bytes_counter: &AtomicU64,
        count_as_traffic: bool,
    ) -> Result<(), StoreError> {
        let slot = self.piece_slot_bytes as usize;
        let p_limbs = self.piece_limbs;
        let p_bytes = p_limbs * 8;
        debug_assert!(slot_bytes.len() >= slot && (slot_bytes.as_ptr() as usize).is_multiple_of(8));
        if count_as_traffic && kernels.count_work {
            kernels
                .stats
                .bytes_moved
                .fetch_add(p_bytes as u64, Ordering::Relaxed);
        }

        let exp_w0 = u64::from_le_bytes(slot_bytes[p_bytes..(p_bytes + 8)].try_into().unwrap());
        let exp_w1 =
            u64::from_le_bytes(slot_bytes[(p_bytes + 8)..(p_bytes + 16)].try_into().unwrap());
        let exp_w2 =
            u64::from_le_bytes(slot_bytes[(p_bytes + 16)..(p_bytes + 24)].try_into().unwrap());
        let expected = [exp_w0, exp_w1, exp_w2];

        telemetry.record_scrub();

        #[cfg(target_endian = "little")]
        let actual = {
            let limb_slice =
                unsafe { std::slice::from_raw_parts(slot_bytes.as_ptr() as *const u64, p_limbs) };
            compute_limbs_all3(kernels, limb_slice)
        };
        #[cfg(not(target_endian = "little"))]
        let mut fallback_buf = {
            let mut tmp = vec![0u64; p_limbs];
            copy_le_bytes_to_u64(&slot_bytes[..p_bytes], &mut tmp);
            tmp
        };
        #[cfg(not(target_endian = "little"))]
        let actual = compute_limbs_all3(kernels, &fallback_buf);

        if actual == expected {
            return Ok(());
        }

        let width = self.slices.len();
        let m_idx = (piece_id as usize) % width;
        let dev_id = self.slices[m_idx].member.id();
        let match_cnt = usize::from(actual[0] == expected[0])
            + usize::from(actual[1] == expected[1])
            + usize::from(actual[2] == expected[2]);
        let cur_core = crate::par::current_core_id();
        let repaired = if match_cnt >= 2 {
            let trailer_page = (slot_bytes.as_ptr() as usize + p_bytes) & !4095usize;
            telemetry.record_correction(cur_core, trailer_page, Some(dev_id));
            true
        } else {
            #[cfg(target_endian = "little")]
            let outcome = {
                let limb_mut = unsafe {
                    std::slice::from_raw_parts_mut(slot_bytes.as_mut_ptr() as *mut u64, p_limbs)
                };
                try_correct_single_limb(limb_mut, actual, expected)
            };
            #[cfg(not(target_endian = "little"))]
            let outcome = {
                let o = try_correct_single_limb(&mut fallback_buf, actual, expected);
                if matches!(o, CorrectionOutcome::Corrected { .. }) {
                    unsafe { copy_u64_to_le_bytes(&fallback_buf, slot_bytes.as_mut_ptr()) };
                }
                o
            };
            match outcome {
                CorrectionOutcome::Clean => true,
                CorrectionOutcome::Corrected { limb_index } => {
                    let limb_page = (slot_bytes.as_ptr() as usize + limb_index * 8) & !4095usize;
                    telemetry.record_correction(cur_core, limb_page, Some(dev_id));
                    true
                }
                CorrectionOutcome::BeyondOneLimb => false,
            }
        };

        if !repaired {
            let slot_page = (slot_bytes.as_ptr() as usize) & !4095usize;
            telemetry.record_failure(cur_core, slot_page, Some(dev_id));
            return Err(StoreError::IntegrityBeyondRepair);
        }

        self.compute_slot_check_in_place(slot_bytes, kernels, false);
        self.write_single_piece_slot(ext, piece_id, &slot_bytes[..slot], telemetry, bytes_counter)
    }

    /// Write a batch of piece ranges of `ext` from `src_limbs`, computing all 3 check words per
    /// piece (across `Scheduler` workers when provided, with zero extra helper threads) and
    /// issuing a single batch write to each stripe member.
    pub fn write_ranges(
        &self,
        ext: &ExtentHandle,
        ranges: &[ExtentRange],
        src_limbs: &[u64],
        kernels: &Kernels,
        bytes_counter: &AtomicU64,
    ) -> Result<(), StoreError> {
        self.write_ranges_with_sched(ext, ranges, src_limbs, kernels, None, 1, bytes_counter)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_ranges_with_sched(
        &self,
        ext: &ExtentHandle,
        ranges: &[ExtentRange],
        src_limbs: &[u64],
        kernels: &Kernels,
        sched: Option<&Scheduler>,
        max_workers: usize,
        bytes_counter: &AtomicU64,
    ) -> Result<(), StoreError> {
        let plan = self.plan_slot_batch(ext, ranges)?;
        if plan.pieces.is_empty() {
            return Ok(());
        }
        let slot = plan.piece_slot_bytes;
        let p_limbs = plan.piece_limbs;
        let slot_buf = AlignedSlotBuf::new_uninit(plan.required_buf_bytes);
        let base_addr = slot_buf.ptr as usize;

        let pack_one = |pe: &SlotPieceEntry| {
            let avail = src_limbs.len().saturating_sub(pe.host_limb_offset).min(p_limbs);
            let dst_slot =
                unsafe { std::slice::from_raw_parts_mut((base_addr + pe.buf_byte_off) as *mut u8, slot) };
            unsafe {
                if avail > 0 {
                    copy_u64_to_le_bytes(
                        &src_limbs[pe.host_limb_offset..(pe.host_limb_offset + avail)],
                        dst_slot.as_mut_ptr(),
                    );
                }
                if avail < p_limbs {
                    std::ptr::write_bytes(
                        dst_slot.as_mut_ptr().add(avail * 8),
                        0,
                        (p_limbs - avail) * 8,
                    );
                }
            }
            self.compute_slot_check_in_place(dst_slot, kernels, false);
        };

        if let Some(sc) = sched.filter(|_| max_workers > 1 && plan.pieces.len() >= 4) {
            sc.par_for_max(plan.pieces.len(), 1, max_workers, |idx| {
                pack_one(&plan.pieces[idx]);
            });
        } else {
            for pe in &plan.pieces {
                pack_one(pe);
            }
        }

        self.write_planned_slots(&plan, &slot_buf, bytes_counter)
    }

    /// Read a batch of piece ranges of `ext` into `dst_limbs`, scrubbing every piece against its
    /// 3 check words `(w0, w1, w2)` and repairing + writing back any single-limb error (Section 11).
    pub fn read_ranges(
        &self,
        ext: &ExtentHandle,
        ranges: &[ExtentRange],
        dst_limbs: &mut [u64],
        kernels: &Kernels,
        telemetry: &Telemetry,
        bytes_counter: &AtomicU64,
    ) -> Result<(), StoreError> {
        self.read_ranges_with_sched(
            ext,
            ranges,
            dst_limbs,
            kernels,
            telemetry,
            None,
            1,
            bytes_counter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_ranges_with_sched(
        &self,
        ext: &ExtentHandle,
        ranges: &[ExtentRange],
        dst_limbs: &mut [u64],
        kernels: &Kernels,
        telemetry: &Telemetry,
        sched: Option<&Scheduler>,
        max_workers: usize,
        bytes_counter: &AtomicU64,
    ) -> Result<(), StoreError> {
        let plan = self.plan_slot_batch(ext, ranges)?;
        if plan.pieces.is_empty() {
            return Ok(());
        }
        let mut slot_buf = AlignedSlotBuf::new_uninit(plan.required_buf_bytes);
        self.read_planned_slots(&plan, &mut slot_buf, telemetry, bytes_counter)?;

        let slot = plan.piece_slot_bytes;
        let p_limbs = plan.piece_limbs;
        let p_bytes = p_limbs * 8;
        let base_addr = slot_buf.ptr as usize;

        let mut monotonic_non_overlapping = true;
        if ranges.len() > 1 {
            let mut prev_end = 0usize;
            for r in ranges {
                let len_limbs = (r.piece_count as usize).saturating_mul(p_limbs);
                if r.host_limb_offset < prev_end {
                    monotonic_non_overlapping = false;
                    break;
                }
                prev_end = r.host_limb_offset.saturating_add(len_limbs);
            }
        }

        if let Some(sc) = sched.filter(|_| {
            monotonic_non_overlapping && max_workers > 1 && plan.pieces.len() >= 4
        }) {
            let dst_addr = dst_limbs.as_mut_ptr() as usize;
            let dst_len = dst_limbs.len();
            let err_flag = AtomicBool::new(false);
            let first_err: Mutex<Option<StoreError>> = Mutex::new(None);
            sc.par_for_max(plan.pieces.len(), 1, max_workers, |idx| {
                if err_flag.load(Ordering::Relaxed) {
                    return;
                }
                let pe = &plan.pieces[idx];
                let slot_mut = unsafe {
                    std::slice::from_raw_parts_mut((base_addr + pe.buf_byte_off) as *mut u8, slot)
                };
                if let Err(e) = self.scrub_or_repair_slot_in_place(
                    ext,
                    pe.piece_id,
                    slot_mut,
                    kernels,
                    telemetry,
                    bytes_counter,
                    false,
                ) {
                    err_flag.store(true, Ordering::Relaxed);
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    return;
                }
                let copy_limbs = dst_len.saturating_sub(pe.host_limb_offset).min(p_limbs);
                if copy_limbs > 0 {
                    unsafe {
                        let dst_slice = std::slice::from_raw_parts_mut(
                            (dst_addr as *mut u64).add(pe.host_limb_offset),
                            copy_limbs,
                        );
                        copy_le_bytes_to_u64(&slot_mut[..(copy_limbs * 8)], dst_slice);
                    }
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            return Ok(());
        }

        let raw_bytes = unsafe { slot_buf.as_import_slice_mut() };
        for pe in &plan.pieces {
            let slot_mut = &mut raw_bytes[pe.buf_byte_off..(pe.buf_byte_off + slot)];
            self.scrub_or_repair_slot_in_place(
                ext,
                pe.piece_id,
                slot_mut,
                kernels,
                telemetry,
                bytes_counter,
                false,
            )?;
            let copy_limbs = dst_limbs.len().saturating_sub(pe.host_limb_offset).min(p_limbs);
            if copy_limbs > 0 {
                copy_le_bytes_to_u64(
                    &slot_mut[..(copy_limbs * 8)],
                    &mut dst_limbs[pe.host_limb_offset..(pe.host_limb_offset + copy_limbs)],
                );
            }
            let _ = p_bytes;
        }
        Ok(())
    }
}

const MAX_COALESCE_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn push_coalesced_range(ranges: &mut Vec<ByteRange>, dev_off: u64, host_off: usize, len: usize) {
    if let Some(last) = ranges.last_mut()
        && last.device_offset + (last.len as u64) == dev_off
        && last.host_offset + last.len == host_off
        && last.len + len <= MAX_COALESCE_BYTES
    {
        last.len += len;
        return;
    }
    ranges.push(ByteRange {
        device_offset: dev_off,
        host_offset: host_off,
        len,
    });
}

#[inline]
unsafe fn copy_u64_to_le_bytes(src: &[u64], dst_bytes: *mut u8) {
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst_bytes, src.len() * 8);
    }
    #[cfg(not(target_endian = "little"))]
    unsafe {
        for (i, &w) in src.iter().enumerate() {
            std::ptr::copy_nonoverlapping(w.to_le_bytes().as_ptr(), dst_bytes.add(i * 8), 8);
        }
    }
}

#[inline]
fn copy_le_bytes_to_u64(src_bytes: &[u8], dst: &mut [u64]) {
    debug_assert_eq!(src_bytes.len(), dst.len() * 8);
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(
            src_bytes.as_ptr(),
            dst.as_mut_ptr() as *mut u8,
            src_bytes.len(),
        );
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (i, out) in dst.iter_mut().enumerate() {
            *out = u64::from_le_bytes(src_bytes[(i * 8)..((i + 1) * 8)].try_into().unwrap());
        }
    }
}

static LIVE_SLOT_BUFS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
type HostBufReleaseHook = Box<dyn Fn(usize, usize) -> bool + Send + Sync>;
static SLOT_RELEASE_HOOKS: Mutex<Vec<HostBufReleaseHook>> = Mutex::new(Vec::new());

/// Register a callback invoked synchronously right before an `AlignedSlotBuf` allocation is
/// returned to the allocator (`false` return removes a dropped device listener).
pub fn register_host_buf_release_hook(hook: HostBufReleaseHook) {
    if let Ok(mut g) = SLOT_RELEASE_HOOKS.lock() {
        g.push(hook);
    }
}

/// If `[span_addr .. span_addr + span_len)` lies inside a live `AlignedSlotBuf`, return its full
/// `(base_addr, byte_capacity)` so DMA backends can reuse a persistent host import.
pub fn lookup_registered_slot_buf(span_addr: usize, span_len: usize) -> Option<(usize, usize)> {
    let end = span_addr.checked_add(span_len)?;
    let g = LIVE_SLOT_BUFS.lock().ok()?;
    g.iter()
        .copied()
        .find(|&(base, cap)| span_addr >= base && end <= base.saturating_add(cap))
}

fn register_slot_buf_alloc(addr: usize, cap: usize) {
    if let Ok(mut g) = LIVE_SLOT_BUFS.lock() {
        g.push((addr, cap));
    }
}

fn unregister_slot_buf_alloc(addr: usize, cap: usize) {
    if let Ok(mut g) = LIVE_SLOT_BUFS.lock() {
        if let Some(pos) = g.iter().position(|&(b, c)| b == addr && c == cap) {
            g.swap_remove(pos);
        }
    }
    if let Ok(mut hooks) = SLOT_RELEASE_HOOKS.lock() {
        hooks.retain(|h| h(addr, cap));
    }
}

struct RawStageBuf {
    raw_ptr: *mut u8,
    raw_layout: std::alloc::Layout,
    ptr: *mut u8,
    alloc_len: usize,
    align: usize,
    arena_pin: Option<Arc<crate::arena::ArenaSet>>,
}

unsafe impl Send for RawStageBuf {}

impl RawStageBuf {
    #[inline]
    fn matches_arena(&self, cur: Option<&Arc<crate::arena::ArenaSet>>) -> bool {
        match (&self.arena_pin, cur) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl Drop for RawStageBuf {
    fn drop(&mut self) {
        if !self.raw_ptr.is_null() {
            unregister_slot_buf_alloc(self.ptr as usize, self.alloc_len);
            if let Some(nn) = std::ptr::NonNull::new(self.raw_ptr) {
                unsafe {
                    crate::arena::dealloc_transforms_pinned(
                        self.arena_pin.as_ref(),
                        nn,
                        self.raw_layout,
                    );
                }
            }
            self.raw_ptr = std::ptr::null_mut();
            self.ptr = std::ptr::null_mut();
        }
        // Drop the pin strictly AFTER deallocating from `TransformsAlloc`.
        self.arena_pin = None;
    }
}

const MAX_STAGE_POOL_ENTRIES: usize = 48;
const MAX_STAGE_POOL_BYTES: usize = 384 * 1024 * 1024;

/// Cross-thread pool of free `AlignedSlotBuf`s so buffers moved from worker/main threads to
/// `supi-loader` (`PreparedWriteJob`) and across OOC NTT sweeps (`PrimeSlotStage`) are reused in
/// place without OS page faults or evicting/re-importing `VK_EXT_external_memory_host` mappings.
static STAGE_BUF_POOL: Mutex<Vec<RawStageBuf>> = Mutex::new(Vec::new());
static STAGE_POOL_NON_EMPTY: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn stage_pool_has_entries() -> bool {
    STAGE_POOL_NON_EMPTY.load(Ordering::Relaxed)
}

thread_local! {
    static TLS_STAGE_BUF: std::cell::RefCell<Option<RawStageBuf>> =
        const { std::cell::RefCell::new(None) };
}

fn stage_pool_byte_cap(pin: Option<&Arc<crate::arena::ArenaSet>>) -> usize {
    match pin {
        Some(a) => (a.transforms_allocation_bytes() / 8).clamp(256 * 1024, MAX_STAGE_POOL_BYTES),
        None => MAX_STAGE_POOL_BYTES,
    }
}

/// Evict idle pooled buffers matching `cur_arena` when allocating a fresh `alloc_len` buffer
/// would otherwise keep idle pool + new allocation above `pool_cap` (preventing pool bloat across
/// sweep transitions with different buffer sizes).
fn evict_stage_pool_for_alloc(cur_arena: Option<&Arc<crate::arena::ArenaSet>>, alloc_len: usize) {
    let pool_cap = stage_pool_byte_cap(cur_arena);
    let target_rem = pool_cap.saturating_sub(alloc_len);
    let mut evicted: Vec<RawStageBuf> = Vec::new();
    if let Ok(mut pool) = STAGE_BUF_POOL.lock() {
        let mut same_bytes = 0usize;
        for item in pool.iter() {
            if item.matches_arena(cur_arena) {
                same_bytes = same_bytes.saturating_add(item.alloc_len);
            }
        }
        while same_bytes > target_rem {
            let Some(pos) = pool.iter().position(|it| it.matches_arena(cur_arena)) else {
                break;
            };
            let old = pool.remove(pos);
            same_bytes = same_bytes.saturating_sub(old.alloc_len);
            evicted.push(old);
        }
        STAGE_POOL_NON_EMPTY.store(!pool.is_empty(), Ordering::Relaxed);
    }
    drop(evicted);
}

/// Evict all idle pooled `AlignedSlotBuf`s belonging to `arena_ptr` back to `TransformsAlloc`
/// when an upcoming arena commit would otherwise cross the run's `soft_cap`. Must be called with
/// NO arena/region locks held.
pub fn evict_stage_pool_for_arena_ptr(arena_ptr: *const crate::arena::ArenaSet) {
    let mut tls_evicted: Option<RawStageBuf> = None;
    let _ = TLS_STAGE_BUF.try_with(|cell| {
        if let Ok(mut opt) = cell.try_borrow_mut()
            && opt
                .as_ref()
                .and_then(|b| b.arena_pin.as_ref())
                .is_some_and(|p| Arc::as_ptr(p) == arena_ptr)
        {
            tls_evicted = opt.take();
        }
    });
    drop(tls_evicted);
    let mut evicted: Vec<RawStageBuf> = Vec::new();
    if let Ok(mut pool) = STAGE_BUF_POOL.try_lock() {
        let mut i = 0usize;
        while i < pool.len() {
            let matches = pool[i]
                .arena_pin
                .as_ref()
                .is_some_and(|p| Arc::as_ptr(p) == arena_ptr);
            if matches {
                evicted.push(pool.swap_remove(i));
            } else {
                i += 1;
            }
        }
        STAGE_POOL_NON_EMPTY.store(!pool.is_empty(), Ordering::Relaxed);
    }
    drop(evicted);
}

/// Release any thread-local and arena-matching pooled `AlignedSlotBuf`s back to `TransformsAlloc`
/// before unbinding arenas.
pub fn clear_tls_stage_buf() {
    let mut dropped: Option<RawStageBuf> = None;
    let _ = TLS_STAGE_BUF.try_with(|cell| {
        dropped = cell.borrow_mut().take();
    });
    drop(dropped);

    let cur_arena = crate::arena::current_thread_arena_set();
    let mut evicted: Vec<RawStageBuf> = Vec::new();
    if let Ok(mut pool) = STAGE_BUF_POOL.lock() {
        let mut i = 0usize;
        while i < pool.len() {
            if pool[i].matches_arena(cur_arena.as_ref()) {
                evicted.push(pool.swap_remove(i));
            } else {
                i += 1;
            }
        }
        STAGE_POOL_NON_EMPTY.store(!pool.is_empty(), Ordering::Relaxed);
    }
    drop(evicted);
}

/// Length of a new slot buffer for `req_len` bytes, a multiple of 64 KiB. One of up to 16 MiB is
/// rounded up, to serve again for a number of about the same size: to a power of two, or, where the
/// arenas' cap is below 512 MiB, by no more than an eighth of what it holds.
fn slot_buf_len(req_len: usize, arenas_cap: u64) -> usize {
    if req_len > 16 * 1024 * 1024 {
        return req_len;
    }
    let whole = req_len.next_power_of_two();
    if arenas_cap == 0 || arenas_cap >= 512 * 1024 * 1024 {
        return whole;
    }
    req_len.next_multiple_of((whole / 16).max(HOST_IMPORT_ALIGN))
}

#[inline]
fn alloc_aligned_transforms_buf(
    alloc_len: usize,
    align: usize,
) -> (
    *mut u8,
    std::alloc::Layout,
    *mut u8,
    Option<Arc<crate::arena::ArenaSet>>,
) {
    let a = align.max(4096).next_power_of_two();
    let pad = a.saturating_sub(4096);
    let raw_size = alloc_len
        .checked_add(pad)
        .expect("AlignedSlotBuf size overflow")
        .div_ceil(4096)
        * 4096;
    let raw_layout =
        std::alloc::Layout::from_size_align(raw_size, 4096).expect("AlignedSlotBuf raw layout");
    let arena_pin = crate::arena::current_thread_arena_set();
    evict_stage_pool_for_alloc(arena_pin.as_ref(), alloc_len);
    let slice = std::alloc::Allocator::allocate(&crate::arena::TransformsAlloc, raw_layout)
        .unwrap_or_else(|_| std::alloc::handle_alloc_error(raw_layout));
    let raw_ptr = slice.as_ptr() as *mut u8;
    let aligned_addr = ((raw_ptr as usize) + (a - 1)) & !(a - 1);
    (raw_ptr, raw_layout, aligned_addr as *mut u8, arena_pin)
}

/// 64 KiB-aligned, 64 KiB-multiple host slot buffer backed by `TransformsAlloc` (Section 10),
/// suitable for zero-copy direct DMA (`OVERLAPPED` unbuffered SSD I/O and
/// `VK_EXT_external_memory_host` GPU transfer import).
pub struct AlignedSlotBuf {
    raw_ptr: *mut u8,
    raw_layout: std::alloc::Layout,
    ptr: *mut u8,
    alloc_len: usize,
    align: usize,
    len: usize,
    arena_pin: Option<Arc<crate::arena::ArenaSet>>,
    tracked: Option<Arc<(AtomicU64, AtomicU64)>>,
}

unsafe impl Send for AlignedSlotBuf {}
unsafe impl Sync for AlignedSlotBuf {}

impl AlignedSlotBuf {
    pub fn new_uninit(bytes: usize) -> Self {
        let req_len = bytes.max(HOST_IMPORT_ALIGN).div_ceil(HOST_IMPORT_ALIGN) * HOST_IMPORT_ALIGN;
        let max_reuse = req_len.max(4 * 1024 * 1024).saturating_mul(4);
        if req_len <= 128 * 1024 * 1024 {
            let reused = TLS_STAGE_BUF
                .try_with(|cell| {
                    let mut opt = cell.borrow_mut();
                    let arena_ok = opt.as_ref().is_some_and(|cur| match &cur.arena_pin {
                        Some(pin) => crate::arena::is_current_thread_arena(pin),
                        None => crate::arena::current_thread_arena_set().is_none(),
                    });
                    if arena_ok
                        && let Some(ref cur) = *opt
                        && cur.alloc_len >= req_len
                        && cur.alloc_len <= max_reuse
                        && cur.align >= HOST_IMPORT_ALIGN
                    {
                        let mut taken = opt.take().unwrap();
                        let res = (
                            taken.raw_ptr,
                            taken.raw_layout,
                            taken.ptr,
                            taken.alloc_len,
                            taken.align,
                            taken.arena_pin.take(),
                        );
                        taken.raw_ptr = std::ptr::null_mut();
                        taken.ptr = std::ptr::null_mut();
                        return Some(res);
                    }
                    None
                })
                .ok()
                .flatten()
                .or_else(|| {
                    let cur_arena = crate::arena::current_thread_arena_set();
                    let mut pool = STAGE_BUF_POOL.lock().ok()?;
                    let mut best: Option<(usize, usize)> = None;
                    for (idx, cur) in pool.iter().enumerate() {
                        if cur.matches_arena(cur_arena.as_ref())
                            && cur.alloc_len >= req_len
                            && cur.alloc_len <= max_reuse
                            && cur.align >= HOST_IMPORT_ALIGN
                            && best.is_none_or(|(_, blen)| cur.alloc_len < blen)
                        {
                            best = Some((idx, cur.alloc_len));
                        }
                    }
                    let (idx, _) = best?;
                    let mut taken = pool.swap_remove(idx);
                    STAGE_POOL_NON_EMPTY.store(!pool.is_empty(), Ordering::Relaxed);
                    let res = (
                        taken.raw_ptr,
                        taken.raw_layout,
                        taken.ptr,
                        taken.alloc_len,
                        taken.align,
                        taken.arena_pin.take(),
                    );
                    taken.raw_ptr = std::ptr::null_mut();
                    taken.ptr = std::ptr::null_mut();
                    Some(res)
                });
            if let Some((raw_ptr, raw_layout, ptr, alloc_len, align, arena_pin)) = reused {
                return Self {
                    raw_ptr,
                    raw_layout,
                    ptr,
                    alloc_len,
                    align,
                    len: bytes,
                    arena_pin,
                    tracked: None,
                };
            }
        }
        let alloc_len = slot_buf_len(req_len, crate::arena::active_arenas_cap_bytes());
        let (raw_ptr, raw_layout, ptr, arena_pin) =
            alloc_aligned_transforms_buf(alloc_len, HOST_IMPORT_ALIGN);
        register_slot_buf_alloc(ptr as usize, alloc_len);
        Self {
            raw_ptr,
            raw_layout,
            ptr,
            alloc_len,
            align: HOST_IMPORT_ALIGN,
            len: bytes,
            arena_pin,
            tracked: None,
        }
    }

    /// No buffer: it holds no memory until `ensure_capacity` asks for some.
    pub const fn none() -> Self {
        Self {
            raw_ptr: std::ptr::null_mut(),
            raw_layout: std::alloc::Layout::new::<u8>(),
            ptr: std::ptr::null_mut(),
            alloc_len: 0,
            align: HOST_IMPORT_ALIGN,
            len: 0,
            arena_pin: None,
            tracked: None,
        }
    }

    pub fn new_tracked(
        bytes: usize,
        align: usize,
        live_peak: Arc<(AtomicU64, AtomicU64)>,
    ) -> Self {
        let a = align.max(4096).next_power_of_two();
        let req_len = bytes.max(a).div_ceil(a) * a;
        let max_reuse = if req_len < 1024 * 1024 {
            req_len
        } else {
            req_len.saturating_add(req_len / 2)
        };
        let reused = {
            let cur_arena = crate::arena::current_thread_arena_set();
            STAGE_BUF_POOL.lock().ok().and_then(|mut pool| {
                let mut best: Option<(usize, usize)> = None;
                for (idx, cur) in pool.iter().enumerate() {
                    if cur.matches_arena(cur_arena.as_ref())
                        && cur.alloc_len >= req_len
                        && cur.alloc_len <= max_reuse
                        && cur.align >= a
                        && best.is_none_or(|(_, blen)| cur.alloc_len < blen)
                    {
                        best = Some((idx, cur.alloc_len));
                    }
                }
                let (idx, _) = best?;
                let mut taken = pool.swap_remove(idx);
                STAGE_POOL_NON_EMPTY.store(!pool.is_empty(), Ordering::Relaxed);
                let res = (
                    taken.raw_ptr,
                    taken.raw_layout,
                    taken.ptr,
                    taken.alloc_len,
                    taken.align,
                    taken.arena_pin.take(),
                );
                taken.raw_ptr = std::ptr::null_mut();
                taken.ptr = std::ptr::null_mut();
                Some(res)
            })
        };
        if let Some((raw_ptr, raw_layout, ptr, alloc_len, align_actual, arena_pin)) = reused {
            let prev = live_peak.0.fetch_add(alloc_len as u64, Ordering::Relaxed);
            live_peak
                .1
                .fetch_max(prev + (alloc_len as u64), Ordering::Relaxed);
            return Self {
                raw_ptr,
                raw_layout,
                ptr,
                alloc_len,
                align: align_actual,
                len: bytes,
                arena_pin,
                tracked: Some(live_peak),
            };
        }
        let alloc_len = req_len;
        let (raw_ptr, raw_layout, ptr, arena_pin) = alloc_aligned_transforms_buf(alloc_len, a);
        register_slot_buf_alloc(ptr as usize, alloc_len);
        let prev = live_peak.0.fetch_add(alloc_len as u64, Ordering::Relaxed);
        live_peak
            .1
            .fetch_max(prev + (alloc_len as u64), Ordering::Relaxed);
        Self {
            raw_ptr,
            raw_layout,
            ptr,
            alloc_len,
            align: a,
            len: bytes,
            arena_pin,
            tracked: Some(live_peak),
        }
    }

    pub fn ensure_capacity(&mut self, min_bytes: usize) {
        if self.alloc_len >= min_bytes {
            self.len = self.len.max(min_bytes);
            return;
        }
        let a = self.align.max(4096);
        let new_alloc = min_bytes.div_ceil(a) * a;
        let (new_raw_ptr, new_raw_lay, new_ptr, new_pin) =
            alloc_aligned_transforms_buf(new_alloc, a);
        register_slot_buf_alloc(new_ptr as usize, new_alloc);
        let old_raw_ptr = self.raw_ptr;
        let old_raw_lay = self.raw_layout;
        let old_ptr = self.ptr;
        let old_alloc = self.alloc_len;
        let old_pin = self.arena_pin.take();
        if let Some(ref tr) = self.tracked {
            tr.0.fetch_sub(old_alloc as u64, Ordering::Relaxed);
            let prev = tr.0.fetch_add(new_alloc as u64, Ordering::Relaxed);
            tr.1.fetch_max(prev + (new_alloc as u64), Ordering::Relaxed);
        }
        if !old_raw_ptr.is_null() {
            unregister_slot_buf_alloc(old_ptr as usize, old_alloc);
            if let Some(nn) = std::ptr::NonNull::new(old_raw_ptr) {
                unsafe {
                    crate::arena::dealloc_transforms_pinned(old_pin.as_ref(), nn, old_raw_lay);
                }
            }
        }
        drop(old_pin);
        self.raw_ptr = new_raw_ptr;
        self.raw_layout = new_raw_lay;
        self.ptr = new_ptr;
        self.alloc_len = new_alloc;
        self.arena_pin = new_pin;
        self.len = min_bytes;
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn byte_capacity(&self) -> usize {
        self.alloc_len
    }

    #[inline]
    pub fn used_len(&self) -> usize {
        self.len
    }

    #[inline]
    pub unsafe fn as_import_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.alloc_len) }
    }

    #[inline]
    pub unsafe fn as_import_slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.alloc_len) }
    }
}

impl Drop for AlignedSlotBuf {
    fn drop(&mut self) {
        if self.raw_ptr.is_null() {
            self.arena_pin = None;
            return;
        }
        let rp = self.raw_ptr;
        let rlay = self.raw_layout;
        let p = self.ptr;
        let alloc_len = self.alloc_len;
        let align = self.align;
        let pin = self.arena_pin.take();
        self.raw_ptr = std::ptr::null_mut();
        self.ptr = std::ptr::null_mut();
        if let Some(tr) = self.tracked.take() {
            tr.0.fetch_sub(alloc_len as u64, Ordering::Relaxed);
        }
        let pool_cap = stage_pool_byte_cap(pin.as_ref());
        let under_cap = pin
            .as_ref()
            .is_none_or(|a| !a.would_exceed_cap(alloc_len));
        if under_cap && alloc_len <= pool_cap {
            let candidate = RawStageBuf {
                raw_ptr: rp,
                raw_layout: rlay,
                ptr: p,
                alloc_len,
                align,
                arena_pin: pin,
            };
            let mut evicted: Vec<RawStageBuf> = Vec::new();
            if let Ok(mut pool) = STAGE_BUF_POOL.lock() {
                let mut same_count = 0usize;
                let mut same_bytes = 0usize;
                for item in pool.iter() {
                    if item.matches_arena(candidate.arena_pin.as_ref()) {
                        same_count += 1;
                        same_bytes = same_bytes.saturating_add(item.alloc_len);
                    }
                }
                pool.push(candidate);
                same_count += 1;
                same_bytes = same_bytes.saturating_add(alloc_len);
                while same_count > MAX_STAGE_POOL_ENTRIES || same_bytes > pool_cap {
                    let Some(pos) = pool.iter().position(|it| {
                        it.matches_arena(pool.last().unwrap().arena_pin.as_ref())
                    }) else {
                        break;
                    };
                    if pos + 1 == pool.len() {
                        break;
                    }
                    let old = pool.remove(pos);
                    same_count -= 1;
                    same_bytes = same_bytes.saturating_sub(old.alloc_len);
                    evicted.push(old);
                }
                STAGE_POOL_NON_EMPTY.store(!pool.is_empty(), Ordering::Relaxed);
            } else {
                evicted.push(candidate);
            }
            drop(evicted);
            return;
        }
        unregister_slot_buf_alloc(p as usize, alloc_len);
        if let Some(nn) = std::ptr::NonNull::new(rp) {
            unsafe {
                crate::arena::dealloc_transforms_pinned(pin.as_ref(), nn, rlay);
            }
        }
        drop(pin);
    }
}

/// Form stripes from rated members according to Section 10:
/// "A stripe takes the fastest members left, as many as give it the highest rate, and the larger
/// count where two counts tie. That rate is counted as the number of its members times the rate
/// of the slowest... Each member gives its stripe the same number of bytes, as many as the
/// smallest has, and what a larger member has beyond that is a member again."
pub fn form_stripes(
    members_with_rates: Vec<(Arc<dyn ExtentMember>, f64)>,
    piece_limbs: usize,
) -> Vec<ExtentDevice> {
    #[derive(Clone)]
    struct PoolItem {
        member: Arc<dyn ExtentMember>,
        rate: f64,
        rem_bytes: u64,
    }

    let min_useful = ((piece_limbs as u64) * 8 + 4096) * 2;
    let mut pool: Vec<PoolItem> = Vec::new();
    for (m, rate) in members_with_rates {
        let align = m.alignment().max(4096);
        let cap = (m.capacity() / align) * align;
        if cap >= min_useful {
            pool.push(PoolItem {
                member: m,
                rate: rate.max(1.0),
                rem_bytes: cap,
            });
        }
    }

    let mut devices = Vec::new();
    let mut stripe_id = 0usize;
    while !pool.is_empty() {
        // Sort fastest first, breaking ties by larger remaining capacity.
        pool.sort_by(|a, b| {
            b.rate
                .total_cmp(&a.rate)
                .then_with(|| b.rem_bytes.cmp(&a.rem_bytes))
        });

        let mut best_k = 1usize;
        let mut best_rate = pool[0].rate;
        for k in 2..=pool.len() {
            let cand_rate = (k as f64) * pool[k - 1].rate;
            if cand_rate + 1e-6 >= best_rate {
                best_rate = cand_rate;
                best_k = k;
            }
        }

        let max_align = pool[..best_k]
            .iter()
            .map(|it| it.member.alignment().max(4096))
            .max()
            .unwrap_or(4096);
        let raw_slot = (piece_limbs as u64) * 8 + 24;
        let slot_bytes = raw_slot.div_ceil(max_align) * max_align;

        let min_bytes = pool[..best_k]
            .iter()
            .map(|it| (it.rem_bytes / slot_bytes) * slot_bytes)
            .min()
            .unwrap_or(0);
        if min_bytes < min_useful || min_bytes < slot_bytes {
            pool.retain(|it| it.rem_bytes >= min_useful);
            if min_bytes < slot_bytes {
                break;
            }
            continue;
        }

        let mut slices = Vec::with_capacity(best_k);
        for item in &mut pool[..best_k] {
            slices.push((Arc::clone(&item.member), min_bytes));
            item.rem_bytes -= min_bytes;
        }
        pool.retain(|it| it.rem_bytes >= min_useful);

        let dev = ExtentDevice::new(
            format!("stripe-{stripe_id}"),
            slices,
            piece_limbs,
            best_rate,
        );
        if dev.capacity() > 0 {
            devices.push(dev);
            stripe_id += 1;
        }
    }

    // Rank extent devices by transfer rate beside sweep step descending.
    devices.sort_by(|a, b| b.beside_sweep_rate_bps.total_cmp(&a.beside_sweep_rate_bps));
    devices
}

/// The way a batch moves: out of the store into RAM, or back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    In,
    Out,
}

/// What the loader is handed, and takes in the order it was handed in.
enum LoaderJob {
    /// Work it does itself, while nothing else of its own moves.
    Whole(Box<dyn FnOnce() + Send>),
    /// A batch it only starts. Batches that move the same way are under way together, so the
    /// device always has the next one at hand; one that moves the other way starts when they are
    /// over, because a device that reads and writes at once is slower at both.
    Batch(Way, Arc<BatchState>, Box<dyn FnOnce() -> BatchStep + Send>),
}

/// How far a batch is that the loader was handed.
enum BatchStep {
    Handed,
    /// Under way, with the buffer it moves.
    Moving(PendingIo<'static>, SlotBatchPlan, AlignedSlotBuf),
    /// Under way, and a thread waits for the device.
    Awaited,
    Over(Result<(SlotBatchPlan, AlignedSlotBuf), StoreError>),
}

struct BatchState {
    step: Mutex<BatchStep>,
    changed: Condvar,
}

impl BatchState {
    fn set(&self, step: BatchStep) {
        *self.step.lock().unwrap() = step;
        self.changed.notify_all();
    }

    fn is_over(&self) -> bool {
        matches!(*self.step.lock().unwrap(), BatchStep::Over(_))
    }

    /// Wait until the batch is over. The first thread that comes waits for the device, any other
    /// for that thread.
    fn settle(&self) -> std::sync::MutexGuard<'_, BatchStep> {
        let mut step = self.step.lock().unwrap();
        loop {
            match std::mem::replace(&mut *step, BatchStep::Awaited) {
                BatchStep::Moving(wait, plan, buf) => {
                    drop(step);
                    let done = wait().map(|()| (plan, buf));
                    step = self.step.lock().unwrap();
                    *step = BatchStep::Over(done);
                    self.changed.notify_all();
                    return step;
                }
                over @ BatchStep::Over(_) => {
                    *step = over;
                    return step;
                }
                before => {
                    *step = before;
                    step = self.changed.wait(step).unwrap();
                }
            }
        }
    }
}

/// A batch handed to the loader. Dropping the handle waits for it.
pub struct BatchHandle<'a> {
    state: Arc<BatchState>,
    _lt: std::marker::PhantomData<&'a ()>,
}

impl BatchHandle<'_> {
    /// Wait until the batch is over; its plan and its buffer come back.
    pub fn wait(self) -> Result<(SlotBatchPlan, AlignedSlotBuf), StoreError> {
        let taken = std::mem::replace(
            &mut *self.state.settle(),
            BatchStep::Over(Err(StoreError::IoFailed)),
        );
        match taken {
            BatchStep::Over(done) => done,
            _ => unreachable!("a settled batch is over"),
        }
    }
}

impl Drop for BatchHandle<'_> {
    fn drop(&mut self) {
        drop(self.state.settle());
    }
}

/// The Store: ranked list of striped `ExtentDevice`s plus the single dedicated `Loader` thread
/// (`supi-loader`, Section 6 & Section 10).
pub struct Store {
    pub devices: Vec<ExtentDevice>,
    pub bytes_moved: AtomicU64,
    pub loader_batches: AtomicU64,
    tile_bytes: Arc<(AtomicU64, AtomicU64)>,
    parked_bytes: AtomicU64,
    parked_peak_bytes: AtomicU64,
    /// Bytes of the extents allocated now, and the most there were.
    held_bytes: AtomicU64,
    held_peak_bytes: AtomicU64,
    /// The request the store last had no room for, as (bytes asked for, bytes held then).
    refused: Mutex<Option<(u64, u64)>>,
    loader_queue: Arc<(Mutex<VecDeque<LoaderJob>>, Condvar, AtomicBool)>,
    loader_thread: Option<JoinHandle<()>>,
}

impl Store {
    pub fn new(devices: Vec<ExtentDevice>) -> Self {
        Self::new_with_placer(devices, None)
    }

    pub fn new_with_placer(
        devices: Vec<ExtentDevice>,
        placer: Option<&'static dyn crate::par::ThreadPlacer>,
    ) -> Self {
        let loader_queue: Arc<(Mutex<VecDeque<LoaderJob>>, Condvar, AtomicBool)> =
            Arc::new((Mutex::new(VecDeque::new()), Condvar::new(), AtomicBool::new(false)));

        let loader_thread = if !devices.is_empty() {
            let q = Arc::clone(&loader_queue);
            Some(
                thread::Builder::new()
                    .name("supi-loader".to_string())
                    .spawn(move || {
                        if let Some(p) = placer {
                            p.elevate_io_thread();
                        }
                        let mut under_way: Vec<Arc<BatchState>> = Vec::new();
                        let mut way = Way::In;
                        loop {
                            let job = {
                                let mut guard = q.0.lock().unwrap();
                                while guard.is_empty() && !q.2.load(Ordering::Acquire) {
                                    guard = q.1.wait(guard).unwrap();
                                }
                                if q.2.load(Ordering::Acquire) && guard.is_empty() {
                                    return;
                                }
                                guard.pop_front()
                            };
                            match job {
                                Some(LoaderJob::Batch(to, batch, start)) => {
                                    if to != way {
                                        under_way.drain(..).for_each(|b| drop(b.settle()));
                                        way = to;
                                    }
                                    under_way.retain(|b| !b.is_over());
                                    batch.set(start());
                                    under_way.push(batch);
                                }
                                Some(LoaderJob::Whole(f)) => {
                                    under_way.drain(..).for_each(|b| drop(b.settle()));
                                    f();
                                }
                                None => {}
                            }
                        }
                    })
                    .expect("spawn store loader thread"),
            )
        } else {
            None
        };

        Self {
            devices,
            bytes_moved: AtomicU64::new(0),
            loader_batches: AtomicU64::new(0),
            tile_bytes: Arc::new((AtomicU64::new(0), AtomicU64::new(0))),
            parked_bytes: AtomicU64::new(0),
            parked_peak_bytes: AtomicU64::new(0),
            held_bytes: AtomicU64::new(0),
            held_peak_bytes: AtomicU64::new(0),
            refused: Mutex::new(None),
            loader_queue,
            loader_thread,
        }
    }

    pub fn total_capacity(&self) -> u64 {
        self.devices.iter().map(|d| d.capacity()).sum()
    }

    pub fn expand_ssd_slices(&self, extra_bytes: u64) {
        for d in &self.devices {
            d.expand_ssd_slices(extra_bytes);
        }
    }

    pub fn total_bytes_moved(&self) -> u64 {
        self.bytes_moved.load(Ordering::Relaxed)
    }

    pub fn total_loader_batches(&self) -> u64 {
        self.loader_batches.load(Ordering::Relaxed)
    }

    pub fn tile_live_bytes(&self) -> u64 {
        self.tile_bytes.0.load(Ordering::Relaxed)
    }

    pub fn tile_peak_bytes(&self) -> u64 {
        self.tile_bytes.1.load(Ordering::Relaxed)
    }

    pub fn required_host_align(&self) -> usize {
        self.devices
            .iter()
            .map(|d| d.required_host_align())
            .max()
            .unwrap_or(4096)
    }

    pub fn upper_slot_buf_bytes(&self, num_pieces: usize) -> usize {
        self.devices
            .iter()
            .map(|d| d.upper_slot_buf_bytes(num_pieces))
            .max()
            .unwrap_or(4096)
    }

    pub fn alloc_tile_slot_buf(&self, bytes: usize) -> AlignedSlotBuf {
        AlignedSlotBuf::new_tracked(bytes, self.required_host_align(), Arc::clone(&self.tile_bytes))
    }

    pub fn note_parked_alloc(&self, bytes: u64) {
        let prev = self.parked_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.parked_peak_bytes
            .fetch_max(prev.saturating_add(bytes), Ordering::Relaxed);
    }

    pub fn note_parked_free(&self, bytes: u64) {
        self.parked_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub fn parked_live_bytes(&self) -> u64 {
        self.parked_bytes.load(Ordering::Relaxed)
    }

    pub fn parked_peak_bytes(&self) -> u64 {
        self.parked_peak_bytes.load(Ordering::Relaxed)
    }

    /// An extent of `payload_bytes` on the first extent device that has room for it. Where none
    /// has, the request is kept for the report that such a run ends with (`refusal`).
    pub fn allocate(&self, payload_bytes: u64) -> Result<ExtentHandle, StoreError> {
        let got = self.try_allocate(payload_bytes);
        if got.is_err() {
            let held = self.held_bytes.load(Ordering::Relaxed);
            *self.refused.lock().unwrap_or_else(|e| e.into_inner()) = Some((payload_bytes, held));
        }
        got
    }

    /// The same for a caller that goes on without the extent where there is no room for it.
    pub fn try_allocate(&self, payload_bytes: u64) -> Result<ExtentHandle, StoreError> {
        for (idx, dev) in self.devices.iter().enumerate() {
            if let Ok(h) = dev.allocate(idx, payload_bytes) {
                let now = self.held_bytes.fetch_add(h.payload_bytes, Ordering::Relaxed)
                    + h.payload_bytes;
                self.held_peak_bytes.fetch_max(now, Ordering::Relaxed);
                return Ok(h);
            }
        }
        Err(StoreError::OutOfSpace)
    }

    /// The bytes of extents that the store has room for.
    pub fn room_bytes(&self) -> u64 {
        self.devices
            .iter()
            .map(|d| d.capacity())
            .fold(0u64, u64::saturating_add)
    }

    /// The most the store held in extents, in bytes.
    pub fn held_peak_bytes(&self) -> u64 {
        self.held_peak_bytes.load(Ordering::Relaxed)
    }

    /// The request the store last had no room for, as (bytes asked for, bytes held then, bytes
    /// of room); `None` where it had room for every one.
    pub fn refusal(&self) -> Option<(u64, u64, u64)> {
        let last = *self.refused.lock().unwrap_or_else(|e| e.into_inner());
        last.map(|(asked, held)| (asked, held, self.room_bytes()))
    }

    pub fn free(&self, handle: ExtentHandle) {
        let _ = self
            .held_bytes
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(handle.payload_bytes))
            });
        if let Some(dev) = self.devices.get(handle.device_idx) {
            dev.free(handle);
        }
    }

    /// Reconfigure all extent devices' piece size to the planner-selected `store_piece_limbs`
    /// while zero extents are allocated (Section 10).
    pub fn reconfigure_piece_limbs(&mut self, piece_limbs: usize) -> bool {
        if piece_limbs == 0 {
            return false;
        }
        let mut all_ok = true;
        for dev in &mut self.devices {
            if !dev.reconfigure_piece_limbs(piece_limbs) {
                all_ok = false;
            }
        }
        all_ok
    }

    pub fn write_all(
        &self,
        handle: &ExtentHandle,
        limbs: &[u64],
        kernels: &Kernels,
    ) -> Result<(), StoreError> {
        let range = [ExtentRange {
            piece_start: 0,
            piece_count: handle.num_pieces,
            host_limb_offset: 0,
        }];
        self.devices[handle.device_idx].write_ranges(
            handle,
            &range,
            limbs,
            kernels,
            &self.bytes_moved,
        )
    }

    pub fn write_all_par(
        &self,
        handle: &ExtentHandle,
        limbs: &[u64],
        kernels: &Kernels,
        sched: &Scheduler,
        max_workers: usize,
    ) -> Result<(), StoreError> {
        let range = [ExtentRange {
            piece_start: 0,
            piece_count: handle.num_pieces,
            host_limb_offset: 0,
        }];
        self.devices[handle.device_idx].write_ranges_with_sched(
            handle,
            &range,
            limbs,
            kernels,
            Some(sched),
            max_workers,
            &self.bytes_moved,
        )
    }

    pub fn read_all(
        &self,
        handle: &ExtentHandle,
        dst_limbs: &mut [u64],
        kernels: &Kernels,
        telemetry: &Telemetry,
    ) -> Result<(), StoreError> {
        let range = [ExtentRange {
            piece_start: 0,
            piece_count: handle.num_pieces,
            host_limb_offset: 0,
        }];
        self.devices[handle.device_idx].read_ranges(
            handle,
            &range,
            dst_limbs,
            kernels,
            telemetry,
            &self.bytes_moved,
        )
    }

    pub fn read_all_par(
        &self,
        handle: &ExtentHandle,
        dst_limbs: &mut [u64],
        kernels: &Kernels,
        telemetry: &Telemetry,
        sched: &Scheduler,
        max_workers: usize,
    ) -> Result<(), StoreError> {
        let range = [ExtentRange {
            piece_start: 0,
            piece_count: handle.num_pieces,
            host_limb_offset: 0,
        }];
        self.devices[handle.device_idx].read_ranges_with_sched(
            handle,
            &range,
            dst_limbs,
            kernels,
            telemetry,
            Some(sched),
            max_workers,
            &self.bytes_moved,
        )
    }

    /// Submit an asynchronous batch transfer to the dedicated `Loader` thread while workers sweep
    /// or work on other numbers, returning a handle that waits until the transfer completes.
    pub fn submit_loader_batch<F, R>(&self, f: F) -> LoaderWaitHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.loader_batches.fetch_add(1, Ordering::Relaxed);
        let pair = Arc::new((Mutex::new(None::<R>), Condvar::new()));
        if self.loader_thread.is_none() {
            let r = f();
            *pair.0.lock().unwrap() = Some(r);
            return LoaderWaitHandle { pair };
        }
        let pair_cl = Arc::clone(&pair);
        {
            let mut guard = self.loader_queue.0.lock().unwrap();
            guard.push_back(LoaderJob::Whole(Box::new(move || {
                let res = f();
                let mut g = pair_cl.0.lock().unwrap();
                *g = Some(res);
                pair_cl.1.notify_one();
            })));
            self.loader_queue.1.notify_one();
        }
        LoaderWaitHandle { pair }
    }

    #[inline]
    pub fn has_loader(&self) -> bool {
        self.loader_thread.is_some()
    }

    /// Hand the loader a planned batch to read into `buf`.
    pub fn hand_read<'a>(
        &'a self,
        plan: SlotBatchPlan,
        mut buf: AlignedSlotBuf,
        telemetry: &'a Telemetry,
    ) -> BatchHandle<'a> {
        self.hand_batch(Way::In, move || {
            let dev = &self.devices[plan.extent.device_idx];
            let wait = dev.start_read(&plan, &mut buf, telemetry, &self.bytes_moved);
            BatchStep::Moving(unsafe { Self::outlives_batch(wait) }, plan, buf)
        })
    }

    /// Hand the loader a planned batch of checked slots in `buf` to write.
    pub fn hand_write<'a>(&'a self, plan: SlotBatchPlan, buf: AlignedSlotBuf) -> BatchHandle<'a> {
        self.hand_batch(Way::Out, move || {
            let dev = &self.devices[plan.extent.device_idx];
            let wait = dev.start_write(&plan, &buf, &self.bytes_moved);
            BatchStep::Moving(unsafe { Self::outlives_batch(wait) }, plan, buf)
        })
    }

    /// # Safety
    /// `wait` borrows the memory of a slot buffer, which stays where it is while the buffer itself
    /// is moved, and what the batch's handle borrows. `BatchStep::Moving` keeps the buffer until
    /// `wait` is done, and the handle does not end before.
    unsafe fn outlives_batch(wait: PendingIo<'_>) -> PendingIo<'static> {
        unsafe { std::mem::transmute::<PendingIo<'_>, PendingIo<'static>>(wait) }
    }

    fn hand_batch<'a>(
        &'a self,
        way: Way,
        start: impl FnOnce() -> BatchStep + Send + 'a,
    ) -> BatchHandle<'a> {
        self.loader_batches.fetch_add(1, Ordering::Relaxed);
        let state = Arc::new(BatchState {
            step: Mutex::new(BatchStep::Handed),
            changed: Condvar::new(),
        });
        let start: Box<dyn FnOnce() -> BatchStep + Send + 'a> = Box::new(start);
        // The handle waits for the batch before any `'a` borrow ends.
        let start: Box<dyn FnOnce() -> BatchStep + Send + 'static> =
            unsafe { std::mem::transmute(start) };
        if self.loader_thread.is_none() {
            state.set(start());
        } else {
            let mut queue = self.loader_queue.0.lock().unwrap();
            queue.push_back(LoaderJob::Batch(way, Arc::clone(&state), start));
            self.loader_queue.1.notify_one();
        }
        BatchHandle {
            state,
            _lt: std::marker::PhantomData,
        }
    }

    /// Submit a lifetime-scoped batch transfer to the `Loader` thread (`'a` borrows `&Store`,
    /// `&Telemetry`, etc.). The returned `LoaderScopedHandle<'a, R>` blocks in `Drop` if not yet
    /// awaited, guaranteeing the job completes before any `'a` borrow ends.
    pub fn submit_loader_scoped<'a, F, R>(&'a self, f: F) -> LoaderScopedHandle<'a, R>
    where
        F: FnOnce() -> R + Send + 'a,
        R: Send + 'static,
    {
        self.loader_batches.fetch_add(1, Ordering::Relaxed);
        let pair: Arc<(Mutex<Option<std::thread::Result<R>>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        if self.loader_thread.is_none() {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            *pair.0.lock().unwrap() = Some(r);
            return LoaderScopedHandle {
                pair,
                waited: false,
                _lt: std::marker::PhantomData,
            };
        }
        let pair_cl = Arc::clone(&pair);
        let job: Box<dyn FnOnce() + Send + 'a> = Box::new(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let mut g = pair_cl.0.lock().unwrap();
            *g = Some(res);
            pair_cl.1.notify_one();
        });
        let static_job: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(job) };
        {
            let mut guard = self.loader_queue.0.lock().unwrap();
            guard.push_back(LoaderJob::Whole(static_job));
            self.loader_queue.1.notify_one();
        }
        LoaderScopedHandle {
            pair,
            waited: false,
            _lt: std::marker::PhantomData,
        }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.loader_queue.2.store(true, Ordering::Release);
        self.loader_queue.1.notify_all();
        if let Some(h) = self.loader_thread.take() {
            let _ = h.join();
        }
        clear_tls_stage_buf();
    }
}

pub struct LoaderWaitHandle<R> {
    pair: Arc<(Mutex<Option<R>>, Condvar)>,
}

impl<R> LoaderWaitHandle<R> {
    pub fn wait(self) -> R {
        let mut g = self.pair.0.lock().unwrap();
        while g.is_none() {
            g = self.pair.1.wait(g).unwrap();
        }
        g.take().unwrap()
    }
}

pub struct LoaderScopedHandle<'a, R: Send + 'static> {
    pair: Arc<(Mutex<Option<std::thread::Result<R>>>, Condvar)>,
    waited: bool,
    _lt: std::marker::PhantomData<&'a ()>,
}

impl<'a, R: Send + 'static> LoaderScopedHandle<'a, R> {
    pub fn wait(mut self) -> R {
        self.waited = true;
        let mut g = self.pair.0.lock().unwrap();
        while g.is_none() {
            g = self.pair.1.wait(g).unwrap();
        }
        match g.take().unwrap() {
            Ok(v) => v,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
}

impl<R: Send + 'static> Drop for LoaderScopedHandle<'_, R> {
    fn drop(&mut self) {
        if !self.waited {
            let mut g = self.pair.0.lock().unwrap();
            while g.is_none() {
                g = self.pair.1.wait(g).unwrap();
            }
        }
    }
}

/// Work for the loader that many workers hand in, bounded by the bytes of memory it holds: a
/// worker waits until the loader has done enough of what was handed in before.
pub struct LoaderBacklog<'a> {
    store: &'a Store,
    room: u64,
    held: Arc<(Mutex<u64>, Condvar)>,
    handles: Mutex<Vec<LoaderScopedHandle<'a, Result<(), StoreError>>>>,
}

/// Bytes that one piece of a backlog's work holds until it is dropped.
struct HeldBytes(Arc<(Mutex<u64>, Condvar)>, u64);

impl Drop for HeldBytes {
    fn drop(&mut self) {
        *self.0.0.lock().unwrap_or_else(|e| e.into_inner()) -= self.1;
        self.0.1.notify_all();
    }
}

impl<'a> LoaderBacklog<'a> {
    pub fn new(store: &'a Store, room: u64) -> Self {
        Self {
            store,
            room,
            held: Arc::new((Mutex::new(0), Condvar::new())),
            handles: Mutex::new(Vec::new()),
        }
    }

    /// Hand in `job`, which holds `bytes` until it is done. Waits while these and what is held
    /// already would pass the room; work larger than the room goes in alone.
    pub fn submit<F>(&self, bytes: u64, job: F)
    where
        F: FnOnce() -> Result<(), StoreError> + Send + 'a,
    {
        {
            let (held, changed) = (&self.held.0, &self.held.1);
            let mut now = held.lock().unwrap();
            while *now > 0 && now.saturating_add(bytes) > self.room {
                now = changed.wait(now).unwrap();
            }
            *now += bytes;
        }
        let held = HeldBytes(Arc::clone(&self.held), bytes);
        let handle = self.store.submit_loader_scoped(move || {
            let done = job();
            drop(held);
            done
        });
        self.handles.lock().unwrap().push(handle);
    }

    /// Wait until all of it is done; the first error there was, if any.
    pub fn finish(self) -> Result<(), StoreError> {
        let handles = self.handles.into_inner().unwrap();
        handles.into_iter().fold(Ok(()), |done, h| done.and(h.wait()))
    }
}

// ============================================================================
// In-Memory Fault-Injecting TestMember for Gate 2 & Gate 3 (Section 15)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestFault {
    None,
    FailNextRead,
    FailNextWrite,
    DropNextWrite,
    MisplaceNextWrite(u64),
    Timeout,
    StopAnswering,
}

pub struct TestMember {
    id: String,
    kind: MemberKind,
    data: Mutex<Vec<u8>>,
    alloc: Mutex<MemberSpanAlloc>,
    fault: Mutex<TestFault>,
}

impl TestMember {
    pub fn new(id: impl Into<String>, kind: MemberKind, bytes: usize) -> Self {
        Self {
            id: id.into(),
            kind,
            data: Mutex::new(vec![0u8; bytes]),
            alloc: Mutex::new(MemberSpanAlloc::new()),
            fault: Mutex::new(TestFault::None),
        }
    }

    pub fn inject_fault(&self, f: TestFault) {
        *self.fault.lock().unwrap() = f;
    }

    pub fn live_allocated_bytes(&self) -> u64 {
        self.alloc.lock().unwrap().live_bytes()
    }

    pub fn corrupt_u64_at(&self, byte_offset: usize, xor_mask: u64) {
        let mut buf = self.data.lock().unwrap();
        if byte_offset + 8 <= buf.len() {
            let cur = u64::from_le_bytes(buf[byte_offset..(byte_offset + 8)].try_into().unwrap());
            buf[byte_offset..(byte_offset + 8)].copy_from_slice(&(cur ^ xor_mask).to_le_bytes());
        }
    }
}

impl ExtentMember for TestMember {
    fn id(&self) -> &str {
        &self.id
    }
    fn kind(&self) -> MemberKind {
        self.kind
    }
    fn alignment(&self) -> u64 {
        4096
    }
    fn capacity(&self) -> u64 {
        self.data.lock().unwrap().len() as u64
    }
    fn allocate(&self, bytes: u64) -> Result<u64, StoreError> {
        let cap = self.capacity();
        self.alloc.lock().unwrap().allocate(bytes, 4096, cap)
    }
    fn read(&self, ranges: &[ByteRange], host_buf: &mut [u8]) -> Result<(), StoreError> {
        {
            let mut flt = self.fault.lock().unwrap();
            match *flt {
                TestFault::StopAnswering | TestFault::Timeout => return Err(StoreError::DeviceLost),
                TestFault::FailNextRead => {
                    *flt = TestFault::None;
                    return Err(StoreError::IoFailed);
                }
                _ => {}
            }
        }
        let data = self.data.lock().unwrap();
        for r in ranges {
            let doff = r.device_offset as usize;
            if doff + r.len > data.len() || r.host_offset + r.len > host_buf.len() {
                return Err(StoreError::IoFailed);
            }
            host_buf[r.host_offset..(r.host_offset + r.len)]
                .copy_from_slice(&data[doff..(doff + r.len)]);
        }
        Ok(())
    }
    fn write(&self, ranges: &[ByteRange], host_buf: &[u8]) -> Result<(), StoreError> {
        let mut misplace = 0u64;
        {
            let mut flt = self.fault.lock().unwrap();
            match *flt {
                TestFault::StopAnswering | TestFault::Timeout => return Err(StoreError::DeviceLost),
                TestFault::FailNextWrite => {
                    *flt = TestFault::None;
                    return Err(StoreError::IoFailed);
                }
                TestFault::DropNextWrite => {
                    *flt = TestFault::None;
                    return Ok(());
                }
                TestFault::MisplaceNextWrite(delta) => {
                    *flt = TestFault::None;
                    misplace = delta;
                }
                TestFault::None | TestFault::FailNextRead => {}
            }
        }
        let mut data = self.data.lock().unwrap();
        for r in ranges {
            let doff =
                ((r.device_offset + misplace) as usize) % data.len().saturating_sub(r.len).max(1);
            if doff + r.len > data.len() || r.host_offset + r.len > host_buf.len() {
                return Err(StoreError::IoFailed);
            }
            data[doff..(doff + r.len)]
                .copy_from_slice(&host_buf[r.host_offset..(r.host_offset + r.len)]);
        }
        Ok(())
    }
    fn free(&self, device_offset: u64, bytes: u64) {
        self.alloc.lock().unwrap().free(device_offset, bytes, 4096);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where memory is short a slot buffer is hardly larger than what it is for. Elsewhere one of
    /// up to 16 MiB is a power of two, which serves again for more sizes.
    #[test]
    fn slot_buffers_waste_little_where_memory_is_short() {
        const MB: u64 = 1024 * 1024;
        for req in (1..=20 * 16usize).map(|i| i * HOST_IMPORT_ALIGN) {
            for cap in [33 * MB, 511 * MB, 512 * MB, 45_000 * MB, u64::MAX, 0] {
                let len = slot_buf_len(req, cap);
                assert!(len >= req && len.is_multiple_of(HOST_IMPORT_ALIGN), "{len} for {req}");
                if req > 16 << 20 {
                    assert_eq!(len, req);
                } else if cap == 0 || cap >= 512 * MB {
                    assert_eq!(len, req.next_power_of_two());
                } else {
                    assert!((len - req) * 8 <= req, "{len} for {req} under {cap}");
                }
            }
        }
    }

    /// Eight threads hand in more than the backlog has room for: what it holds stays within the
    /// room, except for work larger than the room, which goes in alone; every piece is done, and
    /// an error among them comes out at the end.
    #[test]
    fn loader_backlog_keeps_to_its_room() {
        const ROOM: u64 = 100;
        let members: Vec<(Arc<dyn ExtentMember>, f64)> =
            vec![(Arc::new(TestMember::new("m", MemberKind::Ssd, 1 << 20)), 1.0e9)];
        let store = Store::new(form_stripes(members, 512));
        for fails in [false, true] {
            let (done, most) = (AtomicU64::new(0), AtomicU64::new(0));
            let (done, most) = (&done, &most);
            let backlog = LoaderBacklog::new(&store, ROOM);
            thread::scope(|s| {
                for t in 0..8u64 {
                    let backlog = &backlog;
                    s.spawn(move || {
                        for i in 0..50u64 {
                            let bytes = if (t, i) == (3, 25) { 3 * ROOM } else { 10 + (t * 7 + i) % 41 };
                            let held = Arc::clone(&backlog.held);
                            backlog.submit(bytes, move || {
                                let now = *held.0.lock().unwrap();
                                if bytes > ROOM {
                                    assert_eq!(now, bytes, "other work beside the large piece");
                                } else {
                                    most.fetch_max(now, Ordering::Relaxed);
                                }
                                thread::yield_now();
                                done.fetch_add(1, Ordering::Relaxed);
                                if fails && (t, i) == (5, 10) {
                                    Err(StoreError::IoFailed)
                                } else {
                                    Ok(())
                                }
                            });
                        }
                    });
                }
            });
            let held = Arc::clone(&backlog.held);
            let end = backlog.finish();
            assert_eq!(end, if fails { Err(StoreError::IoFailed) } else { Ok(()) });
            assert_eq!(done.load(Ordering::Relaxed), 400);
            assert!((51..=ROOM).contains(&most.load(Ordering::Relaxed)));
            assert_eq!(*held.0.lock().unwrap(), 0);
        }
    }

    /// A member whose transfers happen when they are waited for, and which counts them.
    struct LateMember {
        inner: TestMember,
        /// Reads and writes under way, and how often one began while there were any of the other.
        under_way: [AtomicU64; 2],
        mixed: AtomicU64,
    }

    impl LateMember {
        fn begin(&self, way: usize) {
            self.under_way[way].fetch_add(1, Ordering::SeqCst);
            let other = self.under_way[1 - way].load(Ordering::SeqCst);
            self.mixed.fetch_add(other, Ordering::SeqCst);
        }
    }

    impl ExtentMember for LateMember {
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
            self.inner.capacity()
        }
        fn allocate(&self, bytes: u64) -> Result<u64, StoreError> {
            self.inner.allocate(bytes)
        }
        fn read(&self, ranges: &[ByteRange], host_buf: &mut [u8]) -> Result<(), StoreError> {
            self.inner.read(ranges, host_buf)
        }
        fn write(&self, ranges: &[ByteRange], host_buf: &[u8]) -> Result<(), StoreError> {
            self.inner.write(ranges, host_buf)
        }
        fn free(&self, device_offset: u64, bytes: u64) {
            self.inner.free(device_offset, bytes);
        }
        fn submit_read<'a>(
            &'a self,
            ranges: &[ByteRange],
            host_buf: &'a mut [u8],
        ) -> Result<PendingIo<'a>, StoreError> {
            self.begin(0);
            let ranges = ranges.to_vec();
            Ok(Box::new(move || {
                let done = self.inner.read(&ranges, host_buf);
                self.under_way[0].fetch_sub(1, Ordering::SeqCst);
                done
            }))
        }
        fn submit_write<'a>(
            &'a self,
            ranges: &[ByteRange],
            host_buf: &'a [u8],
        ) -> Result<PendingIo<'a>, StoreError> {
            self.begin(1);
            let ranges = ranges.to_vec();
            Ok(Box::new(move || {
                let done = self.inner.write(&ranges, host_buf);
                self.under_way[1].fetch_sub(1, Ordering::SeqCst);
                done
            }))
        }
    }

    /// The loader has batches that move the same way under way together, and starts one that moves
    /// the other way when they are over, so what is read right after it was handed over for
    /// writing is there. A handle that is dropped waits as well, and a transfer that fails is the
    /// error of its own batch alone.
    #[test]
    fn loader_overlaps_batches_that_move_the_same_way() {
        const BATCHES: u64 = 8;
        const PIECES: u64 = 4;
        let member = Arc::new(LateMember {
            inner: TestMember::new("late", MemberKind::Ssd, 1 << 20),
            under_way: [const { AtomicU64::new(0) }; 2],
            mixed: AtomicU64::new(0),
        });
        let as_member: Arc<dyn ExtentMember> = member.clone();
        let store = Store::new(form_stripes(vec![(as_member, 1.0e9)], 512));
        let telemetry = Telemetry::default();
        let ext = store.allocate(BATCHES * PIECES * 512 * 8).unwrap();
        let hand = |write: Option<u8>, b: u64| {
            let range = [ExtentRange {
                piece_start: b * PIECES,
                piece_count: PIECES,
                host_limb_offset: 0,
            }];
            let plan = store.devices[ext.device_idx].plan_slot_batch(&ext, &range).unwrap();
            let mut buf = AlignedSlotBuf::new_uninit(plan.required_buf_bytes);
            let Some(round) = write else {
                return store.hand_read(plan, buf, &telemetry);
            };
            unsafe { buf.as_import_slice_mut() }.fill(round * 16 + b as u8);
            store.hand_write(plan, buf)
        };
        let all_under_way = |way: usize| {
            let start = std::time::Instant::now();
            while member.under_way[way].load(Ordering::SeqCst) < BATCHES {
                assert!(start.elapsed().as_secs() < 30, "the batches wait for each other");
                thread::yield_now();
            }
        };
        for round in 1..=3u8 {
            let writes: Vec<_> = (0..BATCHES).map(|b| hand(Some(round), b)).collect();
            all_under_way(1);
            let reads: Vec<_> = (0..BATCHES).map(|b| hand(None, b)).collect();
            all_under_way(0);
            let fails = round == 2;
            if fails {
                member.inner.inject_fault(TestFault::FailNextRead);
            }
            for (b, read) in reads.into_iter().enumerate() {
                if fails && b == 0 {
                    assert_eq!(read.wait().err(), Some(StoreError::IoFailed));
                    continue;
                }
                let (plan, buf) = read.wait().unwrap();
                let bytes = unsafe { buf.as_import_slice() };
                for piece in &plan.pieces {
                    let slot = &bytes[piece.buf_byte_off..(piece.buf_byte_off + plan.piece_slot_bytes)];
                    assert!(slot.iter().all(|&x| x == round * 16 + b as u8), "batch {b}");
                }
            }
            drop(writes);
        }
        let dropped: Vec<_> = (0..BATCHES).map(|b| hand(Some(4), b)).collect();
        all_under_way(1);
        drop(dropped);
        for way in &member.under_way {
            assert_eq!(way.load(Ordering::SeqCst), 0);
        }
        assert_eq!(member.mixed.load(Ordering::SeqCst), 0, "reads and writes at once");
        store.free(ext);
    }
}
