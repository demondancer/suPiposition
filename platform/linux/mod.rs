//! Contract:
//! - Inputs: Linux sysfs/procfs topology (`/sys/devices/system/cpu`, `/proc/meminfo`), thread
//!   affinity requests (`sched_setaffinity`), huge-page `mmap` / `madvise` / `mlock` reservations,
//!   SSD paths (raw NVMe block devices or regular files), and output file paths.
//! - Outputs: Populated `Profile`, `LinuxThreadPlacer`, `LinuxRegionMapper`, direct-I/O async
//!   `LinuxSsdMember` (`O_DIRECT` + Linux kernel AIO with all batch ranges in flight at once,
//!   5 s kernel timeout, raw `BLKGETSIZE64` support, and on-demand file growth), and timed
//!   `LinuxOutputSinkFactory`, whose file holds no more digits unwritten than there is room for.
//! - Data format: Standard library + raw `libc` / Linux kernel syscall ABI with zero external crates.
//! - Work & bytes moved: Startup sysfs topology discovery; zero-copy direct NVMe/SSD transfers
//!   when 4096-aligned (aligned bounce buffer only for unaligned edges); digits copied once, by
//!   the workers, into buffers that a thread of the file writes directly, or into the file cache.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, FileTypeExt, OpenOptionsExt};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(not(unix))]
use crate::unix_stand_in::FileExt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use engine::OutputSinkFactory;
use engine::arena::{MappingReport, RegionMapper};
use engine::par::ThreadPlacer;
use engine::radix::DigitSink;
use engine::store::{ByteRange, ExtentMember, MemberKind, MemberSpanAlloc, StoreError};
use engine::tier::{CacheEntry, CoreThreads, DeviceEntry, Profile, RamNode};

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    fn mlock(addr: *const u8, len: usize) -> i32;
    fn munlock(addr: *const u8, len: usize) -> i32;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn syscall(num: i64, ...) -> i64;
    #[cfg(unix)]
    fn ioctl(fd: i32, request: usize, ...) -> i32;
    #[cfg(unix)]
    fn fstatfs(fd: i32, buf: *mut LinuxStatFs) -> i32;
    #[cfg(unix)]
    fn pwritev(fd: i32, iov: *const std::io::IoSlice<'_>, count: i32, offset: i64) -> isize;
    #[cfg(unix)]
    fn sync_file_range(fd: i32, offset: i64, nbytes: i64, flags: u32) -> i32;
}

#[cfg(unix)]
const SYNC_FILE_RANGE_WAIT_BEFORE: u32 = 1;
#[cfg(unix)]
const SYNC_FILE_RANGE_WRITE: u32 = 2;
#[cfg(unix)]
const SYNC_FILE_RANGE_WAIT_AFTER: u32 = 4;

/// `mbind` and Linux kernel AIO (`io_setup`/`io_destroy`/`io_submit`/`io_cancel`/`io_getevents`)
/// have no glibc wrapper; their syscall numbers follow the Linux kernel ABI table.
#[cfg(target_arch = "x86_64")]
const SYS_MBIND: i64 = 237;
#[cfg(not(target_arch = "x86_64"))]
const SYS_MBIND: i64 = 235;

#[cfg(all(unix, target_arch = "x86_64"))]
const SYS_IO_SETUP: i64 = 206;
#[cfg(all(unix, target_arch = "x86_64"))]
const SYS_IO_DESTROY: i64 = 207;
#[cfg(all(unix, target_arch = "x86_64"))]
const SYS_IO_GETEVENTS: i64 = 208;
#[cfg(all(unix, target_arch = "x86_64"))]
const SYS_IO_SUBMIT: i64 = 209;
#[cfg(all(unix, target_arch = "x86_64"))]
const SYS_IO_CANCEL: i64 = 210;

#[cfg(all(unix, not(target_arch = "x86_64")))]
const SYS_IO_SETUP: i64 = 0;
#[cfg(all(unix, not(target_arch = "x86_64")))]
const SYS_IO_DESTROY: i64 = 1;
#[cfg(all(unix, not(target_arch = "x86_64")))]
const SYS_IO_SUBMIT: i64 = 2;
#[cfg(all(unix, not(target_arch = "x86_64")))]
const SYS_IO_CANCEL: i64 = 3;
#[cfg(all(unix, not(target_arch = "x86_64")))]
const SYS_IO_GETEVENTS: i64 = 4;

#[cfg(all(unix, target_arch = "aarch64"))]
const O_DIRECT_FLAG: i32 = 0o200000;
#[cfg(all(unix, not(target_arch = "aarch64")))]
const O_DIRECT_FLAG: i32 = 0o40000;

#[cfg(unix)]
const BLKGETSIZE64: usize = 0x8008_1272;

#[cfg(unix)]
const IOCB_CMD_PREAD: u16 = 0;
#[cfg(unix)]
const IOCB_CMD_PWRITE: u16 = 1;

const SSD_IO_TIMEOUT_SECS: f64 = 5.0;
const OUTPUT_IO_TIMEOUT_SECS: u32 = 30;
const SSD_MAX_IRP_BYTES: usize = 8 * 1024 * 1024;
const RECORD_INIT_BYTES: u64 = 128 * 1024;
#[cfg(unix)]
const MAX_AIO_EVENTS: usize = 512;

#[cfg(unix)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinuxStatFs {
    f_type: i64,
    f_bsize: i64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [i32; 2],
    f_namelen: i64,
    f_frsize: i64,
    f_flags: i64,
    f_spare: [i64; 4],
}

#[cfg(unix)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoCb {
    aio_data: u64,
    aio_key: u32,
    aio_rw_flags: i32,
    aio_lio_opcode: u16,
    aio_reqprio: i16,
    aio_fildes: u32,
    aio_buf: u64,
    aio_nbytes: u64,
    aio_offset: i64,
    aio_reserved2: u64,
    aio_flags: u32,
    aio_resfd: u32,
}

#[cfg(unix)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoEvent {
    data: u64,
    obj: u64,
    res: i64,
    res2: i64,
}

#[cfg(unix)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

struct AlignedBounce {
    ptr: *mut u8,
    layout: Layout,
}

// The memory belongs to the buffer alone.
unsafe impl Send for AlignedBounce {}

impl AlignedBounce {
    #[allow(dead_code)]
    fn new(bytes: usize) -> Option<Self> {
        let aligned = bytes.div_ceil(4096).max(1) * 4096;
        let layout = Layout::from_size_align(aligned, 4096).ok()?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr, layout })
        }
    }
}

impl Drop for AlignedBounce {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

#[cfg(unix)]
fn aio_setup_ctx(nr_events: usize) -> u64 {
    let mut ctx: u64 = 0;
    let rc = unsafe { syscall(SYS_IO_SETUP, nr_events as u32, &mut ctx as *mut u64) };
    if rc == 0 { ctx } else { 0 }
}

#[cfg(unix)]
fn aio_destroy_ctx(ctx: u64) {
    if ctx != 0 {
        unsafe {
            let _ = syscall(SYS_IO_DESTROY, ctx);
        }
    }
}

/// Contexts of the kernel's asynchronous I/O that are in no use. Every transfer on a drive has one
/// to itself until it is done, so that a thread can make another beside one that is pending: while
/// a checkpoint is read back, the numbers to compare it with come from the same drive.
#[cfg(unix)]
#[derive(Default)]
struct AioContexts(Mutex<Vec<u64>>);

#[cfg(unix)]
impl AioContexts {
    /// A context for one transfer, or `None` where the kernel has none to give.
    fn take(&self) -> Option<AioLease<'_>> {
        let idle = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let ctx = idle.unwrap_or_else(|| aio_setup_ctx(MAX_AIO_EVENTS));
        (ctx != 0).then_some(AioLease { of: self, ctx })
    }
}

#[cfg(unix)]
impl Drop for AioContexts {
    fn drop(&mut self) {
        for &ctx in self.0.get_mut().unwrap_or_else(|e| e.into_inner()).iter() {
            aio_destroy_ctx(ctx);
        }
    }
}

/// The context of one transfer, which goes back when the transfer is done.
#[cfg(unix)]
struct AioLease<'a> {
    of: &'a AioContexts,
    ctx: u64,
}

#[cfg(unix)]
impl AioLease<'_> {
    /// Keeps the context of a transfer that was given up from every other: the events of the
    /// requests that the drive still has would come to the one that had it next.
    fn give_up(&mut self) {
        self.ctx = 0;
    }
}

#[cfg(unix)]
impl Drop for AioLease<'_> {
    fn drop(&mut self) {
        if self.ctx != 0 {
            self.of.0.lock().unwrap_or_else(|e| e.into_inner()).push(self.ctx);
        }
    }
}

/// The time until `deadline`, or none once it has passed.
#[cfg(unix)]
fn remaining_timespec(deadline: std::time::Instant) -> Timespec {
    let rem = deadline.saturating_duration_since(std::time::Instant::now());
    Timespec {
        tv_sec: rem.as_secs() as i64,
        tv_nsec: rem.subsec_nanos() as i64,
    }
}

const MPOL_PREFERRED: usize = 1;

/// The system's own number of each memory node of the profile, in the profile's order.
static MEMORY_NODE_IDS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();

/// Asks for the pages of `[ptr, ptr + len)` to be taken from the memory node the profile lists
/// at `node_index`, whichever thread touches them first; where that node is full the kernel
/// takes them elsewhere. A system with one node, or one that did not name its nodes, is left to
/// the thread that touches a page first.
fn prefer_node(ptr: *mut u8, len: usize, node_index: usize) {
    let Some(ids) = MEMORY_NODE_IDS.get() else {
        return;
    };
    if ids.len() < 2 {
        return;
    }
    let Some(&node) = ids.get(node_index) else {
        return;
    };
    if node >= (1 << 16) {
        return;
    }
    let words = (node / 64) as usize + 1;
    let mut mask = vec![0u64; words];
    mask[(node / 64) as usize] = 1u64 << (node % 64);
    unsafe {
        // (the kernel reads one bit fewer than the count it is given)
        let _ = syscall(
            SYS_MBIND,
            ptr as usize,
            len,
            MPOL_PREFERRED,
            mask.as_ptr() as usize,
            words * 64 + 1,
            0usize,
        );
    }
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_NORESERVE: i32 = 0x4000;
const MAP_HUGETLB: i32 = 0x40000;
const MADV_HUGEPAGE: i32 = 14;
const MADV_NOHUGEPAGE: i32 = 15;
/// What the kernel backs at once where it uses a huge page.
const HUGE_PAGE: usize = 2 * 1024 * 1024;
const MADV_DONTNEED: i32 = 4;

pub fn detect_host_profile(vram: Vec<DeviceEntry>, ssd: Vec<DeviceEntry>) -> Profile {
    // What the system itself says of the threads this process may use, of every cache and the
    // threads that share it, and of its memory nodes (`sysfs`). The figures further down are
    // only for a system that does not say.
    if let Some((mut profile, node_ids)) = crate::sysfs::profile_and_nodes_from_reader(&|path| {
        std::fs::read_to_string(Path::new("/").join(path)).ok()
    }) {
        let _ = MEMORY_NODE_IDS.set(node_ids);
        profile.vram = vram;
        profile.ssd = ssd;
        return profile;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);
    let mut avail_ram = 4 * 1024 * 1024 * 1024u64;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        avail_ram = kb * 1024;
                    }
                }
            }
        }
    }
    let mut core_map = Vec::new();
    let mut l1 = Vec::new();
    let mut l2 = Vec::new();
    let mut all_t = Vec::new();
    for t in 0..threads {
        all_t.push(t);
        core_map.push(CoreThreads {
            core_id: t,
            threads: vec![t],
        });
        l1.push(CacheEntry {
            size: 48 * 1024,
            threads: vec![t],
        });
        l2.push(CacheEntry {
            size: 1024 * 1024,
            threads: vec![t],
        });
    }
    let l3 = vec![CacheEntry {
        size: 32 * 1024 * 1024,
        threads: all_t.clone(),
    }];
    let ram = vec![RamNode {
        size: avail_ram,
        threads: all_t,
    }];
    Profile {
        cores: threads,
        threads,
        core_map,
        l1,
        l2,
        l3,
        ram,
        vram,
        ssd,
        os_places_threads: false,
    }
}

pub struct LinuxThreadPlacer;
impl ThreadPlacer for LinuxThreadPlacer {
    fn place_current_thread(&self, hw_thread: u64, os_places_threads: bool) {
        // A mask as long as the thread's number needs: systems number their threads well
        // past 1024.
        if os_places_threads || hw_thread >= (1 << 22) {
            return;
        }
        let words = ((hw_thread / 64) as usize + 1).max(16);
        let mut mask = vec![0u64; words];
        mask[(hw_thread / 64) as usize] = 1u64 << (hw_thread % 64);
        unsafe {
            let _ = sched_setaffinity(0, words * 8, mask.as_ptr());
        }
    }
}

static HUGETLB_FAIL_FLOOR: AtomicUsize = AtomicUsize::new(usize::MAX);
static PIN_REFUSED_STATE: AtomicBool = AtomicBool::new(false);
static PIN_USED_STATE: AtomicBool = AtomicBool::new(false);

pub struct LinuxRegionMapper;
impl RegionMapper for LinuxRegionMapper {
    fn reserve_region(
        &self,
        bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        if bytes == 0 {
            return None;
        }
        let len = bytes.div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
        if len >= 16 * 1024 * 1024 && len < HUGETLB_FAIL_FLOOR.load(Ordering::Relaxed) {
            unsafe {
                let p_huge = mmap(
                    null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB,
                    -1,
                    0,
                );
                if (p_huge as isize) != -1 && !p_huge.is_null() {
                    let mut rep = MappingReport::default();
                    rep.huge_pages_used = true;
                    // Pages of the reserved pool come and go two megabytes at a time, and the
                    // arenas give back in pages of four kilobytes: this backing stays.
                    rep.backing_fixed = true;
                    prefer_node(p_huge, len, numa_node);
                    return Some((p_huge, len, rep));
                }
                HUGETLB_FAIL_FLOOR.fetch_min(len, Ordering::Relaxed);
            }
        }
        self.reserve_decommittable_region(bytes, numa_node)
    }

    fn reserve_bounded_large_region(
        &self,
        max_bytes: usize,
        min_bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        const LP: usize = 2 * 1024 * 1024;
        if max_bytes < 16 * 1024 * 1024 || min_bytes > max_bytes {
            return None;
        }
        let min_aligned = min_bytes.max(16 * 1024 * 1024).div_ceil(LP) * LP;
        let fail_floor = HUGETLB_FAIL_FLOOR.load(Ordering::Relaxed);
        let mut want = (max_bytes / LP) * LP;
        if fail_floor != usize::MAX {
            want = want.min(fail_floor.saturating_sub(LP));
        }
        for _ in 0..6 {
            if want < min_aligned || want == 0 {
                break;
            }
            unsafe {
                let p_huge = mmap(
                    null_mut(),
                    want,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB,
                    -1,
                    0,
                );
                if (p_huge as isize) != -1 && !p_huge.is_null() {
                    let rep = MappingReport {
                        huge_pages_used: true,
                        backing_fixed: true,
                        ..MappingReport::default()
                    };
                    prefer_node(p_huge, want, numa_node);
                    return Some((p_huge, want, rep));
                }
            }
            HUGETLB_FAIL_FLOOR.fetch_min(want, Ordering::Relaxed);
            let next = (((want / 4) * 3) / LP) * LP;
            if next >= want {
                break;
            }
            want = next;
        }
        None
    }

    /// The same mapping: any whole huge pages of it can be unmapped on their own, which is what
    /// `release_pieces` does where a mapper does not say otherwise.
    fn reserve_large_region_in_pieces(
        &self,
        max_bytes: usize,
        min_bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        let (base, len, mut rep) =
            self.reserve_bounded_large_region(max_bytes, min_bytes, numa_node)?;
        rep.piece_bytes = 2 * 1024 * 1024;
        Some((base, len, rep))
    }

    fn reserve_decommittable_region(
        &self,
        bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        if bytes == 0 {
            return None;
        }
        let len = bytes.div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
        let mut rep = MappingReport::default();
        unsafe {
            // (address space alone, of which the arenas ask for several times what they will
            // back: the system is told not to set memory aside for it)
            let p = mmap(
                null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                -1,
                0,
            );
            if (p as isize) == -1 || p.is_null() {
                return None;
            }
            prefer_node(p, len, numa_node);
            if madvise(p, len, MADV_HUGEPAGE) == 0 {
                // (huge pages on request: the system takes them back like any others, so the
                // backing is not fixed and `decommit_range` returns it)
                rep.huge_pages_used = true;
            } else {
                rep.huge_pages_refused = true;
            }
            Some((p, len, rep))
        }
    }

    fn commit_range(
        &self,
        ptr: *mut u8,
        len: usize,
        numa_node: usize,
    ) -> Result<MappingReport, ()> {
        let mut rep = MappingReport::default();
        // (pinning takes the pages at once, by this thread: the node is named first)
        prefer_node(ptr, len, numa_node);
        if PIN_REFUSED_STATE.load(Ordering::Relaxed) {
            rep.pin_refused = true;
        } else {
            unsafe {
                if mlock(ptr, len) == 0 {
                    PIN_USED_STATE.store(true, Ordering::Relaxed);
                    rep.pinned_used = true;
                } else {
                    PIN_REFUSED_STATE.store(true, Ordering::Relaxed);
                    rep.pin_refused = true;
                }
            }
        }
        Ok(rep)
    }

    /// The first touch of a page in these regions brings a huge page, wherever the mapping spans
    /// a whole one. The advice against that for the ends of the range, whose huge pages reach
    /// beyond it, keeps the kernel to the pages that are touched there. What lies between them
    /// may have been an end before, and takes huge pages again.
    fn commit_range_exactly(
        &self,
        ptr: *mut u8,
        len: usize,
        numa_node: usize,
    ) -> Result<MappingReport, ()> {
        let (start, end) = (ptr as usize, ptr as usize + len);
        // The huge pages that lie in the range whole, if there are any.
        let first = start.next_multiple_of(HUGE_PAGE).min(end);
        let last = (end / HUGE_PAGE * HUGE_PAGE).max(first);
        for (from, to, advice) in [
            (start, first, MADV_NOHUGEPAGE),
            (first, last, MADV_HUGEPAGE),
            (last, end, MADV_NOHUGEPAGE),
        ] {
            if from < to {
                unsafe {
                    let _ = madvise(from as *mut u8, to - from, advice);
                }
            }
        }
        self.commit_range(ptr, len, numa_node)
    }

    /// Gives the pages back and keeps the range: the next touch finds fresh pages. Pinned pages
    /// are let go first, which the kernel asks for. Without this the memory the engine counts as
    /// returned would stay resident, and a job held to a memory limit would pass it.
    unsafe fn decommit_range(&self, ptr: *mut u8, len: usize) {
        if !ptr.is_null() && len > 0 {
            unsafe {
                if PIN_USED_STATE.load(Ordering::Relaxed) {
                    let _ = munlock(ptr, len);
                }
                let _ = madvise(ptr, len, MADV_DONTNEED);
            }
        }
    }

    unsafe fn release_region(&self, base: *mut u8, reserved_len: usize) {
        if !base.is_null() && reserved_len > 0 {
            unsafe {
                let _ = munmap(base, reserved_len);
            }
        }
    }
}

pub static LINUX_THREAD_PLACER: LinuxThreadPlacer = LinuxThreadPlacer;
pub static LINUX_REGION_MAPPER: LinuxRegionMapper = LinuxRegionMapper;

pub struct LinuxSsdMember {
    id: String,
    file: File,
    cap_bytes: u64,
    allocated_len: AtomicU64,
    grow_mu: Mutex<()>,
    direct_io: bool,
    is_raw_device: bool,
    #[cfg(unix)]
    aio: AioContexts,
    alloc: Mutex<MemberSpanAlloc>,
}

impl LinuxSsdMember {
    #[cfg(unix)]
    fn query_free_bytes(file: &File) -> Option<u64> {
        let mut st = LinuxStatFs::default();
        let rc = unsafe { fstatfs(file.as_raw_fd(), &mut st as *mut LinuxStatFs) };
        if rc == 0 {
            let bsize = (st.f_frsize.max(st.f_bsize)).max(1) as u64;
            Some(st.f_bavail.saturating_mul(bsize))
        } else {
            None
        }
    }

    fn ensure_file_len(&self, required_end: u64) -> Result<(), StoreError> {
        if self.is_raw_device || required_end <= self.allocated_len.load(Ordering::Acquire) {
            return Ok(());
        }
        if required_end > self.cap_bytes {
            return Err(StoreError::IoFailed);
        }
        let _g = self.grow_mu.lock().unwrap();
        let cur = self.allocated_len.load(Ordering::Relaxed);
        if required_end <= cur {
            return Ok(());
        }
        let aligned = required_end.div_ceil(4096) * 4096;
        let next = aligned.min(self.cap_bytes);
        self.file.set_len(next).map_err(|_| StoreError::DeviceLost)?;
        self.allocated_len.store(next, Ordering::Release);
        Ok(())
    }

    pub fn open(
        path: &Path,
        reserve_override: Option<u64>,
    ) -> Result<(DeviceEntry, Arc<dyn ExtentMember>), String> {
        #[cfg(unix)]
        let is_raw = std::fs::metadata(path)
            .map(|m| m.file_type().is_block_device())
            .unwrap_or(false);
        #[cfg(not(unix))]
        let is_raw = false;

        let (f, direct_io) = {
            #[cfg(unix)]
            {
                let mut direct_opts = OpenOptions::new();
                direct_opts
                    .read(true)
                    .write(true)
                    .create(!is_raw)
                    .truncate(false)
                    .custom_flags(O_DIRECT_FLAG);
                match direct_opts.open(path) {
                    Ok(f) => (f, true),
                    Err(_) => {
                        let f = OpenOptions::new()
                            .read(true)
                            .write(true)
                            .create(!is_raw)
                            .truncate(false)
                            .open(path)
                            .map_err(|e| format!("Failed to open SSD '{}': {e}", path.display()))?;
                        (f, false)
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(!is_raw)
                    .truncate(false)
                    .open(path)
                    .map_err(|e| format!("Failed to open SSD '{}': {e}", path.display()))?;
                (f, false)
            }
        };

        let (cap, allocated_len) = if is_raw {
            #[cfg(unix)]
            let dev_bytes = {
                let mut sz: u64 = 0;
                let rc = unsafe { ioctl(f.as_raw_fd(), BLKGETSIZE64, &mut sz as *mut u64) };
                if rc != 0 || sz == 0 {
                    return Err(format!(
                        "Failed to query raw block device size via BLKGETSIZE64 for '{}'",
                        path.display()
                    ));
                }
                sz
            };
            #[cfg(not(unix))]
            let dev_bytes = 0u64;
            let req = reserve_override.map_or(dev_bytes, |r| r.min(dev_bytes));
            let cap = (req / 4096) * 4096;
            if cap == 0 {
                return Err(format!(
                    "Raw NVMe device '{}' has 0 usable aligned bytes",
                    path.display()
                ));
            }
            (cap, cap)
        } else {
            let cur = f.metadata().map_or(0, |m| m.len());
            if let Some(req) = reserve_override {
                let cap = (req / 4096) * 4096;
                if cap == 0 {
                    return Err(format!(
                        "SSD path '{}' has 0 usable aligned bytes",
                        path.display()
                    ));
                }
                if cur < cap {
                    f.set_len(cap)
                        .map_err(|e| format!("Failed to size SSD '{}': {e}", path.display()))?;
                }
                (cap, cur.max(cap))
            } else {
                // Report available volume space to the planner, but initially preallocate only
                // the record header region and grow on demand to what the run requires (Section 6).
                #[cfg(unix)]
                let avail = Self::query_free_bytes(&f).unwrap_or(256 * 1024 * 1024);
                #[cfg(not(unix))]
                let avail = 256 * 1024 * 1024u64;
                let cap = (cur
                    .saturating_add(avail.saturating_sub(512 * 1024 * 1024))
                    .max(cur)
                    / 4096)
                    * 4096;
                if cap == 0 {
                    return Err(format!(
                        "SSD path '{}' has 0 usable aligned bytes",
                        path.display()
                    ));
                }
                let init_len = cur.max(RECORD_INIT_BYTES.min(cap));
                if cur < init_len {
                    f.set_len(init_len)
                        .map_err(|e| format!("Failed to initialize SSD '{}': {e}", path.display()))?;
                }
                (cap, init_len)
            }
        };

        let id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("ssd")
            .to_string();
        let entry = DeviceEntry {
            id: id.clone(),
            size: cap,
            align: 4096,
        };
        Ok((
            entry,
            Arc::new(Self {
                id,
                file: f,
                cap_bytes: cap,
                allocated_len: AtomicU64::new(allocated_len),
                grow_mu: Mutex::new(()),
                direct_io,
                is_raw_device: is_raw,
                #[cfg(unix)]
                aio: AioContexts::default(),
                alloc: Mutex::new(MemberSpanAlloc::new()),
            }),
        ))
    }

    #[cfg(unix)]
    fn submit_aio_async<'a>(
        &'a self,
        is_write: bool,
        ranges: &[ByteRange],
        host_ptr: *mut u8,
        host_len: usize,
    ) -> Result<Option<engine::store::PendingIo<'a>>, StoreError> {
        let Some(mut lease) = self.aio.take() else {
            return Ok(None);
        };
        let ctx = lease.ctx;
        let fd = self.file.as_raw_fd() as u32;
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_secs_f64(SSD_IO_TIMEOUT_SECS);
        let io_err = if is_write {
            StoreError::DeviceLost
        } else {
            StoreError::IoFailed
        };

        struct SubOp {
            dev_off: u64,
            host_off: usize,
            len: usize,
            io_len: usize,
            bounce: Option<AlignedBounce>,
        }

        let mut ops: Vec<SubOp> = Vec::with_capacity(ranges.len());
        for r in ranges {
            if r.len == 0 {
                continue;
            }
            if r.device_offset
                .checked_add(r.len as u64)
                .is_none_or(|end| end > self.cap_bytes)
                || r.host_offset
                    .checked_add(r.len)
                    .is_none_or(|end| end > host_len)
            {
                return Err(StoreError::IoFailed);
            }
            if self.direct_io && (r.device_offset & 4095) != 0 {
                return Err(StoreError::IoFailed);
            }
            let mut sub_off = 0usize;
            while sub_off < r.len {
                let sub_len = (r.len - sub_off).min(SSD_MAX_IRP_BYTES);
                let dev_off = r.device_offset + (sub_off as u64);
                let host_off = r.host_offset + sub_off;
                let ptr = unsafe { host_ptr.add(host_off) };
                let aligned = ((ptr as usize) & 4095) == 0
                    && (sub_len & 4095) == 0
                    && (dev_off & 4095) == 0;
                let (io_len, bounce) = if !self.direct_io || aligned {
                    (sub_len, None)
                } else {
                    let al_len = sub_len.div_ceil(4096) * 4096;
                    let Some(b) = AlignedBounce::new(al_len) else {
                        return Err(StoreError::IoFailed);
                    };
                    if is_write {
                        unsafe {
                            std::ptr::copy_nonoverlapping(ptr as *const u8, b.ptr, sub_len);
                        }
                    }
                    (al_len, Some(b))
                };
                ops.push(SubOp {
                    dev_off,
                    host_off,
                    len: sub_len,
                    io_len,
                    bounce,
                });
                sub_off += sub_len;
            }
        }
        if ops.is_empty() {
            return Ok(Some(Box::new(|| Ok(()))));
        }

        // Submit the first wave (up to MAX_AIO_EVENTS) immediately so multiple SSD members in a
        // stripe overlap in-flight kernel AIO on the single Loader thread (Section 10).
        fn submit_wave(
            lease: &mut AioLease<'_>,
            fd: u32,
            host_ptr: *mut u8,
            is_write: bool,
            io_err: StoreError,
            wave: &[SubOp],
            cbs: &mut Vec<IoCb>,
        ) -> Result<bool, StoreError> {
            let ctx = lease.ctx;
            let n = wave.len();
            cbs.clear();
            cbs.reserve(n);
            for (i, op) in wave.iter().enumerate() {
                let buf_ptr = match &op.bounce {
                    Some(b) => b.ptr as u64,
                    None => unsafe { host_ptr.add(op.host_off) as u64 },
                };
                cbs.push(IoCb {
                    aio_data: i as u64,
                    aio_lio_opcode: if is_write {
                        IOCB_CMD_PWRITE
                    } else {
                        IOCB_CMD_PREAD
                    },
                    aio_fildes: fd,
                    aio_buf: buf_ptr,
                    aio_nbytes: op.io_len as u64,
                    aio_offset: op.dev_off as i64,
                    ..IoCb::default()
                });
            }
            let mut cb_ptrs: Vec<*mut IoCb> = cbs.iter_mut().map(|c| c as *mut IoCb).collect();
            let mut submitted = 0usize;
            while submitted < n {
                let rc = unsafe {
                    syscall(
                        SYS_IO_SUBMIT,
                        ctx,
                        (n - submitted) as i64,
                        cb_ptrs.as_mut_ptr().add(submitted),
                    )
                };
                if rc <= 0 {
                    let mut dummy = IoEvent::default();
                    for cb in cbs.iter_mut().take(submitted) {
                        let _ = unsafe { syscall(SYS_IO_CANCEL, ctx, cb as *mut IoCb, &mut dummy) };
                    }
                    if submitted == 0 {
                        return Ok(false);
                    }
                    lease.give_up();
                    return Err(io_err);
                }
                submitted += rc as usize;
            }
            Ok(true)
        }

        let first_end = MAX_AIO_EVENTS.min(ops.len());
        let mut first_cbs: Vec<IoCb> = Vec::with_capacity(first_end);
        match submit_wave(
            &mut lease,
            fd,
            host_ptr,
            is_write,
            io_err,
            &ops[..first_end],
            &mut first_cbs,
        ) {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(e) => {
                std::mem::forget(ops);
                return Err(e);
            }
        }

        let host_addr = host_ptr as usize;
        Ok(Some(Box::new(move || {
            let mut lease = lease;
            let mut ops = ops;
            let host_ptr = host_addr as *mut u8;
            let mut events = vec![IoEvent::default(); MAX_AIO_EVENTS];
            let mut cursor = 0usize;
            let mut wave_end = first_end;
            let mut cbs = first_cbs;

            loop {
                let wave = &ops[cursor..wave_end];
                let n = wave.len();
                let mut done_mask = vec![false; n];
                let mut completed = 0usize;
                let mut first_err: Option<StoreError> = None;
                while completed < n {
                    // (What has come by the deadline counts, however late it is asked for.)
                    let mut ts = remaining_timespec(deadline);
                    let got = unsafe {
                        syscall(
                            SYS_IO_GETEVENTS,
                            ctx,
                            1i64,
                            (n - completed) as i64,
                            events.as_mut_ptr(),
                            &mut ts as *mut Timespec,
                        )
                    };
                    if got < 0
                        && std::io::Error::last_os_error().kind()
                            == std::io::ErrorKind::Interrupted
                    {
                        continue;
                    }
                    if got <= 0 {
                        let mut dummy = IoEvent::default();
                        for (i, cb) in cbs.iter_mut().enumerate() {
                            if !done_mask[i] {
                                let _ = unsafe {
                                    syscall(SYS_IO_CANCEL, ctx, cb as *mut IoCb, &mut dummy)
                                };
                            }
                        }
                        // The drive may still write to the buffers of what it has not answered.
                        lease.give_up();
                        std::mem::forget(std::mem::take(&mut ops));
                        return Err(if got < 0 { io_err } else { StoreError::DeviceLost });
                    }
                    for ev in &events[..(got as usize)] {
                        let idx = ev.data as usize;
                        if idx < n && !done_mask[idx] {
                            done_mask[idx] = true;
                            completed += 1;
                            let op = &wave[idx];
                            if ev.res < 0 || (ev.res as usize) < op.len {
                                first_err.get_or_insert(io_err);
                            } else if !is_write
                                && let Some(b) = &op.bounce
                            {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        b.ptr,
                                        host_ptr.add(op.host_off),
                                        op.len,
                                    );
                                }
                            }
                        }
                    }
                }
                if let Some(e) = first_err {
                    return Err(e);
                }
                cursor = wave_end;
                if cursor >= ops.len() {
                    break;
                }
                wave_end = (cursor + MAX_AIO_EVENTS).min(ops.len());
                match submit_wave(
                    &mut lease,
                    fd,
                    host_ptr,
                    is_write,
                    io_err,
                    &ops[cursor..wave_end],
                    &mut cbs,
                ) {
                    Ok(true) => {}
                    Ok(false) => return Err(io_err),
                    Err(e) => {
                        std::mem::forget(std::mem::take(&mut ops));
                        return Err(e);
                    }
                }
            }
            Ok(())
        })))
    }

    #[cfg(unix)]
    fn submit_aio_batch(
        &self,
        is_write: bool,
        ranges: &[ByteRange],
        host_ptr: *mut u8,
        host_len: usize,
    ) -> Result<bool, StoreError> {
        match self.submit_aio_async(is_write, ranges, host_ptr, host_len)? {
            Some(waiter) => {
                waiter()?;
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

impl ExtentMember for LinuxSsdMember {
    fn id(&self) -> &str {
        &self.id
    }
    fn kind(&self) -> MemberKind {
        MemberKind::Ssd
    }
    fn alignment(&self) -> u64 {
        4096
    }
    fn capacity(&self) -> u64 {
        self.cap_bytes
    }
    fn allocate(&self, bytes: u64) -> Result<u64, StoreError> {
        let off = self
            .alloc
            .lock()
            .unwrap()
            .allocate(bytes, 4096, self.cap_bytes)?;
        self.ensure_file_len(off.saturating_add(bytes))?;
        Ok(off)
    }
    fn read(&self, ranges: &[ByteRange], host_buf: &mut [u8]) -> Result<(), StoreError> {
        if ranges.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        if self.submit_aio_batch(false, ranges, host_buf.as_mut_ptr(), host_buf.len())? {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        for r in ranges {
            if r.len == 0 {
                continue;
            }
            if r.device_offset
                .checked_add(r.len as u64)
                .is_none_or(|end| end > self.cap_bytes)
                || r.host_offset
                    .checked_add(r.len)
                    .is_none_or(|end| end > host_buf.len())
            {
                return Err(StoreError::IoFailed);
            }
            let dst = &mut host_buf[r.host_offset..(r.host_offset + r.len)];
            let aligned = !self.direct_io
                || (((dst.as_ptr() as usize) & 4095) == 0
                    && (r.len & 4095) == 0
                    && (r.device_offset & 4095) == 0);
            if aligned {
                self.file
                    .read_exact_at(dst, r.device_offset)
                    .map_err(|_| StoreError::IoFailed)?;
            } else {
                let al_len = r.len.div_ceil(4096) * 4096;
                let b = AlignedBounce::new(al_len).ok_or(StoreError::IoFailed)?;
                let b_slice = unsafe { std::slice::from_raw_parts_mut(b.ptr, al_len) };
                self.file
                    .read_exact_at(b_slice, r.device_offset)
                    .map_err(|_| StoreError::IoFailed)?;
                dst.copy_from_slice(&b_slice[..r.len]);
            }
            if t0.elapsed().as_secs_f64() > SSD_IO_TIMEOUT_SECS {
                return Err(StoreError::DeviceLost);
            }
        }
        Ok(())
    }
    fn write(&self, ranges: &[ByteRange], host_buf: &[u8]) -> Result<(), StoreError> {
        if ranges.is_empty() {
            return Ok(());
        }
        let max_end = ranges
            .iter()
            .filter(|r| r.len > 0)
            .map(|r| r.device_offset.saturating_add(r.len as u64))
            .max()
            .unwrap_or(0);
        self.ensure_file_len(max_end)?;
        #[cfg(unix)]
        if self.submit_aio_batch(true, ranges, host_buf.as_ptr() as *mut u8, host_buf.len())? {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        for r in ranges {
            if r.len == 0 {
                continue;
            }
            if r.device_offset
                .checked_add(r.len as u64)
                .is_none_or(|end| end > self.cap_bytes)
                || r.host_offset
                    .checked_add(r.len)
                    .is_none_or(|end| end > host_buf.len())
            {
                return Err(StoreError::IoFailed);
            }
            let src = &host_buf[r.host_offset..(r.host_offset + r.len)];
            let aligned = !self.direct_io
                || (((src.as_ptr() as usize) & 4095) == 0
                    && (r.len & 4095) == 0
                    && (r.device_offset & 4095) == 0);
            if aligned {
                self.file
                    .write_all_at(src, r.device_offset)
                    .map_err(|_| StoreError::DeviceLost)?;
            } else {
                let al_len = r.len.div_ceil(4096) * 4096;
                let b = AlignedBounce::new(al_len).ok_or(StoreError::IoFailed)?;
                let b_slice = unsafe { std::slice::from_raw_parts_mut(b.ptr, al_len) };
                b_slice[..r.len].copy_from_slice(src);
                self.file
                    .write_all_at(b_slice, r.device_offset)
                    .map_err(|_| StoreError::DeviceLost)?;
            }
            if t0.elapsed().as_secs_f64() > SSD_IO_TIMEOUT_SECS {
                return Err(StoreError::DeviceLost);
            }
        }
        Ok(())
    }
    fn submit_read<'a>(
        &'a self,
        ranges: &[ByteRange],
        host_buf: &'a mut [u8],
    ) -> Result<engine::store::PendingIo<'a>, StoreError> {
        if ranges.is_empty() {
            return Ok(Box::new(|| Ok(())));
        }
        #[cfg(unix)]
        if let Some(waiter) =
            self.submit_aio_async(false, ranges, host_buf.as_mut_ptr(), host_buf.len())?
        {
            return Ok(waiter);
        }
        self.read(ranges, host_buf)?;
        Ok(Box::new(|| Ok(())))
    }
    fn submit_write<'a>(
        &'a self,
        ranges: &[ByteRange],
        host_buf: &'a [u8],
    ) -> Result<engine::store::PendingIo<'a>, StoreError> {
        if ranges.is_empty() {
            return Ok(Box::new(|| Ok(())));
        }
        let max_end = ranges
            .iter()
            .filter(|r| r.len > 0)
            .map(|r| r.device_offset.saturating_add(r.len as u64))
            .max()
            .unwrap_or(0);
        self.ensure_file_len(max_end)?;
        #[cfg(unix)]
        if let Some(waiter) =
            self.submit_aio_async(true, ranges, host_buf.as_ptr() as *mut u8, host_buf.len())?
        {
            return Ok(waiter);
        }
        self.write(ranges, host_buf)?;
        Ok(Box::new(|| Ok(())))
    }
    fn free(&self, device_offset: u64, bytes: u64) {
        self.alloc.lock().unwrap().free(device_offset, bytes, 4096);
    }
}

/// The digit file is written in blocks of this size, at multiples of it in the file and in
/// memory, as direct transfers require.
const DIGIT_BLOCK: usize = 4096;
/// A call to the file takes no further buffer once it has this many bytes, or this many buffers.
const DIGIT_BATCH_BYTES: u64 = 8 * 1024 * 1024;
const DIGIT_BATCH_BUFFERS: usize = 1024;

#[derive(Clone, Copy)]
#[repr(C, align(4096))]
struct DigitBlock([u8; DIGIT_BLOCK]);

/// The bytes of whole blocks.
fn bytes_of(blocks: &[DigitBlock]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(blocks.as_ptr().cast(), size_of_val(blocks)) }
}

/// The digit file of a run. A worker copies its digits into buffers and goes on with the
/// conversion, while a thread of the file's own writes them past the kernel's cache. Workers that
/// wrote into that cache would stand waiting for one another, because the kernel lets one thread
/// at a time do so. More writers than one would wait as well: a scheduler that gives the threads
/// turns at the drive keeps it idle between them.
///
/// Where direct transfers do not pay, one copy into the cache is better than two: the workers put
/// their digits there themselves, and the writer waits until the kernel has them on the disk.
struct LinuxDigitSink(Arc<DigitFile>);

struct DigitFile {
    /// The file through the kernel's cache.
    cached: File,
    /// The file for direct transfers, where they pay.
    direct: Option<File>,
    full_size: u64,
    /// Seconds in which the writer has to get something done, and as many for each MiB under way.
    patience: u32,
    state: Mutex<DigitState>,
    /// Signaled when there is something to do for the writer.
    work: Condvar,
    /// Signaled whenever the writer has done something.
    done: Condvar,
}

#[derive(Default)]
struct DigitState {
    /// Digits that wait for the writer, by their offset in the file.
    queue: BTreeMap<u64, Waiting>,
    /// The part of the file that the writer is at.
    under_way: Range<u64>,
    /// Bytes of the digits that are being copied, wait, or are under way, and the most there may
    /// be (one chunk alone may be larger).
    held: usize,
    room: usize,
    /// Blocks that a chunk covers only in part, until the writer gets them, by their offset in the
    /// file.
    parts: BTreeMap<u64, PartBlock>,
    /// The file was given digits after it was last flushed.
    dirty: bool,
    /// The writer is to flush the file.
    flush: bool,
    closing: bool,
    /// How many times the writer has done something.
    finished: u64,
    /// Whole-block buffers kept for reuse so workers do not fault fresh pages on every chunk.
    spare: Vec<Vec<DigitBlock>>,
    spare_bytes: usize,
    /// The error that has stopped the writing.
    failed: Option<String>,
}

struct Waiting {
    bytes: usize,
    /// The whole blocks that they are, or nothing when the kernel has them in its cache.
    blocks: Vec<DigitBlock>,
}

/// A block of the file that a chunk covers only in part.
struct PartBlock {
    block: Vec<DigitBlock>,
    /// Which of its bytes have come.
    come: Vec<bool>,
}

type DigitGuard<'a> = MutexGuard<'a, DigitState>;

impl DigitState {
    /// Drops spare buffers until `held + spare_bytes <= room`, or all of them when `all` is set.
    fn trim_spare(&mut self, all: bool) {
        while let Some(v) = self.spare.last() {
            if !all && self.held + self.spare_bytes <= self.room {
                break;
            }
            self.spare_bytes -= v.capacity() * DIGIT_BLOCK;
            self.spare.pop();
        }
    }

    /// Takes a recycled buffer whose capacity fits `blocks` without holding more than twice what
    /// is asked for.
    fn take_spare(&mut self, blocks: usize) -> Option<Vec<DigitBlock>> {
        let limit = blocks.saturating_mul(2);
        let idx = self
            .spare
            .iter()
            .enumerate()
            .filter(|(_, v)| v.capacity() >= blocks && v.capacity() <= limit)
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i)?;
        let mut v = self.spare.swap_remove(idx);
        self.spare_bytes -= v.capacity() * DIGIT_BLOCK;
        v.clear();
        Some(v)
    }

    /// Keeps finished multi-block buffers for reuse while `held + spare_bytes <= room`.
    fn keep_spare(&mut self, batch: Vec<Vec<DigitBlock>>) {
        for mut v in batch {
            let cap_bytes = v.capacity() * DIGIT_BLOCK;
            if v.capacity() > 1 && self.held + self.spare_bytes + cap_bytes <= self.room {
                v.clear();
                self.spare_bytes += cap_bytes;
                self.spare.push(v);
            }
        }
    }

    /// Takes the first digits that wait, with those that follow them in the file.
    fn next_batch(&mut self) -> Option<Vec<Vec<DigitBlock>>> {
        let start = *self.queue.first_key_value()?.0;
        let mut end = start;
        let mut batch = Vec::new();
        while end - start < DIGIT_BATCH_BYTES
            && batch.len() < DIGIT_BATCH_BUFFERS
            && let Some(digits) = self.queue.remove(&end)
        {
            end += digits.bytes as u64;
            batch.push(digits.blocks);
        }
        self.under_way = start..end;
        Some(batch)
    }

    /// Whether digits that were given before are still on their way to a part of the file.
    fn on_the_way_to(&self, part: &Range<u64>) -> bool {
        let meets = |at: u64, end: u64| at < part.end && part.start < end;
        // (Those that wait have no byte in common, so the last to begin is the last to end.)
        let last = self.queue.range(..part.end).next_back();
        meets(self.under_way.start, self.under_way.end)
            || last.is_some_and(|(&at, digits)| meets(at, at + digits.bytes as u64))
    }
}

impl DigitFile {
    /// The state, unless an error has stopped the writing.
    fn state(&self) -> Result<DigitGuard<'_>, String> {
        Self::unless_failed(self.state.lock().unwrap())
    }

    fn unless_failed(st: DigitGuard<'_>) -> Result<DigitGuard<'_>, String> {
        match st.failed.clone() {
            Some(e) => Err(e),
            None => Ok(st),
        }
    }

    /// Waits until the writer has done something. A drive that lets it do nothing for too long is
    /// given up. The time is counted in turns of a second, so that it does not run out while the
    /// whole program is stopped.
    fn wait<'a>(&'a self, mut st: DigitGuard<'a>) -> Result<DigitGuard<'a>, String> {
        let before = st.finished;
        let mut seconds = 0;
        loop {
            let nothing = |st: &mut DigitState| st.finished == before && st.failed.is_none();
            let (next, turn) =
                self.done.wait_timeout_while(st, Duration::from_secs(1), nothing).unwrap();
            st = next;
            if !turn.timed_out() {
                return Self::unless_failed(st);
            }
            seconds += 1;
            let mib_under_way = (st.under_way.end - st.under_way.start) >> 20;
            if seconds >= u64::from(self.patience) * (1 + mib_under_way) {
                let e = format!("Output file operation timed out after {seconds}s");
                st.failed = Some(e.clone());
                return Err(e);
            }
        }
    }

    /// Waits until there is room for the digits of a part of the file, and until none that were
    /// given before are on their way to it. More digits than there is room for go alone.
    fn make_way(&self, part: &Range<u64>) -> Result<DigitGuard<'_>, String> {
        let len = (part.end - part.start) as usize;
        let mut st = self.state()?;
        while st.held > 0 && (st.held + len > st.room || st.on_the_way_to(part)) {
            st = self.wait(st)?;
        }
        Ok(st)
    }

    /// Copies whole blocks and leaves them to the writer.
    fn pass_on(&self, offset: u64, blocks: &[[u8; DIGIT_BLOCK]]) -> Result<(), String> {
        let part = offset..(offset + size_of_val(blocks) as u64);
        let mut st = self.make_way(&part)?;
        st.held += size_of_val(blocks);
        st.dirty = true;
        st.parts.retain(|at, _| !part.contains(at));
        let reused = st.take_spare(blocks.len());
        st.trim_spare(false);
        drop(st);
        let mut copy = reused.unwrap_or_else(|| Vec::<DigitBlock>::with_capacity(blocks.len()));
        // (The digits come from any address, so they are copied as bytes.)
        unsafe {
            let (from, to) = (blocks.as_ptr(), copy.as_mut_ptr().cast());
            std::ptr::copy_nonoverlapping::<[u8; DIGIT_BLOCK]>(from, to, blocks.len());
            copy.set_len(blocks.len());
        }
        let digits = Waiting { bytes: size_of_val(blocks), blocks: copy };
        self.state.lock().unwrap().queue.insert(offset, digits);
        self.work.notify_one();
        Ok(())
    }

    /// Puts digits into the kernel's cache. The workers take turns at it by holding the state: at
    /// the kernel's own lock those that wait would take the processors' time. A file with more
    /// digits than there is room for starts on its way to the disk at once, and the writer waits
    /// for that.
    fn pass_through_cache(&self, offset: u64, digits: &[u8]) -> Result<(), String> {
        let bytes = digits.len();
        let part = offset..(offset + bytes as u64);
        let mut st = self.make_way(&part)?;
        self.write_cached(offset, digits).inspect_err(|e| st.failed = Some(e.clone()))?;
        st.dirty = true;
        if self.full_size <= st.room as u64 {
            return Ok(());
        }
        st.held += bytes;
        st.trim_spare(false);
        drop(st);
        let started = self.write_out(&part, false);
        let digits = Waiting { bytes, blocks: Vec::new() };
        self.state.lock().unwrap().queue.insert(offset, digits);
        self.work.notify_one();
        started
    }

    /// Keeps digits of a block that has others as well, and leaves it to the writer when all of
    /// them have come.
    fn keep(&self, offset: u64, digits: &[u8]) -> Result<(), String> {
        if digits.is_empty() {
            return Ok(());
        }
        let into = (offset % DIGIT_BLOCK as u64) as usize;
        let first = offset - into as u64;
        let mut st = self.state()?;
        st.dirty = true;
        let part = st.parts.entry(first).or_insert_with(|| PartBlock {
            block: vec![DigitBlock([0; DIGIT_BLOCK])],
            come: vec![false; DIGIT_BLOCK],
        });
        part.block[0].0[into..(into + digits.len())].copy_from_slice(digits);
        part.come[into..(into + digits.len())].fill(true);
        let whole =
            |st: &DigitState| st.parts.get(&first).is_some_and(|part| !part.come.contains(&false));
        if !whole(&st) {
            return Ok(());
        }
        // The block stays where it is until there is room for it: some of its digits may be
        // written again meanwhile, and whoever comes first then takes it from there.
        drop(st);
        let mut st = self.make_way(&(first..(first + DIGIT_BLOCK as u64)))?;
        if whole(&st)
            && let Some(part) = st.parts.remove(&first)
        {
            st.held += DIGIT_BLOCK;
            st.trim_spare(false);
            st.queue.insert(first, Waiting { bytes: DIGIT_BLOCK, blocks: part.block });
            self.work.notify_one();
        }
        Ok(())
    }

    /// What the writer does until the file is closed.
    fn write_what_comes(&self) {
        let mut st = self.state.lock().unwrap();
        loop {
            if st.failed.is_some() {
                st.queue.clear();
                st.trim_spare(true);
                st.flush = false;
                self.done.notify_all();
            }
            let result = if let Some(batch) = st.next_batch() {
                let part = st.under_way.clone();
                drop(st);
                let result = self.put(&part, &batch);
                st = self.state.lock().unwrap();
                st.held -= (part.end - part.start) as usize;
                st.under_way = 0..0;
                if result.is_ok() {
                    st.keep_spare(batch);
                }
                result
            } else if st.flush {
                let parts = std::mem::take(&mut st.parts);
                drop(st);
                let result = self.finish(parts);
                st = self.state.lock().unwrap();
                st.trim_spare(true);
                st.flush = false;
                result
            } else if st.closing {
                return;
            } else {
                st = self.work.wait(st).unwrap();
                continue;
            };
            if let Err(e) = result {
                st.failed.get_or_insert(e);
            }
            st.finished += 1;
            self.done.notify_all();
        }
    }

    /// Brings a part of the file to the disk. Blocks that the file system does not take directly
    /// go through the kernel's cache, and some it puts there without a word, as ext4 does those of
    /// encrypted files. So the wait comes after every way: a job held to a memory limit pays for
    /// the pages of that cache until they are written.
    fn put(&self, part: &Range<u64>, batch: &[Vec<DigitBlock>]) -> Result<(), String> {
        if let Some(direct) = &self.direct
            && !write_together(direct, part.start, batch)
        {
            let mut at = part.start;
            for blocks in batch {
                self.write_cached(at, bytes_of(blocks))?;
                at += bytes_of(blocks).len() as u64;
            }
        }
        self.write_out(part, true)
    }

    fn write_cached(&self, offset: u64, digits: &[u8]) -> Result<(), String> {
        let written = self.cached.write_all_at(digits, offset);
        written.map_err(|e| format!("Output write failed: {e}"))
    }

    /// Has the kernel bring a part of the file from its cache to the disk, and waits for it if
    /// `wait` is set. Where the file or the kernel does not know the request, there is nothing to
    /// wait for.
    #[cfg(unix)]
    fn write_out(&self, part: &Range<u64>, wait: bool) -> Result<(), String> {
        let flags = if wait {
            SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER
        } else {
            SYNC_FILE_RANGE_WRITE
        };
        let (fd, at, len) = (self.cached.as_raw_fd(), part.start, part.end - part.start);
        while unsafe { sync_file_range(fd, at as i64, len as i64, flags) } != 0 {
            use std::io::ErrorKind::{Interrupted, InvalidInput, NotSeekable, Unsupported};
            let e = std::io::Error::last_os_error();
            match e.kind() {
                Interrupted => {}
                InvalidInput | NotSeekable | Unsupported => break,
                _ => return Err(format!("Output write failed: {e}")),
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    fn write_out(&self, _part: &Range<u64>, _wait: bool) -> Result<(), String> {
        Ok(())
    }

    /// Writes what has come of the incomplete blocks, and brings the file to the disk. What is in
    /// the kernel's cache goes in steps, so that a slow drive is not taken for one that does
    /// nothing. A file system may keep an error for the descriptor it met, so both are asked.
    fn finish(&self, parts: BTreeMap<u64, PartBlock>) -> Result<(), String> {
        for (first, part) in &parts {
            let mut at = 0;
            for run in part.come.chunk_by(|a, b| a == b) {
                let end = at + run.len();
                if run[0] {
                    self.write_cached(first + at as u64, &bytes_of(&part.block)[at..end])?;
                }
                at = end;
            }
        }
        if self.direct.is_none() {
            let steps = || (0..self.full_size).step_by(DIGIT_BATCH_BYTES as usize);
            for (at, wait) in steps().map(|at| (at, false)).chain(steps().map(|at| (at, true))) {
                self.write_out(&(at..(at + DIGIT_BATCH_BYTES)), wait)?;
                self.state.lock().unwrap().finished += 1;
                self.done.notify_all();
            }
        }
        for file in self.direct.iter().chain([&self.cached]) {
            file.sync_all().map_err(|e| format!("Output sync failed: {e}"))?;
        }
        Ok(())
    }
}

impl LinuxDigitSink {
    fn new(
        cached: File,
        direct: Option<File>,
        full_size: u64,
        patience: u32,
    ) -> Result<Self, String> {
        let file = Arc::new(DigitFile {
            cached,
            direct,
            full_size,
            patience,
            state: Mutex::default(),
            work: Condvar::new(),
            done: Condvar::new(),
        });
        let writer = Arc::clone(&file);
        std::thread::Builder::new()
            .name("supi-digits".to_string())
            .spawn(move || writer.write_what_comes())
            .map_err(|e| format!("Cannot start the writer of the output file: {e}"))?;
        let sink = Self(file);
        sink.hold_at_most(u64::MAX);
        Ok(sink)
    }
}

impl DigitSink for LinuxDigitSink {
    fn write_at(&self, file_offset: u64, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let file = &*self.0;
        if file_offset.saturating_add(bytes.len() as u64) > file.full_size {
            return Err("Write past preallocated size".to_string());
        }
        if file.direct.is_none() {
            return file.pass_through_cache(file_offset, bytes);
        }
        let to_block = (file_offset.next_multiple_of(DIGIT_BLOCK as u64) - file_offset) as usize;
        let (head, rest) = bytes.split_at(to_block.min(bytes.len()));
        let (blocks, tail) = rest.as_chunks::<DIGIT_BLOCK>();
        file.keep(file_offset, head)?;
        let mut at = file_offset + head.len() as u64;
        let most = file.state()?.room / 4 / DIGIT_BLOCK;
        for chunk in blocks.chunks(most) {
            file.pass_on(at, chunk)?;
            at += size_of_val(chunk) as u64;
        }
        file.keep(at, tail)
    }

    /// The memory is for the digits on their way, in buffers or in the kernel's cache. Half of the
    /// one for buffers is left to blocks that are incomplete or are not taken directly.
    fn hold_at_most(&self, bytes: u64) {
        const LEAST: u64 = 256 * 1024;
        let share = if self.0.direct.is_some() { bytes / 2 } else { bytes };
        let mut st = self.0.state.lock().unwrap();
        st.room = share.max(LEAST) as usize;
        st.trim_spare(false);
    }

    fn flush(&self) -> Result<(), String> {
        let mut st = self.0.state()?;
        while st.held > 0 {
            st = self.0.wait(st)?;
        }
        if std::mem::take(&mut st.dirty) {
            st.flush = true;
            self.0.work.notify_one();
        }
        while st.flush {
            st = self.0.wait(st)?;
        }
        Ok(())
    }
}

impl Drop for LinuxDigitSink {
    fn drop(&mut self) {
        // (A run that ended well has flushed its file already.)
        let _ = self.flush();
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closing = true;
        self.0.work.notify_one();
        // After an error the writer gets the time to end what it is at: that must not reach the
        // file when another run has taken it up.
        let limit = Duration::from_secs(self.0.patience.into());
        let busy = |st: &mut DigitState| st.flush || !st.under_way.is_empty();
        let _ = self.0.done.wait_timeout_while(st, limit, busy);
    }
}

/// Writes buffers that follow one another in the file with one direct transfer, and reports
/// whether all of them arrived.
#[cfg(unix)]
fn write_together(direct: &File, offset: u64, batch: &[Vec<DigitBlock>]) -> bool {
    let slices: Vec<_> = batch.iter().map(|b| std::io::IoSlice::new(bytes_of(b))).collect();
    let bytes: usize = slices.iter().map(|s| s.len()).sum();
    let (fd, count) = (direct.as_raw_fd(), slices.len() as i32);
    unsafe { pwritev(fd, slices.as_ptr(), count, offset as i64) == bytes as isize }
}
#[cfg(not(unix))]
fn write_together(_direct: &File, _offset: u64, _batch: &[Vec<DigitBlock>]) -> bool {
    false
}

/// The sink of a file that has its full size.
fn digit_sink(file: File, full_size: u64) -> Result<Box<dyn DigitSink>, String> {
    let direct = open_for_direct_writes(&file);
    Ok(Box::new(LinuxDigitSink::new(file, direct, full_size, OUTPUT_IO_TIMEOUT_SECS)?))
}

/// The file behind `file` once more, for direct transfers, or `None` where they do not pay. They
/// do on XFS, on ext4, and on the Windows drives of WSL. Elsewhere they may go through the cache
/// all the same (tmpfs, btrfs), wait for the drive of a server (NFS), or write zeros first (FAT).
#[cfg(unix)]
fn open_for_direct_writes(file: &File) -> Option<File> {
    const XFS: i64 = 0x5846_5342;
    const EXT4: i64 = 0xEF53;
    const PLAN9: i64 = 0x0102_1997;
    let mut st = LinuxStatFs::default();
    let known = unsafe { fstatfs(file.as_raw_fd(), &mut st) } == 0;
    if !known || !matches!(st.f_type, XFS | EXT4 | PLAN9) {
        return None;
    }
    OpenOptions::new()
        .write(true)
        .custom_flags(O_DIRECT_FLAG)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
        .ok()
}
#[cfg(not(unix))]
fn open_for_direct_writes(_file: &File) -> Option<File> {
    None
}

pub struct LinuxOutputSinkFactory {
    pub path: PathBuf,
}

impl LinuxOutputSinkFactory {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl OutputSinkFactory for LinuxOutputSinkFactory {
    fn create_full_size(&self, full_size_bytes: u64) -> Result<Box<dyn DigitSink>, String> {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&self.path)
            .map_err(|e| format!("Cannot create '{}': {e}", self.path.display()))?;
        f.set_len(full_size_bytes)
            .map_err(|e| format!("Cannot preallocate '{}' to {full_size_bytes} B: {e}", self.path.display()))?;
        digit_sink(f, full_size_bytes)
    }
    fn open_existing_exact(&self, expected_bytes: u64) -> Result<Box<dyn DigitSink>, String> {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.path)
            .map_err(|e| format!("Output '{}' missing: {e}", self.path.display()))?;
        let sz = f.metadata().map_err(|e| e.to_string())?.len();
        if sz != expected_bytes {
            return Err(format!("Output '{}' size {sz} != {expected_bytes}", self.path.display()));
        }
        digit_sink(f, expected_bytes)
    }
    #[cfg(unix)]
    fn shares_volume_with_any_member(&self, member_ids: &[&str]) -> Option<bool> {
        use std::os::unix::fs::MetadataExt;
        if member_ids.is_empty() {
            return Some(false);
        }
        let probe_dev = |p: &Path| -> Option<u64> {
            std::fs::metadata(p)
                .or_else(|_| {
                    let parent = p.parent().filter(|q| !q.as_os_str().is_empty()).unwrap_or(Path::new("."));
                    std::fs::metadata(parent)
                })
                .ok()
                .map(|m| m.dev())
        };
        let out_dev = probe_dev(&self.path)?;
        let mut any_checked = false;
        for &mid in member_ids {
            if let Some(m_dev) = probe_dev(Path::new(mid)) {
                any_checked = true;
                if m_dev == out_dev {
                    return Some(true);
                }
            }
        }
        if any_checked { Some(false) } else { None }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// A range that is committed exactly has no memory behind it but its own pages, in the middle
    /// of a huge page, across the border of two, and around a whole one, and its huge page stays
    /// away when the rest of it is committed later. A range that covers the huge page whole takes
    /// it, also where only a part of it was committed before.
    #[test]
    fn exact_commits_bring_no_more_than_their_range() {
        unsafe extern "C" {
            fn mincore(addr: *mut u8, len: usize, vec: *mut u8) -> i32;
            fn setrlimit(resource: i32, limits: *const [u64; 2]) -> i32;
        }
        // (pinned ranges are mappings of their own, which no huge page reaches beyond: this is
        // about the ranges that come after the limit on them)
        const RLIMIT_MEMLOCK: i32 = 8;
        unsafe { setrlimit(RLIMIT_MEMLOCK, &[0, 0]) };
        const PAGE: usize = 4096;
        const K: usize = 1024;
        let mapper = &LINUX_REGION_MAPPER;
        let (base, len, _) = mapper.reserve_decommittable_region(16 * HUGE_PAGE, 0).unwrap();
        // (a mapping need not start at a huge page)
        let shift = (base as usize).next_multiple_of(HUGE_PAGE) - base as usize;
        let resident = || {
            let mut pages = vec![0u8; len / PAGE];
            assert_eq!(unsafe { mincore(base, len, pages.as_mut_ptr()) }, 0);
            pages.iter().filter(|&&p| p & 1 != 0).count() * PAGE
        };
        assert_eq!(resident(), 0);
        let mut committed = 0;
        for (at, size) in [
            (192 * K, 64 * K),
            (256 * K, 1024 * K),
            (3 * HUGE_PAGE - 128 * K, 256 * K),
            (5 * HUGE_PAGE - 64 * K, HUGE_PAGE + 100 * K),
            (9 * HUGE_PAGE, HUGE_PAGE),
        ] {
            let ptr = unsafe { base.add(shift + at) };
            mapper.commit_range_exactly(ptr, size, 0).unwrap();
            committed += size;
            for page in (0..size).step_by(PAGE) {
                unsafe { ptr.add(page).write_volatile(1) };
                assert!(resident() <= committed, "{} B resident, {committed} B committed", resident());
            }
            assert_eq!(resident(), committed);
        }
        let has_huge_pages = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .is_ok_and(|s| s.contains("[always]") || s.contains("[madvise]"));
        if has_huge_pages {
            let at = |offset: usize| unsafe { base.add(shift + offset) };
            mapper.commit_range_exactly(at(12 * HUGE_PAGE - 64 * K), 128 * K, 0).unwrap();
            unsafe { mapper.decommit_range(at(12 * HUGE_PAGE - 64 * K), 128 * K) };
            mapper.commit_range_exactly(at(11 * HUGE_PAGE), 2 * HUGE_PAGE, 0).unwrap();
            for page in [11 * HUGE_PAGE, 12 * HUGE_PAGE] {
                unsafe { at(page).write_volatile(1) };
            }
            // (the kernel may be short of one for a moment)
            let brought = resident() - committed;
            assert!(brought >= HUGE_PAGE, "two touches brought {brought} B");
        }
        unsafe { mapper.release_region(base, len) };
    }

    /// A thread can use a drive while transfers of its own are pending there, and each gets its own
    /// bytes. They once shared a lock, and a run stood still at the first checkpoint that it
    /// compared with numbers held on the same drive.
    #[test]
    fn a_transfer_goes_on_beside_those_that_are_pending() {
        const LEN: usize = 256 * 1024;
        let path = std::env::temp_dir().join(format!("supi_aio_beside_{}.bin", std::process::id()));
        let at = path.clone();
        let (done, all_done) = std::sync::mpsc::channel();
        let run = std::thread::spawn(move || {
            let (_, drive) = LinuxSsdMember::open(&at, Some(16 * LEN as u64)).unwrap();
            let part = |i: usize| {
                [ByteRange { device_offset: (i * LEN) as u64, host_offset: 0, len: LEN }]
            };
            let bytes_of = |i: usize| vec![i as u8 + 1; LEN];
            for i in 0..8 {
                drive.write(&part(i), &bytes_of(i)).unwrap();
            }
            let (mut first, mut second, mut third) = (vec![0; LEN], vec![0; LEN], vec![0; LEN]);
            let fourth = bytes_of(8);
            {
                let pending_read = drive.submit_read(&part(0), &mut first).unwrap();
                drive.read(&part(1), &mut second).unwrap();
                let pending_write = drive.submit_write(&part(8), &fourth).unwrap();
                drive.read(&part(2), &mut third).unwrap();
                pending_write().unwrap();
                pending_read().unwrap();
            }
            assert!(first == bytes_of(0) && second == bytes_of(1) && third == bytes_of(2));
            drive.read(&part(8), &mut first).unwrap();
            assert!(first == fourth);
            done.send(()).unwrap();
        });
        let in_time = all_done.recv_timeout(std::time::Duration::from_secs(30));
        let _ = std::fs::remove_file(&path);
        assert_ne!(in_time, Err(std::sync::mpsc::RecvTimeoutError::Timeout), "it stands still");
        run.join().unwrap();
    }

    /// A path beside the tests' program: the folder for temporary files may be in memory.
    fn path_on_a_drive(name: &str) -> PathBuf {
        let program = std::env::current_exe().unwrap();
        program.with_file_name(format!("supi_{name}_{}.txt", std::process::id()))
    }

    /// Bytes of a file that wait in the kernel's cache for the disk, where the kernel tells them
    /// (`cachestat`, from Linux 6.5 on).
    fn unwritten(file: &File) -> u64 {
        let (whole_file, mut pages) = ([0u64; 2], [0u64; 5]);
        unsafe { syscall(451, file.as_raw_fd(), whole_file.as_ptr(), pages.as_mut_ptr(), 0) };
        let [_, dirty, under_way, ..] = pages;
        (dirty + under_way) * 4096
    }

    /// Every digit reaches its place in the file, whatever the chunks, their order and the memory
    /// for them: directly, through the kernel's cache, and where the file system refuses what it
    /// was to take directly or caches it all the same. Digits that are written again stand, a
    /// flush brings all that was written so far, closing the file does so too, and a file that is
    /// opened again keeps what is not written over.
    #[test]
    fn digits_reach_their_places_in_any_order_and_by_any_way() {
        const FULL: usize = 3 * 1024 * 1024 + 1234;
        let path = path_on_a_drive("digits");
        for (way, memory, size) in [
            ("directly", u64::MAX, 311_296),
            ("directly", 2 << 20, 48 * 1024 - 19),
            ("directly", 0, 1000),
            ("by the cache", u64::MAX, 48 * 1024 - 19),
            ("by the cache", 1 << 20, 48 * 1024 - 19),
            ("by the cache", 0, 311_296),
            ("by the cache", 0, 5000),
            ("refused", 0, 48 * 1024 - 19),
            ("cached all the same", 1 << 20, 48 * 1024 - 19),
        ] {
            let case = format!("{way}, {memory} B of memory, chunks of {size} B");
            let mut want: Vec<u8> =
                (0..FULL).map(|i| b'0' + ((i * 7 + i / 1013) % 10) as u8).collect();
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            file.set_len(FULL as u64).unwrap();
            let direct = match way {
                "directly" => open_for_direct_writes(&file),
                "refused" => Some(File::open(&path).unwrap()),
                "cached all the same" => Some(OpenOptions::new().write(true).open(&path).unwrap()),
                _ => None,
            };
            // (what the drive takes in one piece it takes from several buffers, too)
            if way == "directly"
                && let Some(direct) = &direct
            {
                let blocks = vec![DigitBlock([b'0'; DIGIT_BLOCK]); 2];
                let taken = direct.write_all_at(bytes_of(&blocks), 0).is_ok();
                assert_eq!(write_together(direct, 0, &[blocks.clone(), blocks]), taken, "{case}");
            }
            let sink =
                LinuxDigitSink::new(file, direct, FULL as u64, OUTPUT_IO_TIMEOUT_SECS).unwrap();
            sink.hold_at_most(memory);
            let room = sink.0.state.lock().unwrap().room;
            assert!(room as u64 <= memory.max(256 * 1024), "{case}: {room} B");

            // The chunks follow two bytes of their own, and are written in another order.
            let chunks = (FULL - 2).div_ceil(size);
            assert_ne!(chunks % 37, 0);
            let part_of = |i: usize| {
                let at = 2 + (i * 37 % chunks) * size;
                at..(at + size).min(FULL)
            };
            let write = |some: Range<usize>| {
                let next = AtomicUsize::new(some.start);
                std::thread::scope(|s| {
                    for _ in 0..8 {
                        s.spawn(|| {
                            loop {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                if i >= some.end {
                                    break;
                                }
                                let part = part_of(i);
                                let at = part.start as u64;
                                if i % 5 == 0 {
                                    sink.write_at(at, &vec![b'x'; part.len()]).unwrap();
                                }
                                sink.write_at(at, &want[part]).unwrap();
                                let st = sink.0.state.lock().unwrap();
                                let held = st.held + st.spare_bytes;
                                assert!(held <= room.max(size), "{case}: {held} B held");
                            }
                        });
                    }
                });
            };
            let dirty = || sink.0.state.lock().unwrap().dirty;
            sink.write_at(5000, &[]).unwrap();
            assert!(!dirty(), "{case}: nothing is written");
            write(0..(chunks / 2));
            assert!(dirty(), "{case}: digits are written");
            if way == "by the cache" {
                let waited = sink.0.state.lock().unwrap().finished > 0;
                assert_eq!(waited, room < FULL, "{case}: more than there is room for waits");
            } else if way == "cached all the same" {
                while sink.0.state.lock().unwrap().held > 0 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(unwritten(&sink.0.cached), 0, "{case}: what is done is on the disk");
            }
            sink.flush().unwrap();
            assert!(!dirty(), "{case}: digits are flushed");
            assert_eq!(sink.0.state.lock().unwrap().spare_bytes, 0, "{case}: spares freed");
            let so_far = std::fs::read(&path).unwrap();
            for part in (0..(chunks / 2)).map(part_of) {
                assert!(so_far[part.clone()] == want[part.clone()], "{case}: {part:?} flushed");
            }
            write((chunks / 2)..chunks);
            sink.write_at(0, &want[..2]).unwrap();
            assert!(sink.write_at(FULL as u64 - 1, b"00").is_err(), "{case}: past the end");
            drop(sink);
            assert!(std::fs::read(&path).unwrap() == want, "{case}: the digits");

            let factory = LinuxOutputSinkFactory::new(&path);
            assert!(factory.open_existing_exact(FULL as u64 - 1).is_err(), "{case}: the size");
            let again = factory.open_existing_exact(FULL as u64).unwrap();
            // (a digit whose block does not come to its end before other digits take its place)
            again.write_at(20_000, b"x").unwrap();
            for part in [5000..5001, 9000..70_001, (FULL - 5000)..FULL] {
                want[part.clone()].fill(b'y');
                again.write_at(part.start as u64, &want[part]).unwrap();
            }
            again.flush().unwrap();
            assert!(std::fs::read(&path).unwrap() == want, "{case}: opened again");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// Two chunks share a block. The digits of one come, those of the other complete it and wait
    /// for room, and the first ones are written again meanwhile: these stand. When the block has
    /// been taken and begun anew while they wait, it stays where it is until it is complete.
    #[test]
    fn digits_written_again_stand_in_a_block_that_waits() {
        const FULL: usize = 2 * DIGIT_BLOCK;
        let path = path_on_a_drive("shared_block");
        for begun_anew in [false, true] {
            std::fs::write(&path, vec![b'0'; FULL]).unwrap();
            let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
            // (whole blocks go to a file that refuses them, and then through the cache)
            let refusing = File::open(&path).unwrap();
            let sink = LinuxDigitSink::new(file, Some(refusing), FULL as u64, 30).unwrap();
            let state = || sink.0.state.lock().unwrap();
            sink.write_at(0, &[b'3'; DIGIT_BLOCK]).unwrap();
            assert!(state().dirty);
            sink.flush().unwrap();
            assert!(!state().dirty);

            // (as many bytes as may be held, which leaves no room until they are gone)
            sink.hold_at_most(0);
            let room = state().room;
            state().held = room;
            sink.write_at(5000, &[b'x'; FULL - 5000]).unwrap();
            std::thread::scope(|s| {
                for digits in [(4096, [b'1'; 904].as_slice()), (5000, &[b'2'; FULL - 5000])] {
                    let sink = &sink;
                    s.spawn(move || sink.write_at(digits.0, digits.1).unwrap());
                    let first = digits.0 as usize - DIGIT_BLOCK;
                    while state().parts[&4096].block[0].0[first] != digits.1[0] {
                        std::thread::yield_now();
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                let mut st = state();
                if begun_anew {
                    st.parts.get_mut(&4096).unwrap().come[..904].fill(false);
                }
                st.held -= room;
                st.finished += 1;
                sink.0.done.notify_all();
            });
            sink.flush().unwrap();
            let first = if begun_anew { b'0' } else { b'1' };
            let want = [vec![b'3'; 4096], vec![first; 904], vec![b'2'; FULL - 5000]].concat();
            assert!(std::fs::read(&path).unwrap() == want, "begun anew: {begun_anew}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// A digit file whose drive fails, or gets nothing done in its time, says so to everyone who
    /// uses it from then on, and can be closed.
    #[test]
    fn a_digit_file_reports_a_drive_that_fails_or_does_not_answer() {
        const FULL: usize = 64 * 1024;
        let path = path_on_a_drive("failing_digits");
        std::fs::write(&path, vec![b'0'; FULL]).unwrap();
        // (opened for reading, a file refuses every write)
        let refusing = || File::open(&path).unwrap();
        let taking = OpenOptions::new().write(true).open(&path).unwrap();
        // (a pipe takes no blocks and no sync: an error that only direct transfers meet)
        let (_, pipe) = std::io::pipe().unwrap();
        let pipe = File::from(std::os::fd::OwnedFd::from(pipe));
        for (cached, direct, error) in [
            (refusing(), None, "Output write failed"),
            (refusing(), Some(refusing()), "Output write failed"),
            (taking, Some(pipe), "Output sync failed"),
        ] {
            let sink = LinuxDigitSink::new(cached, direct, FULL as u64, 30).unwrap();
            let done = sink.write_at(100, &[b'1'; FULL / 2]).and_then(|()| sink.flush());
            let e = done.unwrap_err();
            assert!(e.contains(error), "{e}");
            assert_eq!(sink.flush(), Err(e.clone()));
            assert_eq!(sink.write_at(0, b"1"), Err(e));
        }
        // (blocks that the writer never gets, and a MiB that it is at for longer than it may)
        for (under_way, seconds) in [(0..0, 1), (0..(1 << 20), 2)] {
            let sink = LinuxDigitSink::new(refusing(), None, FULL as u64, 1).unwrap();
            let mut st = sink.0.state.lock().unwrap();
            (st.held, st.under_way) = (DIGIT_BLOCK, under_way);
            drop(st);
            let e = sink.flush().unwrap_err();
            assert!(e.contains(&format!("timed out after {seconds}s")), "{e}");
            assert_eq!(sink.write_at(0, b"1"), Err(e));
        }
        std::fs::remove_file(&path).unwrap();
    }
}
