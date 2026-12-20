//! Contract:
//! - Inputs: Linux sysfs/procfs topology (`/sys/devices/system/cpu`, `/proc/meminfo`), thread
//!   affinity requests (`sched_setaffinity`), huge-page `mmap` / `madvise` / `mlock` reservations,
//!   SSD paths (raw NVMe block devices or regular files), and output file paths.
//! - Outputs: Populated `Profile`, `LinuxThreadPlacer`, `LinuxRegionMapper`, direct-I/O async
//!   `LinuxSsdMember` (`O_DIRECT` + Linux kernel AIO with all batch ranges in flight at once,
//!   5 s kernel timeout, raw `BLKGETSIZE64` support, and on-demand file growth), and timed
//!   `LinuxOutputSinkFactory`, whose file leaves no more digits unwritten than the run has room for.
//! - Data format: Standard library + raw `libc` / Linux kernel syscall ABI with zero external crates.
//! - Work & bytes moved: Startup sysfs topology discovery; zero-copy direct NVMe/SSD transfers
//!   when 4096-aligned (aligned bounce buffer only for unaligned edges).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, FileTypeExt, OpenOptionsExt};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(not(unix))]
use crate::unix_stand_in::FileExt;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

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
#[cfg(unix)]
const IOCB_CMD_FSYNC: u16 = 2;

const SSD_IO_TIMEOUT_SECS: f64 = 5.0;
const OUTPUT_IO_TIMEOUT_SECS: f64 = 30.0;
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
        unsafe {
            if mlock(ptr, len) == 0 {
                rep.pinned_used = true;
            } else {
                rep.pin_refused = true;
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
                let _ = munlock(ptr, len);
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

struct LinuxDigitSink {
    file: File,
    full_size: u64,
    #[cfg(unix)]
    aio_ctx: Mutex<u64>,
    /// Most bytes of the file that may wait in the kernel's cache for the disk.
    room: AtomicU64,
    unwritten: Mutex<Unwritten>,
    /// Signaled whenever less is unwritten, or another range can be waited for.
    written: Condvar,
}

/// Digits that the kernel has taken from the program and has not yet brought to the disk.
///
/// A job held to a memory limit is charged for those pages until they are written, and a write
/// that finds no room for its own pages cannot wait for them: the kernel ends the program. So
/// the sink itself waits for the digits it wrote first before more than its room is unwritten.
#[derive(Default)]
struct Unwritten {
    /// Ranges of the file (offset and length), oldest first.
    ranges: VecDeque<(u64, u64)>,
    /// Bytes of those ranges and of the ones that a thread is writing or waiting for.
    bytes: u64,
    #[cfg(test)]
    most: u64,
}

impl Drop for LinuxDigitSink {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Ok(ctx) = self.aio_ctx.lock() {
            aio_destroy_ctx(*ctx);
        }
    }
}

impl LinuxDigitSink {
    fn new(file: File, full_size: u64) -> Self {
        Self {
            file,
            full_size,
            #[cfg(unix)]
            aio_ctx: Mutex::new(aio_setup_ctx(32)),
            room: AtomicU64::new(u64::MAX),
            unwritten: Mutex::new(Unwritten::default()),
            written: Condvar::new(),
        }
    }

    /// Waits until `bytes` more may be unwritten and counts them. Digits that alone are more
    /// than the room go when nothing else is unwritten.
    fn make_room(&self, bytes: u64) -> Result<(), String> {
        let room = self.room.load(Ordering::Relaxed);
        let mut u = self.unwritten.lock().unwrap();
        while u.bytes > 0 && u.bytes.saturating_add(bytes) > room {
            let Some((offset, len)) = u.ranges.pop_front() else {
                u = self.written.wait(u).unwrap();
                continue;
            };
            drop(u);
            let done = self.write_out(offset, len, true);
            u = self.unwritten.lock().unwrap();
            u.bytes -= len;
            self.written.notify_all();
            done?;
        }
        u.bytes += bytes;
        #[cfg(test)]
        {
            u.most = u.most.max(u.bytes);
        }
        Ok(())
    }

    /// Has the kernel bring a range of the file to the disk, and waits for it if `wait` is set.
    /// Where the file or the kernel does not know the request, there is nothing to wait for.
    #[cfg(unix)]
    fn write_out(&self, offset: u64, len: u64, wait: bool) -> Result<(), String> {
        let flags = if wait {
            SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER
        } else {
            SYNC_FILE_RANGE_WRITE
        };
        let t0 = std::time::Instant::now();
        while unsafe { sync_file_range(self.file.as_raw_fd(), offset as i64, len as i64, flags) } != 0 {
            use std::io::ErrorKind::{Interrupted, InvalidInput, NotSeekable, Unsupported};
            let e = std::io::Error::last_os_error();
            match e.kind() {
                Interrupted => {}
                InvalidInput | NotSeekable | Unsupported => return Ok(()),
                _ => return Err(format!("Output write failed: {e}")),
            }
        }
        if t0.elapsed().as_secs_f64() > OUTPUT_IO_TIMEOUT_SECS {
            return Err(format!(
                "Output write exceeded {OUTPUT_IO_TIMEOUT_SECS:.0}s timeout"
            ));
        }
        Ok(())
    }
    #[cfg(not(unix))]
    fn write_out(&self, _offset: u64, _len: u64, _wait: bool) -> Result<(), String> {
        Ok(())
    }

    #[cfg(unix)]
    fn aio_op_with_timeout(&self, mut cb: IoCb, expected_res: i64) -> Result<bool, String> {
        let ctx_guard = self.aio_ctx.lock().unwrap();
        let ctx = *ctx_guard;
        if ctx == 0 {
            return Ok(false);
        }
        let mut ptr = &mut cb as *mut IoCb;
        let rc = unsafe { syscall(SYS_IO_SUBMIT, ctx, 1i64, &mut ptr as *mut *mut IoCb) };
        if rc != 1 {
            return Ok(false);
        }
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_secs_f64(OUTPUT_IO_TIMEOUT_SECS);
        let mut ev = IoEvent::default();
        loop {
            let mut ts = remaining_timespec(deadline);
            let got = unsafe {
                syscall(
                    SYS_IO_GETEVENTS,
                    ctx,
                    1i64,
                    1i64,
                    &mut ev as *mut IoEvent,
                    &mut ts as *mut Timespec,
                )
            };
            if got < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("Output file AIO failed: {e}"));
            }
            if got == 0 {
                let mut dummy = IoEvent::default();
                let _ = unsafe { syscall(SYS_IO_CANCEL, ctx, &mut cb as *mut IoCb, &mut dummy) };
                return Err(format!(
                    "Output file operation timed out after {OUTPUT_IO_TIMEOUT_SECS:.0}s"
                ));
            }
            if ev.res < 0 || (expected_res > 0 && ev.res != expected_res) {
                return Err(format!("Output file AIO error (res={})", ev.res));
            }
            return Ok(true);
        }
    }
}

impl LinuxDigitSink {
    /// Hands `bytes` to the kernel.
    fn put(&self, file_offset: u64, bytes: &[u8]) -> Result<(), String> {
        #[cfg(unix)]
        {
            let cb = IoCb {
                aio_lio_opcode: IOCB_CMD_PWRITE,
                aio_fildes: self.file.as_raw_fd() as u32,
                aio_buf: bytes.as_ptr() as u64,
                aio_nbytes: bytes.len() as u64,
                aio_offset: file_offset as i64,
                ..IoCb::default()
            };
            if self.aio_op_with_timeout(cb, bytes.len() as i64)? {
                return Ok(());
            }
        }
        let t0 = std::time::Instant::now();
        self.file
            .write_all_at(bytes, file_offset)
            .map_err(|e| format!("Output write failed: {e}"))?;
        if t0.elapsed().as_secs_f64() > OUTPUT_IO_TIMEOUT_SECS {
            return Err(format!(
                "Output write exceeded {OUTPUT_IO_TIMEOUT_SECS:.0}s timeout"
            ));
        }
        Ok(())
    }
}

impl DigitSink for LinuxDigitSink {
    fn write_at(&self, file_offset: u64, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let len = bytes.len() as u64;
        if file_offset.saturating_add(len) > self.full_size {
            return Err("Write past preallocated size".to_string());
        }
        if self.full_size <= self.room.load(Ordering::Relaxed) {
            return self.put(file_offset, bytes);
        }
        self.make_room(len)?;
        // The kernel starts on these digits now, so that there is little left to wait for when
        // their turn comes.
        let done = self
            .put(file_offset, bytes)
            .and_then(|()| self.write_out(file_offset, len, false));
        let mut u = self.unwritten.lock().unwrap();
        if done.is_ok() {
            u.ranges.push_back((file_offset, len));
        } else {
            u.bytes -= len;
        }
        self.written.notify_all();
        done
    }
    /// The digits on their way to the file are the kernel's pages here, which a job with a
    /// memory limit pays for like its own.
    fn hold_at_most(&self, bytes: u64) {
        self.room.store(bytes, Ordering::Relaxed);
    }
    fn flush(&self) -> Result<(), String> {
        #[cfg(unix)]
        {
            let cb = IoCb {
                aio_lio_opcode: IOCB_CMD_FSYNC,
                aio_fildes: self.file.as_raw_fd() as u32,
                ..IoCb::default()
            };
            if self.aio_op_with_timeout(cb, 0)? {
                return Ok(());
            }
        }
        let t0 = std::time::Instant::now();
        self.file
            .sync_all()
            .map_err(|e| format!("Output sync failed: {e}"))?;
        if t0.elapsed().as_secs_f64() > OUTPUT_IO_TIMEOUT_SECS {
            return Err(format!(
                "Output flush exceeded {OUTPUT_IO_TIMEOUT_SECS:.0}s timeout"
            ));
        }
        Ok(())
    }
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
        Ok(Box::new(LinuxDigitSink::new(f, full_size_bytes)))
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
        Ok(Box::new(LinuxDigitSink::new(f, expected_bytes)))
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

    /// Threads that write chunks of a digit file in any order leave no more unwritten than the
    /// sink's room, a chunk larger than the room goes alone, and every digit arrives.
    #[test]
    fn digit_file_leaves_no_more_unwritten_than_its_room() {
        const CHUNK: usize = 48 * 1024 - 19;
        const CHUNKS: usize = 160;
        const LAST: usize = 400 * 1024;
        const ROOM: u64 = 256 * 1024;
        let full = 2 + CHUNKS * CHUNK + LAST;
        let digit = |i: usize| b'0' + ((i * 7 + i / 1013) % 10) as u8;
        let want: Vec<u8> = (0..full).map(digit).collect();
        let path = std::env::temp_dir().join(format!("supi_digit_room_{}.txt", std::process::id()));
        for room in [None, Some(ROOM)] {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            file.set_len(full as u64).unwrap();
            let sink = LinuxDigitSink::new(file, full as u64);
            if let Some(bytes) = room {
                sink.hold_at_most(bytes);
            }
            sink.write_at(0, &want[..2]).unwrap();
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= CHUNKS {
                                break;
                            }
                            // (in an order that is not the file's)
                            let at = 2 + (i * 37 % CHUNKS) * CHUNK;
                            sink.write_at(at as u64, &want[at..(at + CHUNK)]).unwrap();
                        }
                    });
                }
            });
            let most = sink.unwritten.lock().unwrap().most;
            match room {
                Some(bytes) => assert!(
                    most <= bytes && most >= bytes / 2,
                    "{most} B unwritten at once, room for {bytes} B"
                ),
                None => assert_eq!(most, 0, "a file that fits its room waits for nothing"),
            }
            sink.write_at((full - LAST) as u64, &want[(full - LAST)..]).unwrap();
            if room.is_some() {
                assert_eq!(sink.unwritten.lock().unwrap().bytes, LAST as u64, "alone");
            }
            assert!(sink.write_at(full as u64 - 1, b"00").is_err(), "past the end");
            sink.flush().unwrap();
            drop(sink);
            assert!(std::fs::read(&path).unwrap() == want, "digits in the file (room {room:?})");
        }
        let _ = std::fs::remove_file(&path);
    }
}
