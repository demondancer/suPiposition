//! Contract:
//! - Inputs: Win32 kernel queries (`GetLogicalProcessorInformationEx` incl. `RELATION_NUMA_NODE_EX`,
//!   `GetProcessGroupAffinity`, `GetNumaAvailableMemoryNodeEx`, `QueryInformationJobObject`,
//!   `GlobalMemoryStatusEx`, `GetDiskFreeSpaceExW`), thread placement requests, arena
//!   virtual-memory reservations, SSD paths (raw `\\.\PhysicalDriveN` or regular files), and
//!   output file paths.
//! - Outputs: Populated `Profile` (honoring multi-group affinity, per-node NUMA memory, Job
//!   Object memory/CPU limits, and the commit that the system has left, which a reservation of
//!   VRAM made before the profile is taken has already been charged to), `WinThreadPlacer`,
//!   `WinRegionMapper` (tracking large-page regions
//!   explicitly so ordinary commit failures return `Err`), direct-I/O overlapped `WinSsdMember`
//!   (with `IOCTL_DISK_GET_LENGTH_INFO` raw NVMe support, on-demand file growth, all batch ranges
//!   in flight at once, and a 5 s timeout), and timed `WinOutputSinkFactory` (zero extra compute
//!   threads; a file of 32 MiB and more is written by a thread of its own, which holds a bounded
//!   part of the file in buffers on the heap).
//! - Data format: Raw Win32 FFI (`kernel32`, `advapi32`, `ntdll`) with zero external crates.
//! - Work & bytes moved: Startup topology discovery; zero-copy direct NVMe/SSD transfers when
//!   4096-aligned (4096-aligned bounce buffer only for unaligned edges).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use engine::OutputSinkFactory;
use engine::arena::{MappingReport, RegionMapper};
use engine::par::ThreadPlacer;
use engine::radix::DigitSink;
use engine::store::{ByteRange, ExtentMember, MemberKind, MemberSpanAlloc, StoreError};
use engine::tier::{CacheEntry, CoreThreads, DeviceEntry, Profile, RamNode};

type Handle = *mut std::ffi::c_void;
type Bool = i32;
type Dword = u32;

const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
const GENERIC_READ: Dword = 0x8000_0000;
const GENERIC_WRITE: Dword = 0x4000_0000;
const FILE_SHARE_READ: Dword = 0x0000_0001;
const FILE_SHARE_WRITE: Dword = 0x0000_0002;
const CREATE_ALWAYS: Dword = 2;
const OPEN_EXISTING: Dword = 3;
const OPEN_ALWAYS: Dword = 4;
const FILE_ATTRIBUTE_NORMAL: Dword = 0x0000_0080;
const FILE_FLAG_OVERLAPPED: Dword = 0x4000_0000;
const FILE_FLAG_NO_BUFFERING: Dword = 0x2000_0000;
const FILE_FLAG_WRITE_THROUGH: Dword = 0x8000_0000;
const ERROR_IO_PENDING: Dword = 997;
const WAIT_OBJECT_0: Dword = 0x0000_0000;
const WAIT_TIMEOUT: Dword = 0x0000_0102;
const SSD_IO_TIMEOUT_MS: Dword = 5_000;
const OUTPUT_IO_TIMEOUT_MS: Dword = 30_000;
const RECORD_INIT_BYTES: u64 = 128 * 1024;
const IOCTL_DISK_GET_LENGTH_INFO: Dword = 0x0007_405C;

const MEM_COMMIT: Dword = 0x0000_1000;
const MEM_RESERVE: Dword = 0x0000_2000;
const MEM_DECOMMIT: Dword = 0x0000_4000;
const MEM_RELEASE: Dword = 0x0000_8000;
const MEM_LARGE_PAGES: Dword = 0x2000_0000;
const PAGE_READWRITE: Dword = 0x04;

const TOKEN_QUERY: Dword = 0x0008;
const TOKEN_ADJUST_PRIVILEGES: Dword = 0x0020;
const SE_PRIVILEGE_ENABLED: Dword = 0x0000_0002;
const ERROR_SUCCESS: Dword = 0;
const ERROR_INVALID_ADDRESS: Dword = 487;

const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_NUMA_NODE: u32 = 1;
const RELATION_CACHE: u32 = 2;
const RELATION_NUMA_NODE_EX: u32 = 6;
const RELATION_ALL: u32 = 0xFFFF;

const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
const JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION_CLASS: u32 = 15;
const JOB_OBJECT_LIMIT_PROCESS_MEMORY: Dword = 0x0000_0100;
const JOB_OBJECT_LIMIT_JOB_MEMORY: Dword = 0x0000_0200;
const JOB_OBJECT_CPU_RATE_CONTROL_ENABLE: Dword = 0x0000_0001;
const JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP: Dword = 0x0000_0004;

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

#[repr(C)]
struct MemoryStatusEx {
    dw_length: Dword,
    dw_memory_load: Dword,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[repr(C)]
struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: Dword,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: Dword,
    affinity: usize,
    priority_class: Dword,
    scheduling_class: Dword,
}

#[repr(C)]
struct IoCounters {
    read_operation_count: u64,
    write_operation_count: u64,
    other_operation_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[repr(C)]
struct JobObjectExtendedLimitInformation {
    basic_limit_information: JobObjectBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[repr(C)]
struct JobObjectCpuRateControlInformation {
    control_flags: Dword,
    cpu_rate: Dword,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Luid {
    low_part: Dword,
    high_part: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LuidAndAttributes {
    luid: Luid,
    attributes: Dword,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TokenPrivileges {
    privilege_count: Dword,
    privileges: [LuidAndAttributes; 1],
}

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: Dword,
    offset_high: Dword,
    h_event: Handle,
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQuerySystemInformation(
        system_information_class: u32,
        system_information: *mut std::ffi::c_void,
        system_information_length: u32,
        return_length: *mut u32,
    ) -> i32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(
        process_handle: Handle,
        desired_access: Dword,
        token_handle: *mut Handle,
    ) -> Bool;
    fn LookupPrivilegeValueW(
        lp_system_name: *const u16,
        lp_name: *const u16,
        lp_luid: *mut Luid,
    ) -> Bool;
    fn AdjustTokenPrivileges(
        token_handle: Handle,
        disable_all_privileges: Bool,
        new_state: *const TokenPrivileges,
        buffer_length: Dword,
        previous_state: *mut TokenPrivileges,
        return_length: *mut Dword,
    ) -> Bool;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLastError() -> Dword;
    fn CloseHandle(h_object: Handle) -> Bool;
    fn GetCurrentProcess() -> Handle;
    fn GetCurrentThread() -> Handle;

    fn GetLogicalProcessorInformationEx(
        relationship_type: u32,
        buffer: *mut u8,
        returned_length: *mut Dword,
    ) -> Bool;
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> Bool;
    fn GetActiveProcessorGroupCount() -> u16;
    fn GetActiveProcessorCount(group_number: u16) -> Dword;
    fn GetNumaAvailableMemoryNodeEx(node: u16, available_bytes: *mut u64) -> Bool;
    fn QueryInformationJobObject(
        h_job: Handle,
        job_object_information_class: u32,
        lp_job_object_information: *mut u8,
        cb_job_object_information_length: Dword,
        lp_return_length: *mut Dword,
    ) -> Bool;
    fn SetThreadGroupAffinity(
        h_thread: Handle,
        group_affinity: *const GroupAffinity,
        previous_group_affinity: *mut GroupAffinity,
    ) -> Bool;
    fn SetThreadPriority(h_thread: Handle, n_priority: i32) -> Bool;
    fn GetProcessAffinityMask(
        h_process: Handle,
        lp_process_affinity_mask: *mut usize,
        lp_system_affinity_mask: *mut usize,
    ) -> Bool;
    fn GetProcessGroupAffinity(
        h_process: Handle,
        group_count: *mut u16,
        group_array: *mut u16,
    ) -> Bool;

    fn GetLargePageMinimum() -> usize;
    fn VirtualAllocExNuma(
        h_process: Handle,
        lp_address: *mut u8,
        dw_size: usize,
        fl_allocation_type: Dword,
        fl_protect: Dword,
        nnd_preferred: Dword,
    ) -> *mut u8;
    fn VirtualLock(lp_address: *mut u8, dw_size: usize) -> Bool;
    fn VirtualFree(lp_address: *mut u8, dw_size: usize, dw_free_type: Dword) -> Bool;

    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: Dword,
        dw_share_mode: Dword,
        lp_security_attributes: *const std::ffi::c_void,
        dw_creation_disposition: Dword,
        dw_flags_and_attributes: Dword,
        h_template_file: Handle,
    ) -> Handle;
    fn DeleteFileW(lp_file_name: *const u16) -> Bool;
    fn GetFileSizeEx(h_file: Handle, lp_file_size: *mut i64) -> Bool;
    fn DeviceIoControl(
        h_device: Handle,
        dw_io_control_code: Dword,
        lp_in_buffer: *const std::ffi::c_void,
        n_in_buffer_size: Dword,
        lp_out_buffer: *mut std::ffi::c_void,
        n_out_buffer_size: Dword,
        lp_bytes_returned: *mut Dword,
        lp_overlapped: *mut Overlapped,
    ) -> Bool;
    fn SetFilePointerEx(
        h_file: Handle,
        li_distance_to_move: i64,
        lp_new_file_pointer: *mut i64,
        dw_move_method: Dword,
    ) -> Bool;
    fn SetEndOfFile(h_file: Handle) -> Bool;
    fn SetFileValidData(h_file: Handle, valid_data_length: i64) -> Bool;
    fn FlushFileBuffers(h_file: Handle) -> Bool;
    fn GetDiskFreeSpaceExW(
        lp_directory_name: *const u16,
        lp_free_bytes_available_to_caller: *mut u64,
        lp_total_number_of_bytes: *mut u64,
        lp_total_number_of_free_bytes: *mut u64,
    ) -> Bool;

    fn CreateEventW(
        lp_event_attributes: *const std::ffi::c_void,
        b_manual_reset: Bool,
        b_initial_state: Bool,
        lp_name: *const u16,
    ) -> Handle;
    fn ReadFile(
        h_file: Handle,
        lp_buffer: *mut u8,
        n_number_of_bytes_to_read: Dword,
        lp_number_of_bytes_read: *mut Dword,
        lp_overlapped: *mut Overlapped,
    ) -> Bool;
    fn WriteFile(
        h_file: Handle,
        lp_buffer: *const u8,
        n_number_of_bytes_to_write: Dword,
        lp_number_of_bytes_written: *mut Dword,
        lp_overlapped: *mut Overlapped,
    ) -> Bool;
    fn GetOverlappedResult(
        h_file: Handle,
        lp_overlapped: *mut Overlapped,
        lp_number_of_bytes_transferred: *mut Dword,
        b_wait: Bool,
    ) -> Bool;
    fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: Dword) -> Dword;
    fn WaitForMultipleObjects(
        n_count: Dword,
        lp_handles: *const Handle,
        b_wait_all: Bool,
        dw_milliseconds: Dword,
    ) -> Dword;
    fn ResetEvent(h_event: Handle) -> Bool;
    fn CancelIoEx(h_file: Handle, lp_overlapped: *mut Overlapped) -> Bool;
    fn GetVolumePathNameW(
        lpsz_file_name: *const u16,
        lpsz_volume_path_name: *mut u16,
        cch_buffer_length: Dword,
    ) -> Bool;
}

fn to_wide_null(s: &OsStr) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_wide().collect();
    v.push(0);
    v
}

fn expand_group_mask(group: u16, mask: usize) -> Vec<u64> {
    let mut out = Vec::new();
    let base = (group as u64) * 64;
    let mut m = mask as u64;
    while m != 0 {
        let bit = m.trailing_zeros() as u64;
        out.push(base + bit);
        m &= m - 1;
    }
    out
}

/// Real Windows NUMA node numbers corresponding to `Profile::ram` entries.
static WIN_NUMA_NODE_IDS: OnceLock<Vec<u32>> = OnceLock::new();

fn real_numa_node(node_idx: usize) -> Dword {
    WIN_NUMA_NODE_IDS
        .get()
        .and_then(|ids| ids.get(node_idx).copied())
        .unwrap_or(node_idx as u32)
}

/// The hardware threads the operating system lets this process use (Section 6), supporting both
/// single-group affinity masks and multi-group (>64 logical CPU) group subsets. Returns `None`
/// when the process is completely unrestricted across all active processor groups.
fn process_allowed_threads() -> Option<Vec<u64>> {
    unsafe {
        let total_groups = GetActiveProcessorGroupCount().max(1);
        let mut groups = [0u16; 64];
        let mut count: u16 = groups.len() as u16;
        if GetProcessGroupAffinity(GetCurrentProcess(), &mut count, groups.as_mut_ptr()) == 0
            || count == 0
        {
            return None;
        }
        if count == 1 {
            let mut proc_mask: usize = 0;
            let mut sys_mask: usize = 0;
            if GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask) == 0
                || proc_mask == 0
            {
                return None;
            }
            if total_groups == 1 && proc_mask == sys_mask {
                return None;
            }
            return Some(expand_group_mask(groups[0], proc_mask));
        }
        // Process spans multiple processor groups (>64 logical CPUs): unrestricted if all active
        // groups are included, otherwise collect every active processor in the allowed groups.
        if count >= total_groups {
            return None;
        }
        let mut out = Vec::new();
        for &g in &groups[..(count as usize)] {
            let active = GetActiveProcessorCount(g);
            let base = (g as u64) * 64;
            for bit in 0..(active as u64) {
                out.push(base + bit);
            }
        }
        if out.is_empty() { None } else { Some(out) }
    }
}

/// Query Windows Job Object memory and CPU hard-cap limits for the current process, if any.
fn query_job_object_limits() -> (Option<u64>, Option<u32>) {
    unsafe {
        let mut mem_limit: Option<u64> = None;
        let mut ext: JobObjectExtendedLimitInformation = std::mem::zeroed();
        let mut ret_len: Dword = 0;
        if QueryInformationJobObject(
            null_mut(),
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            (&mut ext as *mut JobObjectExtendedLimitInformation) as *mut u8,
            std::mem::size_of::<JobObjectExtendedLimitInformation>() as Dword,
            &mut ret_len,
        ) != 0
        {
            let flags = ext.basic_limit_information.limit_flags;
            if (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) != 0 && ext.process_memory_limit > 0 {
                let lim = ext.process_memory_limit as u64;
                mem_limit = Some(mem_limit.map_or(lim, |cur| cur.min(lim)));
            }
            if (flags & JOB_OBJECT_LIMIT_JOB_MEMORY) != 0 && ext.job_memory_limit > 0 {
                let lim = ext.job_memory_limit as u64;
                mem_limit = Some(mem_limit.map_or(lim, |cur| cur.min(lim)));
            }
        }

        let mut cpu_rate_cap: Option<u32> = None;
        let mut rate: JobObjectCpuRateControlInformation = std::mem::zeroed();
        let mut ret_len2: Dword = 0;
        if QueryInformationJobObject(
            null_mut(),
            JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION_CLASS,
            (&mut rate as *mut JobObjectCpuRateControlInformation) as *mut u8,
            std::mem::size_of::<JobObjectCpuRateControlInformation>() as Dword,
            &mut ret_len2,
        ) != 0
            && (rate.control_flags & JOB_OBJECT_CPU_RATE_CONTROL_ENABLE) != 0
            && (rate.control_flags & JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP) != 0
            && rate.cpu_rate > 0
            && rate.cpu_rate < 10_000
        {
            cpu_rate_cap = Some(rate.cpu_rate);
        }

        (mem_limit, cpu_rate_cap)
    }
}

fn parse_numa_records(rel_query: u32, out: &mut BTreeMap<u32, Vec<u64>>) {
    unsafe {
        let mut len: Dword = 0;
        let _ = GetLogicalProcessorInformationEx(rel_query, null_mut(), &mut len);
        if len == 0 {
            return;
        }
        let mut buf = vec![0u8; len as usize];
        if GetLogicalProcessorInformationEx(rel_query, buf.as_mut_ptr(), &mut len) == 0 {
            return;
        }
        let mut offset = 0usize;
        let total = len as usize;
        let ga_size = std::mem::size_of::<GroupAffinity>();
        while offset + 8 <= total {
            let rel = u32::from_le_bytes(buf[offset..(offset + 4)].try_into().unwrap());
            let rec_size =
                u32::from_le_bytes(buf[(offset + 4)..(offset + 8)].try_into().unwrap()) as usize;
            if rec_size < 8 || offset + rec_size > total {
                break;
            }
            let body = &buf[(offset + 8)..(offset + rec_size)];
            if (rel == RELATION_NUMA_NODE || rel == RELATION_NUMA_NODE_EX)
                && body.len() >= 24 + ga_size
            {
                let node_num = u32::from_le_bytes(body[0..4].try_into().unwrap());
                let group_count = u16::from_le_bytes([body[22], body[23]]).max(1) as usize;
                let mut threads = Vec::new();
                for g in 0..group_count {
                    let goff = 24 + g * ga_size;
                    if goff + ga_size <= body.len() {
                        let ga: GroupAffinity =
                            std::ptr::read_unaligned(body.as_ptr().add(goff) as *const GroupAffinity);
                        threads.extend(expand_group_mask(ga.group, ga.mask));
                    }
                }
                if !threads.is_empty() {
                    threads.sort_unstable();
                    threads.dedup();
                    out.insert(node_num, threads);
                }
            }
            offset += rec_size;
        }
    }
}

pub fn detect_host_profile(vram: Vec<DeviceEntry>, ssd: Vec<DeviceEntry>) -> Profile {
    let mut core_map: Vec<CoreThreads> = Vec::new();
    let mut l1: Vec<CacheEntry> = Vec::new();
    let mut l2: Vec<CacheEntry> = Vec::new();
    let mut l3: Vec<CacheEntry> = Vec::new();
    let mut numa_by_node: BTreeMap<u32, Vec<u64>> = BTreeMap::new();

    // Prefer `RELATION_NUMA_NODE_EX` first so nodes spanning >64 logical CPUs report all groups.
    parse_numa_records(RELATION_NUMA_NODE_EX, &mut numa_by_node);

    unsafe {
        let mut len: Dword = 0;
        let _ = GetLogicalProcessorInformationEx(RELATION_ALL, null_mut(), &mut len);
        if len > 0 {
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(RELATION_ALL, buf.as_mut_ptr(), &mut len) != 0 {
                let mut offset = 0usize;
                let total = len as usize;
                while offset + 8 <= total {
                    let rel =
                        u32::from_le_bytes(buf[offset..(offset + 4)].try_into().unwrap());
                    let rec_size =
                        u32::from_le_bytes(buf[(offset + 4)..(offset + 8)].try_into().unwrap())
                            as usize;
                    if rec_size < 8 || offset + rec_size > total {
                        break;
                    }
                    let body = &buf[(offset + 8)..(offset + rec_size)];

                    match rel {
                        RELATION_PROCESSOR_CORE if body.len() >= 24 + std::mem::size_of::<GroupAffinity>() => {
                            // PROCESSOR_RELATIONSHIP: Flags(1), EfficiencyClass(1), Reserved(20), GroupCount(2), GroupMask[GroupCount]
                            let group_count = u16::from_le_bytes([body[22], body[23]]) as usize;
                            let mut threads = Vec::new();
                            let ga_size = std::mem::size_of::<GroupAffinity>();
                            for g in 0..group_count {
                                let goff = 24 + g * ga_size;
                                if goff + ga_size <= body.len() {
                                    let ga: GroupAffinity =
                                        std::ptr::read_unaligned(body.as_ptr().add(goff) as *const GroupAffinity);
                                    threads.extend(expand_group_mask(ga.group, ga.mask));
                                }
                            }
                            if !threads.is_empty() {
                                let cid = core_map.len() as u64;
                                core_map.push(CoreThreads {
                                    core_id: cid,
                                    threads,
                                });
                            }
                        }
                        RELATION_CACHE if body.len() >= 28 + std::mem::size_of::<GroupAffinity>() => {
                            // CACHE_RELATIONSHIP: Level(1), Associativity(1), LineSize(2), CacheSize(4), Type(4), Reserved(18), GroupCount(2), GroupMasks...
                            let level = body[0];
                            let cache_size =
                                u32::from_le_bytes(body[4..8].try_into().unwrap()) as u64;
                            let cache_type =
                                u32::from_le_bytes(body[8..12].try_into().unwrap());
                            // Type: 0 = Unified, 1 = Instruction, 2 = Data. Keep Unified and Data only!
                            if cache_type == 0 || cache_type == 2 {
                                let group_count =
                                    u16::from_le_bytes([body[30], body[31]]) as usize;
                                let ga_size = std::mem::size_of::<GroupAffinity>();
                                let mut threads = Vec::new();
                                if group_count > 0 && 32 + group_count * ga_size <= body.len() {
                                    for g in 0..group_count {
                                        let goff = 32 + g * ga_size;
                                        let ga: GroupAffinity = std::ptr::read_unaligned(
                                            body.as_ptr().add(goff) as *const GroupAffinity,
                                        );
                                        threads.extend(expand_group_mask(ga.group, ga.mask));
                                    }
                                } else {
                                    let ga: GroupAffinity = std::ptr::read_unaligned(
                                        body.as_ptr().add(32) as *const GroupAffinity,
                                    );
                                    threads.extend(expand_group_mask(ga.group, ga.mask));
                                }
                                if cache_size > 0 && !threads.is_empty() {
                                    let entry = CacheEntry {
                                        size: cache_size,
                                        threads,
                                    };
                                    match level {
                                        1 => l1.push(entry),
                                        2 => l2.push(entry),
                                        3 => l3.push(entry),
                                        _ => {}
                                    }
                                }
                            }
                        }
                        RELATION_NUMA_NODE
                            if numa_by_node.is_empty()
                                && body.len() >= 24 + std::mem::size_of::<GroupAffinity>() =>
                        {
                            let node_num = u32::from_le_bytes(body[0..4].try_into().unwrap());
                            let group_count =
                                u16::from_le_bytes([body[22], body[23]]).max(1) as usize;
                            let ga_size = std::mem::size_of::<GroupAffinity>();
                            let mut threads = Vec::new();
                            for g in 0..group_count {
                                let goff = 24 + g * ga_size;
                                if goff + ga_size <= body.len() {
                                    let ga: GroupAffinity = std::ptr::read_unaligned(
                                        body.as_ptr().add(goff) as *const GroupAffinity,
                                    );
                                    threads.extend(expand_group_mask(ga.group, ga.mask));
                                }
                            }
                            if !threads.is_empty() {
                                numa_by_node.entry(node_num).or_default().extend(threads);
                            }
                        }
                        _ => {}
                    }
                    offset += rec_size;
                }
            }
        }
    }

    // Count only what the operating system lets the process use: process affinity and Job Object
    // CPU hard-cap limits (Section 6).
    let (job_mem_limit, job_cpu_rate) = query_job_object_limits();
    let mut os_places_threads = false;
    let mut allowed_opt = process_allowed_threads();

    if let Some(allowed) = &allowed_opt {
        let keep = |ts: &mut Vec<u64>| ts.retain(|t| allowed.contains(t));
        for c in &mut core_map {
            keep(&mut c.threads);
        }
        core_map.retain(|c| !c.threads.is_empty());
        for level in [&mut l1, &mut l2, &mut l3] {
            for e in level.iter_mut() {
                keep(&mut e.threads);
            }
            level.retain(|e| !e.threads.is_empty());
        }
        for ts in numa_by_node.values_mut() {
            keep(ts);
        }
        numa_by_node.retain(|_, ts| !ts.is_empty());
    }

    if let Some(rate) = job_cpu_rate {
        let cur_threads: usize = core_map.iter().map(|c| c.threads.len()).sum();
        let cap_threads = (((cur_threads as u64) * (rate as u64)).div_ceil(10_000)).max(1) as usize;
        if cap_threads < cur_threads {
            let mut picked = Vec::with_capacity(cap_threads);
            let mut depth = 0usize;
            while picked.len() < cap_threads {
                let before = picked.len();
                for c in &core_map {
                    if picked.len() < cap_threads
                        && let Some(&t) = c.threads.get(depth)
                    {
                        picked.push(t);
                    }
                }
                if picked.len() == before {
                    break;
                }
                depth += 1;
            }
            picked.sort_unstable();
            os_places_threads = true;
            let keep = |ts: &mut Vec<u64>| ts.retain(|t| picked.binary_search(t).is_ok());
            for c in &mut core_map {
                keep(&mut c.threads);
            }
            core_map.retain(|c| !c.threads.is_empty());
            for level in [&mut l1, &mut l2, &mut l3] {
                for e in level.iter_mut() {
                    keep(&mut e.threads);
                }
                level.retain(|e| !e.threads.is_empty());
            }
            for ts in numa_by_node.values_mut() {
                keep(ts);
            }
            numa_by_node.retain(|_, ts| !ts.is_empty());
            allowed_opt = Some(picked);
        }
    }
    let _ = allowed_opt;

    let fallback_threads = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);
    if core_map.is_empty() {
        for t in 0..fallback_threads {
            core_map.push(CoreThreads {
                core_id: t,
                threads: vec![t],
            });
        }
    }
    let cores = (core_map.len() as u64).max(1);
    let all_threads: Vec<u64> = core_map.iter().flat_map(|c| c.threads.iter().copied()).collect();
    let threads = (all_threads.len() as u64).max(cores);

    if l1.is_empty() {
        for c in &core_map {
            l1.push(CacheEntry {
                size: 48 * 1024,
                threads: c.threads.clone(),
            });
        }
    }
    if l2.is_empty() {
        for c in &core_map {
            l2.push(CacheEntry {
                size: 1024 * 1024,
                threads: c.threads.clone(),
            });
        }
    }

    // What the process may take is the physical memory that is available and, within it, what
    // the system will still let this process commit. The two differ once something has been
    // committed that is not memory of this process's own: the reservation of a GPU's memory,
    // made before this profile is taken, is charged against the commit limit in full.
    let mut avail_ram = unsafe {
        let mut ms: MemoryStatusEx = std::mem::zeroed();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as Dword;
        if GlobalMemoryStatusEx(&mut ms) != 0 && ms.ull_avail_phys > 0 {
            if ms.ull_avail_page_file > 0 {
                ms.ull_avail_phys.min(ms.ull_avail_page_file)
            } else {
                ms.ull_avail_phys
            }
        } else {
            4 * 1024 * 1024 * 1024
        }
    };
    if let Some(lim) = job_mem_limit {
        avail_ram = avail_ram.min(lim);
    }

    let (ram, real_node_ids): (Vec<RamNode>, Vec<u32>) = if numa_by_node.is_empty() {
        (
            vec![RamNode {
                size: avail_ram,
                threads: all_threads,
            }],
            Vec::new(),
        )
    } else {
        // Query real per-node available memory via `GetNumaAvailableMemoryNodeEx` and scale/clamp
        // to `avail_ram` (which already reflects GlobalMemoryStatusEx & Job Object limits).
        let mut per_node_raw: Vec<(u32, Vec<u64>, u64)> = Vec::with_capacity(numa_by_node.len());
        let mut raw_sum: u128 = 0;
        for (node_num, ts) in numa_by_node {
            let mut node_avail: u64 = 0;
            let ok = unsafe { GetNumaAvailableMemoryNodeEx(node_num as u16, &mut node_avail) };
            let sz = if ok != 0 { node_avail } else { 0 };
            raw_sum += sz as u128;
            per_node_raw.push((node_num, ts, sz));
        }
        let ids: Vec<u32> = per_node_raw.iter().map(|(id, _, _)| *id).collect();
        let nodes: Vec<RamNode> = if raw_sum > 0 {
            let cap = (avail_ram as u128).min(raw_sum);
            per_node_raw
                .into_iter()
                .map(|(_, ts, sz)| RamNode {
                    size: ((sz as u128) * cap / raw_sum) as u64,
                    threads: ts,
                })
                .collect()
        } else {
            let per_node = avail_ram / (per_node_raw.len() as u64);
            per_node_raw
                .into_iter()
                .map(|(_, ts, _)| RamNode {
                    size: per_node,
                    threads: ts,
                })
                .collect()
        };
        (nodes, ids)
    };
    let _ = WIN_NUMA_NODE_IDS.set(real_node_ids);

    Profile {
        cores,
        threads,
        core_map,
        l1,
        l2,
        l3,
        ram,
        vram,
        ssd,
        os_places_threads,
    }
}

pub struct WinThreadPlacer;

impl ThreadPlacer for WinThreadPlacer {
    fn place_current_thread(&self, hw_thread: u64, os_places_threads: bool) {
        if os_places_threads {
            return;
        }
        let group = (hw_thread / 64) as u16;
        let bit = (hw_thread % 64) as u32;
        let ga = GroupAffinity {
            mask: 1usize << bit,
            group,
            reserved: [0; 3],
        };
        unsafe {
            let _ = SetThreadGroupAffinity(GetCurrentThread(), &ga, null_mut());
        }
    }

    fn elevate_io_thread(&self) {
        // THREAD_PRIORITY_HIGHEST (2): DMA submission thread (`supi-loader` / calibration probe)
        // sleeps on condvars/fences almost all the time and needs immediate wakeup to issue
        // Vulkan / overlapped NVMe batches without waiting behind pinned compute workers.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), 2);
        }
    }
}

// 0 = unprobed, 1 = available, 2 = refused
static LARGE_PAGES_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static LOCK_PRIV_INIT: OnceLock<bool> = OnceLock::new();
static PIN_REFUSED_STATE: AtomicBool = AtomicBool::new(false);

/// Returns `true` when Windows Virtualization-Based Security (VBS / HVCI) is running.
/// Under VBS, `MEM_LARGE_PAGES` reservations incur heavy Hyper-V nested-page-table / memory
/// compaction overhead and measurable 2D NTT throughput loss compared to 4 KiB pages.
fn windows_vbs_active() -> bool {
    const SYSTEM_CODEINTEGRITY_INFORMATION_CLASS: u32 = 103;
    const SYSTEM_ISOLATED_USER_MODE_INFORMATION_CLASS: u32 = 165;
    const CODEINTEGRITY_OPTION_HVCI_KMCI_ENABLED: u32 = 0x0400;

    #[repr(C)]
    struct SystemCodeIntegrityInfo {
        length: u32,
        options: u32,
    }

    unsafe {
        let mut ium = [0u8; 16];
        let mut ret_len = 0u32;
        if NtQuerySystemInformation(
            SYSTEM_ISOLATED_USER_MODE_INFORMATION_CLASS,
            ium.as_mut_ptr() as *mut std::ffi::c_void,
            ium.len() as u32,
            &mut ret_len,
        ) == 0
            && (ium[0] & 0x03) != 0
        {
            return true;
        }
        let mut sci = SystemCodeIntegrityInfo {
            length: std::mem::size_of::<SystemCodeIntegrityInfo>() as u32,
            options: 0,
        };
        if NtQuerySystemInformation(
            SYSTEM_CODEINTEGRITY_INFORMATION_CLASS,
            (&mut sci as *mut SystemCodeIntegrityInfo) as *mut std::ffi::c_void,
            sci.length,
            &mut ret_len,
        ) == 0
            && (sci.options & CODEINTEGRITY_OPTION_HVCI_KMCI_ENABLED) != 0
        {
            return true;
        }
    }
    false
}

/// Enable `SeLockMemoryPrivilege` in the current process token when the account holds it
/// (Windows starts this privilege in the Disabled state until explicitly adjusted).
fn try_enable_lock_memory_privilege() -> bool {
    *LOCK_PRIV_INIT.get_or_init(|| unsafe {
        let mut token: Handle = null_mut();
        if OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
            &mut token,
        ) == 0
            || token.is_null()
        {
            return false;
        }
        let priv_name = to_wide_null(OsStr::new("SeLockMemoryPrivilege"));
        let mut luid = Luid::default();
        let ok = if LookupPrivilegeValueW(null(), priv_name.as_ptr(), &mut luid) != 0 {
            let tp = TokenPrivileges {
                privilege_count: 1,
                privileges: [LuidAndAttributes {
                    luid,
                    attributes: SE_PRIVILEGE_ENABLED,
                }],
            };
            AdjustTokenPrivileges(token, 0, &tp, 0, null_mut(), null_mut()) != 0
                && GetLastError() == ERROR_SUCCESS
        } else {
            false
        };
        let _ = CloseHandle(token);
        ok
    })
}
/// Ranges `(base_addr, len)` reserved with `MEM_LARGE_PAGES` (already committed & locked).
static LARGE_PAGE_REGIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Total bytes currently locked in `MEM_LARGE_PAGES` regions.
static LARGE_PAGES_LOCKED_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Smallest `huge_len` for which `MEM_LARGE_PAGES` failed so larger requests never stall compaction.
static LARGE_PAGES_FAIL_FLOOR: AtomicUsize = AtomicUsize::new(usize::MAX);
/// Most pieces that a large-page region which goes back in pieces is made of. A piece is one large
/// page until the region is larger than this many of them.
const LARGE_REGION_MAX_PIECES: usize = 1024;

/// Dynamic headroom currently safe to lock with `MEM_LARGE_PAGES`, always leaving at least
/// `max(avail / 8, min(avail / 6, 4 GiB))` of currently available physical RAM unlocked for
/// Windows, WDDM/GPU drivers, and file-system caches.
fn large_pages_available_headroom_bytes() -> usize {
    let avail = unsafe {
        let mut ms: MemoryStatusEx = std::mem::zeroed();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as Dword;
        if GlobalMemoryStatusEx(&mut ms) != 0 && ms.ull_avail_phys > 0 {
            ms.ull_avail_phys
        } else {
            0
        }
    };
    let reserve = (avail / 6)
        .min(4u64 * 1024 * 1024 * 1024)
        .max(avail / 8);
    avail.saturating_sub(reserve).min(usize::MAX as u64) as usize
}

/// Probe once whether 2 MiB `MEM_LARGE_PAGES` are enabled and permitted on this host (VBS off +
/// `SeLockMemoryPrivilege`), returning the OS large-page size (`GetLargePageMinimum()`) on success.
unsafe fn probe_large_page_min(nnd: Dword) -> Option<usize> {
    let state = LARGE_PAGES_STATE.load(Ordering::Relaxed);
    if state == 2 {
        return None;
    }
    let lp_min = unsafe { GetLargePageMinimum() };
    if lp_min == 0 {
        LARGE_PAGES_STATE.store(2, Ordering::Relaxed);
        return None;
    }
    if state == 1 {
        return Some(lp_min);
    }
    if !windows_vbs_active() && try_enable_lock_memory_privilege() {
        // Probe a single minimum-sized large page first so an unprivileged token fails
        // instantaneously instead of compacting hundreds of MiB of physical RAM.
        let probe = unsafe {
            VirtualAllocExNuma(
                GetCurrentProcess(),
                null_mut(),
                lp_min,
                MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                PAGE_READWRITE,
                nnd,
            )
        };
        if !probe.is_null() {
            let _ = unsafe { VirtualFree(probe, 0, MEM_RELEASE) };
            LARGE_PAGES_STATE.store(1, Ordering::Relaxed);
            return Some(lp_min);
        }
    }
    LARGE_PAGES_STATE.store(2, Ordering::Relaxed);
    None
}

fn record_large_page_region(base: *mut u8, len: usize) {
    LARGE_PAGE_REGIONS.lock().unwrap().push((base as usize, len));
    LARGE_PAGES_LOCKED_BYTES.fetch_add(len, Ordering::Relaxed);
}

fn is_in_large_page_region(ptr: *mut u8, len: usize) -> bool {
    let start = ptr as usize;
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let regions = LARGE_PAGE_REGIONS.lock().unwrap();
    regions
        .iter()
        .any(|&(b, l)| start >= b && end <= b.saturating_add(l))
}

fn remove_large_page_region(base: *mut u8) {
    let addr = base as usize;
    let mut regions = LARGE_PAGE_REGIONS.lock().unwrap();
    let mut removed = 0usize;
    regions.retain(|&(b, l)| {
        if b == addr {
            removed = removed.saturating_add(l);
            false
        } else {
            true
        }
    });
    count_unlocked_large_pages(removed);
}

/// Takes `[base, base + len)` out of the recorded ranges: the part of a region that goes back in
/// pieces, whose neighbours stay.
fn remove_large_page_range(base: *mut u8, len: usize) {
    let (from, to) = (base as usize, base as usize + len);
    let mut regions = LARGE_PAGE_REGIONS.lock().unwrap();
    let mut removed = 0usize;
    for (b, l) in std::mem::take(&mut *regions) {
        let (cut_from, cut_to) = (from.max(b), to.min(b + l));
        if cut_from >= cut_to {
            regions.push((b, l));
            continue;
        }
        removed += cut_to - cut_from;
        if b < cut_from {
            regions.push((b, cut_from - b));
        }
        if cut_to < b + l {
            regions.push((cut_to, b + l - cut_to));
        }
    }
    count_unlocked_large_pages(removed);
}

fn count_unlocked_large_pages(removed: usize) {
    if removed > 0 {
        let _ = LARGE_PAGES_LOCKED_BYTES.try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |cur| Some(cur.saturating_sub(removed)),
        );
        if LARGE_PAGES_LOCKED_BYTES.load(Ordering::Relaxed) == 0 {
            LARGE_PAGES_FAIL_FLOOR.store(usize::MAX, Ordering::Relaxed);
        }
    }
}

pub struct WinRegionMapper;

impl RegionMapper for WinRegionMapper {
    fn reserve_region(
        &self,
        bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        if bytes == 0 {
            return None;
        }
        let nnd = real_numa_node(numa_node);
        unsafe {
            let mut rep = MappingReport::default();
            if let Some(lp_min) = probe_large_page_min(nnd) {
                if bytes >= lp_min {
                    let huge_len = bytes.div_ceil(lp_min) * lp_min;
                    let headroom = large_pages_available_headroom_bytes();
                    let fail_floor = LARGE_PAGES_FAIL_FLOOR.load(Ordering::Relaxed);
                    if huge_len < fail_floor && huge_len <= headroom {
                        let p = VirtualAllocExNuma(
                            GetCurrentProcess(),
                            null_mut(),
                            huge_len,
                            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                            PAGE_READWRITE,
                            nnd,
                        );
                        if !p.is_null() {
                            record_large_page_region(p, huge_len);
                            rep.huge_pages_used = true;
                            rep.backing_fixed = true;
                            rep.pinned_used = true;
                            return Some((p, huge_len, rep));
                        }
                        LARGE_PAGES_FAIL_FLOOR.fetch_min(huge_len, Ordering::Relaxed);
                    }
                    rep.huge_pages_refused = true;
                }
            } else {
                rep.huge_pages_refused = true;
            }

            let ord_len = bytes.div_ceil(65_536) * 65_536;
            let p = VirtualAllocExNuma(
                GetCurrentProcess(),
                null_mut(),
                ord_len,
                MEM_RESERVE,
                PAGE_READWRITE,
                nnd,
            );
            if p.is_null() {
                None
            } else {
                Some((p, ord_len, rep))
            }
        }
    }

    fn reserve_bounded_large_region(
        &self,
        max_bytes: usize,
        min_bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        if max_bytes == 0 || min_bytes > max_bytes {
            return None;
        }
        let nnd = real_numa_node(numa_node);
        unsafe {
            let lp_min = probe_large_page_min(nnd)?;
            let min_aligned = min_bytes.max(lp_min).div_ceil(lp_min) * lp_min;
            let headroom = (large_pages_available_headroom_bytes() / lp_min) * lp_min;
            let fail_floor = LARGE_PAGES_FAIL_FLOOR.load(Ordering::Relaxed);
            let mut want = ((max_bytes / lp_min) * lp_min).min(headroom);
            if fail_floor != usize::MAX {
                want = want.min(fail_floor.saturating_sub(lp_min));
            }
            for _ in 0..6 {
                if want < min_aligned || want == 0 {
                    break;
                }
                let p = VirtualAllocExNuma(
                    GetCurrentProcess(),
                    null_mut(),
                    want,
                    MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                    PAGE_READWRITE,
                    nnd,
                );
                if !p.is_null() {
                    record_large_page_region(p, want);
                    let rep = MappingReport {
                        huge_pages_used: true,
                        backing_fixed: true,
                        pinned_used: true,
                        ..MappingReport::default()
                    };
                    return Some((p, want, rep));
                }
                LARGE_PAGES_FAIL_FLOOR.fetch_min(want, Ordering::Relaxed);
                let next = (((want / 4) * 3) / lp_min) * lp_min;
                if next >= want {
                    break;
                }
                want = next;
            }
            None
        }
    }

    /// Windows takes large pages back only as it gave them, an allocation at a time: no part of
    /// one can be decommitted or released. A region that has to go back in pieces is therefore
    /// made of as many allocations, at addresses that follow one another.
    fn reserve_large_region_in_pieces(
        &self,
        max_bytes: usize,
        min_bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        if max_bytes == 0 || min_bytes > max_bytes {
            return None;
        }
        let nnd = real_numa_node(numa_node);
        let lp_min = unsafe { probe_large_page_min(nnd)? };
        let piece = lp_min.max((max_bytes / LARGE_REGION_MAX_PIECES).next_power_of_two());
        let least = min_bytes.div_ceil(piece).max(1) * piece;
        let fail_floor = LARGE_PAGES_FAIL_FLOOR.load(Ordering::Relaxed);
        let want = max_bytes
            .min(large_pages_available_headroom_bytes())
            .min(fail_floor.saturating_sub(1))
            / piece
            * piece;
        if want < least {
            return None;
        }
        // The addresses are found with a reservation that is let go again before the pieces are
        // put there. Another thread may take some of them in between, and then new ones are
        // looked for.
        for _ in 0..3 {
            let range = unsafe {
                VirtualAllocExNuma(
                    GetCurrentProcess(),
                    null_mut(),
                    want + piece,
                    MEM_RESERVE,
                    PAGE_READWRITE,
                    nnd,
                )
            };
            if range.is_null() {
                return None;
            }
            let base = (range as usize).next_multiple_of(piece);
            unsafe {
                let _ = VirtualFree(range, 0, MEM_RELEASE);
            }
            let mut len = 0usize;
            let mut taken = false;
            while len < want {
                let at = (base + len) as *mut u8;
                let p = unsafe {
                    VirtualAllocExNuma(
                        GetCurrentProcess(),
                        at,
                        piece,
                        MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                        PAGE_READWRITE,
                        nnd,
                    )
                };
                if p.is_null() {
                    taken = unsafe { GetLastError() } == ERROR_INVALID_ADDRESS;
                    break;
                }
                len += piece;
            }
            let region = base as *mut u8;
            if len > 0 {
                record_large_page_region(region, len);
            }
            if len >= least && !taken {
                if len < want {
                    LARGE_PAGES_FAIL_FLOOR.fetch_min(len + piece, Ordering::Relaxed);
                }
                let rep = MappingReport {
                    huge_pages_used: true,
                    backing_fixed: true,
                    pinned_used: true,
                    piece_bytes: piece,
                    ..MappingReport::default()
                };
                return Some((region, len, rep));
            }
            if len > 0 {
                unsafe { self.release_pieces(region, len, piece) };
            }
            if !taken {
                LARGE_PAGES_FAIL_FLOOR.fetch_min(len + piece, Ordering::Relaxed);
                return None;
            }
        }
        None
    }

    unsafe fn release_pieces(&self, ptr: *mut u8, len: usize, piece_bytes: usize) {
        if ptr.is_null() || piece_bytes == 0 {
            return;
        }
        remove_large_page_range(ptr, len);
        for off in (0..len).step_by(piece_bytes) {
            unsafe {
                let _ = VirtualFree(ptr.add(off), 0, MEM_RELEASE);
            }
        }
    }

    fn reserve_decommittable_region(
        &self,
        bytes: usize,
        numa_node: usize,
    ) -> Option<(*mut u8, usize, MappingReport)> {
        if bytes == 0 {
            return None;
        }
        let nnd = real_numa_node(numa_node);
        let ord_len = bytes.div_ceil(65_536) * 65_536;
        let rep = MappingReport {
            huge_pages_refused: true,
            ..MappingReport::default()
        };
        unsafe {
            let p = VirtualAllocExNuma(
                GetCurrentProcess(),
                null_mut(),
                ord_len,
                MEM_RESERVE,
                PAGE_READWRITE,
                nnd,
            );
            if p.is_null() {
                None
            } else {
                Some((p, ord_len, rep))
            }
        }
    }

    fn commit_range(
        &self,
        ptr: *mut u8,
        len: usize,
        numa_node: usize,
    ) -> Result<MappingReport, ()> {
        let mut rep = MappingReport::default();
        if is_in_large_page_region(ptr, len) {
            // Already committed and locked via `MEM_LARGE_PAGES` during `reserve_region`.
            rep.huge_pages_used = true;
            rep.backing_fixed = true;
            rep.pinned_used = true;
            return Ok(rep);
        }
        let nnd = real_numa_node(numa_node);
        unsafe {
            let c = VirtualAllocExNuma(
                GetCurrentProcess(),
                ptr,
                len,
                MEM_COMMIT,
                PAGE_READWRITE,
                nnd,
            );
            if c.is_null() {
                return Err(());
            }
            if PIN_REFUSED_STATE.load(Ordering::Relaxed) {
                rep.pin_refused = true;
            } else if VirtualLock(ptr, len) != 0 {
                rep.pinned_used = true;
            } else {
                PIN_REFUSED_STATE.store(true, Ordering::Relaxed);
                rep.pin_refused = true;
            }
            Ok(rep)
        }
    }

    unsafe fn decommit_range(&self, ptr: *mut u8, len: usize) {
        if !ptr.is_null() && len > 0 && !is_in_large_page_region(ptr, len) {
            unsafe {
                let _ = VirtualFree(ptr, len, MEM_DECOMMIT);
            }
        }
    }

    unsafe fn release_region(&self, base: *mut u8, _reserved_len: usize) {
        if !base.is_null() {
            remove_large_page_region(base);
            unsafe {
                let _ = VirtualFree(base, 0, MEM_RELEASE);
            }
        }
    }
}

pub static WIN_THREAD_PLACER: WinThreadPlacer = WinThreadPlacer;
pub static WIN_REGION_MAPPER: WinRegionMapper = WinRegionMapper;

fn query_free_disk_bytes(path: &Path) -> Option<u64> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let wide = to_wide_null(parent.as_os_str());
    let mut avail = 0u64;
    let mut total = 0u64;
    let mut total_free = 0u64;
    unsafe {
        if GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut total_free) != 0 {
            Some(avail)
        } else {
            None
        }
    }
}

struct AlignedBounce {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedBounce {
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

const SSD_MAX_IRP_BYTES: usize = 8 * 1024 * 1024;

pub struct WinSsdMember {
    id: String,
    handle: Handle,
    cap_bytes: u64,
    allocated_len: AtomicU64,
    grow_mu: Mutex<()>,
    direct_io: bool,
    is_raw_device: bool,
    alloc: Mutex<MemberSpanAlloc>,
    events: Mutex<Vec<Handle>>,
}

unsafe impl Send for WinSsdMember {}
unsafe impl Sync for WinSsdMember {}

impl Drop for WinSsdMember {
    fn drop(&mut self) {
        if let Ok(mut pool) = self.events.lock() {
            for ev in pool.drain(..) {
                if !ev.is_null() {
                    unsafe {
                        let _ = CloseHandle(ev);
                    }
                }
            }
        }
        if self.handle != INVALID_HANDLE_VALUE && !self.handle.is_null() {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

fn is_raw_windows_device_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    let lower = s.to_ascii_lowercase();
    lower.starts_with(r"\\.\physicaldrive")
        || lower.starts_with(r"\\.\volume{")
        || lower.starts_with(r"\\?\physicaldrive")
        || lower.starts_with(r"\\?\volume{")
        || lower.starts_with(r"\\?\globalroot\device\harddisk")
        || (lower.starts_with(r"\\.\") && lower.len() == 6 && lower.ends_with(':'))
}

impl WinSsdMember {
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
        let next = (required_end.div_ceil(4096) * 4096).min(self.cap_bytes);
        unsafe {
            if SetFilePointerEx(self.handle, next as i64, null_mut(), 0) == 0
                || SetEndOfFile(self.handle) == 0
            {
                return Err(StoreError::DeviceLost);
            }
            let _ = SetFileValidData(self.handle, next as i64);
        }
        self.allocated_len.store(next, Ordering::Release);
        Ok(())
    }

    unsafe fn take_event(&self) -> Option<Handle> {
        if let Some(ev) = self.events.lock().unwrap().pop() {
            unsafe {
                let _ = ResetEvent(ev);
            }
            return Some(ev);
        }
        let ev = unsafe { CreateEventW(null(), 1, 0, null()) };
        if ev.is_null() { None } else { Some(ev) }
    }

    fn put_events(&self, returned: &mut Vec<Handle>) {
        if returned.is_empty() {
            return;
        }
        let mut pool = self.events.lock().unwrap();
        for ev in returned.drain(..) {
            if ev.is_null() {
                continue;
            }
            if pool.len() < 128 {
                pool.push(ev);
            } else {
                unsafe {
                    let _ = CloseHandle(ev);
                }
            }
        }
    }

    pub fn open(path: &Path, reserve_override: Option<u64>) -> Result<(DeviceEntry, Arc<dyn ExtentMember>), String> {
        let is_raw = is_raw_windows_device_path(path);
        let disp = if is_raw { OPEN_EXISTING } else { OPEN_ALWAYS };
        let wide = to_wide_null(path.as_os_str());
        unsafe {
            // Try opening with direct I/O + overlapped first!
            let mut direct_io = true;
            let mut h = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                null(),
                disp,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                null_mut(),
            );
            if h == INVALID_HANDLE_VALUE {
                direct_io = false;
                h = CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    null(),
                    disp,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
                    null_mut(),
                );
                if h == INVALID_HANDLE_VALUE {
                    return Err(format!(
                        "Failed to open SSD path '{}' (Win32 error {})",
                        path.display(),
                        GetLastError()
                    ));
                }
            }

            let (target_aligned, allocated_len) = if is_raw {
                let mut len_info: i64 = 0;
                let mut ret_bytes: Dword = 0;
                if DeviceIoControl(
                    h,
                    IOCTL_DISK_GET_LENGTH_INFO,
                    null(),
                    0,
                    (&mut len_info as *mut i64) as *mut std::ffi::c_void,
                    std::mem::size_of::<i64>() as Dword,
                    &mut ret_bytes,
                    null_mut(),
                ) == 0
                    || len_info <= 0
                {
                    let err = GetLastError();
                    let _ = CloseHandle(h);
                    return Err(format!(
                        "Failed to query raw NVMe length via IOCTL_DISK_GET_LENGTH_INFO for '{}' (Win32 error {err})",
                        path.display()
                    ));
                }
                let dev_bytes = len_info as u64;
                let cap = (reserve_override.map_or(dev_bytes, |r| r.min(dev_bytes)) / 4096) * 4096;
                if cap == 0 {
                    let _ = CloseHandle(h);
                    return Err(format!(
                        "Raw NVMe device '{}' has 0 usable aligned bytes",
                        path.display()
                    ));
                }
                (cap, cap)
            } else {
                let mut existing_size: i64 = 0;
                let _ = GetFileSizeEx(h, &mut existing_size);
                let cur_bytes = (existing_size.max(0)) as u64;

                if let Some(req) = reserve_override {
                    let target_aligned = (req / 4096) * 4096;
                    if target_aligned == 0 {
                        let _ = CloseHandle(h);
                        return Err(format!(
                            "SSD path '{}' has 0 usable aligned bytes",
                            path.display()
                        ));
                    }
                    if cur_bytes < target_aligned {
                        if SetFilePointerEx(h, target_aligned as i64, null_mut(), 0) == 0
                            || SetEndOfFile(h) == 0
                        {
                            let err = GetLastError();
                            let _ = CloseHandle(h);
                            return Err(format!(
                                "Failed to preallocate SSD file '{}' to {} B (Win32 error {})",
                                path.display(),
                                target_aligned,
                                err
                            ));
                        }
                        let _ = SetFileValidData(h, target_aligned as i64);
                    }
                    (target_aligned, cur_bytes.max(target_aligned))
                } else {
                    // Report available volume space to the planner, but initially preallocate only
                    // the 128 KiB record header region and grow on demand to what the run requires
                    // (Section 6: "of SSD what the run requires").
                    let free = query_free_disk_bytes(path).unwrap_or(256 * 1024 * 1024);
                    let target_aligned = (cur_bytes
                        .saturating_add(free.saturating_sub(512 * 1024 * 1024))
                        .max(cur_bytes)
                        / 4096)
                        * 4096;
                    if target_aligned == 0 {
                        let _ = CloseHandle(h);
                        return Err(format!(
                            "SSD path '{}' has 0 usable aligned bytes",
                            path.display()
                        ));
                    }
                    let init_len = cur_bytes.max(RECORD_INIT_BYTES.min(target_aligned));
                    if cur_bytes < init_len {
                        if SetFilePointerEx(h, init_len as i64, null_mut(), 0) == 0
                            || SetEndOfFile(h) == 0
                        {
                            let err = GetLastError();
                            let _ = CloseHandle(h);
                            return Err(format!(
                                "Failed to initialize SSD file '{}' to {} B (Win32 error {})",
                                path.display(),
                                init_len,
                                err
                            ));
                        }
                        let _ = SetFileValidData(h, init_len as i64);
                    }
                    (target_aligned, init_len)
                }
            };

            let id = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ssd")
                .to_string();
            let entry = DeviceEntry {
                id: id.clone(),
                size: target_aligned,
                align: 4096,
            };
            let member = Arc::new(Self {
                id,
                handle: h,
                cap_bytes: target_aligned,
                allocated_len: AtomicU64::new(allocated_len),
                grow_mu: Mutex::new(()),
                direct_io,
                is_raw_device: is_raw,
                alloc: Mutex::new(MemberSpanAlloc::new()),
                events: Mutex::new(Vec::with_capacity(64)),
            });
            Ok((entry, member))
        }
    }
}

struct InFlightOp {
    overlapped: Box<Overlapped>,
    event: Handle,
    bounce: Option<AlignedBounce>,
    host_offset: usize,
    len: usize,
}

// The buffers and the event belong to the operation alone, and any thread may wait for it.
unsafe impl Send for InFlightOp {}

impl Drop for InFlightOp {
    fn drop(&mut self) {
        if !self.event.is_null() {
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

unsafe fn cancel_and_drain_inflight(handle: Handle, ops: Vec<InFlightOp>) {
    for mut op in ops {
        unsafe {
            let _ = CancelIoEx(handle, op.overlapped.as_mut());
            if WaitForSingleObject(op.event, 500) == WAIT_TIMEOUT {
                // Keep kernel DMA targets pinned if driver refuses to complete cancellation promptly.
                std::mem::forget(op);
            } else {
                let mut dummy: Dword = 0;
                let _ = GetOverlappedResult(handle, op.overlapped.as_mut(), &mut dummy, 0);
            }
        }
    }
}

impl ExtentMember for WinSsdMember {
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
        self.submit_read(ranges, host_buf)?()
    }
    fn submit_read<'a>(
        &'a self,
        ranges: &[ByteRange],
        host_buf: &'a mut [u8],
    ) -> Result<engine::store::PendingIo<'a>, StoreError> {
        if ranges.is_empty() {
            return Ok(Box::new(|| Ok(())));
        }
        let mut inflight: Vec<InFlightOp>;
        unsafe {
            // Submit all ranges in flight at once via OVERLAPPED I/O, splitting large transfers
            // into 8 MiB sub-IRPs to drive multi-queue NVMe depth (Section 10)!
            let est_ops: usize = ranges
                .iter()
                .map(|r| r.len.div_ceil(SSD_MAX_IRP_BYTES))
                .sum();
            inflight = Vec::with_capacity(est_ops);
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
                    cancel_and_drain_inflight(self.handle, inflight);
                    return Err(StoreError::IoFailed);
                }
                if self.direct_io && (r.device_offset & 4095) != 0 {
                    cancel_and_drain_inflight(self.handle, inflight);
                    return Err(StoreError::IoFailed);
                }
                let mut sub_off = 0usize;
                while sub_off < r.len {
                    let sub_len = (r.len - sub_off).min(SSD_MAX_IRP_BYTES);
                    let dev_off = r.device_offset + (sub_off as u64);
                    let host_off = r.host_offset + sub_off;
                    let dst_ptr = host_buf.as_mut_ptr().add(host_off);
                    let is_aligned = ((dst_ptr as usize) & 4095) == 0
                        && (sub_len & 4095) == 0
                        && (dev_off & 4095) == 0;

                    let Some(ev) = self.take_event() else {
                        cancel_and_drain_inflight(self.handle, inflight);
                        return Err(StoreError::IoFailed);
                    };
                    let mut ov = Box::new(Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset: (dev_off & 0xFFFF_FFFF) as Dword,
                        offset_high: (dev_off >> 32) as Dword,
                        h_event: ev,
                    });

                    let (io_ptr, io_len, bounce) = if !self.direct_io || is_aligned {
                        (dst_ptr, sub_len as Dword, None)
                    } else {
                        let al_len = sub_len.div_ceil(4096) * 4096;
                        let Some(b) = AlignedBounce::new(al_len) else {
                            let _ = CloseHandle(ev);
                            cancel_and_drain_inflight(self.handle, inflight);
                            return Err(StoreError::IoFailed);
                        };
                        (b.ptr, al_len as Dword, Some(b))
                    };

                    let mut done: Dword = 0;
                    let ok = ReadFile(self.handle, io_ptr, io_len, &mut done, ov.as_mut());
                    if ok == 0 && GetLastError() != ERROR_IO_PENDING {
                        let _ = CloseHandle(ev);
                        cancel_and_drain_inflight(self.handle, inflight);
                        return Err(StoreError::IoFailed);
                    }
                    inflight.push(InFlightOp {
                        overlapped: ov,
                        event: ev,
                        bounce,
                        host_offset: host_off,
                        len: sub_len,
                    });
                    sub_off += sub_len;
                }
            }
        }
        let start = std::time::Instant::now();
        Ok(Box::new(move || {
            unsafe {
                // Reap all in-flight operations within the bounded SSD transfer timeout (Section 11)!
                let mut returned_events: Vec<Handle> = Vec::with_capacity(inflight.len());
                let mut iter = inflight.into_iter();
                while let Some(mut op) = iter.next() {
                    let elapsed_ms =
                        start.elapsed().as_millis().min(SSD_IO_TIMEOUT_MS as u128) as Dword;
                    let rem_ms = SSD_IO_TIMEOUT_MS.saturating_sub(elapsed_ms);
                    let wait_rc = WaitForSingleObject(op.event, rem_ms);
                    if wait_rc == WAIT_TIMEOUT {
                        let mut rest = Vec::with_capacity(iter.len() + 1);
                        rest.push(op);
                        rest.extend(iter);
                        cancel_and_drain_inflight(self.handle, rest);
                        self.put_events(&mut returned_events);
                        return Err(StoreError::DeviceLost);
                    }
                    let mut transferred: Dword = 0;
                    if wait_rc != WAIT_OBJECT_0
                        || GetOverlappedResult(
                            self.handle,
                            op.overlapped.as_mut(),
                            &mut transferred,
                            0,
                        ) == 0
                        || (transferred as usize) < op.len
                    {
                        let rest: Vec<InFlightOp> = iter.collect();
                        cancel_and_drain_inflight(self.handle, rest);
                        self.put_events(&mut returned_events);
                        return Err(StoreError::IoFailed);
                    }
                    if let Some(b) = &op.bounce {
                        std::ptr::copy_nonoverlapping(
                            b.ptr,
                            host_buf.as_mut_ptr().add(op.host_offset),
                            op.len,
                        );
                    }
                    returned_events.push(std::mem::replace(&mut op.event, null_mut()));
                }
                self.put_events(&mut returned_events);
            }
            Ok(())
        }))
    }
    fn write(&self, ranges: &[ByteRange], host_buf: &[u8]) -> Result<(), StoreError> {
        self.submit_write(ranges, host_buf)?()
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
        let mut inflight: Vec<InFlightOp>;
        unsafe {
            let est_ops: usize = ranges
                .iter()
                .map(|r| r.len.div_ceil(SSD_MAX_IRP_BYTES))
                .sum();
            inflight = Vec::with_capacity(est_ops);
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
                    cancel_and_drain_inflight(self.handle, inflight);
                    return Err(StoreError::IoFailed);
                }
                if self.direct_io && ((r.device_offset & 4095) != 0 || (r.len & 4095) != 0) {
                    cancel_and_drain_inflight(self.handle, inflight);
                    return Err(StoreError::IoFailed);
                }
                let mut sub_off = 0usize;
                while sub_off < r.len {
                    let sub_len = (r.len - sub_off).min(SSD_MAX_IRP_BYTES);
                    let dev_off = r.device_offset + (sub_off as u64);
                    let host_off = r.host_offset + sub_off;
                    let src_ptr = host_buf.as_ptr().add(host_off);
                    let is_aligned = ((src_ptr as usize) & 4095) == 0
                        && (sub_len & 4095) == 0
                        && (dev_off & 4095) == 0;

                    let Some(ev) = self.take_event() else {
                        cancel_and_drain_inflight(self.handle, inflight);
                        return Err(StoreError::IoFailed);
                    };
                    let mut ov = Box::new(Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset: (dev_off & 0xFFFF_FFFF) as Dword,
                        offset_high: (dev_off >> 32) as Dword,
                        h_event: ev,
                    });

                    let (io_ptr, io_len, bounce) = if !self.direct_io || is_aligned {
                        (src_ptr, sub_len as Dword, None)
                    } else {
                        let Some(b) = AlignedBounce::new(sub_len) else {
                            let _ = CloseHandle(ev);
                            cancel_and_drain_inflight(self.handle, inflight);
                            return Err(StoreError::IoFailed);
                        };
                        std::ptr::copy_nonoverlapping(src_ptr, b.ptr, sub_len);
                        (b.ptr as *const u8, sub_len as Dword, Some(b))
                    };

                    let mut done: Dword = 0;
                    let ok = WriteFile(self.handle, io_ptr, io_len, &mut done, ov.as_mut());
                    if ok == 0 && GetLastError() != ERROR_IO_PENDING {
                        let _ = CloseHandle(ev);
                        cancel_and_drain_inflight(self.handle, inflight);
                        return Err(StoreError::DeviceLost);
                    }
                    inflight.push(InFlightOp {
                        overlapped: ov,
                        event: ev,
                        bounce,
                        host_offset: host_off,
                        len: sub_len,
                    });
                    sub_off += sub_len;
                }
            }
        }
        let start = std::time::Instant::now();
        Ok(Box::new(move || {
            unsafe {
                let mut returned_events: Vec<Handle> = Vec::with_capacity(inflight.len());
                let mut iter = inflight.into_iter();
                while let Some(mut op) = iter.next() {
                    let elapsed_ms =
                        start.elapsed().as_millis().min(SSD_IO_TIMEOUT_MS as u128) as Dword;
                    let rem_ms = SSD_IO_TIMEOUT_MS.saturating_sub(elapsed_ms);
                    let wait_rc = WaitForSingleObject(op.event, rem_ms);
                    if wait_rc == WAIT_TIMEOUT {
                        let mut rest = Vec::with_capacity(iter.len() + 1);
                        rest.push(op);
                        rest.extend(iter);
                        cancel_and_drain_inflight(self.handle, rest);
                        self.put_events(&mut returned_events);
                        return Err(StoreError::DeviceLost);
                    }
                    let mut transferred: Dword = 0;
                    if wait_rc != WAIT_OBJECT_0
                        || GetOverlappedResult(
                            self.handle,
                            op.overlapped.as_mut(),
                            &mut transferred,
                            0,
                        ) == 0
                        || (transferred as usize) < op.len
                    {
                        let rest: Vec<InFlightOp> = iter.collect();
                        cancel_and_drain_inflight(self.handle, rest);
                        self.put_events(&mut returned_events);
                        return Err(StoreError::DeviceLost);
                    }
                    returned_events.push(std::mem::replace(&mut op.event, null_mut()));
                }
                self.put_events(&mut returned_events);
            }
            Ok(())
        }))
    }
    fn free(&self, device_offset: u64, bytes: u64) {
        self.alloc.lock().unwrap().free(device_offset, bytes, 4096);
    }
}

struct ThreadOverlappedEvent(Handle);

impl Drop for ThreadOverlappedEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

thread_local! {
    static TLS_WRITE_EVENT: std::cell::RefCell<Option<ThreadOverlappedEvent>> =
        const { std::cell::RefCell::new(None) };
}

const ASYNC_WRITER_MIN_FILE_BYTES: u64 = 32 * 1024 * 1024;
/// What the writer may hold of digits that are not yet written: a sixteenth of the file, within
/// these bounds, and less where the run has less to spare (`WriterRoom`). Its buffers are part of
/// the program's own heap, which is outside the arenas, so the bound is on the capacity of the
/// buffers and not on what is in them. Free buffers are kept for the next chunks up to half as
/// much again.
const ASYNC_WRITER_CAP_MIN_BYTES: usize = 32 * 1024 * 1024;
const ASYNC_WRITER_CAP_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Maximum concurrent overlapped `WriteFile` operations pipelined by `supi-digit-writer`.
const ASYNC_WRITER_MAX_INFLIGHT: usize = 8;
/// Sector alignment for `FILE_FLAG_NO_BUFFERING` direct output writes, and the largest and the
/// smallest stripe the file is written in: chunks that follow one another are written together, up
/// to a stripe.
const DIRECT_SECTOR_BYTES: usize = 4096;
const DIRECT_STRIPE_BYTES: usize = 4 * 1024 * 1024;
const DIRECT_STRIPE_MIN_BYTES: usize = 128 * 1024;
const DIRECT_MAX_INFLIGHT: usize = 4;

/// How the writer shares out the memory it may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WriterRoom {
    /// Most that waits to be written, by the capacity of the buffers.
    cap_bytes: usize,
    /// Size of the buffers that whole stripes are written from.
    stripe_bytes: usize,
}

impl WriterRoom {
    /// The shares of a file of `full_size` bytes that make up no more than `room` together. The
    /// stripes take up to half of it: those under way and the one being filled. The other half is
    /// for the chunks that wait, with the free buffers kept for the next ones (half as much) and
    /// the one that the writer has in hand (a quarter).
    fn within(room: usize, full_size: u64) -> Self {
        let stripes = DIRECT_MAX_INFLIGHT + 1;
        let most = usize::try_from(full_size / 16)
            .unwrap_or(usize::MAX)
            .clamp(ASYNC_WRITER_CAP_MIN_BYTES, ASYNC_WRITER_CAP_MAX_BYTES);
        let stripe = (room / (2 * stripes)).clamp(DIRECT_STRIPE_MIN_BYTES, DIRECT_STRIPE_BYTES);
        let stripe_bytes = 1 << stripe.ilog2();
        Self {
            cap_bytes: (room.saturating_sub(stripes * stripe_bytes) / 7 * 4)
                .clamp(4 * DIRECT_STRIPE_MIN_BYTES, most),
            stripe_bytes,
        }
    }
}

struct AlignedDirectBuf {
    ptr: *mut u8,
    cap: usize,
    len: usize,
}

unsafe impl Send for AlignedDirectBuf {}

impl AlignedDirectBuf {
    /// No buffer yet.
    const NONE: Self = Self {
        ptr: null_mut(),
        cap: 0,
        len: 0,
    };

    fn new(cap: usize) -> Option<Self> {
        let cap_al = (cap.max(DIRECT_SECTOR_BYTES) + DIRECT_SECTOR_BYTES - 1) & !(DIRECT_SECTOR_BYTES - 1);
        let layout = Layout::from_size_align(cap_al, DIRECT_SECTOR_BYTES).ok()?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return None;
        }
        Some(Self {
            ptr,
            cap: cap_al,
            len: 0,
        })
    }

    #[inline]
    fn as_mut_full(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }
}

impl Drop for AlignedDirectBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            if let Ok(layout) = Layout::from_size_align(self.cap, DIRECT_SECTOR_BYTES) {
                unsafe {
                    dealloc(self.ptr, layout);
                }
            }
        }
    }
}

/// The stripes of the direct writer, each made when it is first needed: the writer is there from
/// the start of a run, and what it does not use until the digits come belongs to the series.
struct Stripes {
    bytes: usize,
    made: usize,
    free: Vec<AlignedDirectBuf>,
}

impl Stripes {
    /// A free stripe, or a new one while there are fewer than the writes under way and the one
    /// being filled take.
    fn take(&mut self) -> Option<AlignedDirectBuf> {
        if let Some(b) = self.free.pop() {
            return Some(b);
        }
        if self.made > DIRECT_MAX_INFLIGHT {
            return None;
        }
        let b = AlignedDirectBuf::new(self.bytes)?;
        self.made += 1;
        Some(b)
    }
}

struct AsyncWriterState {
    pending: std::collections::BTreeMap<u64, Vec<u8>>,
    /// Capacity of the buffers in `pending`, of those being filled for it, and of those that
    /// overlapped writes are reading.
    pending_bytes: usize,
    pool: Vec<Vec<u8>>,
    /// Capacity of the buffers in `pool`.
    pool_bytes: usize,
    room: WriterRoom,
    /// Callers that `queue` holds back until the writer has written more.
    held_back: usize,
    err: Option<String>,
    flush_req_gen: u64,
    flush_done_gen: u64,
    closing: bool,
}

impl AsyncWriterState {
    /// Whether a chunk that waits has any of the `len` bytes of the file from `offset` on. Those
    /// that wait have no byte in common, so the last one to begin before the end of the bytes is
    /// also the last to end.
    fn waits_at(&self, offset: u64, len: usize) -> bool {
        self.pending
            .range(..offset + len as u64)
            .next_back()
            .is_some_and(|(&k, b)| k + b.len() as u64 > offset)
    }

    /// Keeps a buffer that has been written for a later chunk, while the free ones stay within
    /// half the bound.
    fn give_back(&mut self, buf: Vec<u8>) {
        if self.pool_bytes.saturating_add(buf.capacity()) <= self.room.cap_bytes / 2 {
            self.pool_bytes += buf.capacity();
            self.pool.push(buf);
        }
    }
}

struct AsyncDigitWriter {
    shared: Arc<(Mutex<AsyncWriterState>, Condvar, Condvar)>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl AsyncDigitWriter {
    /// Hands the writer the first bytes of a chunk and returns how many it took.
    ///
    /// It takes up to a quarter of its bound at a time. Chunks that are not the next in the file
    /// are written once the bound is three quarters full or a caller is held back, so a caller
    /// always waits for something the writer is about to write. Chunks wait in the order of the
    /// file and not of their age, so digits that are written again are held back until those of
    /// the first time are out of the way.
    fn queue(&self, file_offset: u64, bytes: &[u8]) -> Result<usize, String> {
        let (mu, cv_writer, cv_caller) = &*self.shared;
        // The room is taken before the chunk is copied, so that the buffers waiting and the
        // ones being filled stay within the bound together.
        let (mut buf, len) = {
            let mut st = mu.lock().unwrap();
            loop {
                if let Some(ref e) = st.err {
                    return Err(e.clone());
                }
                let len = bytes.len().min(st.room.cap_bytes / 4);
                let takes = st.pool.last().map_or(len, |b| b.capacity().max(len));
                let has_room = st.pending_bytes == 0
                    || st.pending_bytes.saturating_add(takes) <= st.room.cap_bytes;
                if has_room && !st.waits_at(file_offset, len) {
                    let buf = st.pool.pop().unwrap_or_default();
                    st.pool_bytes = st.pool_bytes.saturating_sub(buf.capacity());
                    st.pending_bytes = st.pending_bytes.saturating_add(takes);
                    break (buf, len);
                }
                st.held_back += 1;
                cv_writer.notify_one();
                st = cv_caller.wait(st).unwrap();
                st.held_back -= 1;
            }
        };
        buf.clear();
        buf.reserve_exact(len);
        buf.extend_from_slice(&bytes[..len]);
        let mut st = mu.lock().unwrap();
        if let Some(ref e) = st.err {
            return Err(e.clone());
        }
        st.pending.insert(file_offset, buf);
        cv_writer.notify_one();
        Ok(len)
    }
}

pub struct WinFileDigitSink {
    handle: Handle,
    full_size: u64,
    dirty: AtomicBool,
    /// Set if a timed flush or overlapped cancellation left an I/O stuck in the kernel, so `Drop`
    /// avoids blocking on `CloseHandle`.
    io_timed_out: Arc<AtomicBool>,
    async_writer: Option<AsyncDigitWriter>,
}

unsafe impl Send for WinFileDigitSink {}
unsafe impl Sync for WinFileDigitSink {}

impl WinFileDigitSink {
    fn new_sink(handle: Handle, full_size: u64) -> Self {
        Self::new_sink_ext(handle, full_size, false)
    }

    fn new_sink_ext(handle: Handle, full_size: u64, no_buffering: bool) -> Self {
        let io_timed_out = Arc::new(AtomicBool::new(false));
        let async_writer = if full_size >= ASYNC_WRITER_MIN_FILE_BYTES {
            let shared = Arc::new((
                Mutex::new(AsyncWriterState {
                    pending: std::collections::BTreeMap::new(),
                    pending_bytes: 0,
                    pool: Vec::new(),
                    pool_bytes: 0,
                    room: WriterRoom::within(usize::MAX, full_size),
                    held_back: 0,
                    err: None,
                    flush_req_gen: 0,
                    flush_done_gen: 0,
                    closing: false,
                }),
                Condvar::new(),
                Condvar::new(),
            ));
            let shared_bg = Arc::clone(&shared);
            let timed_bg = Arc::clone(&io_timed_out);
            let h_usize = handle as usize;
            let th = if no_buffering {
                std::thread::Builder::new()
                    .name("supi-digit-writer".to_string())
                    .spawn(move || {
                        unsafe {
                            let _ = SetThreadPriority(GetCurrentThread(), 1);
                        }
                        Self::run_direct_writer(h_usize as Handle, full_size, &shared_bg, &timed_bg);
                    })
                    .ok()
            } else {
                std::thread::Builder::new()
                    .name("supi-digit-writer".to_string())
                    .spawn(move || {
                    unsafe {
                        let _ = SetThreadPriority(GetCurrentThread(), 2);
                    }
                    let h = h_usize as Handle;
                    let (mu, cv_writer, cv_caller) = &*shared_bg;
                    let mut next_off: u64 = 0;

                    struct InFlightWrite {
                        off: u64,
                        end: u64,
                        buf: Vec<u8>,
                        is_joined: bool,
                        accounted_bytes: usize,
                        ov: Box<Overlapped>,
                        event: Handle,
                        submitted_at: std::time::Instant,
                    }

                    let mut free_events: Vec<Handle> = Vec::with_capacity(ASYNC_WRITER_MAX_INFLIGHT);
                    for _ in 0..ASYNC_WRITER_MAX_INFLIGHT {
                        let ev = unsafe { CreateEventW(null(), 1, 0, null()) };
                        if !ev.is_null() {
                            free_events.push(ev);
                        }
                    }
                    let max_inflight = free_events.len().max(1);
                    let mut in_flight: Vec<InFlightWrite> = Vec::with_capacity(max_inflight);
                    let mut free_joined: Vec<Vec<u8>> = Vec::with_capacity(max_inflight);

                    let complete_op = |mut op: InFlightWrite,
                                       free_events: &mut Vec<Handle>,
                                       free_joined: &mut Vec<Vec<u8>>,
                                       st: &mut AsyncWriterState| {
                        let mut written: Dword = 0;
                        let ok = unsafe {
                            GetOverlappedResult(h, op.ov.as_mut(), &mut written, 0)
                        };
                        let res = if ok == 0 {
                            Err(format!(
                                "Output file GetOverlappedResult failed (Win32 error {})",
                                unsafe { GetLastError() }
                            ))
                        } else if (written as usize) != op.buf.len() {
                            Err("Output file short write".to_string())
                        } else {
                            Ok(())
                        };
                        free_events.push(op.event);
                        st.pending_bytes = st.pending_bytes.saturating_sub(op.accounted_bytes);
                        if op.is_joined {
                            let mut jb = op.buf;
                            jb.clear();
                            if free_joined.len() < 4 {
                                free_joined.push(jb);
                            }
                        } else {
                            st.give_back(op.buf);
                        }
                        if let Err(e) = res {
                            if st.err.is_none() {
                                st.err = Some(e);
                            }
                            st.pending.clear();
                            st.pending_bytes = 0;
                            st.flush_done_gen = st.flush_req_gen;
                        }
                        cv_caller.notify_all();
                    };

                    let reap_one = |in_flight: &mut Vec<InFlightWrite>,
                                    free_events: &mut Vec<Handle>,
                                    free_joined: &mut Vec<Vec<u8>>,
                                    wait_ms: Dword|
                     -> bool {
                        if in_flight.is_empty() {
                            return false;
                        }
                        let mut evs = [null_mut(); ASYNC_WRITER_MAX_INFLIGHT];
                        let n = in_flight.len();
                        for (i, op) in in_flight.iter().enumerate() {
                            evs[i] = op.event;
                        }
                        let rc = unsafe { WaitForMultipleObjects(n as Dword, evs.as_ptr(), 0, wait_ms) };
                        if rc >= WAIT_OBJECT_0 && (rc - WAIT_OBJECT_0) < (n as Dword) {
                            let idx = (rc - WAIT_OBJECT_0) as usize;
                            let op = in_flight.swap_remove(idx);
                            let mut st = mu.lock().unwrap();
                            complete_op(op, free_events, free_joined, &mut st);
                            return true;
                        }
                        if rc == WAIT_TIMEOUT {
                            if wait_ms >= OUTPUT_IO_TIMEOUT_MS
                                || in_flight
                                    .iter()
                                    .any(|op| op.submitted_at.elapsed().as_millis() >= OUTPUT_IO_TIMEOUT_MS as u128)
                            {
                                let ops = std::mem::take(in_flight);
                                let mut st = mu.lock().unwrap();
                                for mut op in ops {
                                    unsafe {
                                        let _ = CancelIoEx(h, op.ov.as_mut());
                                        if WaitForSingleObject(op.event, 500) == WAIT_TIMEOUT {
                                            timed_bg.store(true, Ordering::Release);
                                            std::mem::forget(op.ov);
                                            std::mem::forget(op.buf);
                                        } else {
                                            let mut dummy: Dword = 0;
                                            let _ = GetOverlappedResult(h, op.ov.as_mut(), &mut dummy, 0);
                                            free_events.push(op.event);
                                        }
                                    }
                                }
                                if st.err.is_none() {
                                    st.err = Some(format!(
                                        "Output file WriteFile timed out after {} ms",
                                        OUTPUT_IO_TIMEOUT_MS
                                    ));
                                }
                                st.pending.clear();
                                st.pending_bytes = 0;
                                st.flush_done_gen = st.flush_req_gen;
                                cv_caller.notify_all();
                                return true;
                            }
                            return false;
                        }
                        let ops = std::mem::take(in_flight);
                        let mut st = mu.lock().unwrap();
                        for op in ops {
                            free_events.push(op.event);
                        }
                        if st.err.is_none() {
                            st.err = Some(format!(
                                "Output file WaitForMultipleObjects failed (Win32 error {})",
                                unsafe { GetLastError() }
                            ));
                        }
                        st.pending.clear();
                        st.pending_bytes = 0;
                        st.flush_done_gen = st.flush_req_gen;
                        cv_caller.notify_all();
                        true
                    };

                    loop {
                        // First reap any already-completed overlapped writes without blocking.
                        while reap_one(&mut in_flight, &mut free_events, &mut free_joined, 0) {}

                        // If at max queue depth, block until one write completes.
                        if in_flight.len() >= max_inflight {
                            reap_one(
                                &mut in_flight,
                                &mut free_events,
                                &mut free_joined,
                                OUTPUT_IO_TIMEOUT_MS,
                            );
                            continue;
                        }

                        enum Action {
                            Submit {
                                off: u64,
                                buf: Vec<u8>,
                                is_joined: bool,
                                accounted_bytes: usize,
                            },
                            DrainInFlight,
                            PollInFlight,
                            Exit,
                        }

                        let action = {
                            let mut st = mu.lock().unwrap();
                            loop {
                                if st.err.is_some() {
                                    st.pending.clear();
                                    st.pending_bytes = 0;
                                    st.flush_done_gen = st.flush_req_gen;
                                    cv_caller.notify_all();
                                    if !in_flight.is_empty() {
                                        break Action::DrainInFlight;
                                    }
                                    if st.closing {
                                        break Action::Exit;
                                    }
                                    st = cv_writer.wait(st).unwrap();
                                    continue;
                                }
                                let flush_waiting = st.flush_done_gen < st.flush_req_gen;
                                let ready_first = st.pending.keys().next().copied().is_some_and(|k| {
                                    k <= next_off
                                        || st.pending_bytes >= (st.room.cap_bytes / 4) * 3
                                        || st.held_back > 0
                                        || flush_waiting
                                        || st.closing
                                });
                                if ready_first {
                                    // Check if the head chunk overlaps any currently in-flight range.
                                    let head_overlaps = st
                                        .pending
                                        .first_key_value()
                                        .is_some_and(|(&k, b)| {
                                            let end = k.saturating_add(b.len() as u64);
                                            in_flight.iter().any(|op| k < op.end && end > op.off)
                                        });
                                    if head_overlaps {
                                        break Action::DrainInFlight;
                                    }
                                    if let Some((off, buf)) = st.pending.pop_first() {
                                        let mut end = off.saturating_add(buf.len() as u64);
                                        let mut accounted = buf.capacity();
                                        let join_bytes = st.room.stripe_bytes;
                                        let mut single = Some(buf);
                                        let mut join_buf: Option<Vec<u8>> = None;
                                        loop {
                                            let have = single
                                                .as_ref()
                                                .map_or_else(|| join_buf.as_ref().map_or(0, Vec::len), Vec::len);
                                            let follows = st.pending.first_key_value().is_some_and(
                                                |(&k, nb)| {
                                                    let n_end = k.saturating_add(nb.len() as u64);
                                                    k == end
                                                        && have.saturating_add(nb.len())
                                                            <= join_bytes
                                                        && !in_flight
                                                            .iter()
                                                            .any(|op| k < op.end && n_end > op.off)
                                                },
                                            );
                                            if !follows {
                                                break;
                                            }
                                            if let Some(first) = single.take() {
                                                let mut jb = free_joined
                                                    .pop()
                                                    .unwrap_or_else(|| Vec::with_capacity(join_bytes));
                                                jb.clear();
                                                jb.extend_from_slice(&first);
                                                // What is joined counts until it is written, like
                                                // a chunk that is written on its own.
                                                st.pending_bytes = st
                                                    .pending_bytes
                                                    .saturating_sub(first.capacity() - first.len());
                                                accounted = first.len();
                                                st.give_back(first);
                                                join_buf = Some(jb);
                                            }
                                            if let Some((_, next_buf)) = st.pending.pop_first() {
                                                st.pending_bytes = st
                                                    .pending_bytes
                                                    .saturating_sub(next_buf.capacity() - next_buf.len());
                                                accounted += next_buf.len();
                                                join_buf.as_mut().unwrap().extend_from_slice(&next_buf);
                                                end = end.saturating_add(next_buf.len() as u64);
                                                st.give_back(next_buf);
                                            }
                                        }
                                        if join_buf.is_some() {
                                            cv_caller.notify_all();
                                        }
                                        let (sub_buf, is_joined) = match single {
                                            Some(b) => (b, false),
                                            None => (join_buf.unwrap(), true),
                                        };
                                        break Action::Submit {
                                            off,
                                            buf: sub_buf,
                                            is_joined,
                                            accounted_bytes: accounted,
                                        };
                                    }
                                }
                                if flush_waiting && st.pending.is_empty() {
                                    if !in_flight.is_empty() {
                                        break Action::DrainInFlight;
                                    }
                                    st.flush_done_gen = st.flush_req_gen;
                                    cv_caller.notify_all();
                                }
                                if st.closing && st.pending.is_empty() {
                                    if !in_flight.is_empty() {
                                        break Action::DrainInFlight;
                                    }
                                    break Action::Exit;
                                }
                                if !in_flight.is_empty() {
                                    break Action::PollInFlight;
                                }
                                st = cv_writer.wait(st).unwrap();
                            }
                        };

                        match action {
                            Action::Exit => break,
                            Action::DrainInFlight => {
                                reap_one(
                                    &mut in_flight,
                                    &mut free_events,
                                    &mut free_joined,
                                    OUTPUT_IO_TIMEOUT_MS,
                                );
                            }
                            Action::PollInFlight => {
                                reap_one(&mut in_flight, &mut free_events, &mut free_joined, 1);
                            }
                            Action::Submit {
                                off,
                                buf,
                                is_joined,
                                accounted_bytes,
                            } => {
                                next_off = next_off.max(off.saturating_add(buf.len() as u64));
                                if free_events.is_empty() || buf.len() > 16 * 1024 * 1024 {
                                    // Fallback synchronous path for oversized chunks or missing event.
                                    let res = Self::write_raw_handle(h, &timed_bg, off, &buf);
                                    let mut st = mu.lock().unwrap();
                                    st.pending_bytes = st.pending_bytes.saturating_sub(accounted_bytes);
                                    if is_joined {
                                        let mut jb = buf;
                                        jb.clear();
                                        if free_joined.len() < 4 {
                                            free_joined.push(jb);
                                        }
                                    } else {
                                        st.give_back(buf);
                                    }
                                    if let Err(e) = res {
                                        if st.err.is_none() {
                                            st.err = Some(e);
                                        }
                                        st.pending.clear();
                                        st.pending_bytes = 0;
                                        st.flush_done_gen = st.flush_req_gen;
                                    }
                                    cv_caller.notify_all();
                                    continue;
                                }
                                let ev = free_events.pop().unwrap();
                                let mut ov = Box::new(Overlapped {
                                    internal: 0,
                                    internal_high: 0,
                                    offset: (off & 0xFFFF_FFFF) as Dword,
                                    offset_high: (off >> 32) as Dword,
                                    h_event: ev,
                                });
                                let mut written: Dword = 0;
                                let ok = unsafe {
                                    let _ = ResetEvent(ev);
                                    WriteFile(
                                        h,
                                        buf.as_ptr(),
                                        buf.len() as Dword,
                                        &mut written,
                                        ov.as_mut(),
                                    )
                                };
                                if ok != 0 {
                                    // Completed synchronously without pending!
                                    free_events.push(ev);
                                    let mut st = mu.lock().unwrap();
                                    st.pending_bytes = st.pending_bytes.saturating_sub(accounted_bytes);
                                    if (written as usize) != buf.len() && st.err.is_none() {
                                        st.err = Some("Output file short write".to_string());
                                        st.pending.clear();
                                        st.pending_bytes = 0;
                                        st.flush_done_gen = st.flush_req_gen;
                                    }
                                    if is_joined {
                                        let mut jb = buf;
                                        jb.clear();
                                        if free_joined.len() < 4 {
                                            free_joined.push(jb);
                                        }
                                    } else {
                                        st.give_back(buf);
                                    }
                                    cv_caller.notify_all();
                                } else {
                                    let err = unsafe { GetLastError() };
                                    if err == ERROR_IO_PENDING {
                                        let end = off.saturating_add(buf.len() as u64);
                                        in_flight.push(InFlightWrite {
                                            off,
                                            end,
                                            buf,
                                            is_joined,
                                            accounted_bytes,
                                            ov,
                                            event: ev,
                                            submitted_at: std::time::Instant::now(),
                                        });
                                    } else {
                                        free_events.push(ev);
                                        let mut st = mu.lock().unwrap();
                                        st.pending_bytes =
                                            st.pending_bytes.saturating_sub(accounted_bytes);
                                        if is_joined {
                                            let mut jb = buf;
                                            jb.clear();
                                            if free_joined.len() < 4 {
                                                free_joined.push(jb);
                                            }
                                        } else {
                                            st.give_back(buf);
                                        }
                                        if st.err.is_none() {
                                            st.err = Some(format!(
                                                "Output file WriteFile failed (Win32 error {err})"
                                            ));
                                        }
                                        st.pending.clear();
                                        st.pending_bytes = 0;
                                        st.flush_done_gen = st.flush_req_gen;
                                        cv_caller.notify_all();
                                    }
                                }
                            }
                        }
                    }

                    for ev in free_events {
                        unsafe {
                            let _ = CloseHandle(ev);
                        }
                    }
                })
                .ok()
            };
            th.map(|t| AsyncDigitWriter {
                shared,
                thread: Mutex::new(Some(t)),
            })
        } else {
            None
        };
        Self {
            handle,
            full_size,
            dirty: AtomicBool::new(false),
            io_timed_out,
            async_writer,
        }
    }

    fn read_aligned_sector(
        h: Handle,
        ev: Handle,
        io_timed_out: &AtomicBool,
        sector_off: u64,
        dst: &mut AlignedDirectBuf,
    ) -> Result<(), String> {
        debug_assert!(sector_off.is_multiple_of(DIRECT_SECTOR_BYTES as u64));
        debug_assert!(dst.cap >= DIRECT_SECTOR_BYTES);
        unsafe {
            let _ = ResetEvent(ev);
            let mut ov = Box::new(Overlapped {
                internal: 0,
                internal_high: 0,
                offset: (sector_off & 0xFFFF_FFFF) as Dword,
                offset_high: (sector_off >> 32) as Dword,
                h_event: ev,
            });
            let mut got: Dword = 0;
            let ok = ReadFile(h, dst.ptr, DIRECT_SECTOR_BYTES as Dword, &mut got, ov.as_mut());
            if ok == 0 {
                let err = GetLastError();
                if err != ERROR_IO_PENDING {
                    return Err(format!("Output file direct ReadFile failed (Win32 error {err})"));
                }
                let rc = WaitForSingleObject(ev, OUTPUT_IO_TIMEOUT_MS);
                if rc == WAIT_TIMEOUT {
                    let _ = CancelIoEx(h, ov.as_mut());
                    if WaitForSingleObject(ev, 500) == WAIT_TIMEOUT {
                        io_timed_out.store(true, Ordering::Release);
                        std::mem::forget(ov);
                    } else {
                        let mut dummy: Dword = 0;
                        let _ = GetOverlappedResult(h, ov.as_mut(), &mut dummy, 0);
                    }
                    return Err(format!(
                        "Output file direct ReadFile timed out after {} ms",
                        OUTPUT_IO_TIMEOUT_MS
                    ));
                }
                if rc != WAIT_OBJECT_0 || GetOverlappedResult(h, ov.as_mut(), &mut got, 0) == 0 {
                    return Err(format!(
                        "Output file direct ReadFile GetOverlappedResult failed (Win32 error {})",
                        GetLastError()
                    ));
                }
            }
            if (got as usize) < DIRECT_SECTOR_BYTES {
                std::ptr::write_bytes(dst.ptr.add(got as usize), 0, DIRECT_SECTOR_BYTES - (got as usize));
            }
        }
        Ok(())
    }

    fn write_aligned_sync(
        h: Handle,
        ev: Handle,
        io_timed_out: &AtomicBool,
        aligned_off: u64,
        buf: &AlignedDirectBuf,
        aligned_len: usize,
    ) -> Result<(), String> {
        debug_assert!(aligned_off.is_multiple_of(DIRECT_SECTOR_BYTES as u64));
        debug_assert!(aligned_len.is_multiple_of(DIRECT_SECTOR_BYTES) && aligned_len <= buf.cap);
        unsafe {
            let _ = ResetEvent(ev);
            let mut ov = Box::new(Overlapped {
                internal: 0,
                internal_high: 0,
                offset: (aligned_off & 0xFFFF_FFFF) as Dword,
                offset_high: (aligned_off >> 32) as Dword,
                h_event: ev,
            });
            let mut written: Dword = 0;
            let ok = WriteFile(h, buf.ptr, aligned_len as Dword, &mut written, ov.as_mut());
            if ok == 0 {
                let err = GetLastError();
                if err != ERROR_IO_PENDING {
                    return Err(format!("Output file direct WriteFile failed (Win32 error {err})"));
                }
                let rc = WaitForSingleObject(ev, OUTPUT_IO_TIMEOUT_MS);
                if rc == WAIT_TIMEOUT {
                    let _ = CancelIoEx(h, ov.as_mut());
                    if WaitForSingleObject(ev, 500) == WAIT_TIMEOUT {
                        io_timed_out.store(true, Ordering::Release);
                        std::mem::forget(ov);
                    } else {
                        let mut dummy: Dword = 0;
                        let _ = GetOverlappedResult(h, ov.as_mut(), &mut dummy, 0);
                    }
                    return Err(format!(
                        "Output file direct WriteFile timed out after {} ms",
                        OUTPUT_IO_TIMEOUT_MS
                    ));
                }
                if rc != WAIT_OBJECT_0 || GetOverlappedResult(h, ov.as_mut(), &mut written, 0) == 0 {
                    return Err(format!(
                        "Output file direct GetOverlappedResult failed (Win32 error {})",
                        GetLastError()
                    ));
                }
            }
            if (written as usize) != aligned_len {
                return Err("Output file direct short write".to_string());
            }
        }
        Ok(())
    }

    fn run_direct_writer(
        h: Handle,
        full_size: u64,
        shared_bg: &Arc<(Mutex<AsyncWriterState>, Condvar, Condvar)>,
        timed_bg: &Arc<AtomicBool>,
    ) {
        let (mu, cv_writer, cv_caller) = &**shared_bg;
        let aligned_full = (full_size + (DIRECT_SECTOR_BYTES as u64) - 1) & !((DIRECT_SECTOR_BYTES as u64) - 1);

        struct DirectInFlight {
            buf: AlignedDirectBuf,
            aligned_len: usize,
            ov: Box<Overlapped>,
            event: Handle,
            submitted_at: std::time::Instant,
        }

        let mut free_events: Vec<Handle> = Vec::with_capacity(DIRECT_MAX_INFLIGHT + 1);
        for _ in 0..(DIRECT_MAX_INFLIGHT + 1) {
            let ev = unsafe { CreateEventW(null(), 1, 0, null()) };
            if !ev.is_null() {
                free_events.push(ev);
            }
        }
        let sync_ev = free_events.pop().unwrap_or(null_mut());
        let max_inflight = free_events.len().min(DIRECT_MAX_INFLIGHT).max(1);
        let mut stripes = Stripes {
            bytes: DIRECT_STRIPE_BYTES,
            made: 0,
            free: Vec::with_capacity(max_inflight + 1),
        };
        let mut stage = AlignedDirectBuf::NONE;
        let mut sec_buf = AlignedDirectBuf::new(DIRECT_SECTOR_BYTES).unwrap();
        let mut in_flight: Vec<DirectInFlight> = Vec::with_capacity(max_inflight);
        let mut stream_off: u64 = 0;
        let mut file_truncated = false;

        let fail_all = |e: String| {
            let mut st = mu.lock().unwrap();
            if st.err.is_none() {
                st.err = Some(e);
            }
            st.pending.clear();
            st.pending_bytes = 0;
            st.flush_done_gen = st.flush_req_gen;
            cv_caller.notify_all();
        };

        let reap_one = |in_flight: &mut Vec<DirectInFlight>,
                        free_events: &mut Vec<Handle>,
                        stripes: &mut Stripes,
                        wait_ms: Dword|
         -> Result<bool, String> {
            if in_flight.is_empty() {
                return Ok(false);
            }
            let mut evs = [null_mut(); DIRECT_MAX_INFLIGHT];
            let n = in_flight.len();
            for (i, op) in in_flight.iter().enumerate() {
                evs[i] = op.event;
            }
            let rc = unsafe { WaitForMultipleObjects(n as Dword, evs.as_ptr(), 0, wait_ms) };
            if rc >= WAIT_OBJECT_0 && (rc - WAIT_OBJECT_0) < (n as Dword) {
                let idx = (rc - WAIT_OBJECT_0) as usize;
                let mut op = in_flight.swap_remove(idx);
                let mut written: Dword = 0;
                let ok = unsafe { GetOverlappedResult(h, op.ov.as_mut(), &mut written, 0) };
                free_events.push(op.event);
                op.buf.len = 0;
                stripes.free.push(op.buf);
                if ok == 0 {
                    return Err(format!(
                        "Output file direct GetOverlappedResult failed (Win32 error {})",
                        unsafe { GetLastError() }
                    ));
                }
                if (written as usize) != op.aligned_len {
                    return Err("Output file direct short write".to_string());
                }
                return Ok(true);
            }
            if rc == WAIT_TIMEOUT {
                if wait_ms >= OUTPUT_IO_TIMEOUT_MS
                    || in_flight
                        .iter()
                        .any(|op| op.submitted_at.elapsed().as_millis() >= OUTPUT_IO_TIMEOUT_MS as u128)
                {
                    let ops = std::mem::take(in_flight);
                    for mut op in ops {
                        unsafe {
                            let _ = CancelIoEx(h, op.ov.as_mut());
                            if WaitForSingleObject(op.event, 500) == WAIT_TIMEOUT {
                                timed_bg.store(true, Ordering::Release);
                                std::mem::forget(op.ov);
                                std::mem::forget(op.buf);
                            } else {
                                let mut dummy: Dword = 0;
                                let _ = GetOverlappedResult(h, op.ov.as_mut(), &mut dummy, 0);
                                free_events.push(op.event);
                                op.buf.len = 0;
                                stripes.free.push(op.buf);
                            }
                        }
                    }
                    return Err(format!(
                        "Output file direct WriteFile timed out after {} ms",
                        OUTPUT_IO_TIMEOUT_MS
                    ));
                }
                return Ok(false);
            }
            let ops = std::mem::take(in_flight);
            for mut op in ops {
                free_events.push(op.event);
                op.buf.len = 0;
                stripes.free.push(op.buf);
            }
            Err(format!(
                "Output file direct WaitForMultipleObjects failed (Win32 error {})",
                unsafe { GetLastError() }
            ))
        };

        let drain_all = |in_flight: &mut Vec<DirectInFlight>,
                         free_events: &mut Vec<Handle>,
                         stripes: &mut Stripes|
         -> Result<(), String> {
            while !in_flight.is_empty() {
                reap_one(in_flight, free_events, stripes, OUTPUT_IO_TIMEOUT_MS)?;
            }
            Ok(())
        };

        let ensure_aligned_eof = |file_truncated: &mut bool| -> Result<(), String> {
            if *file_truncated && aligned_full > full_size {
                unsafe {
                    if SetFilePointerEx(h, aligned_full as i64, null_mut(), 0) == 0
                        || SetEndOfFile(h) == 0
                    {
                        return Err(format!(
                            "Output file direct re-extend failed (Win32 error {})",
                            GetLastError()
                        ));
                    }
                }
                *file_truncated = false;
            }
            Ok(())
        };

        let submit_full_stripe = |buf: AlignedDirectBuf,
                                  off: u64,
                                  in_flight: &mut Vec<DirectInFlight>,
                                  free_events: &mut Vec<Handle>,
                                  stripes: &mut Stripes,
                                  file_truncated: &mut bool|
         -> Result<(), String> {
            ensure_aligned_eof(file_truncated)?;
            while in_flight.len() >= max_inflight || free_events.is_empty() {
                reap_one(in_flight, free_events, stripes, OUTPUT_IO_TIMEOUT_MS)?;
            }
            let aligned_len = buf.len;
            debug_assert!(off.is_multiple_of(DIRECT_SECTOR_BYTES as u64));
            debug_assert!(aligned_len.is_multiple_of(DIRECT_SECTOR_BYTES));
            let ev = free_events.pop().unwrap();
            let mut ov = Box::new(Overlapped {
                internal: 0,
                internal_high: 0,
                offset: (off & 0xFFFF_FFFF) as Dword,
                offset_high: (off >> 32) as Dword,
                h_event: ev,
            });
            let mut written: Dword = 0;
            let ok = unsafe {
                let _ = ResetEvent(ev);
                WriteFile(h, buf.ptr, aligned_len as Dword, &mut written, ov.as_mut())
            };
            if ok != 0 {
                free_events.push(ev);
                let mut b = buf;
                b.len = 0;
                stripes.free.push(b);
                if (written as usize) != aligned_len {
                    return Err("Output file direct short write".to_string());
                }
                return Ok(());
            }
            let err = unsafe { GetLastError() };
            if err == ERROR_IO_PENDING {
                in_flight.push(DirectInFlight {
                    buf,
                    aligned_len,
                    ov,
                    event: ev,
                    submitted_at: std::time::Instant::now(),
                });
                Ok(())
            } else {
                free_events.push(ev);
                let mut b = buf;
                b.len = 0;
                stripes.free.push(b);
                Err(format!("Output file direct WriteFile failed (Win32 error {err})"))
            }
        };

        let flush_stage = |stage: &mut AlignedDirectBuf,
                           stream_off: &mut u64,
                           in_flight: &mut Vec<DirectInFlight>,
                           free_events: &mut Vec<Handle>,
                           stripes: &mut Stripes,
                           sec_buf: &mut AlignedDirectBuf,
                           file_truncated: &mut bool|
         -> Result<(), String> {
            drain_all(in_flight, free_events, stripes)?;
            if stage.len == 0 {
                return Ok(());
            }
            ensure_aligned_eof(file_truncated)?;
            let cur_len = stage.len;
            let padded = (cur_len + DIRECT_SECTOR_BYTES - 1) & !(DIRECT_SECTOR_BYTES - 1);
            let tail_rem = cur_len & (DIRECT_SECTOR_BYTES - 1);
            if padded > cur_len {
                let end_byte = *stream_off + (cur_len as u64);
                if end_byte < full_size {
                    let last_sec_off = *stream_off + ((padded - DIRECT_SECTOR_BYTES) as u64);
                    Self::read_aligned_sector(h, sync_ev, timed_bg, last_sec_off, sec_buf)?;
                    let dst = stage.as_mut_full();
                    let src = unsafe { std::slice::from_raw_parts(sec_buf.ptr, DIRECT_SECTOR_BYTES) };
                    dst[cur_len..padded].copy_from_slice(&src[tail_rem..DIRECT_SECTOR_BYTES]);
                } else {
                    stage.as_mut_full()[cur_len..padded].fill(0);
                }
            }
            Self::write_aligned_sync(h, sync_ev, timed_bg, *stream_off, stage, padded)?;
            if tail_rem == 0 {
                *stream_off += padded as u64;
                stage.len = 0;
            } else {
                let keep_start = padded - DIRECT_SECTOR_BYTES;
                unsafe {
                    std::ptr::copy(stage.ptr.add(keep_start), stage.ptr, tail_rem);
                }
                *stream_off += keep_start as u64;
                stage.len = tail_rem;
            }
            Ok(())
        };

        let write_unaligned_rmw = |off: u64,
                                   data: &[u8],
                                   stage: &mut AlignedDirectBuf,
                                   stream_off: &mut u64,
                                   in_flight: &mut Vec<DirectInFlight>,
                                   free_events: &mut Vec<Handle>,
                                   stripes: &mut Stripes,
                                   sec_buf: &mut AlignedDirectBuf,
                                   file_truncated: &mut bool|
         -> Result<(), String> {
            flush_stage(stage, stream_off, in_flight, free_events, stripes, sec_buf, file_truncated)?;
            ensure_aligned_eof(file_truncated)?;
            // If this write overlaps the retained partial tail in `stage`, clear `stage` so it
            // cannot later write stale bytes over what we are about to commit.
            if stage.len > 0 {
                let st_end = *stream_off + (stage.len as u64);
                let data_end = off + (data.len() as u64);
                if off < st_end && data_end > *stream_off {
                    stage.len = 0;
                }
            }
            let mut rmw = stripes
                .take()
                .ok_or_else(|| "OOM allocating direct RMW buffer".to_string())?;
            let sec_mask = (DIRECT_SECTOR_BYTES as u64) - 1;
            let mut pos = 0usize;
            while pos < data.len() {
                let cur_off = off + (pos as u64);
                let a_start = cur_off & !sec_mask;
                let lead = (cur_off - a_start) as usize;
                let max_data = (rmw.cap - lead).min(data.len() - pos);
                let cur_end = cur_off + (max_data as u64);
                let a_end = (cur_end + sec_mask) & !sec_mask;
                let a_len = (a_end - a_start) as usize;
                if lead > 0 {
                    Self::read_aligned_sector(h, sync_ev, timed_bg, a_start, sec_buf)?;
                    let src = unsafe { std::slice::from_raw_parts(sec_buf.ptr, DIRECT_SECTOR_BYTES) };
                    rmw.as_mut_full()[..lead].copy_from_slice(&src[..lead]);
                }
                let trail_off = lead + max_data;
                if trail_off < a_len {
                    if cur_end < full_size {
                        let last_sec_off = a_end - (DIRECT_SECTOR_BYTES as u64);
                        Self::read_aligned_sector(h, sync_ev, timed_bg, last_sec_off, sec_buf)?;
                        let src = unsafe { std::slice::from_raw_parts(sec_buf.ptr, DIRECT_SECTOR_BYTES) };
                        let rem_in_sec = trail_off & (DIRECT_SECTOR_BYTES - 1);
                        rmw.as_mut_full()[trail_off..a_len]
                            .copy_from_slice(&src[rem_in_sec..DIRECT_SECTOR_BYTES]);
                    } else {
                        rmw.as_mut_full()[trail_off..a_len].fill(0);
                    }
                }
                rmw.as_mut_full()[lead..(lead + max_data)]
                    .copy_from_slice(&data[pos..(pos + max_data)]);
                Self::write_aligned_sync(h, sync_ev, timed_bg, a_start, &rmw, a_len)?;
                pos += max_data;
            }
            rmw.len = 0;
            stripes.free.push(rmw);
            Ok(())
        };

        let mut prev_done_buf: Option<Vec<u8>> = None;
        loop {
            loop {
                match reap_one(&mut in_flight, &mut free_events, &mut stripes, 0) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => {
                        fail_all(e);
                        break;
                    }
                }
            }

            enum DirectAction {
                Contiguous(u64, Vec<u8>),
                Unaligned(u64, Vec<u8>),
                Flush,
                Exit,
            }

            let action = {
                let mut st = mu.lock().unwrap();
                if let Some(b) = prev_done_buf.take() {
                    st.give_back(b);
                }
                loop {
                    if st.err.is_some() {
                        st.pending.clear();
                        st.pending_bytes = 0;
                        st.flush_done_gen = st.flush_req_gen;
                        cv_caller.notify_all();
                        if st.closing {
                            break DirectAction::Exit;
                        }
                        st = cv_writer.wait(st).unwrap();
                        continue;
                    }
                    let want_off = stream_off + (stage.len as u64);
                    let flush_waiting = st.flush_done_gen < st.flush_req_gen;
                    if let Some((&k, _)) = st.pending.first_key_value() {
                        if k == want_off {
                            let (off, buf) = st.pending.pop_first().unwrap();
                            st.pending_bytes = st.pending_bytes.saturating_sub(buf.capacity());
                            cv_caller.notify_all();
                            break DirectAction::Contiguous(off, buf);
                        }
                        if k < want_off
                            || st.pending_bytes >= (st.room.cap_bytes / 4) * 3
                            || st.held_back > 0
                            || flush_waiting
                            || st.closing
                        {
                            let (off, buf) = st.pending.pop_first().unwrap();
                            st.pending_bytes = st.pending_bytes.saturating_sub(buf.capacity());
                            cv_caller.notify_all();
                            break DirectAction::Unaligned(off, buf);
                        }
                    }
                    if flush_waiting && st.pending.is_empty() {
                        break DirectAction::Flush;
                    }
                    if st.closing && st.pending.is_empty() {
                        break DirectAction::Exit;
                    }
                    if stage.cap == 0 {
                        stripes.bytes = st.room.stripe_bytes;
                    }
                    st = cv_writer.wait(st).unwrap();
                }
            };
            if stage.cap == 0
                && matches!(
                    action,
                    DirectAction::Contiguous(..) | DirectAction::Unaligned(..)
                )
            {
                match stripes.take() {
                    Some(b) => stage = b,
                    None => {
                        fail_all("Failed to allocate direct output staging buffer".to_string());
                        continue;
                    }
                }
            }

            match action {
                DirectAction::Contiguous(_off, buf) => {
                    let mut pos = 0usize;
                    let mut res = Ok(());
                    while pos < buf.len() {
                        let dst_off = stage.len;
                        let space = stage.cap - dst_off;
                        let take = space.min(buf.len() - pos);
                        stage.as_mut_full()[dst_off..(dst_off + take)]
                            .copy_from_slice(&buf[pos..(pos + take)]);
                        stage.len = dst_off + take;
                        pos += take;
                        if stage.len == stage.cap {
                            let next_stage = loop {
                                if let Some(b) = stripes.take() {
                                    break b;
                                }
                                if in_flight.is_empty() {
                                    res = Err("Failed to allocate direct output buffer".to_string());
                                    break AlignedDirectBuf::NONE;
                                }
                                if let Err(e) = reap_one(
                                    &mut in_flight,
                                    &mut free_events,
                                    &mut stripes,
                                    OUTPUT_IO_TIMEOUT_MS,
                                ) {
                                    res = Err(e);
                                    break AlignedDirectBuf::NONE;
                                }
                            };
                            if res.is_err() {
                                break;
                            }
                            let full_buf = std::mem::replace(&mut stage, next_stage);
                            let write_off = stream_off;
                            stream_off += full_buf.len as u64;
                            if let Err(e) = submit_full_stripe(
                                full_buf,
                                write_off,
                                &mut in_flight,
                                &mut free_events,
                                &mut stripes,
                                &mut file_truncated,
                            ) {
                                res = Err(e);
                                break;
                            }
                        }
                    }
                    prev_done_buf = Some(buf);
                    if let Err(e) = res {
                        fail_all(e);
                    }
                }
                DirectAction::Unaligned(off, buf) => {
                    let res = write_unaligned_rmw(
                        off,
                        &buf,
                        &mut stage,
                        &mut stream_off,
                        &mut in_flight,
                        &mut free_events,
                        &mut stripes,
                        &mut sec_buf,
                        &mut file_truncated,
                    );
                    prev_done_buf = Some(buf);
                    if let Err(e) = res {
                        fail_all(e);
                    }
                }
                DirectAction::Flush => {
                    let mut res = flush_stage(
                        &mut stage,
                        &mut stream_off,
                        &mut in_flight,
                        &mut free_events,
                        &mut stripes,
                        &mut sec_buf,
                        &mut file_truncated,
                    );
                    if res.is_ok() && !file_truncated && aligned_full > full_size {
                        unsafe {
                            if SetFilePointerEx(h, full_size as i64, null_mut(), 0) == 0
                                || SetEndOfFile(h) == 0
                            {
                                res = Err(format!(
                                    "Output file SetEndOfFile({}) failed (Win32 error {})",
                                    full_size,
                                    GetLastError()
                                ));
                            } else {
                                file_truncated = true;
                            }
                        }
                    }
                    match res {
                        Ok(()) => {
                            let mut st = mu.lock().unwrap();
                            if st.pending.is_empty() {
                                st.flush_done_gen = st.flush_req_gen;
                                cv_caller.notify_all();
                            }
                        }
                        Err(e) => fail_all(e),
                    }
                }
                DirectAction::Exit => {
                    let _ = flush_stage(
                        &mut stage,
                        &mut stream_off,
                        &mut in_flight,
                        &mut free_events,
                        &mut stripes,
                        &mut sec_buf,
                        &mut file_truncated,
                    );
                    if !file_truncated && aligned_full > full_size {
                        unsafe {
                            if SetFilePointerEx(h, full_size as i64, null_mut(), 0) != 0 {
                                let _ = SetEndOfFile(h);
                            }
                        }
                    }
                    break;
                }
            }
        }

        if let Some(b) = prev_done_buf.take() {
            let mut st = mu.lock().unwrap();
            st.give_back(b);
        }
        for ev in free_events {
            unsafe {
                let _ = CloseHandle(ev);
            }
        }
        if !sync_ev.is_null() {
            unsafe {
                let _ = CloseHandle(sync_ev);
            }
        }
    }

    fn write_raw_handle(
        handle: Handle,
        io_timed_out: &AtomicBool,
        file_offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        let ev = TLS_WRITE_EVENT.with(|cell| -> Result<Handle, String> {
            let mut slot = cell.borrow_mut();
            if let Some(ref g) = *slot {
                return Ok(g.0);
            }
            let h = unsafe { CreateEventW(null(), 1, 0, null()) };
            if h.is_null() {
                return Err(format!(
                    "Output file CreateEventW failed (Win32 error {})",
                    unsafe { GetLastError() }
                ));
            }
            *slot = Some(ThreadOverlappedEvent(h));
            Ok(h)
        })?;

        unsafe {
            let mut pos = 0usize;
            while pos < bytes.len() {
                let chunk = (bytes.len() - pos).min(16 * 1024 * 1024);
                let cur_off = file_offset + (pos as u64);
                let _ = ResetEvent(ev);
                let mut ov = Box::new(Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: (cur_off & 0xFFFF_FFFF) as Dword,
                    offset_high: (cur_off >> 32) as Dword,
                    h_event: ev,
                });
                let mut written: Dword = 0;
                let ok = WriteFile(
                    handle,
                    bytes.as_ptr().add(pos),
                    chunk as Dword,
                    &mut written,
                    ov.as_mut(),
                );
                if ok == 0 {
                    let err = GetLastError();
                    if err != ERROR_IO_PENDING {
                        return Err(format!("Output file WriteFile failed (Win32 error {err})"));
                    }
                    let wait_rc = WaitForSingleObject(ev, OUTPUT_IO_TIMEOUT_MS);
                    if wait_rc == WAIT_TIMEOUT {
                        let _ = CancelIoEx(handle, ov.as_mut());
                        if WaitForSingleObject(ev, 500) == WAIT_TIMEOUT {
                            io_timed_out.store(true, Ordering::Release);
                            std::mem::forget(ov);
                        } else {
                            let mut dummy: Dword = 0;
                            let _ = GetOverlappedResult(handle, ov.as_mut(), &mut dummy, 0);
                        }
                        return Err(format!(
                            "Output file WriteFile timed out after {} ms",
                            OUTPUT_IO_TIMEOUT_MS
                        ));
                    }
                    if wait_rc != WAIT_OBJECT_0
                        || GetOverlappedResult(handle, ov.as_mut(), &mut written, 0) == 0
                    {
                        return Err(format!(
                            "Output file GetOverlappedResult failed (Win32 error {})",
                            GetLastError()
                        ));
                    }
                }
                if (written as usize) != chunk {
                    return Err("Output file short write".to_string());
                }
                pos += chunk;
            }
        }
        Ok(())
    }

    fn drain_async(&self) -> Result<(), String> {
        let Some(ref aw) = self.async_writer else {
            return Ok(());
        };
        let (mu, cv_writer, cv_caller) = &*aw.shared;
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_millis(OUTPUT_IO_TIMEOUT_MS as u64);
        let mut st = mu.lock().unwrap();
        if let Some(ref e) = st.err {
            return Err(e.clone());
        }
        st.flush_req_gen = st.flush_req_gen.wrapping_add(1);
        let target_gen = st.flush_req_gen;
        cv_writer.notify_one();
        while st.flush_done_gen < target_gen && st.err.is_none() {
            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                self.io_timed_out.store(true, Ordering::Release);
                return Err(format!(
                    "Output file async write drain timed out after {} ms",
                    OUTPUT_IO_TIMEOUT_MS
                ));
            };
            let (new_st, tr) = cv_caller.wait_timeout(st, rem).unwrap();
            st = new_st;
            if tr.timed_out() && st.flush_done_gen < target_gen && st.err.is_none() {
                self.io_timed_out.store(true, Ordering::Release);
                return Err(format!(
                    "Output file async write drain timed out after {} ms",
                    OUTPUT_IO_TIMEOUT_MS
                ));
            }
        }
        if let Some(ref e) = st.err {
            return Err(e.clone());
        }
        Ok(())
    }
}

impl Drop for WinFileDigitSink {
    fn drop(&mut self) {
        if let Some(ref aw) = self.async_writer {
            let (mu, cv_writer, _) = &*aw.shared;
            {
                let mut st = mu.lock().unwrap();
                st.closing = true;
                cv_writer.notify_one();
            }
            if !self.io_timed_out.load(Ordering::Acquire)
                && let Some(th) = aw.thread.lock().unwrap().take()
            {
                let _ = th.join();
            }
        }
        if !self.io_timed_out.load(Ordering::Acquire)
            && self.handle != INVALID_HANDLE_VALUE
            && !self.handle.is_null()
        {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

impl DigitSink for WinFileDigitSink {
    fn write_at(&self, file_offset: u64, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        if file_offset.saturating_add(bytes.len() as u64) > self.full_size {
            return Err(format!(
                "Output write at {}+{} exceeds preallocated {} B",
                file_offset,
                bytes.len(),
                self.full_size
            ));
        }
        if let Some(ref aw) = self.async_writer {
            let mut at = 0usize;
            while at < bytes.len() {
                at += aw.queue(file_offset + (at as u64), &bytes[at..])?;
            }
            self.dirty.store(true, Ordering::Release);
            return Ok(());
        }
        Self::write_raw_handle(self.handle, &self.io_timed_out, file_offset, bytes)?;
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }

    fn hold_at_most(&self, bytes: u64) {
        if let Some(ref aw) = self.async_writer {
            let room = usize::try_from(bytes).unwrap_or(usize::MAX);
            aw.shared.0.lock().unwrap().room = WriterRoom::within(room, self.full_size);
        }
    }

    fn flush(&self) -> Result<(), String> {
        self.drain_async()?;
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        // `FlushFileBuffers` is synchronous in Win32; run it under a bounded deadline so a hung
        // output device cannot block indefinitely and instead escalates to Rung 4 (Section 11).
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), Dword>>(1);
        let h_usize = self.handle as usize;
        let _ = std::thread::Builder::new()
            .name("supi-flush-wait".to_string())
            .spawn(move || {
                let h = h_usize as Handle;
                let res = unsafe {
                    if FlushFileBuffers(h) == 0 {
                        Err(GetLastError())
                    } else {
                        Ok(())
                    }
                };
                let _ = tx.send(res);
            });
        match rx.recv_timeout(std::time::Duration::from_millis(OUTPUT_IO_TIMEOUT_MS as u64)) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(format!(
                "Output file FlushFileBuffers failed (Win32 error {err})"
            )),
            Err(_) => {
                self.io_timed_out.store(true, Ordering::Release);
                Err(format!(
                    "Output file FlushFileBuffers timed out after {} ms",
                    OUTPUT_IO_TIMEOUT_MS
                ))
            }
        }
    }
}

pub struct WinOutputSinkFactory {
    pub path: PathBuf,
}

/// The length a direct output file of `full_size_bytes` has while its run is under way: whole
/// sectors, because writes that pass the file cache move whole sectors. A smaller file is not
/// written that way and keeps its own length.
fn length_under_way(full_size_bytes: u64) -> u64 {
    if full_size_bytes >= ASYNC_WRITER_MIN_FILE_BYTES {
        (full_size_bytes + (DIRECT_SECTOR_BYTES as u64) - 1) & !((DIRECT_SECTOR_BYTES as u64) - 1)
    } else {
        full_size_bytes
    }
}

impl WinOutputSinkFactory {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl OutputSinkFactory for WinOutputSinkFactory {
    fn create_full_size(&self, full_size_bytes: u64) -> Result<Box<dyn DigitSink>, String> {
        if full_size_bytes > (i64::MAX as u64) {
            return Err(format!(
                "Requested output file size {} B exceeds filesystem maximum",
                full_size_bytes
            ));
        }
        if let Some(avail) = query_free_disk_bytes(&self.path) {
            // Account for replacing an existing file of the same name if already present!
            let existing = std::fs::metadata(&self.path).map_or(0, |m| m.len());
            if avail.saturating_add(existing) < full_size_bytes {
                return Err(format!(
                    "Insufficient disk space for output file '{}' (need {} B, free {} B)",
                    self.path.display(),
                    full_size_bytes,
                    avail.saturating_add(existing)
                ));
            }
        }

        let wide = to_wide_null(self.path.as_os_str());
        let try_no_buf = full_size_bytes >= ASYNC_WRITER_MIN_FILE_BYTES;
        unsafe {
            let mut no_buffering = try_no_buf;
            let mut h = if no_buffering {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ,
                    null(),
                    CREATE_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
                    null_mut(),
                )
            } else {
                INVALID_HANDLE_VALUE
            };
            if h == INVALID_HANDLE_VALUE {
                no_buffering = false;
                let flags = if full_size_bytes >= ASYNC_WRITER_MIN_FILE_BYTES {
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_WRITE_THROUGH
                } else {
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED
                };
                h = CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ,
                    null(),
                    CREATE_ALWAYS,
                    flags,
                    null_mut(),
                );
            }
            if h == INVALID_HANDLE_VALUE {
                return Err(format!(
                    "Cannot create output file '{}' (Win32 error {})",
                    self.path.display(),
                    GetLastError()
                ));
            }
            let alloc_bytes = if no_buffering {
                length_under_way(full_size_bytes)
            } else {
                full_size_bytes
            };
            if SetFilePointerEx(h, alloc_bytes as i64, null_mut(), 0) == 0
                || SetEndOfFile(h) == 0
            {
                let err = GetLastError();
                let _ = CloseHandle(h);
                let _ = DeleteFileW(wide.as_ptr());
                return Err(format!(
                    "Cannot preallocate output file '{}' to {} B (Win32 error {})",
                    self.path.display(),
                    full_size_bytes,
                    err
                ));
            }
            let _ = SetFileValidData(h, alloc_bytes as i64);
            Ok(Box::new(WinFileDigitSink::new_sink_ext(h, full_size_bytes, no_buffering)))
        }
    }

    fn open_existing_exact(&self, expected_bytes: u64) -> Result<Box<dyn DigitSink>, String> {
        let wide = to_wide_null(self.path.as_os_str());
        let flags = if expected_bytes >= ASYNC_WRITER_MIN_FILE_BYTES {
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_WRITE_THROUGH
        } else {
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED
        };
        unsafe {
            let h = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ,
                null(),
                OPEN_EXISTING,
                flags,
                null_mut(),
            );
            if h == INVALID_HANDLE_VALUE {
                return Err(format!(
                    "Output file '{}' is missing (Win32 error {})",
                    self.path.display(),
                    GetLastError()
                ));
            }
            let mut sz: i64 = 0;
            let known = GetFileSizeEx(h, &mut sz) != 0;
            // A run that was killed leaves the file as long as it was while the run was under
            // way: `create_full_size` rounds a direct output file up to a whole sector, and the
            // writer cuts it to its own length only when it has flushed. Nothing is kept past
            // the last digit, so the file of such a run is cut to its own length here.
            if known && (sz as u64) != expected_bytes && (sz as u64) == length_under_way(expected_bytes) {
                if SetFilePointerEx(h, expected_bytes as i64, null_mut(), 0) == 0
                    || SetEndOfFile(h) == 0
                {
                    let err = GetLastError();
                    let _ = CloseHandle(h);
                    return Err(format!(
                        "Output file '{}' cannot be cut from {} B to {} B (Win32 error {})",
                        self.path.display(),
                        sz,
                        expected_bytes,
                        err
                    ));
                }
                sz = expected_bytes as i64;
            }
            if !known || (sz as u64) != expected_bytes {
                let _ = CloseHandle(h);
                return Err(format!(
                    "Output file '{}' has size {} B, expected {} B",
                    self.path.display(),
                    sz,
                    expected_bytes
                ));
            }
            Ok(Box::new(WinFileDigitSink::new_sink(h, expected_bytes)))
        }
    }

    fn shares_volume_with_any_member(&self, member_ids: &[&str]) -> Option<bool> {
        if member_ids.is_empty() {
            return Some(false);
        }
        let vol_for_path = |p: &Path| -> Option<String> {
            let probe = if p.exists() {
                p
            } else {
                p.parent()
                    .filter(|q| !q.as_os_str().is_empty())
                    .unwrap_or(Path::new("."))
            };
            let wide = to_wide_null(probe.as_os_str());
            let mut out = [0u16; 512];
            let ok = unsafe {
                GetVolumePathNameW(wide.as_ptr(), out.as_mut_ptr(), out.len() as Dword) != 0
            };
            if !ok {
                return None;
            }
            let len = out.iter().position(|&c| c == 0).unwrap_or(out.len());
            Some(String::from_utf16_lossy(&out[..len]).to_ascii_lowercase())
        };
        let out_vol = vol_for_path(&self.path)?;
        let mut any_checked = false;
        for &mid in member_ids {
            if let Some(m_vol) = vol_for_path(Path::new(mid)) {
                any_checked = true;
                if m_vol == out_vol {
                    return Some(true);
                }
            }
        }
        if any_checked { Some(false) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run that is killed leaves its output file at the length it had while the run was under
    /// way. The next start has to take that file, cut to its own length, and no file of any
    /// other length.
    #[test]
    fn output_file_of_a_killed_run_is_taken_and_cut_to_its_length() {
        let dir = std::env::temp_dir().join(format!("supi_win_out_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("killed.txt");
        let factory = WinOutputSinkFactory::new(&path);
        let full = ASYNC_WRITER_MIN_FILE_BYTES + 2;
        let under_way = length_under_way(full);
        assert!(under_way > full && under_way.is_multiple_of(DIRECT_SECTOR_BYTES as u64));

        // While a run is under way its file has that length (or its own, where the volume takes
        // no direct writes), and a sink that is closed leaves the file at its own length.
        let made = factory.create_full_size(full).expect("create");
        let while_open = std::fs::metadata(&path).unwrap().len();
        assert!(while_open == under_way || while_open == full, "{while_open}");
        drop(made);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), full);
        let _ = std::fs::remove_file(&path);

        // The file of a process that is gone: the length of a run under way, and nobody to cut it.
        let left = dir.join("left.txt");
        let set = |bytes: u64| {
            let f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).open(&left).unwrap();
            f.set_len(bytes).unwrap();
        };
        let factory = WinOutputSinkFactory::new(&left);
        set(under_way);
        let sink = factory.open_existing_exact(full).expect("the file of a killed run");
        sink.write_at(full - 3, b"159").expect("write at the end");
        sink.flush().expect("flush");
        drop(sink);
        assert_eq!(std::fs::metadata(&left).unwrap().len(), full);
        let bytes = std::fs::read(&left).unwrap();
        assert_eq!(&bytes[bytes.len() - 3..], b"159");

        set(full);
        drop(factory.open_existing_exact(full).expect("the file at its own length"));
        for other in [full - 1, full + 1, under_way + DIRECT_SECTOR_BYTES as u64, under_way - DIRECT_SECTOR_BYTES as u64, 0] {
            set(other);
            assert!(factory.open_existing_exact(full).is_err(), "a file of {other} B was taken");
            assert_eq!(std::fs::metadata(&left).unwrap().len(), other, "a refused file was changed");
        }
        // A small file is never rounded, so a rounded length is another size there.
        let small = 10_002u64;
        set(small.next_multiple_of(DIRECT_SECTOR_BYTES as u64));
        assert!(factory.open_existing_exact(small).is_err());
        let _ = std::fs::remove_file(&left);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn commit_range_rejects_unreserved_address() {
        // Previously, `commit_range` treated any `VirtualAllocExNuma(..., MEM_COMMIT) == NULL`
        // failure as an already-committed large page and returned `Ok`. It must return `Err(())`.
        let bogus = 0x1000usize as *mut u8;
        assert!(WIN_REGION_MAPPER.commit_range(bogus, 4096, 0).is_err());
    }

    #[test]
    fn unsized_ssd_file_grows_on_demand_instead_of_preallocating_all_free_space() {
        let dir = std::env::temp_dir().join(format!("supi_win_ssd_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let ssd_path = dir.join("ondemand.bin");
        let _ = std::fs::remove_file(&ssd_path);

        let (entry, member) = WinSsdMember::open(&ssd_path, None).expect("open unsized ssd");
        assert!(entry.size >= 128 * 1024);
        let initial_disk_len = std::fs::metadata(&ssd_path).unwrap().len();
        assert_eq!(
            initial_disk_len, RECORD_INIT_BYTES,
            "Unsized SSD file must only preallocate the 128 KiB record header initially"
        );

        let off = member.allocate(64 * 1024).expect("allocate 64 KiB");
        let payload = vec![0x5Au8; 64 * 1024];
        member
            .write(
                &[ByteRange {
                    device_offset: off + RECORD_INIT_BYTES,
                    host_offset: 0,
                    len: payload.len(),
                }],
                &payload,
            )
            .expect("write beyond initial 128 KiB");
        let grown_len = std::fs::metadata(&ssd_path).unwrap().len();
        assert_eq!(grown_len, off + RECORD_INIT_BYTES + 64 * 1024);

        let mut back = vec![0u8; payload.len()];
        member
            .read(
                &[ByteRange {
                    device_offset: off + RECORD_INIT_BYTES,
                    host_offset: 0,
                    len: back.len(),
                }],
                &mut back,
            )
            .expect("read back grown extent");
        assert_eq!(back, payload);

        drop(member);
        let _ = std::fs::remove_file(&ssd_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn raw_windows_device_paths_are_detected() {
        assert!(is_raw_windows_device_path(Path::new(r"\\.\PhysicalDrive0")));
        assert!(is_raw_windows_device_path(Path::new(r"\\.\D:")));
        assert!(is_raw_windows_device_path(Path::new(
            r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}"
        )));
        assert!(!is_raw_windows_device_path(Path::new(r"C:\temp\ssd.bin")));
    }

    /// The writer of the digit file holds a bounded amount of memory whatever order the chunks
    /// come in: the buffers that wait and the ones being filled within its bound (and the room of
    /// a chunk a caller beyond it), the free ones within half of it. Its bound once counted the
    /// bytes that waited and not the buffers that held them, and 64 MiB waiting could occupy
    /// some 290 MiB of the heap. What it writes is what it was given, chunk for chunk. A run in
    /// little memory sets the bound lower.
    #[test]
    fn digit_writer_holds_bounded_buffers_and_writes_every_chunk() {
        digit_writer_keeps_its_bound(None);
        digit_writer_keeps_its_bound(Some(6 * 1024 * 1024));
    }

    /// All that the writer may hold together stays within the room it is given.
    #[test]
    fn digit_writer_shares_out_no_more_than_its_room() {
        const MIB: usize = 1024 * 1024;
        for room in [3 * MIB, 5 * MIB, 25 * MIB / 4, 16 * MIB, 100 * MIB, 4096 * MIB] {
            for full in [1u64 << 24, 1 << 30, 1 << 40] {
                let r = WriterRoom::within(room, full);
                let waiting = r.cap_bytes + r.cap_bytes / 2 + r.cap_bytes / 4;
                let stripes = (DIRECT_MAX_INFLIGHT + 1) * r.stripe_bytes;
                assert!(waiting + stripes <= room, "{r:?} in {room} bytes");
                assert!(r.stripe_bytes.is_power_of_two() && r.stripe_bytes % DIRECT_SECTOR_BYTES == 0);
            }
        }
    }

    fn digit_writer_keeps_its_bound(hold: Option<u64>) {
        const FULL: usize = 80 * 1024 * 1024;
        const CALLERS: usize = 4;
        let path = std::env::temp_dir().join(format!("supi_win_writer_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let wide = to_wide_null(path.as_os_str());
        let handle = unsafe {
            let h = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ,
                null(),
                CREATE_ALWAYS,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
                null_mut(),
            );
            assert!(h != INVALID_HANDLE_VALUE, "create the test file");
            assert!(SetFilePointerEx(h, FULL as i64, null_mut(), 0) != 0 && SetEndOfFile(h) != 0);
            h
        };
        let sink = WinFileDigitSink::new_sink(handle, FULL as u64);
        let writer = sink.async_writer.as_ref().expect("a file of this size has the writer");
        if let Some(bytes) = hold {
            sink.hold_at_most(bytes);
        }
        let cap = writer.shared.0.lock().unwrap().room.cap_bytes;
        match hold {
            Some(bytes) => assert!(cap < bytes as usize),
            None => assert_eq!(cap, ASYNC_WRITER_CAP_MIN_BYTES),
        }

        let expect: Vec<u8> = (0..FULL).map(|i| (i.wrapping_mul(31) ^ (i >> 13)) as u8).collect();
        // Chunks of unequal sizes that cover the file.
        let mut chunks: Vec<(usize, usize)> = Vec::new();
        let mut at = 0usize;
        let mut k = 0usize;
        while at < FULL {
            let len = (700 * 1024 + (k * 97_531) % (600 * 1024)).min(FULL - at);
            chunks.push((at, len));
            at += len;
            k += 1;
        }
        let max_chunk = chunks.iter().map(|c| c.1).max().unwrap();
        // Every caller takes every fourth chunk from the end of the file backwards, so the chunk
        // that the file begins with comes last and the writer has to take chunks out of order.
        std::thread::scope(|scope| {
            for c in 0..CALLERS {
                let (sink, chunks, expect, shared) = (&sink, &chunks, &expect, &writer.shared);
                scope.spawn(move || {
                    for &(off, len) in chunks.iter().rev().skip(c).step_by(CALLERS) {
                        sink.write_at(off as u64, &expect[off..off + len]).expect("write a chunk");
                        let st = shared.0.lock().unwrap();
                        assert!(
                            st.pending_bytes <= cap + CALLERS * max_chunk,
                            "{} bytes of buffers wait under a bound of {cap}",
                            st.pending_bytes
                        );
                        assert!(
                            st.pool_bytes <= cap / 2,
                            "{} bytes of free buffers are kept under a bound of {}",
                            st.pool_bytes,
                            cap / 2
                        );
                        assert!(st.pool.iter().all(|b| b.capacity() <= max_chunk));
                    }
                });
            }
        });
        sink.flush().expect("flush the file");
        {
            let st = writer.shared.0.lock().unwrap();
            assert_eq!(st.pending_bytes, 0, "nothing waits after a flush");
            assert!(st.pool_bytes <= cap / 2);
        }
        drop(sink);
        let written = std::fs::read(&path).expect("read the file back");
        let _ = std::fs::remove_file(&path);
        assert_eq!(written.len(), FULL);
        assert!(written == expect, "the file is what was written");
    }

    /// The digits of a node that is made again stand in the file, whatever of the first time was
    /// still waiting. Chunks wait in the order of the file and not of their age, so one of the
    /// first time that begins behind a new one was once written after it. And a caller that
    /// waited for room was once not told of the room that a chunk replaced by a new one gave back.
    #[test]
    fn digits_written_again_stand_in_the_file() {
        const BLOCK: usize = 300_007;
        const FULL: usize = 8 * 16 * BLOCK;
        let path = std::env::temp_dir().join(format!("supi_win_again_{}.bin", std::process::id()));
        let factory = WinOutputSinkFactory::new(&path);
        let expect: Vec<u8> = (0..FULL).map(|i| b'0' + (i % 9) as u8).collect();
        let wrong = [b'9'; BLOCK];
        let direct = factory.create_full_size(FULL as u64).expect("create the test file");
        let check = |sink: Box<dyn DigitSink>, what: &str| {
            sink.hold_at_most(3 * 1024 * 1024);
            std::thread::scope(|scope| {
                for part in expect.chunks(FULL / 8).enumerate() {
                    let (sink, wrong) = (&sink, &wrong);
                    scope.spawn(move || {
                        for (i, right) in part.1.chunks(BLOCK).enumerate() {
                            let at = part.0 * (FULL / 8) + i * BLOCK;
                            let write = |bytes: &[u8], len: usize| {
                                for (j, piece) in bytes.chunks(len).enumerate() {
                                    sink.write_at((at + j * len) as u64, piece).expect("write a piece");
                                }
                            };
                            write(wrong, 20_000 + 7_000 * (i % 3));
                            write(right, [BLOCK, 20_000, 90_000][i % 3]);
                        }
                    });
                }
            });
            sink.flush().expect("flush the file");
            drop(sink);
            let written = std::fs::read(&path).expect("read the file back");
            let stale = written.iter().zip(&expect).filter(|(a, b)| a != b).count();
            assert_eq!((written.len(), stale), (FULL, 0), "{what}: digits of the first time in the file");
        };
        check(direct, "new file");
        // A run that resumes writes through the system's file cache.
        check(factory.open_existing_exact(FULL as u64).expect("open the test file"), "file of a resumed run");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn digit_writer_no_buffering_sequential_and_reverse_unaligned_size() {
        const FULL: usize = 48 * 1024 * 1024 + 123;
        let expect: Vec<u8> = (0..FULL)
            .map(|i| (i.wrapping_mul(37) ^ (i >> 11) ^ 0x5A) as u8)
            .collect();
        for &reverse in &[false, true] {
            let path = std::env::temp_dir().join(format!(
                "supi_nb_writer_{}_{}_{}.bin",
                std::process::id(),
                u8::from(reverse),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let factory = WinOutputSinkFactory::new(&path);
            let sink = factory
                .create_full_size(FULL as u64)
                .expect("create direct output file");
            if !reverse {
                // Header + unaligned 2.375 MiB subtrees (matches real pi text output).
                sink.write_at(0, &expect[..2]).expect("write header");
                let mut at = 2usize;
                while at < FULL {
                    let len = (2_490_368usize).min(FULL - at);
                    sink.write_at(at as u64, &expect[at..at + len])
                        .expect("write sequential subtree");
                    at += len;
                }
            } else {
                // Out-of-order reverse unaligned chunks forcing direct RMW fallback.
                let mut chunks: Vec<(usize, usize)> = Vec::new();
                let mut at = 0usize;
                let mut k = 0usize;
                while at < FULL {
                    let len = (700 * 1024 + (k * 97_531) % (600 * 1024)).min(FULL - at);
                    chunks.push((at, len));
                    at += len;
                    k += 1;
                }
                for &(off, len) in chunks.iter().rev() {
                    sink.write_at(off as u64, &expect[off..off + len])
                        .expect("write reverse chunk");
                }
            }
            sink.flush().expect("flush direct file");
            drop(sink);
            let got = std::fs::read(&path).expect("read back direct file");
            let _ = std::fs::remove_file(&path);
            assert_eq!(got.len(), FULL, "size mismatch (reverse={reverse})");
            assert!(got == expect, "content mismatch (reverse={reverse})");
        }
    }
}
