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
//!   4096-aligned (4096-aligned bounce buffer only for unaligned edges); digits copied once by
//!   workers into recycled 4096-aligned buffers written directly via `WriteFileGather`.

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
    fn WriteFileGather(
        h_file: Handle,
        a_segment_array: *const u64,
        n_number_of_bytes_to_write: Dword,
        lp_reserved: *mut Dword,
        lp_overlapped: *mut Overlapped,
    ) -> Bool;
    fn GetOverlappedResult(
        h_file: Handle,
        lp_overlapped: *mut Overlapped,
        lp_number_of_bytes_transferred: *mut Dword,
        b_wait: Bool,
    ) -> Bool;
    fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: Dword) -> Dword;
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
                        RELATION_CACHE if body.len() >= 32 + std::mem::size_of::<GroupAffinity>() => {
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
            let want = ((max_bytes / lp_min) * lp_min).min(headroom);
            if want >= min_aligned && want < fail_floor {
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
            }
        }
        // When a single full-size large-page commit fails on fragmented RAM, assemble the
        // contiguous range piece by piece to capture virtually all available 2 MiB frames down
        // to `min_bytes` rather than stepping down by coarse quarters.
        self.reserve_large_region_in_pieces(max_bytes, min_bytes, numa_node)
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
        let cap = max_bytes
            .min(large_pages_available_headroom_bytes())
            .min(LARGE_PAGES_FAIL_FLOOR.load(Ordering::Relaxed).saturating_sub(1));
        if cap < min_bytes.max(lp_min) {
            return None;
        }
        let piece = lp_min.max((cap / LARGE_REGION_MAX_PIECES).next_power_of_two());
        let least = min_bytes.div_ceil(piece).max(1) * piece;
        let want = (cap / piece) * piece;
        if want < least {
            return None;
        }
        // The addresses are found with a reservation that is let go again before the pieces are
        // put there. Another thread may take some of them in between, and then new ones are
        // looked for.
        for _ in 0..3 {
            let reserve_bytes = want.checked_add(piece)?;
            let range = unsafe {
                VirtualAllocExNuma(
                    GetCurrentProcess(),
                    null_mut(),
                    reserve_bytes,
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
const DIRECT_SECTOR_BYTES: usize = 4096;
/// The digit file is written in 4 KiB blocks, at multiples of 4 KiB in the file and in memory,
/// matching `FILE_FLAG_NO_BUFFERING` and `WriteFileGather` requirements.
const DIGIT_BLOCK: usize = DIRECT_SECTOR_BYTES;
/// A call to the file coalesces contiguous chunks up to this many bytes or buffers.
const DIGIT_BATCH_BYTES: u64 = 8 * 1024 * 1024;
const DIGIT_BATCH_BUFFERS: usize = 1024;
const OUTPUT_IO_TIMEOUT_SECS: u32 = 30;

#[derive(Clone, Copy)]
#[repr(C, align(4096))]
struct DigitBlock([u8; DIGIT_BLOCK]);

fn bytes_of(blocks: &[DigitBlock]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(blocks.as_ptr().cast(), size_of_val(blocks)) }
}

/// Shared state for a digit file of `ASYNC_WRITER_MIN_FILE_BYTES` or more. Workers copy aligned
/// 4 KiB blocks once into recycled 4 KiB-aligned buffers (`DigitBlock`) and return to radix
/// conversion, while `supi-digits` coalesces contiguous blocks into `WriteFileGather` direct
/// transfers (falling back to overlapped `WriteFile`) and merges partial 4 KiB edge blocks in
/// memory.
struct DigitFile {
    handle: Handle,
    direct: bool,
    full_size: u64,
    aligned_full: u64,
    patience: u32,
    io_timed_out: AtomicBool,
    state: Mutex<DigitState>,
    work: Condvar,
    done: Condvar,
}

unsafe impl Send for DigitFile {}
unsafe impl Sync for DigitFile {}

#[derive(Default)]
struct DigitState {
    /// Whole aligned blocks waiting for the writer, by file offset.
    queue: BTreeMap<u64, Waiting>,
    /// File byte range currently being written by the writer thread.
    under_way: std::ops::Range<u64>,
    /// Bytes held across active copies, `queue`, and `under_way`, and the room limit.
    held: usize,
    room: usize,
    /// Multi-block aligned buffers kept for reuse within `held + spare_bytes <= room`.
    spare: Vec<Vec<DigitBlock>>,
    spare_bytes: usize,
    /// Partial 4 KiB boundary blocks assembled in memory until complete or flushed.
    parts: BTreeMap<u64, PartBlock>,
    /// Callers currently blocked waiting for room, ordering, or flush drain.
    waiting_callers: usize,
    /// Highest sequential file offset known valid on disk (prevents NTFS VDL gap zeroing when
    /// `SetFileValidData` is unavailable; `u64::MAX` when unrestricted).
    vdl: u64,
    dirty: bool,
    flush: bool,
    closing: bool,
    finished: u64,
    failed: Option<String>,
}

struct Waiting {
    bytes: usize,
    blocks: Vec<DigitBlock>,
}

struct PartBlock {
    block: Vec<DigitBlock>,
    come: Vec<bool>,
}

type DigitGuard<'a> = std::sync::MutexGuard<'a, DigitState>;

impl DigitState {
    fn trim_spare(&mut self, all: bool) {
        while let Some(v) = self.spare.last() {
            if !all && self.held + self.spare_bytes <= self.room {
                break;
            }
            self.spare_bytes -= v.capacity() * DIGIT_BLOCK;
            self.spare.pop();
        }
    }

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

    /// Takes the lowest-offset contiguous batch ready to write. When NTFS `ValidDataLength` is
    /// still advancing from 0 (`vdl < u64::MAX`), prefers sequential offsets near `vdl` until
    /// buffers reach three quarters of `room`, a caller waits, or flush/close arrives.
    fn next_batch(&mut self) -> Option<Vec<Vec<DigitBlock>>> {
        let start = *self.queue.first_key_value()?.0;
        if start > self.vdl.saturating_add(DIGIT_BLOCK as u64)
            && self.held < (self.room / 4) * 3
            && self.waiting_callers == 0
            && !self.flush
            && !self.closing
        {
            return None;
        }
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
        if end > self.vdl {
            self.vdl = end;
        }
        Some(batch)
    }

    fn on_the_way_to(&self, part: &std::ops::Range<u64>) -> bool {
        let meets = |at: u64, end: u64| at < part.end && part.start < end;
        let last = self.queue.range(..part.end).next_back();
        meets(self.under_way.start, self.under_way.end)
            || last.is_some_and(|(&at, digits)| meets(at, at + digits.bytes as u64))
    }
}

impl DigitFile {
    fn state(&self) -> Result<DigitGuard<'_>, String> {
        Self::unless_failed(self.state.lock().unwrap())
    }

    fn unless_failed(st: DigitGuard<'_>) -> Result<DigitGuard<'_>, String> {
        match st.failed.clone() {
            Some(e) => Err(e),
            None => Ok(st),
        }
    }

    fn wait<'a>(&'a self, mut st: DigitGuard<'a>) -> Result<DigitGuard<'a>, String> {
        let before = st.finished;
        let mut seconds = 0u64;
        loop {
            let nothing = |st: &mut DigitState| st.finished == before && st.failed.is_none();
            let (next, turn) = self
                .done
                .wait_timeout_while(st, std::time::Duration::from_secs(1), nothing)
                .unwrap();
            st = next;
            if !turn.timed_out() {
                return Self::unless_failed(st);
            }
            seconds += 1;
            let mib_under_way = (st.under_way.end - st.under_way.start) >> 20;
            if seconds >= u64::from(self.patience) * (1 + mib_under_way) {
                self.io_timed_out.store(true, Ordering::Release);
                let e = format!("Output file operation timed out after {seconds}s");
                st.failed = Some(e.clone());
                return Err(e);
            }
        }
    }

    fn make_way(&self, part: &std::ops::Range<u64>) -> Result<DigitGuard<'_>, String> {
        let len = (part.end - part.start) as usize;
        let mut st = self.state()?;
        while st.held > 0 && (st.held + len > st.room || st.on_the_way_to(part)) {
            st.waiting_callers += 1;
            self.work.notify_one();
            match self.wait(st) {
                Ok(mut next) => {
                    next.waiting_callers -= 1;
                    st = next;
                }
                Err(e) => {
                    self.state.lock().unwrap().waiting_callers -= 1;
                    return Err(e);
                }
            }
        }
        Ok(st)
    }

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
            |st: &DigitState| st.parts.get(&first).is_some_and(|p| !p.come.contains(&false));
        if !whole(&st) {
            return Ok(());
        }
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

    fn wait_overlapped(
        &self,
        ev: Handle,
        ov: &mut Box<Overlapped>,
        bytes: usize,
        op_name: &str,
    ) -> Result<bool, String> {
        let timeout_ms = u64::from(self.patience)
            .saturating_mul(1 + ((bytes as u64) >> 20))
            .saturating_mul(1000)
            .min(Dword::MAX as u64) as Dword;
        let wait_rc = unsafe { WaitForSingleObject(ev, timeout_ms) };
        if wait_rc == WAIT_TIMEOUT {
            unsafe {
                let _ = CancelIoEx(self.handle, ov.as_mut());
                if WaitForSingleObject(ev, 500) == WAIT_TIMEOUT {
                    self.io_timed_out.store(true, Ordering::Release);
                    return Ok(false);
                }
                let mut dummy: Dword = 0;
                let _ = GetOverlappedResult(self.handle, ov.as_mut(), &mut dummy, 0);
            }
            return Err(format!("Output file {op_name} timed out after {timeout_ms} ms"));
        }
        let mut transferred: Dword = 0;
        let ok = unsafe { GetOverlappedResult(self.handle, ov.as_mut(), &mut transferred, 0) };
        if wait_rc != WAIT_OBJECT_0 || ok == 0 {
            return Err(format!(
                "Output file {op_name} failed (Win32 error {})",
                unsafe { GetLastError() }
            ));
        }
        if (transferred as usize) != bytes {
            return Err(format!("Output file {op_name} short transfer"));
        }
        Ok(true)
    }

    fn write_slice_sync(&self, ev: Handle, offset: u64, data: &[u8]) -> Result<(), String> {
        let mut pos = 0usize;
        while pos < data.len() {
            let chunk = (data.len() - pos).min(16 * 1024 * 1024);
            let cur_off = offset + pos as u64;
            let mut ov = Box::new(Overlapped {
                internal: 0,
                internal_high: 0,
                offset: (cur_off & 0xFFFF_FFFF) as Dword,
                offset_high: (cur_off >> 32) as Dword,
                h_event: ev,
            });
            unsafe {
                let _ = ResetEvent(ev);
                let mut written: Dword = 0;
                let ok = WriteFile(
                    self.handle,
                    data.as_ptr().add(pos),
                    chunk as Dword,
                    &mut written,
                    ov.as_mut(),
                );
                if ok == 0 {
                    let err = GetLastError();
                    if err != ERROR_IO_PENDING {
                        return Err(format!("Output file WriteFile failed (Win32 error {err})"));
                    }
                    if !self.wait_overlapped(ev, &mut ov, chunk, "WriteFile")? {
                        std::mem::forget(ov);
                        return Err("Output file WriteFile timed out (I/O stuck)".to_string());
                    }
                } else if (written as usize) != chunk {
                    return Err("Output file WriteFile short write".to_string());
                }
            }
            pos += chunk;
        }
        Ok(())
    }

    fn read_block_sync(&self, ev: Handle, offset: u64, dst: &mut DigitBlock) -> Result<(), String> {
        let mut ov = Box::new(Overlapped {
            internal: 0,
            internal_high: 0,
            offset: (offset & 0xFFFF_FFFF) as Dword,
            offset_high: (offset >> 32) as Dword,
            h_event: ev,
        });
        unsafe {
            let _ = ResetEvent(ev);
            let mut got: Dword = 0;
            let ok = ReadFile(
                self.handle,
                dst.0.as_mut_ptr(),
                DIGIT_BLOCK as Dword,
                &mut got,
                ov.as_mut(),
            );
            if ok == 0 {
                let err = GetLastError();
                if err != ERROR_IO_PENDING {
                    return Err(format!("Output file ReadFile failed (Win32 error {err})"));
                }
                if !self.wait_overlapped(ev, &mut ov, DIGIT_BLOCK, "ReadFile")? {
                    std::mem::forget(ov);
                    return Err("Output file ReadFile timed out (I/O stuck)".to_string());
                }
            } else if (got as usize) != DIGIT_BLOCK {
                return Err("Output file ReadFile short read".to_string());
            }
        }
        Ok(())
    }

    fn write_batch_gather(
        &self,
        ev: Handle,
        offset: u64,
        batch: &mut Vec<Vec<DigitBlock>>,
        segments: &mut Vec<u64>,
        gather_ok: &mut bool,
    ) -> Result<(), String> {
        if self.direct && *gather_ok && batch.len() > 1 {
            segments.clear();
            let mut total_blocks = 0usize;
            for v in batch.iter() {
                total_blocks += v.len();
                for b in v.iter() {
                    segments.push((b as *const DigitBlock) as usize as u64);
                }
            }
            segments.push(0);
            let total_bytes = total_blocks * DIGIT_BLOCK;
            let mut ov = Box::new(Overlapped {
                internal: 0,
                internal_high: 0,
                offset: (offset & 0xFFFF_FFFF) as Dword,
                offset_high: (offset >> 32) as Dword,
                h_event: ev,
            });
            unsafe {
                let _ = ResetEvent(ev);
                let ok = WriteFileGather(
                    self.handle,
                    segments.as_ptr(),
                    total_bytes as Dword,
                    null_mut(),
                    ov.as_mut(),
                );
                if ok != 0 {
                    let mut transferred: Dword = 0;
                    if GetOverlappedResult(self.handle, ov.as_mut(), &mut transferred, 1) == 0 {
                        return Err(format!(
                            "Output file WriteFileGather failed (Win32 error {})",
                            GetLastError()
                        ));
                    }
                    if (transferred as usize) != total_bytes {
                        return Err("Output file WriteFileGather short transfer".to_string());
                    }
                    return Ok(());
                }
                let err = GetLastError();
                if err == ERROR_IO_PENDING {
                    if !self.wait_overlapped(ev, &mut ov, total_bytes, "WriteFileGather")? {
                        std::mem::forget(ov);
                        std::mem::forget(std::mem::take(batch));
                        std::mem::forget(std::mem::take(segments));
                        return Err(
                            "Output file WriteFileGather timed out (I/O stuck)".to_string()
                        );
                    }
                    return Ok(());
                }
                if err == 87 || err == 50 {
                    *gather_ok = false;
                } else {
                    return Err(format!(
                        "Output file WriteFileGather failed (Win32 error {err})"
                    ));
                }
            }
        }
        let mut at = offset;
        for blocks in batch.iter() {
            let sl = bytes_of(blocks);
            self.write_slice_sync(ev, at, sl)?;
            at += sl.len() as u64;
        }
        Ok(())
    }

    fn ensure_aligned_eof(&self, file_truncated: &mut bool) -> Result<(), String> {
        if self.direct && *file_truncated && self.aligned_full > self.full_size {
            unsafe {
                if SetFilePointerEx(self.handle, self.aligned_full as i64, null_mut(), 0) == 0
                    || SetEndOfFile(self.handle) == 0
                {
                    return Err(format!(
                        "Output file SetEndOfFile({}) failed (Win32 error {})",
                        self.aligned_full,
                        GetLastError()
                    ));
                }
            }
            *file_truncated = false;
        }
        Ok(())
    }

    fn truncate_to_full(&self, file_truncated: &mut bool) -> Result<(), String> {
        if self.direct && !*file_truncated && self.aligned_full > self.full_size {
            unsafe {
                if SetFilePointerEx(self.handle, self.full_size as i64, null_mut(), 0) == 0
                    || SetEndOfFile(self.handle) == 0
                {
                    return Err(format!(
                        "Output file SetEndOfFile({}) failed (Win32 error {})",
                        self.full_size,
                        GetLastError()
                    ));
                }
            }
            *file_truncated = true;
        }
        Ok(())
    }

    fn finish(
        &self,
        ev: Handle,
        parts: &mut BTreeMap<u64, PartBlock>,
        sec_buf: &mut DigitBlock,
        file_truncated: &mut bool,
    ) -> Result<(), String> {
        if !parts.is_empty() {
            self.ensure_aligned_eof(file_truncated)?;
        }
        if self.direct {
            for (&first, part) in parts.iter_mut() {
                let valid_len = (self.full_size - first).min(DIGIT_BLOCK as u64) as usize;
                let all_valid = part.come[..valid_len].iter().all(|&c| c);
                if all_valid {
                    part.block[0].0[valid_len..DIGIT_BLOCK].fill(0);
                    self.write_slice_sync(ev, first, bytes_of(&part.block))?;
                } else {
                    self.read_block_sync(ev, first, sec_buf)?;
                    let mut at = 0;
                    for run in part.come.chunk_by(|a, b| a == b) {
                        let end = at + run.len();
                        if run[0] {
                            sec_buf.0[at..end].copy_from_slice(&part.block[0].0[at..end]);
                        }
                        at = end;
                    }
                    if valid_len < DIGIT_BLOCK {
                        sec_buf.0[valid_len..DIGIT_BLOCK].fill(0);
                    }
                    self.write_slice_sync(ev, first, &sec_buf.0)?;
                }
            }
            self.truncate_to_full(file_truncated)?;
        } else {
            for (&first, part) in parts.iter() {
                let mut at = 0;
                for run in part.come.chunk_by(|a, b| a == b) {
                    let end = at + run.len();
                    if run[0] {
                        self.write_slice_sync(
                            ev,
                            first + at as u64,
                            &bytes_of(&part.block)[at..end],
                        )?;
                    }
                    at = end;
                }
            }
        }
        if unsafe { FlushFileBuffers(self.handle) } == 0 {
            return Err(format!(
                "Output file FlushFileBuffers failed (Win32 error {})",
                unsafe { GetLastError() }
            ));
        }
        Ok(())
    }

    fn write_what_comes(&self) {
        let ev = unsafe { CreateEventW(null(), 1, 0, null()) };
        if ev.is_null() {
            let mut st = self.state.lock().unwrap();
            st.failed = Some(format!(
                "Output file CreateEventW failed (Win32 error {})",
                unsafe { GetLastError() }
            ));
            st.flush = false;
            st.finished += 1;
            self.done.notify_all();
            return;
        }
        let mut segments: Vec<u64> = Vec::new();
        let mut gather_ok = true;
        let mut sec_buf = Some(Box::new(DigitBlock([0; DIGIT_BLOCK])));
        let mut file_truncated = false;

        let mut st = self.state.lock().unwrap();
        loop {
            if st.failed.is_some() {
                st.queue.clear();
                st.trim_spare(true);
                st.flush = false;
                self.done.notify_all();
            }
            let result = if let Some(mut batch) = st.next_batch() {
                let part = st.under_way.clone();
                drop(st);
                let result = self.ensure_aligned_eof(&mut file_truncated).and_then(|()| {
                    self.write_batch_gather(
                        ev,
                        part.start,
                        &mut batch,
                        &mut segments,
                        &mut gather_ok,
                    )
                });
                let stuck = self.io_timed_out.load(Ordering::Acquire);
                if stuck {
                    std::mem::forget(batch);
                    batch = Vec::new();
                }
                st = self.state.lock().unwrap();
                st.held -= (part.end - part.start) as usize;
                st.under_way = 0..0;
                if result.is_ok() {
                    st.keep_spare(batch);
                }
                result
            } else if st.flush {
                let mut parts = std::mem::take(&mut st.parts);
                drop(st);
                let result = if let Some(sb) = sec_buf.as_mut() {
                    self.finish(ev, &mut parts, sb, &mut file_truncated)
                } else {
                    Err("Output file I/O previously timed out".to_string())
                };
                if self.io_timed_out.load(Ordering::Acquire) {
                    std::mem::forget(parts);
                    std::mem::forget(sec_buf.take());
                }
                st = self.state.lock().unwrap();
                st.trim_spare(true);
                st.flush = false;
                result
            } else if st.closing {
                drop(st);
                if !self.io_timed_out.load(Ordering::Acquire) {
                    let _ = self.truncate_to_full(&mut file_truncated);
                    unsafe {
                        let _ = CloseHandle(ev);
                    }
                }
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
}

pub struct WinFileDigitSink {
    handle: Handle,
    full_size: u64,
    dirty: AtomicBool,
    io_timed_out: AtomicBool,
    async_file: Option<(Arc<DigitFile>, Mutex<Option<std::thread::JoinHandle<()>>>)>,
}

unsafe impl Send for WinFileDigitSink {}
unsafe impl Sync for WinFileDigitSink {}

impl WinFileDigitSink {
    fn new_sink(handle: Handle, full_size: u64) -> Self {
        Self::new_sink_ext(handle, full_size, false, false)
    }

    fn new_sink_ext(
        handle: Handle,
        full_size: u64,
        no_buffering: bool,
        valid_data_set: bool,
    ) -> Self {
        let async_file = if full_size >= ASYNC_WRITER_MIN_FILE_BYTES {
            let aligned_full = if no_buffering {
                length_under_way(full_size)
            } else {
                full_size
            };
            let vdl = if no_buffering && !valid_data_set { 0 } else { u64::MAX };
            let default_room = (usize::try_from(full_size / 4).unwrap_or(usize::MAX))
                .clamp(256 * 1024, 64 * 1024 * 1024);
            let file = Arc::new(DigitFile {
                handle,
                direct: no_buffering,
                full_size,
                aligned_full,
                patience: OUTPUT_IO_TIMEOUT_SECS,
                io_timed_out: AtomicBool::new(false),
                state: Mutex::new(DigitState {
                    room: default_room,
                    vdl,
                    ..DigitState::default()
                }),
                work: Condvar::new(),
                done: Condvar::new(),
            });
            let bg = Arc::clone(&file);
            let th = std::thread::Builder::new()
                .name("supi-digits".to_string())
                .spawn(move || bg.write_what_comes())
                .ok();
            th.map(|h| (file, Mutex::new(Some(h))))
        } else {
            None
        };
        Self {
            handle,
            full_size,
            dirty: AtomicBool::new(false),
            io_timed_out: AtomicBool::new(false),
            async_file,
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
}

impl Drop for WinFileDigitSink {
    fn drop(&mut self) {
        let mut timed_out = self.io_timed_out.load(Ordering::Acquire);
        if let Some((ref file, ref th_mu)) = self.async_file {
            let _ = self.flush();
            {
                let mut st = file.state.lock().unwrap_or_else(|e| e.into_inner());
                st.closing = true;
                file.work.notify_one();
            }
            timed_out |= file.io_timed_out.load(Ordering::Acquire);
            if !timed_out
                && let Some(th) = th_mu.lock().unwrap().take()
            {
                let _ = th.join();
            }
            timed_out |= file.io_timed_out.load(Ordering::Acquire);
        }
        if !timed_out && self.handle != INVALID_HANDLE_VALUE && !self.handle.is_null() {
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
        if let Some((ref file, _)) = self.async_file {
            let to_block =
                (file_offset.next_multiple_of(DIGIT_BLOCK as u64) - file_offset) as usize;
            let (head, rest) = bytes.split_at(to_block.min(bytes.len()));
            let (blocks, tail) = rest.as_chunks::<DIGIT_BLOCK>();
            file.keep(file_offset, head)?;
            let mut at = file_offset + head.len() as u64;
            let most = (file.state()?.room / 4 / DIGIT_BLOCK).max(1);
            for chunk in blocks.chunks(most) {
                file.pass_on(at, chunk)?;
                at += size_of_val(chunk) as u64;
            }
            return file.keep(at, tail);
        }
        Self::write_raw_handle(self.handle, &self.io_timed_out, file_offset, bytes)?;
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }

    fn hold_at_most(&self, bytes: u64) {
        const LEAST: u64 = 256 * 1024;
        if let Some((ref file, _)) = self.async_file {
            let share = (bytes / 2).max(LEAST);
            let mut st = file.state.lock().unwrap();
            st.room = usize::try_from(share).unwrap_or(usize::MAX);
            st.trim_spare(false);
            file.work.notify_one();
        }
    }

    fn flush(&self) -> Result<(), String> {
        if let Some((ref file, _)) = self.async_file {
            let mut st = file.state()?;
            while st.held > 0 {
                st.waiting_callers += 1;
                file.work.notify_one();
                match file.wait(st) {
                    Ok(mut next) => {
                        next.waiting_callers -= 1;
                        st = next;
                    }
                    Err(e) => {
                        file.state.lock().unwrap().waiting_callers -= 1;
                        return Err(e);
                    }
                }
            }
            if std::mem::take(&mut st.dirty) {
                st.flush = true;
                file.work.notify_one();
            }
            while st.flush {
                st = file.wait(st)?;
            }
            return Ok(());
        }
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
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
            let valid_data_set = SetFileValidData(h, alloc_bytes as i64) != 0;
            Ok(Box::new(WinFileDigitSink::new_sink_ext(
                h,
                full_size_bytes,
                no_buffering,
                valid_data_set,
            )))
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
    fn bounded_large_region_fast_path_and_piece_fallback() {
        assert!(WIN_REGION_MAPPER.reserve_bounded_large_region(0, 0, 0).is_none());
        assert!(
            WIN_REGION_MAPPER
                .reserve_bounded_large_region(4 * 1024 * 1024, 8 * 1024 * 1024, 0)
                .is_none()
        );

        let Some(lp_min) = (unsafe { probe_large_page_min(real_numa_node(0)) }) else {
            return;
        };
        let max_b = lp_min * 6;
        let min_b = lp_min * 3;

        // Fast path: single contiguous allocation (`piece_bytes == 0`).
        let (p, len, rep) = WIN_REGION_MAPPER
            .reserve_bounded_large_region(max_b, min_b, 0)
            .expect("fast-path bounded large region");
        assert_eq!(len, max_b);
        assert!(rep.huge_pages_used && rep.backing_fixed && rep.pinned_used);
        assert_eq!(rep.piece_bytes, 0);
        unsafe { WIN_REGION_MAPPER.release_region(p, len) };
        assert_eq!(LARGE_PAGES_LOCKED_BYTES.load(Ordering::Relaxed), 0);

        // Fragmented fallback: when the full request is at or above `LARGE_PAGES_FAIL_FLOOR`,
        // `reserve_bounded_large_region` falls through to piece-by-piece assembly and captures
        // right up to `fail_floor - piece` instead of coarse quarter steps.
        LARGE_PAGES_FAIL_FLOOR.store(lp_min * 5, Ordering::Relaxed);
        let got = WIN_REGION_MAPPER.reserve_bounded_large_region(max_b, min_b, 0);
        let (p2, len2, rep2) = match got {
            Some(r) => r,
            None => {
                LARGE_PAGES_FAIL_FLOOR.store(usize::MAX, Ordering::Relaxed);
                panic!("piece fallback should capture lp_min * 4 below fail_floor");
            }
        };
        assert_eq!(len2, lp_min * 4);
        assert!(rep2.huge_pages_used && rep2.backing_fixed && rep2.pinned_used);
        assert_eq!(rep2.piece_bytes, lp_min);
        assert!(is_in_large_page_region(p2, len2));
        unsafe {
            *p2 = 0xA5;
            *p2.add(len2 - 1) = 0x5A;
            assert_eq!((*p2, *p2.add(len2 - 1)), (0xA5, 0x5A));
            WIN_REGION_MAPPER.release_pieces(p2, len2, rep2.piece_bytes);
        }
        assert_eq!(LARGE_PAGES_LOCKED_BYTES.load(Ordering::Relaxed), 0);
        assert_eq!(LARGE_PAGES_FAIL_FLOOR.load(Ordering::Relaxed), usize::MAX);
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

    /// All that the writer may hold together stays within the room it is given, and errors or
    /// stalls propagate to every subsequent caller.
    #[test]
    fn digit_writer_shares_out_no_more_than_its_room() {
        const MIB: u64 = 1024 * 1024;
        let path = std::env::temp_dir().join(format!("supi_win_room_{}.bin", std::process::id()));
        let factory = WinOutputSinkFactory::new(&path);
        let sink = factory.create_full_size(ASYNC_WRITER_MIN_FILE_BYTES).expect("create");
        for bytes in [0, 256 * 1024, 3 * MIB, 16 * MIB, 100 * MIB, 4096 * MIB] {
            sink.hold_at_most(bytes);
        }
        drop(sink);
        let _ = std::fs::remove_file(&path);

        // Verify sticky timeout error and MiB-scaled patience on a stalled writer state.
        for (under_way, secs) in [(0..0, 1), (0..(1 << 20), 2)] {
            let file = Arc::new(DigitFile {
                handle: INVALID_HANDLE_VALUE,
                direct: false,
                full_size: ASYNC_WRITER_MIN_FILE_BYTES,
                aligned_full: ASYNC_WRITER_MIN_FILE_BYTES,
                patience: 1,
                io_timed_out: AtomicBool::new(false),
                state: Mutex::new(DigitState {
                    room: 256 * 1024,
                    held: DIGIT_BLOCK,
                    under_way,
                    vdl: u64::MAX,
                    ..DigitState::default()
                }),
                work: Condvar::new(),
                done: Condvar::new(),
            });
            let sink = WinFileDigitSink {
                handle: INVALID_HANDLE_VALUE,
                full_size: ASYNC_WRITER_MIN_FILE_BYTES,
                dirty: AtomicBool::new(false),
                io_timed_out: AtomicBool::new(false),
                async_file: Some((file, Mutex::new(None))),
            };
            let e = sink.flush().unwrap_err();
            assert!(e.contains(&format!("timed out after {secs}s")), "{e}");
            assert_eq!(sink.write_at(0, b"1"), Err(e.clone()));
            assert_eq!(sink.flush(), Err(e));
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
        let (file, _) = sink.async_file.as_ref().expect("a file of this size has the writer");
        if let Some(bytes) = hold {
            sink.hold_at_most(bytes);
        }
        let cap = file.state.lock().unwrap().room;
        if let Some(bytes) = hold {
            assert!(cap <= (bytes as usize).max(256 * 1024));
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
                let (sink, chunks, expect, file) = (&sink, &chunks, &expect, file);
                scope.spawn(move || {
                    for &(off, len) in chunks.iter().rev().skip(c).step_by(CALLERS) {
                        sink.write_at(off as u64, &expect[off..off + len]).expect("write a chunk");
                        let st = file.state.lock().unwrap();
                        let total = st.held + st.spare_bytes;
                        assert!(
                            total <= cap.max(max_chunk),
                            "{total} bytes held under a bound of {cap}"
                        );
                    }
                });
            }
        });
        sink.flush().expect("flush the file");
        {
            let st = file.state.lock().unwrap();
            assert_eq!(st.held, 0, "nothing waits after a flush");
            assert_eq!(st.spare_bytes, 0, "spares freed after a flush");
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
                let mid = chunks.len() / 2;
                for &(off, len) in chunks[mid..].iter().rev() {
                    sink.write_at(off as u64, &expect[off..off + len])
                        .expect("write reverse chunk (first half)");
                }
                // Mid-run flush exercises partial-sector RMW and subsequent EOF re-extension.
                sink.flush().expect("mid-run flush direct file");
                for &(off, len) in chunks[..mid].iter().rev() {
                    sink.write_at(off as u64, &expect[off..off + len])
                        .expect("write reverse chunk (second half)");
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
