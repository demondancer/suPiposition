//! Contract:
//! - Inputs: a reader of the small text files in which a Linux system describes itself
//!   (`sys/devices/system/cpu/...`, `sys/devices/system/node/...`, `proc/meminfo`,
//!   `proc/self/status`, `proc/self/cgroup`, `sys/fs/cgroup/.../memory.max`), paths given from the
//!   root without a leading slash.
//! - Outputs: the `Profile` of what this process may use: its hardware threads grouped by core,
//!   every data cache with its size and the threads that share it, every memory node with the
//!   memory available on it and the threads nearest to it. `None` where the files do not give
//!   the whole picture; the caller then keeps its own fallback.
//! - Data format: counts and bytes as `u64`; hardware threads keep the numbers the system gives
//!   them, which are the numbers a thread is placed by.
//! - Work & bytes moved: a few short reads per hardware thread, once at startup. The module is
//!   plain text handling and is built and tested on every system, not only where it is used.

use std::collections::BTreeMap;

use engine::tier::{CacheEntry, CoreThreads, Profile, RamNode};

/// A list as the kernel writes it, `0-3,8,10-11`, as the numbers it names in rising order.
pub fn parse_cpu_list(text: &str) -> Vec<u64> {
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (lo, hi) = match part.split_once('-') {
            Some((a, b)) => (a.trim().parse::<u64>().ok(), b.trim().parse::<u64>().ok()),
            None => {
                let v = part.parse::<u64>().ok();
                (v, v)
            }
        };
        if let (Some(lo), Some(hi)) = (lo, hi)
            && lo <= hi
            && hi - lo < (1 << 22)
        {
            out.extend(lo..=hi);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// A size as sysfs writes it, `48K`, `1024K`, `16M` or plain bytes.
pub fn parse_size(text: &str) -> Option<u64> {
    let t = text.trim();
    let last = t.chars().last()?;
    let (digits, unit) = match last {
        'K' | 'k' => (&t[..t.len() - 1], 1024u64),
        'M' | 'm' => (&t[..t.len() - 1], 1024 * 1024),
        'G' | 'g' => (&t[..t.len() - 1], 1024 * 1024 * 1024),
        _ => (t, 1),
    };
    digits.trim().parse::<u64>().ok()?.checked_mul(unit)
}

/// The bytes of one entry of a `meminfo` file (`MemAvailable:  123 kB`, `Node 0 MemFree: 123 kB`).
fn meminfo_bytes(text: &str, key: &str) -> Option<u64> {
    for line in text.lines() {
        let Some(at) = line.find(key) else { continue };
        let rest = line[at + key.len()..].trim_start();
        let Some(rest) = rest.strip_prefix(':') else { continue };
        if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
            return kb.checked_mul(1024);
        }
    }
    None
}

/// One of the lists of `proc/self/status` (`Cpus_allowed_list`, `Mems_allowed_list`).
fn status_list(status: &str, key: &str) -> Option<Vec<u64>> {
    status
        .lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.trim_start().strip_prefix(':')))
        .map(parse_cpu_list)
        .filter(|v| !v.is_empty())
}

/// Parse a cgroup v1 controller path from `/proc/self/cgroup` for a given controller name
/// (e.g. `"memory"` or `"cpu"`), returning `(mount_dir_candidates, relative_path)`.
fn cgroup_v1_path(groups: &str, controller: &str) -> Option<(Vec<String>, String)> {
    for line in groups.lines() {
        let mut parts = line.splitn(3, ':');
        let id = parts.next()?;
        let ctrls = parts.next()?;
        let path = parts.next()?;
        if id == "0" && ctrls.is_empty() {
            continue;
        }
        if ctrls.split(',').any(|c| c.trim() == controller) {
            let mut dirs = vec![controller.to_string()];
            let trimmed_ctrls = ctrls.trim();
            if trimmed_ctrls != controller {
                dirs.push(trimmed_ctrls.to_string());
            }
            return Some((dirs, path.trim().trim_matches('/').to_string()));
        }
    }
    None
}

/// The memory limit of the control group this process runs in, the smallest set on the group
/// or on any group above it (checking both cgroup v2 `memory.max` and cgroup v1
/// `memory.limit_in_bytes`): where a batch system confines a job, this is what it may use.
fn cgroup_memory_limit(read: &dyn Fn(&str) -> Option<String>) -> Option<u64> {
    let groups = read("proc/self/cgroup")?;
    let mut limit: Option<u64> = None;

    // cgroup v2 unified hierarchy (`0::<path>`)
    if let Some(path) = groups.lines().find_map(|l| l.strip_prefix("0::")) {
        let mut dir = path.trim().trim_matches('/').to_string();
        loop {
            let file = if dir.is_empty() {
                "sys/fs/cgroup/memory.max".to_string()
            } else {
                format!("sys/fs/cgroup/{dir}/memory.max")
            };
            if let Some(v) = read(&file).and_then(|t| t.trim().parse::<u64>().ok()) {
                limit = Some(limit.map_or(v, |l| l.min(v)));
            }
            if dir.is_empty() {
                break;
            }
            dir = match dir.rfind('/') {
                Some(i) => dir[..i].to_string(),
                None => String::new(),
            };
        }
    }

    // cgroup v1 memory controller (`<id>:memory:<path>`)
    if let Some((mounts, rel)) = cgroup_v1_path(&groups, "memory") {
        // Linux cgroup v1 uses a huge near-i64::MAX sentinel (typically 9223372036854771712) for
        // "unlimited"; ignore values >= 2^60 bytes (1 EiB).
        const UNLIMITED_THRESHOLD: u64 = 1u64 << 60;
        for mount in mounts {
            let mut dir = rel.clone();
            loop {
                let file = if dir.is_empty() {
                    format!("sys/fs/cgroup/{mount}/memory.limit_in_bytes")
                } else {
                    format!("sys/fs/cgroup/{mount}/{dir}/memory.limit_in_bytes")
                };
                if let Some(v) = read(&file).and_then(|t| t.trim().parse::<u64>().ok())
                    && v > 0
                    && v < UNLIMITED_THRESHOLD
                {
                    limit = Some(limit.map_or(v, |l| l.min(v)));
                }
                if dir.is_empty() {
                    break;
                }
                dir = match dir.rfind('/') {
                    Some(i) => dir[..i].to_string(),
                    None => String::new(),
                };
            }
        }
    }

    limit
}

/// The processor time the control group of this process may use, in whole processors (rounded
/// up), the least set on the group or on any group above it (checking both cgroup v2 `cpu.max`
/// and cgroup v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`); `None` where no group sets one.
fn cgroup_cpu_limit(read: &dyn Fn(&str) -> Option<String>) -> Option<u64> {
    let groups = read("proc/self/cgroup")?;
    let mut limit: Option<u64> = None;

    // cgroup v2 unified hierarchy (`0::<path>`)
    if let Some(path) = groups.lines().find_map(|l| l.strip_prefix("0::")) {
        let mut dir = path.trim().trim_matches('/').to_string();
        loop {
            let file = if dir.is_empty() {
                "sys/fs/cgroup/cpu.max".to_string()
            } else {
                format!("sys/fs/cgroup/{dir}/cpu.max")
            };
            if let Some(text) = read(&file) {
                let mut parts = text.split_whitespace();
                let quota = parts.next().and_then(|t| t.parse::<u64>().ok());
                let period = parts.next().and_then(|t| t.parse::<u64>().ok());
                if let (Some(q), Some(per)) = (quota, period)
                    && per > 0
                {
                    let cpus = q.div_ceil(per).max(1);
                    limit = Some(limit.map_or(cpus, |l| l.min(cpus)));
                }
            }
            if dir.is_empty() {
                break;
            }
            dir = match dir.rfind('/') {
                Some(i) => dir[..i].to_string(),
                None => String::new(),
            };
        }
    }

    // cgroup v1 cpu controller (`<id>:cpu,...:<path>`)
    if let Some((mounts, rel)) = cgroup_v1_path(&groups, "cpu") {
        for mount in mounts {
            let mut dir = rel.clone();
            loop {
                let (q_file, p_file) = if dir.is_empty() {
                    (
                        format!("sys/fs/cgroup/{mount}/cpu.cfs_quota_us"),
                        format!("sys/fs/cgroup/{mount}/cpu.cfs_period_us"),
                    )
                } else {
                    (
                        format!("sys/fs/cgroup/{mount}/{dir}/cpu.cfs_quota_us"),
                        format!("sys/fs/cgroup/{mount}/{dir}/cpu.cfs_period_us"),
                    )
                };
                if let (Some(q_txt), Some(p_txt)) = (read(&q_file), read(&p_file))
                    && let (Ok(q), Ok(per)) = (q_txt.trim().parse::<i64>(), p_txt.trim().parse::<i64>())
                    && q > 0
                    && per > 0
                {
                    let cpus = (q as u64).div_ceil(per as u64).max(1);
                    limit = Some(limit.map_or(cpus, |l| l.min(cpus)));
                }
                if dir.is_empty() {
                    break;
                }
                dir = match dir.rfind('/') {
                    Some(i) => dir[..i].to_string(),
                    None => String::new(),
                };
            }
        }
    }

    limit
}

/// The threads of `usable` by core: the threads that name the same set of siblings.
fn threads_by_core(
    usable: &[u64],
    read: &dyn Fn(&str) -> Option<String>,
) -> BTreeMap<u64, Vec<u64>> {
    let mut by_core: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &c in usable {
        let dir = format!("sys/devices/system/cpu/cpu{c}/topology/");
        let siblings = read(&format!("{dir}core_cpus_list"))
            .or_else(|| read(&format!("{dir}thread_siblings_list")))
            .map(|t| parse_cpu_list(&t))
            .unwrap_or_default();
        let key = siblings.first().copied().unwrap_or(c);
        by_core.entry(key).or_default().push(c);
    }
    for threads in by_core.values_mut() {
        threads.sort_unstable();
    }
    by_core
}

/// The profile of the system `read` describes, without its extent devices (`vram` and `ssd`
/// are left empty for the caller to fill).
pub fn profile_from_reader(read: &dyn Fn(&str) -> Option<String>) -> Option<Profile> {
    profile_and_nodes_from_reader(read).map(|(profile, _)| profile)
}

/// The same profile, and with it the system's own number of each memory node of `ram`, in that
/// order: a job given the nodes 2 and 3 has them as its first and second, and memory for its
/// workers has to be asked from 2 and 3. Empty where the memory is listed as one node that the
/// system did not name.
pub fn profile_and_nodes_from_reader(
    read: &dyn Fn(&str) -> Option<String>,
) -> Option<(Profile, Vec<u64>)> {
    let online = parse_cpu_list(&read("sys/devices/system/cpu/online")?);
    let status = read("proc/self/status").unwrap_or_default();
    // What the operating system lets this process use decides, not what the machine has.
    let usable: Vec<u64> = match status_list(&status, "Cpus_allowed_list") {
        Some(allowed) => online
            .iter()
            .copied()
            .filter(|c| allowed.binary_search(c).is_ok())
            .collect(),
        None => online,
    };
    if usable.is_empty() {
        return None;
    }
    // A job may also be held to a share of processor time on processors it is not confined to
    // (`cpu.max`). It is then worth as many workers as that share has whole processors: the
    // first thread of each core in turn, then second threads. Their placing is left to the
    // system, which moves them among all the processors the job may use.
    let mut os_places_threads = false;
    let usable: Vec<u64> = match cgroup_cpu_limit(read) {
        Some(cpus) if (cpus as usize) < usable.len() => {
            let by_core = threads_by_core(&usable, read);
            let mut picked: Vec<u64> = Vec::with_capacity(cpus as usize);
            let mut depth = 0usize;
            while picked.len() < cpus as usize {
                let before = picked.len();
                for threads in by_core.values() {
                    if picked.len() < cpus as usize
                        && let Some(&t) = threads.get(depth)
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
            picked
        }
        _ => usable,
    };
    let is_usable = |c: &u64| usable.binary_search(c).is_ok();

    // Cores: the threads that name the same set of siblings.
    let core_map: Vec<CoreThreads> = threads_by_core(&usable, read)
        .into_values()
        .enumerate()
        .map(|(i, threads)| CoreThreads {
            core_id: i as u64,
            threads,
        })
        .collect();

    // Caches that hold data, each once, with those of its sharers that this process may use.
    let mut caches: BTreeMap<(u32, Vec<u64>), u64> = BTreeMap::new();
    for &c in &usable {
        for index in 0..16 {
            let dir = format!("sys/devices/system/cpu/cpu{c}/cache/index{index}/");
            let Some(level) = read(&format!("{dir}level")).and_then(|t| t.trim().parse::<u32>().ok())
            else {
                break;
            };
            let kind = read(&format!("{dir}type")).unwrap_or_default();
            if !matches!(kind.trim(), "Data" | "Unified") {
                continue;
            }
            let Some(size) = read(&format!("{dir}size")).and_then(|t| parse_size(&t)) else {
                continue;
            };
            let mut sharers = read(&format!("{dir}shared_cpu_list"))
                .map(|t| parse_cpu_list(&t))
                .unwrap_or_default();
            sharers.retain(|t| is_usable(t));
            if sharers.is_empty() {
                sharers.push(c);
            }
            caches.insert((level, sharers), size);
        }
    }
    let (mut l1, mut l2, mut l3) = (Vec::new(), Vec::new(), Vec::new());
    for ((level, threads), size) in caches {
        let entry = CacheEntry { size, threads };
        match level {
            1 => l1.push(entry),
            2 => l2.push(entry),
            3 => l3.push(entry),
            _ => {}
        }
    }
    if l1.is_empty() && l2.is_empty() && l3.is_empty() {
        return None;
    }

    // Memory: what the system reports as available on the memory nodes this process may use,
    // scaled against ALL online nodes' free/reclaimable memory (so restricting `Mems_allowed_list`
    // does not credit the whole machine's `MemAvailable` to the allowed subset) and clamped to
    // each node's `MemTotal` and to the control group's limit.
    let meminfo = read("proc/meminfo")?;
    let host_available =
        meminfo_bytes(&meminfo, "MemAvailable").or_else(|| meminfo_bytes(&meminfo, "MemFree"))?;
    let cgroup_limit = cgroup_memory_limit(read);
    let mems_allowed = status_list(&status, "Mems_allowed_list");
    let node_ids = read("sys/devices/system/node/online")
        .map(|t| parse_cpu_list(&t))
        .unwrap_or_default();

    struct NodeMemInfo {
        id: u64,
        threads: Vec<u64>,
        weight: u64,
        total: Option<u64>,
        allowed: bool,
    }

    let mut all_nodes: Vec<NodeMemInfo> = Vec::new();
    for n in node_ids {
        let allowed = mems_allowed
            .as_ref()
            .is_none_or(|a| a.binary_search(&n).is_ok());
        let dir = format!("sys/devices/system/node/node{n}/");
        let threads: Vec<u64> = read(&format!("{dir}cpulist"))
            .map(|t| parse_cpu_list(&t))
            .unwrap_or_default()
            .into_iter()
            .filter(|c| is_usable(c))
            .collect();
        let node_meminfo = read(&format!("{dir}meminfo")).unwrap_or_default();
        let free = meminfo_bytes(&node_meminfo, "MemFree").unwrap_or(0);
        let file_pages = meminfo_bytes(&node_meminfo, "FilePages").unwrap_or(0);
        let reclaimable = meminfo_bytes(&node_meminfo, "SReclaimable").unwrap_or(0);
        let total = meminfo_bytes(&node_meminfo, "MemTotal");
        let raw_weight = free
            .saturating_add(file_pages)
            .saturating_add(reclaimable);
        let weight = total.map_or(raw_weight, |t| raw_weight.min(t));
        if threads.is_empty() && weight == 0 {
            continue;
        }
        all_nodes.push(NodeMemInfo {
            id: n,
            threads,
            weight,
            total,
            allowed,
        });
    }

    let all_weight_sum: u128 = all_nodes.iter().map(|n| n.weight as u128).sum();
    let allowed_nodes: Vec<NodeMemInfo> = all_nodes.into_iter().filter(|n| n.allowed).collect();
    let allowed_weight_sum: u128 = allowed_nodes.iter().map(|n| n.weight as u128).sum();

    let (ram, ram_node_ids): (Vec<RamNode>, Vec<u64>) = if all_weight_sum == 0
        || allowed_weight_sum == 0
        || allowed_nodes.iter().all(|n| n.threads.is_empty())
    {
        let avail = cgroup_limit.map_or(host_available, |l| host_available.min(l));
        (
            vec![RamNode {
                size: avail,
                threads: usable.clone(),
            }],
            Vec::new(),
        )
    } else {
        let mut node_sizes: Vec<u64> = allowed_nodes
            .iter()
            .map(|n| {
                let share = ((host_available as u128) * (n.weight as u128) / all_weight_sum) as u64;
                n.total.map_or(share, |t| share.min(t))
            })
            .collect();
        if let Some(limit) = cgroup_limit {
            let sum: u128 = node_sizes.iter().map(|&s| s as u128).sum();
            if sum > (limit as u128) && sum > 0 {
                for s in &mut node_sizes {
                    *s = ((*s as u128) * (limit as u128) / sum) as u64;
                }
            }
        }
        let ids: Vec<u64> = allowed_nodes.iter().map(|n| n.id).collect();
        let ram_nodes: Vec<RamNode> = allowed_nodes
            .into_iter()
            .zip(node_sizes)
            .map(|(n, size)| RamNode {
                size,
                threads: n.threads,
            })
            .collect();
        (ram_nodes, ids)
    };

    let profile = Profile {
        cores: core_map.len() as u64,
        threads: usable.len() as u64,
        core_map,
        l1,
        l2,
        l3,
        ram,
        vram: Vec::new(),
        ssd: Vec::new(),
        os_places_threads,
    };
    Some((profile, ram_node_ids))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn profile_of(files: &HashMap<String, String>) -> Option<Profile> {
        profile_from_reader(&|p| files.get(p).cloned())
    }

    #[test]
    fn lists_and_sizes_are_read_as_the_kernel_writes_them() {
        assert_eq!(parse_cpu_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpu_list("5"), vec![5]);
        assert_eq!(parse_cpu_list(" 2 , 0-1 ,2"), vec![0, 1, 2]);
        assert_eq!(parse_cpu_list(""), Vec::<u64>::new());
        assert_eq!(parse_cpu_list("7-3,x,4"), vec![4]);
        assert_eq!(parse_size("48K\n"), Some(48 * 1024));
        assert_eq!(parse_size("98304K"), Some(96 * 1024 * 1024));
        assert_eq!(parse_size("16M"), Some(16 * 1024 * 1024));
        assert_eq!(parse_size("4096"), Some(4096));
        assert_eq!(parse_size("K"), None);
        assert_eq!(parse_size(""), None);
        assert_eq!(
            meminfo_bytes("MemTotal: 10 kB\nMemAvailable:   47537204 kB\n", "MemAvailable"),
            Some(47_537_204 * 1024)
        );
        assert_eq!(
            meminfo_bytes("Node 1 MemFree:        123 kB\n", "MemFree"),
            Some(123 * 1024)
        );
    }

    /// A single-node system with consecutive SMT sibling numbering (`0-1`, `2-3`, ...), one
    /// shared last-level cache, and no per-node `node0/` directory.
    fn single_node_system(
        cores: u64,
        l1_kib: u64,
        l2_kib: u64,
        l3_kib: u64,
        avail_kib: u64,
    ) -> HashMap<String, String> {
        let threads = 2 * cores;
        let all_list = format!("0-{}", threads - 1);
        let mut f: HashMap<String, String> = HashMap::new();
        f.insert("sys/devices/system/cpu/online".into(), format!("{all_list}\n"));
        f.insert("sys/devices/system/cpu/possible".into(), format!("{all_list}\n"));
        f.insert("sys/devices/system/node/online".into(), "0\n".into());
        f.insert("proc/self/cgroup".into(), "0::/non-systemd\n".into());
        f.insert("sys/fs/cgroup/memory.max".into(), "max\n".into());
        f.insert("proc/self/status".into(), format!("Cpus_allowed_list:\t{all_list}\n"));
        f.insert(
            "proc/meminfo".into(),
            format!("MemTotal: {} kB\nMemAvailable: {} kB\n", avail_kib + 524_288, avail_kib),
        );
        for c in 0..cores {
            let pair = format!("{}-{}", 2 * c, 2 * c + 1);
            let caches = [
                ("1", "Data", format!("{l1_kib}K"), pair.clone()),
                ("1", "Instruction", "32K".into(), pair.clone()),
                ("2", "Unified", format!("{l2_kib}K"), pair.clone()),
                ("3", "Unified", format!("{l3_kib}K"), all_list.clone()),
            ];
            for t in [2 * c, 2 * c + 1] {
                let d = format!("sys/devices/system/cpu/cpu{t}/");
                f.insert(format!("{d}topology/core_cpus_list"), format!("{pair}\n"));
                f.insert(format!("{d}topology/thread_siblings_list"), format!("{pair}\n"));
                f.insert(format!("{d}topology/physical_package_id"), "0\n".into());
                f.insert(format!("{d}topology/core_id"), format!("{c}\n"));
                for (i, (level, kind, size, shared)) in caches.iter().enumerate() {
                    let cd = format!("{d}cache/index{i}/");
                    f.insert(format!("{cd}level"), format!("{level}\n"));
                    f.insert(format!("{cd}type"), format!("{kind}\n"));
                    f.insert(format!("{cd}size"), format!("{size}\n"));
                    f.insert(format!("{cd}shared_cpu_list"), format!("{shared}\n"));
                }
            }
        }
        f
    }

    /// A single-node system: eight cores with consecutive SMT siblings, one shared last-level
    /// cache, and one unnamed memory node.
    #[test]
    fn a_real_eight_core_system_is_read_whole() {
        let files = single_node_system(8, 48, 1024, 98_304, 47_537_204);
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (8, 16));
        assert_eq!(p.core_map.len(), 8);
        for (i, core) in p.core_map.iter().enumerate() {
            assert_eq!(core.threads, vec![2 * i as u64, 2 * i as u64 + 1]);
        }
        assert_eq!(p.l1.len(), 8);
        assert!(p.l1.iter().all(|c| c.size == 48 * 1024 && c.threads.len() == 2));
        assert_eq!(p.l2.len(), 8);
        assert!(p.l2.iter().all(|c| c.size == 1024 * 1024 && c.threads.len() == 2));
        assert_eq!(p.l3.len(), 1);
        assert_eq!(p.l3[0].size, 96 * 1024 * 1024);
        assert_eq!(p.l3[0].threads, (0..16).collect::<Vec<u64>>());
        assert_eq!(p.ram.len(), 1);
        assert_eq!(p.ram[0].size, 47_537_204 * 1024);
        assert_eq!(p.ram[0].threads.len(), 16);
        let shares = engine::tier::Shares::from_profile(&p);
        assert_eq!(shares.active_workers, 16);
        assert_eq!(shares.num_l3_domains, 1);
        assert_eq!(shares.min_l1_share, 24 * 1024);
        assert_eq!(shares.min_l2_share, 512 * 1024);
        assert_eq!(shares.total_l3, 96 * 1024 * 1024);
    }

    /// A made-up large system in the numbering Linux uses: `sockets` packages of `cores` cores,
    /// two threads a core (thread `c` and `c + all cores`), a last-level cache for every
    /// `l3_cores` cores, a memory node a package.
    fn large_system(sockets: u64, cores: u64, l3_cores: u64) -> HashMap<String, String> {
        let all = sockets * cores;
        let mut f: HashMap<String, String> = HashMap::new();
        f.insert("sys/devices/system/cpu/online".into(), format!("0-{}\n", 2 * all - 1));
        f.insert(
            "sys/devices/system/node/online".into(),
            format!("0-{}\n", sockets - 1),
        );
        f.insert(
            "proc/meminfo".into(),
            format!("MemTotal: {} kB\nMemAvailable: {} kB\n", all * 8_388_608, all * 8_000_000),
        );
        for c in 0..all {
            for t in [c, c + all] {
                let d = format!("sys/devices/system/cpu/cpu{t}/");
                f.insert(format!("{d}topology/core_cpus_list"), format!("{c},{}\n", c + all));
                let l3_first = c / l3_cores * l3_cores;
                let l3_last = l3_first + l3_cores - 1;
                let caches = [
                    ("1", "Data", "48K", format!("{c},{}", c + all)),
                    ("1", "Instruction", "32K", format!("{c},{}", c + all)),
                    ("2", "Unified", "1024K", format!("{c},{}", c + all)),
                    (
                        "3",
                        "Unified",
                        "32768K",
                        format!("{l3_first}-{l3_last},{}-{}", l3_first + all, l3_last + all),
                    ),
                ];
                for (i, (level, kind, size, shared)) in caches.iter().enumerate() {
                    let cd = format!("{d}cache/index{i}/");
                    f.insert(format!("{cd}level"), format!("{level}\n"));
                    f.insert(format!("{cd}type"), format!("{kind}\n"));
                    f.insert(format!("{cd}size"), format!("{size}\n"));
                    f.insert(format!("{cd}shared_cpu_list"), format!("{shared}\n"));
                }
            }
        }
        for s in 0..sockets {
            let d = format!("sys/devices/system/node/node{s}/");
            let (a, b) = (s * cores, (s + 1) * cores - 1);
            f.insert(format!("{d}cpulist"), format!("{a}-{b},{}-{}\n", a + all, b + all));
            f.insert(
                format!("{d}meminfo"),
                format!("Node {s} MemTotal: {} kB\nNode {s} MemFree: {} kB\n", cores * 8_388_608, cores * 8_000_000),
            );
        }
        f
    }

    #[test]
    fn a_two_socket_system_of_384_threads_is_read_whole() {
        let files = large_system(2, 96, 8);
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (192, 384));
        assert!(p.core_map.iter().all(|c| c.threads.len() == 2));
        assert_eq!(p.core_map[5].threads, vec![5, 197]);
        assert_eq!((p.l1.len(), p.l2.len(), p.l3.len()), (192, 192, 24));
        assert!(p.l3.iter().all(|c| c.size == 32 * 1024 * 1024 && c.threads.len() == 16));
        assert_eq!(p.ram.len(), 2);
        assert_eq!(p.ram[0].threads.len(), 192);
        assert_eq!(p.ram[0].size + p.ram[1].size, 192 * 8_000_000 * 1024);
        let shares = engine::tier::Shares::from_profile(&p);
        assert_eq!(shares.active_workers, 384);
        assert_eq!(shares.num_l3_domains, 24);
        assert_eq!(shares.min_l3_domain_size, 32 * 1024 * 1024);
        assert_eq!(shares.min_l3_share, 2 * 1024 * 1024);
    }

    /// The system's own numbers of the memory nodes go with the profile: a job given the second
    /// package only has that package's node as its first, and its memory is asked from node 1.
    #[test]
    fn memory_nodes_keep_the_numbers_the_system_gives_them() {
        let nodes_of = |files: &HashMap<String, String>| -> Vec<u64> {
            super::profile_and_nodes_from_reader(&|path| files.get(path).cloned())
                .expect("profile")
                .1
        };
        let mut files = large_system(2, 96, 8);
        assert_eq!(nodes_of(&files), vec![0, 1]);
        files.insert(
            "proc/self/status".into(),
            "Cpus_allowed_list:\t96-191,288-383\nMems_allowed_list:\t1\n".into(),
        );
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (96, 192));
        assert_eq!(p.ram.len(), 1);
        assert_eq!(nodes_of(&files), vec![1]);
        // Without a cgroup limit, restricting to node 1 of a 2-socket system must report only
        // node 1's share (half of host MemAvailable), NOT the entire machine's MemAvailable.
        assert_eq!(p.ram[0].size, 96 * 8_000_000 * 1024);
        // one node that the system does not name: nothing to ask for by number
        let one = single_node_system(8, 48, 1024, 98_304, 47_537_204);
        assert_eq!(profile_of(&one).expect("profile").ram.len(), 1);
        assert!(nodes_of(&one).len() <= 1);
    }

    #[test]
    fn cgroup_v1_memory_and_cpu_limits_are_honored() {
        let mut files = large_system(2, 96, 8);
        files.insert(
            "proc/self/cgroup".into(),
            "6:memory:/kubepods/burstable/pod1\n3:cpu,cpuacct:/kubepods/burstable/pod1\n".into(),
        );
        // Unlimited sentinel on child, 32 GiB limit on parent:
        files.insert(
            "sys/fs/cgroup/memory/kubepods/burstable/pod1/memory.limit_in_bytes".into(),
            "9223372036854771712\n".into(),
        );
        files.insert(
            "sys/fs/cgroup/memory/kubepods/burstable/memory.limit_in_bytes".into(),
            format!("{}\n", 32u64 * 1024 * 1024 * 1024),
        );
        // 4.5 CPUs via cpu,cpuacct mount:
        files.insert(
            "sys/fs/cgroup/cpu,cpuacct/kubepods/burstable/pod1/cpu.cfs_quota_us".into(),
            "450000\n".into(),
        );
        files.insert(
            "sys/fs/cgroup/cpu,cpuacct/kubepods/burstable/pod1/cpu.cfs_period_us".into(),
            "100000\n".into(),
        );
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (5, 5));
        assert!(p.os_places_threads);
        let total_ram: u64 = p.ram.iter().map(|r| r.size).sum();
        assert_eq!(total_ram, 32 * 1024 * 1024 * 1024);
    }

    /// A job held to a share of processor time, as a container is: on a machine of 384 threads
    /// it runs as many workers as its share has whole processors, on a core each, and leaves
    /// their placing to the system.
    #[test]
    fn a_share_of_processor_time_sets_the_workers() {
        let mut files = large_system(2, 96, 8);
        files.insert("proc/self/cgroup".into(), "0::/pods/pod_3/main\n".into());
        files.insert("sys/fs/cgroup/pods/pod_3/main/cpu.max".into(), "1600000 100000\n".into());
        files.insert("sys/fs/cgroup/pods/cpu.max".into(), "max 100000\n".into());
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (16, 16));
        assert!(p.os_places_threads);
        assert!(p.core_map.iter().all(|c| c.threads.len() == 1));
        assert_eq!(p.core_map[15].threads, vec![15]);
        assert_eq!((p.l1.len(), p.l2.len(), p.l3.len()), (16, 16, 2));
        assert!(p.l3.iter().all(|c| c.threads.len() == 8));
        let shares = engine::tier::Shares::from_profile(&p);
        assert_eq!(shares.active_workers, 16);
        // a part of a processor counts as a whole one, and the least share on the way up decides
        files.insert("sys/fs/cgroup/pods/pod_3/cpu.max".into(), "250000 100000\n".into());
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (3, 3));
        // more than every core has a first thread for: second threads follow
        files.insert("sys/fs/cgroup/pods/pod_3/cpu.max".into(), "max 100000\n".into());
        files.insert("sys/fs/cgroup/pods/pod_3/main/cpu.max".into(), "20000000 100000\n".into());
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (192, 200));
        assert_eq!(p.core_map.iter().filter(|c| c.threads.len() == 2).count(), 8);
        // no share set, or one larger than the machine: every thread, placed by the program
        files.insert("sys/fs/cgroup/pods/pod_3/main/cpu.max".into(), "max 100000\n".into());
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (192, 384));
        assert!(!p.os_places_threads);
        files.insert("sys/fs/cgroup/pods/pod_3/main/cpu.max".into(), "99900000 100000\n".into());
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (192, 384));
        assert!(!p.os_places_threads);
    }

    /// A job confined by its batch system: the threads of one package, that package's memory
    /// node, and a memory limit on a group above the job's own.
    #[test]
    fn a_confined_job_sees_only_what_it_was_given() {
        let mut files = large_system(2, 96, 8);
        files.insert(
            "proc/self/status".into(),
            "Name:\tx\nCpus_allowed_list:\t0-95,192-287\nMems_allowed_list:\t0\n".into(),
        );
        files.insert("proc/self/cgroup".into(), "0::/batch/job_7/step_0\n".into());
        files.insert("sys/fs/cgroup/batch/job_7/step_0/memory.max".into(), "max\n".into());
        files.insert("sys/fs/cgroup/batch/job_7/memory.max".into(), "68719476736\n".into());
        files.insert("sys/fs/cgroup/memory.max".into(), "max\n".into());
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (96, 192));
        assert_eq!(p.l3.len(), 12);
        assert_eq!(p.ram.len(), 1);
        assert_eq!(p.ram[0].size, 64 * 1024 * 1024 * 1024);
        assert_eq!(p.ram[0].threads.len(), 192);
        // half the threads of every core: each core is seen with the one thread it was given
        files.insert(
            "proc/self/status".into(),
            "Cpus_allowed_list:\t0-191\n".into(),
        );
        let p = profile_of(&files).expect("profile");
        assert_eq!((p.cores, p.threads), (192, 192));
        assert!(p.l1.iter().all(|c| c.threads.len() == 1));
        assert!(p.l3.iter().all(|c| c.threads.len() == 8));
    }

    /// The reader the Linux layer passes, over the real root: on a system without these files
    /// (this test also runs on other systems) it finds nothing and says so.
    #[test]
    fn the_reader_over_a_real_root_is_well_formed() {
        let p = profile_from_reader(&|path| {
            std::fs::read_to_string(std::path::Path::new("/").join(path)).ok()
        });
        if let Some(p) = p {
            assert!(p.cores >= 1 && p.threads >= p.cores);
        }
    }

    #[test]
    fn a_system_that_does_not_describe_itself_gives_none() {
        let mut files = large_system(1, 4, 4);
        assert!(profile_of(&files).is_some());
        files.remove("sys/devices/system/cpu/online");
        assert!(profile_of(&files).is_none());
        let mut files = large_system(1, 4, 4);
        files.retain(|k, _| !k.contains("/cache/"));
        assert!(profile_of(&files).is_none());
        let mut files = large_system(1, 4, 4);
        files.remove("proc/meminfo");
        assert!(profile_of(&files).is_none());
    }
}
