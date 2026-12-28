//! Contract:
//! - Inputs: Command-line arguments (`<digits>`, `-output <path>`, `-format <text|packed19>`,
//!   `-ssd <path>[@<size>]`, `-discard`, `-vram_off`, `-checkpoint_mult <f>`, `-plan_only`,
//!   `-profile`, `-calibration`, `-ref_kernels`, `-help`, and hidden crash/resume test flags).
//! - Outputs: Startup kernel-binding (kernel file, any mismatched/untested entries) & topology
//!   report, deterministic plan summary, live checkpoint/return telemetry lines, and verified `pi`
//!   digits + `Dec Hash` + end-of-run telemetry report (or non-zero exit code with diagnostic).
//! - Data format: Plain UTF-8 reports on `stdout` / `stderr`.
//! - Work & bytes moved: Joins `kernels::supi_bind`, `platform::probe_platform`, and `engine::run`;
//!   stacks and small heap stay on the standard allocator while `engine::arena::ArenaSet` manages
//!   the run's `numbers`, `scratch`, and `transforms` arenas.

use std::path::PathBuf;
use std::process::ExitCode;

use engine::plan::{Calibration, DeviceCalibration, OutputFormat, Plan, PlanOverrides};
use engine::refk::{Kernels, SUPI_ABI_VERSION};
use engine::tier::Profile;
use engine::{
    CheckpointStageKind, EngineConfig, StopCondition, least_memory_for_run, plan_only, run,
};

/// Prints a report line. One that cannot be written (a closed pipe, a full disk under the log) is
/// lost, where the standard macro would end the run; the exit code still tells how it ended.
macro_rules! println {
    ($($arg:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stdout(), $($arg)*);
    }};
}

/// The same for the reports of errors.
macro_rules! eprintln {
    ($($arg:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

fn strip_english_suffix(s: &str) -> (&str, Option<u32>) {
    let Some(last) = s.bytes().last() else {
        return (s, None);
    };
    let exp = match last {
        b'M' | b'm' => 6,
        b'B' | b'b' => 9,
        b'T' | b't' => 12,
        b'Q' | b'q' => 15,
        _ => return (s, None),
    };
    (&s[..s.len() - 1], Some(exp))
}

fn parse_int_digits(int_part: &str, allow_commas: bool, orig: &str) -> Result<String, String> {
    if int_part.is_empty() {
        return Err(format!("Invalid number '{orig}'"));
    }
    if !int_part.contains(',') {
        if !int_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid number '{orig}'"));
        }
        return Ok(int_part.to_string());
    }
    if !allow_commas {
        return Err(format!("Invalid comma in '{orig}'"));
    }
    let mut out = String::with_capacity(int_part.len());
    for (idx, grp) in int_part.split(',').enumerate() {
        let valid_len = if idx == 0 {
            (1..=3).contains(&grp.len())
        } else {
            grp.len() == 3
        };
        if !valid_len || !grp.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid comma grouping in '{orig}'"));
        }
        out.push_str(grp);
    }
    Ok(out)
}

fn parse_mantissa_parts<'a>(
    mant: &'a str,
    allow_commas: bool,
    orig: &str,
) -> Result<(String, &'a str), String> {
    if let Some((int_part, frac_part)) = mant.split_once('.') {
        if frac_part.is_empty() || !frac_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid decimal in '{orig}'"));
        }
        let int_digits = parse_int_digits(int_part, allow_commas, orig)?;
        Ok((int_digits, frac_part))
    } else {
        let int_digits = parse_int_digits(mant, allow_commas, orig)?;
        Ok((int_digits, ""))
    }
}

fn parse_count_u64(s: &str) -> Result<u64, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("Empty number".to_string());
    }
    let (body, suffix_exp) = strip_english_suffix(trimmed);
    let (mant, scale_exp, allow_commas) = if let Some(exp) = suffix_exp {
        if body.contains(['e', 'E']) {
            return Err(format!(
                "Cannot combine scientific notation and suffix in '{s}'"
            ));
        }
        (body, exp, true)
    } else if let Some((m, e_str)) = body.split_once(['e', 'E']) {
        let e_digits = e_str.strip_prefix('+').unwrap_or(e_str);
        if e_digits.is_empty() || !e_digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid exponent in '{s}'"));
        }
        let e: u32 = e_digits
            .parse()
            .map_err(|_| format!("Invalid exponent in '{s}'"))?;
        (m, e, false)
    } else {
        (body, 0, true)
    };

    let (int_digits, raw_frac) = parse_mantissa_parts(mant, allow_commas, s)?;
    let frac = raw_frac.trim_end_matches('0');
    if frac.len() > scale_exp as usize {
        return Err(format!("Non-integer count '{s}'"));
    }
    let mut val: u128 = 0;
    for b in int_digits.bytes().chain(frac.bytes()) {
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as u128))
            .ok_or_else(|| format!("Overflow in '{s}'"))?;
    }
    let shift = scale_exp - (frac.len() as u32);
    if val != 0 && shift > 0 {
        let pow10 = 10u128
            .checked_pow(shift)
            .ok_or_else(|| format!("Overflow in '{s}'"))?;
        val = val
            .checked_mul(pow10)
            .ok_or_else(|| format!("Overflow in '{s}'"))?;
    }
    u64::try_from(val).map_err(|_| format!("Overflow in '{s}'"))
}

fn parse_ssd_arg(arg: &str) -> Result<(PathBuf, Option<u64>), String> {
    // The last `@` comes before a size, unless a directory's name holds it.
    if let Some((p, sz)) = arg.rsplit_once('@')
        && !sz.contains(['/', '\\'])
    {
        let bytes = parse_count_u64(sz)?;
        Ok((PathBuf::from(p), Some(bytes)))
    } else {
        Ok((PathBuf::from(arg), None))
    }
}

fn parse_synthetic_profile(spec: &str) -> Result<Profile, String> {
    let parts: Vec<&str> = spec.split(',').collect();
    if parts.len() < 6 {
        return Err(
            "-profile expects <cores>,<threads>,<l1>,<l2>,<l3>,<ram>[,<vram>,<ssd>] (<l3> may be <n>x<size>)"
                .to_string(),
        );
    }
    let cores = parse_count_u64(parts[0])?;
    let threads = parse_count_u64(parts[1])?;
    let l1 = parse_count_u64(parts[2])?;
    let l2 = parse_count_u64(parts[3])?;
    // The last-level cache may be written `<n>x<size>`: that many separate caches of that size,
    // each with its own memory node, the cores shared out evenly among them (the sockets of a
    // large system, the tiles or core groups of one chip).
    let (l3_caches, l3) = match parts[4].split_once('x') {
        Some((n, size)) => (parse_count_u64(n)?, parse_count_u64(size)?),
        None => (1, parse_count_u64(parts[4])?),
    };
    let ram = parse_count_u64(parts[5])?;
    let vram = if parts.len() >= 7 {
        let v = parse_count_u64(parts[6])?;
        if v > 0 { vec![v] } else { Vec::new() }
    } else {
        Vec::new()
    };
    let ssd = if parts.len() >= 8 {
        let s = parse_count_u64(parts[7])?;
        if s > 0 { vec![s] } else { Vec::new() }
    } else {
        Vec::new()
    };
    if l3_caches > 1 {
        Ok(Profile::synthetic_multi_domain(
            cores, threads, l3_caches, l1, l2, l3, ram, &vram, &ssd,
        ))
    } else {
        Ok(Profile::synthetic(cores, threads, l1, l2, l3, ram, &vram, &ssd))
    }
}

fn parse_rate_f64(s: &str) -> Result<f64, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("Empty rate".to_string());
    }
    let (body, suffix_exp) = strip_english_suffix(trimmed);
    let (mant, exp_str, mult, allow_commas) = if let Some(exp) = suffix_exp {
        if body.contains(['e', 'E']) {
            return Err(format!(
                "Cannot combine scientific notation and suffix in '{s}'"
            ));
        }
        (body, None, 10f64.powi(exp as i32), true)
    } else if let Some((m, e_str)) = body.split_once(['e', 'E']) {
        let e_digits = e_str
            .strip_prefix('+')
            .or_else(|| e_str.strip_prefix('-'))
            .unwrap_or(e_str);
        if e_digits.is_empty() || !e_digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid exponent in '{s}'"));
        }
        (m, Some(e_str), 1.0, false)
    } else {
        (body, None, 1.0, true)
    };
    let (int_digits, frac) = parse_mantissa_parts(mant, allow_commas, s)?;
    let mut canonical = int_digits;
    if !frac.is_empty() {
        canonical.push('.');
        canonical.push_str(frac);
    }
    if let Some(e) = exp_str {
        canonical.push('e');
        canonical.push_str(e);
    }
    let val: f64 = canonical
        .parse()
        .map_err(|_| format!("Invalid float rate '{s}'"))?;
    let out = val * mult;
    if !out.is_finite() || out <= 0.0 {
        return Err(format!("Rate '{s}' must be positive and finite"));
    }
    Ok(out)
}

fn parse_supplied_calibration(spec: &str) -> Result<Calibration, String> {
    let parts: Vec<&str> = spec.split(',').collect();
    if parts.len() < 2 {
        return Err(
            "-calibration expects <ntt_bf>,<ram_bw>[,<nt:0|1>[,<sieve_ops>[,<base_max>,<kara_max>[,<dev_idle>,<dev_beside>]]]]"
                .to_string(),
        );
    }
    let ntt_bf = parse_rate_f64(parts[0])?;
    let ram_bw = parse_rate_f64(parts[1])?;
    let nt_eff = if parts.len() >= 3 {
        match parts[2].trim() {
            "1" => true,
            "0" => false,
            other => {
                return Err(format!(
                    "Invalid non-temporal flag '{other}' in -calibration (expected 0 or 1)"
                ));
            }
        }
    } else {
        true
    };
    let mut devs = Vec::new();
    if parts.len() >= 8 {
        let idle = parse_rate_f64(parts[6])?;
        let beside = parse_rate_f64(parts[7])?;
        devs.push(DeviceCalibration {
            name: "supplied-store-0".to_string(),
            idle_rate_bps: idle,
            beside_sweep_rate_bps: beside,
            sweep_step_beside_sec: 1.15e-5,
            min_batch_range_bytes: 65_536,
            stripe_width: 1,
        });
    }
    let mut cal = Calibration::synthetic(ntt_bf, ram_bw, nt_eff, devs);
    if parts.len() >= 4 {
        cal.sieve_ops_per_sec = parse_rate_f64(parts[3])?;
    }
    if parts.len() >= 6 {
        let bm = parse_count_u64(parts[4])? as usize;
        let km = parse_count_u64(parts[5])? as usize;
        if bm == 0 || km <= bm {
            return Err("Invalid basecase/Karatsuba crossovers in -calibration".to_string());
        }
        cal.basecase_max_limbs = bm;
        cal.karatsuba_max_limbs = km;
    }
    Ok(cal)
}

fn print_usage() {
    eprintln!(
        "Usage: suPiposition <digits> [options]\n\
         Numbers accept digits (1000000000), commas (1,000,000,000), scientific notation\n\
         (1e9, 1.5E9), and English suffixes M/B/T/Q (10^6..10^15, e.g. 2.5B; case-insensitive).\n\
         Options:\n  \
           -output <path>                 Output file for digits (default: pi.txt)\n  \
           -format <text|packed19>        Output format (default: text)\n  \
           -ssd <path>[@<size>]           Add SSD file/device member (repeatable)\n  \
           -discard                       Discard existing SSD checkpoint records\n  \
           -vram_off                      Disable discrete GPU VRAM as storage\n  \
           -checkpoint_mult <f>           Checkpoint threshold multiplier (default: 10.0)\n  \
           -plan_only                     Print profile and deterministic plan without running\n  \
           -profile <c,t,l1,l2,l3,ram[,vram,ssd]>\n  \
           \x20                              Override hardware profile (l3 accepts <n>x<size>)\n  \
           -calibration <bf,bw[,...]>     Supply calibration figures without host measurement\n  \
           -ref_kernels                   Use portable Rust reference kernels\n  \
           -help                          Print usage and exit"
    );
}

fn main() -> ExitCode {
    // A panic in any thread ends the run at once, in every build. A worker that stopped would
    // otherwise leave the rest waiting for it for ever.
    let report_panic = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report_panic(info);
        std::process::abort();
    }));
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-help") {
        print_usage();
        return if args.is_empty() {
            ExitCode::from(2)
        } else {
            ExitCode::SUCCESS
        };
    }

    let mut digits_opt: Option<u64> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut format = OutputFormat::Text;
    let mut ssd_specs: Vec<(PathBuf, Option<u64>)> = Vec::new();
    let mut discard_records = false;
    let mut enable_vram = true;
    let mut force_ref_kernels = false;
    let mut is_plan_only = false;
    let mut synthetic_prof: Option<Profile> = None;
    let mut supplied_cal: Option<Calibration> = None;
    let mut overrides = PlanOverrides::default();
    let mut stop_condition: Option<StopCondition> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-output" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -output");
                    return ExitCode::from(2);
                };
                output_path = Some(PathBuf::from(v));
            }
            "-format" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -format");
                    return ExitCode::from(2);
                };
                format = match v.as_str() {
                    "text" => OutputFormat::Text,
                    "packed19" => OutputFormat::Packed19,
                    other => {
                        eprintln!("Error: unknown format '{other}' (expected text or packed19)");
                        return ExitCode::from(2);
                    }
                };
            }
            "-ssd" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -ssd");
                    return ExitCode::from(2);
                };
                match parse_ssd_arg(v) {
                    Ok(spec) => ssd_specs.push(spec),
                    Err(e) => {
                        eprintln!("Error in -ssd: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "-discard" => discard_records = true,
            "-vram_off" => enable_vram = false,
            "-ref_kernels" => force_ref_kernels = true,
            "-plan_only" => is_plan_only = true,
            "-profile" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -profile");
                    return ExitCode::from(2);
                };
                match parse_synthetic_profile(v) {
                    Ok(p) => synthetic_prof = Some(p),
                    Err(e) => {
                        eprintln!("Error in -profile: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "-calibration" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -calibration");
                    return ExitCode::from(2);
                };
                match parse_supplied_calibration(v) {
                    Ok(c) => supplied_cal = Some(c),
                    Err(e) => {
                        eprintln!("Error in -calibration: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "-checkpoint_mult" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -checkpoint_mult");
                    return ExitCode::from(2);
                };
                let Some(mult) = v.parse::<f64>().ok().filter(|m| !m.is_nan()) else {
                    eprintln!("Error: invalid float for -checkpoint_mult");
                    return ExitCode::from(2);
                };
                overrides.checkpoint_mult = mult;
            }
            "-stop_after_stage" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -stop_after_stage");
                    return ExitCode::from(2);
                };
                let st = match v.as_str() {
                    "series" => CheckpointStageKind::Series,
                    "finish" => CheckpointStageKind::Finish,
                    "convert" => CheckpointStageKind::Convert,
                    other => {
                        eprintln!("Error: unknown stage '{other}'");
                        return ExitCode::from(2);
                    }
                };
                stop_condition = Some(StopCondition::AfterStageCheckpoint(st));
            }
            "-stop_after_ckpt" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("Error: missing value for -stop_after_ckpt");
                    return ExitCode::from(2);
                };
                let Ok(n) = v.parse::<u64>() else {
                    eprintln!("Error: invalid integer for -stop_after_ckpt");
                    return ExitCode::from(2);
                };
                stop_condition = Some(StopCondition::AfterAnyCheckpoint(n));
            }
            "-truncate_record_once" => {
                stop_condition = Some(StopCondition::TruncateRecordWriteOnce);
            }
            arg if !arg.starts_with('-') && digits_opt.is_none() => match parse_count_u64(arg) {
                Ok(d) => digits_opt = Some(d),
                Err(e) => {
                    eprintln!("Error parsing digits '{arg}': {e}");
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("Error: unexpected argument '{other}'");
                print_usage();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(digits) = digits_opt else {
        eprintln!("Error: missing <digits> count");
        print_usage();
        return ExitCode::from(2);
    };

    let out_path = output_path.unwrap_or_else(|| PathBuf::from("pi.txt"));

    // 1. Bind & startup-verify kernels, on a thread of their own while the platform is probed:
    // opening a GPU takes longer than the test of the kernels.
    let binding = std::thread::spawn(move || {
        if force_ref_kernels {
            (Kernels::reference_only(), None, None)
        } else {
            let (k, rep) = Kernels::bind_and_verify(kernels::supi_bind);
            (k, Some(rep), kernels::selected_file(SUPI_ABI_VERSION))
        }
    });

    // 2. Probe platform topology, VRAM, and SSDs.
    // Skip eager Vulkan VRAM reservation on pure in-memory runs (no `-ssd`, not `-plan_only`,
    // and comfortably inside available RAM at 8 B/digit + 128 MiB vs ~5.4 B/digit actual) so
    // in-memory runs (e.g. 5e9 in 48 GiB) do not lose ~8-10 GiB of host RAM to unused WDDM
    // commit charge and GPU driver startup overhead.
    let is_host_profile = synthetic_prof.is_none();
    let want_vram = enable_vram && synthetic_prof.as_ref().is_none_or(|p| p.vram.is_empty());
    // The driver of a GPU holds memory of its own in the process. Where that would be over a third
    // of what there is, a run that has an SSD is faster without the GPU, and keeps to its memory.
    let want_vram = want_vram
        && (ssd_specs.is_empty() || {
            let ram_of = |p: &Profile| p.ram.iter().map(|r| r.size).sum();
            let ram = match &synthetic_prof {
                Some(p) => ram_of(p),
                None => platform::probe_platform(&[], false)
                    .map_or(u64::MAX, |env| ram_of(&env.profile)),
            };
            engine::tier::has_room_for_driver(ram)
        });
    let (penv, probe_vram) = if want_vram && !is_plan_only && ssd_specs.is_empty() {
        let env0 = match platform::probe_platform(&[], false) {
            Ok(env) => env,
            Err(e) => {
                eprintln!("Platform initialization failed: {e}");
                return ExitCode::from(1);
            }
        };
        let eff_ram: u64 = synthetic_prof
            .as_ref()
            .map_or(&env0.profile.ram, |sp| &sp.ram)
            .iter()
            .map(|r| r.size)
            .sum();
        if digits.saturating_mul(8).saturating_add(128 * 1024 * 1024) <= eff_ram {
            (env0, false)
        } else {
            drop(env0);
            match platform::probe_platform(&ssd_specs, true) {
                Ok(env) => (env, true),
                Err(e) => {
                    eprintln!("Platform initialization failed: {e}");
                    return ExitCode::from(1);
                }
            }
        }
    } else {
        match platform::probe_platform(&ssd_specs, want_vram) {
            Ok(env) => (env, want_vram),
            Err(e) => {
                eprintln!("Platform initialization failed: {e}");
                return ExitCode::from(1);
            }
        }
    };

    let (kernels, bind_rep, kernel_file) = binding.join().expect("the kernels are bound");
    if let Some(rep) = &bind_rep {
        let bound_cnt = rep.bound_mask.count_ones();
        let source = kernel_file.map_or(String::new(), |f| format!(" from {}", f.name));
        if rep.untested.is_empty() {
            println!(
                "suPiposition kernels: {bound_cnt}/24 assembly bound{source} (mask=0x{:06x}, mismatched={:?})",
                rep.bound_mask, rep.mismatched
            );
        } else {
            println!(
                "suPiposition kernels: {bound_cnt}/24 assembly bound{source} (mask=0x{:06x}, mismatched={:?}, untested={:?})",
                rep.bound_mask, rep.mismatched, rep.untested
            );
        }
    } else {
        println!("suPiposition kernels: portable reference mode (24/24 refk)");
    }

    let same_cpu_as_host = match synthetic_prof.as_ref() {
        None => true,
        Some(sp) => {
            let hp = &penv.profile;
            let cache_sum = |v: &[engine::tier::CacheEntry]| -> u64 {
                v.iter().map(|c| c.size).sum()
            };
            let cache_min = |v: &[engine::tier::CacheEntry]| -> u64 {
                v.iter().map(|c| c.size).min().unwrap_or(0)
            };
            sp.cores == hp.cores
                && sp.threads == hp.threads
                && sp.l3.len() == hp.l3.len()
                && cache_sum(&sp.l3) == cache_sum(&hp.l3)
                && cache_min(&sp.l1) == cache_min(&hp.l1)
                && cache_min(&sp.l2) == cache_min(&hp.l2)
        }
    };
    let mut profile = match synthetic_prof {
        Some(mut sp) => {
            if same_cpu_as_host && !penv.profile.core_map.is_empty() {
                sp.core_map = penv.profile.core_map;
                sp.os_places_threads = penv.profile.os_places_threads;
            }
            sp
        }
        None => penv.profile,
    };
    if probe_vram && profile.vram.is_empty() {
        for m in &penv.members {
            if m.kind() == engine::store::MemberKind::Vram {
                profile.vram.push(engine::tier::DeviceEntry {
                    id: m.id().to_string(),
                    size: m.capacity(),
                    align: m.alignment(),
                });
            }
        }
    }
    if !ssd_specs.is_empty() && profile.ssd.is_empty() {
        for m in &penv.members {
            if m.kind() == engine::store::MemberKind::Ssd {
                profile.ssd.push(engine::tier::DeviceEntry {
                    id: m.id().to_string(),
                    size: m.capacity(),
                    align: m.alignment(),
                });
            }
        }
    }

    let out_factory = platform::make_output_factory(&out_path);
    let out_id = out_path.to_string_lossy().into_owned();

    let mut cfg = EngineConfig::new(
        digits,
        format,
        out_id,
        profile,
        &kernels,
        out_factory.as_ref(),
    );
    let live_reporter = |msg: &str| {
        println!("{msg}");
    };
    cfg.discard_records = discard_records;
    cfg.supplied_calibration = supplied_cal;
    cfg.build_id = kernel_file.map_or(kernels::SUPI_BUILD_ID, |f| f.build_id);
    if (is_host_profile || same_cpu_as_host) && cfg.supplied_calibration.is_none() {
        let cache_dir = std::env::var_os("SUPI_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                #[cfg(target_os = "windows")]
                {
                    std::env::var_os("LOCALAPPDATA")
                        .filter(|v| !v.is_empty())
                        .map(|p| PathBuf::from(p).join("suPiposition"))
                }
                #[cfg(unix)]
                {
                    std::env::var_os("XDG_CACHE_HOME")
                        .filter(|v| !v.is_empty())
                        .map(|p| PathBuf::from(p).join("suPiposition"))
                        .or_else(|| {
                            std::env::var_os("HOME")
                                .filter(|v| !v.is_empty())
                                .map(|p| PathBuf::from(p).join(".cache").join("suPiposition"))
                        })
                }
            })
            .unwrap_or_else(std::env::temp_dir);
        cfg.calibration_cache_path = Some(cache_dir.join("calibration_v3.bin"));
    }
    cfg.overrides = overrides;
    cfg.members = penv.members;
    cfg.region_mapper = Some(penv.region_mapper);
    // The workers of a described machine with different core/thread counts are numbered by that
    // machine's threads, which this one does not have: tying the few whose numbers exist here to
    // those threads only makes the tied ones wait. When `-profile` matches this host's CPU and
    // cache topology (e.g. capping RAM on the live host), preserve host worker placement and
    // elevated `supi-loader` priority!
    cfg.thread_placer = (is_host_profile || same_cpu_as_host).then_some(penv.thread_placer);
    cfg.stop_condition = stop_condition;
    cfg.progress_reporter = Some(&live_reporter);

    if is_plan_only {
        match plan_only(&cfg) {
            Ok((shares, cal, plan)) => {
                println!(
                    "Profile: cores={} threads={} L1={} KiB L2={} KiB L3={} KiB RAM={:.2} GiB VRAM={:.2} GiB SSD={:.2} GiB",
                    shares.cores,
                    shares.threads,
                    shares.min_l1_share / 1024,
                    shares.min_l2_share / 1024,
                    shares.min_l3_share / 1024,
                    (shares.total_ram as f64) / (1024.0 * 1024.0 * 1024.0),
                    (shares.total_vram as f64) / (1024.0 * 1024.0 * 1024.0),
                    (shares.total_ssd as f64) / (1024.0 * 1024.0 * 1024.0),
                );
                println!(
                    "Plan: digits={} terms={} height={} leaf_len={} dividing_levels={} out_of_core={} bound={:?} planned_sec={:.4} store_peak={} B store_piece_limbs={}",
                    plan.digits,
                    plan.term_count,
                    plan.tree_height,
                    plan.leaf_len,
                    plan.dividing_levels.len(),
                    plan.out_of_core,
                    plan.pace_bound,
                    plan.planned_total_sec,
                    plan.peak_store_bytes,
                    plan.store_piece_limbs,
                );
                // What a job has to ask its batch system for.
                if let Some(least) =
                    Plan::least_memory_admitted(cfg.digits, cfg.format, &shares, &cal, &cfg.overrides)
                {
                    println!(
                        "Memory: at least {:.2} GiB for this run in memory; the profile has {:.2} GiB",
                        (least as f64) / (1024.0 * 1024.0 * 1024.0),
                        (shares.total_ram as f64) / (1024.0 * 1024.0 * 1024.0),
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("Plan error: {e}");
                if let Some(least) = least_memory_for_run(&cfg) {
                    eprintln!(
                        "Memory: at least {:.2} GiB for this run in memory",
                        (least as f64) / (1024.0 * 1024.0 * 1024.0),
                    );
                }
                return ExitCode::from(1);
            }
        }
    }

    match run(&cfg) {
        Ok(rep) => {
            let comp_sec = rep.series_sec + rep.finish_sec + rep.convert_sec;
            println!(
                "Completed {} digits in {:.3} s (compute={:.3}s: series={:.3}s finish={:.3}s convert={:.3}s | calib={:.3}s) | Dec Hash = {} | digits_in_doubt = {}",
                rep.plan.digits,
                rep.wall_sec,
                comp_sec,
                rep.series_sec,
                rep.finish_sec,
                rep.convert_sec,
                rep.calib_sec,
                rep.dec_hash_w0,
                rep.digits_in_doubt
            );
            println!(
                "Arenas: huge={} refused={} pinned={} pin_refused={} | store_moved={} B | ckpts={} resumed={:?} rollbacks={} excluded={:?} | {}",
                rep.arena_report.huge_pages_used,
                rep.arena_report.huge_pages_refused,
                rep.arena_report.pinned_used,
                rep.arena_report.pin_refused,
                rep.store_bytes_moved,
                rep.checkpoints_written,
                rep.resumed_from_serial,
                rep.rollbacks,
                rep.excluded_devices,
                rep.telemetry_summary,
            );
            // What the run held against what the plan had for it: the arenas at their most and
            // the cap on them, what they stood over it, what came from the system beside them,
            // and the store at its most.
            println!(
                "Memory: arenas_peak={} B cap={} B over_cap={} B system={} B | store_peak={} B",
                rep.arena_usage.committed_peak_bytes,
                rep.arena_usage.cap_bytes,
                rep.arena_usage.over_cap_peak_bytes,
                rep.arena_usage.sys_fallback_peak_bytes,
                rep.store_held_peak_bytes,
            );
            ExitCode::SUCCESS
        }
        Err(engine::EngineError::StoppedForTest { serial, stage }) => {
            println!("STOPPED_FOR_TEST serial={serial} stage={stage:?}");
            ExitCode::from(75)
        }
        Err(e) => {
            eprintln!("suPiposition failed: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        parse_count_u64, parse_rate_f64, parse_ssd_arg, parse_supplied_calibration,
        parse_synthetic_profile,
    };

    #[test]
    fn a_store_path_may_hold_an_at_sign() {
        for (arg, path, size) in [
            ("s0.bin", "s0.bin", None),
            ("s0.bin@8M", "s0.bin", Some(8_000_000)),
            ("/home/a@b/s0.bin", "/home/a@b/s0.bin", None),
            ("/home/a@b/s0.bin@8M", "/home/a@b/s0.bin", Some(8_000_000)),
            (r"\\srv\a@b\s0.bin", r"\\srv\a@b\s0.bin", None),
        ] {
            assert_eq!(parse_ssd_arg(arg).unwrap(), (path.into(), size));
        }
        assert!(parse_ssd_arg("s0.bin@b").is_err());
    }

    #[test]
    fn a_described_machine_may_have_several_last_level_caches() {
        let one = parse_synthetic_profile("8,16,49152,1048576,100663296,51539607552").unwrap();
        assert_eq!((one.cores, one.threads, one.l3.len()), (8, 16, 1));
        assert_eq!(one.l3[0].size, 96 * 1024 * 1024);
        let many = parse_synthetic_profile("192,384,49152,1048576,24x33554432,1099511627776").unwrap();
        assert_eq!((many.cores, many.threads, many.l3.len()), (192, 384, 24));
        assert!(many.l3.iter().all(|c| c.size == 32 * 1024 * 1024 && c.threads.len() == 16));
        assert_eq!(many.ram.len(), 24);
        assert!(parse_synthetic_profile("8,16,49152,1048576,x33554432,51539607552").is_err());
        assert!(parse_synthetic_profile("8,16,49152,1048576").is_err());
    }

    #[test]
    fn number_formats_and_strict_calibration_flags() {
        assert_eq!(parse_count_u64("1000000000").unwrap(), 1_000_000_000);
        assert_eq!(parse_count_u64("1,000,000,000").unwrap(), 1_000_000_000);
        assert_eq!(parse_count_u64("1e9").unwrap(), 1_000_000_000);
        assert_eq!(parse_count_u64("1E9").unwrap(), 1_000_000_000);
        assert_eq!(parse_count_u64("1.5e9").unwrap(), 1_500_000_000);
        assert_eq!(parse_count_u64("1.5E9").unwrap(), 1_500_000_000);
        assert_eq!(parse_count_u64("1M").unwrap(), 1_000_000);
        assert_eq!(parse_count_u64("1m").unwrap(), 1_000_000);
        assert_eq!(parse_count_u64("1B").unwrap(), 1_000_000_000);
        assert_eq!(parse_count_u64("2.5b").unwrap(), 2_500_000_000);
        assert_eq!(parse_count_u64("1T").unwrap(), 1_000_000_000_000);
        assert_eq!(parse_count_u64("1.5t").unwrap(), 1_500_000_000_000);
        assert_eq!(parse_count_u64("1Q").unwrap(), 1_000_000_000_000_000);
        assert_eq!(parse_count_u64("1.25q").unwrap(), 1_250_000_000_000_000);
        assert_eq!(parse_count_u64("0").unwrap(), 0);
        assert_eq!(parse_count_u64("18446744073709551615").unwrap(), u64::MAX);

        for bad in [
            "1_000_000_000",
            "1K",
            "1k",
            "1G",
            "1g",
            "48Ki",
            "320Mi",
            "1Gi",
            "1Ti",
            "1.5",
            "1.0000001M",
            "1,00",
            ",100",
            "100,",
            "1,,000",
            "1,000e3",
            "1e3M",
            "20000Q",
        ] {
            assert!(parse_count_u64(bad).is_err(), "'{bad}' should be rejected");
        }

        assert_eq!(parse_rate_f64("5B").unwrap(), 5.0e9);
        assert_eq!(parse_rate_f64("2.5b").unwrap(), 2.5e9);
        assert_eq!(parse_rate_f64("1.5e9").unwrap(), 1.5e9);
        assert_eq!(parse_rate_f64("1.5E9").unwrap(), 1.5e9);
        assert_eq!(parse_rate_f64("1T").unwrap(), 1.0e12);
        assert_eq!(parse_rate_f64("1q").unwrap(), 1.0e15);
        assert!(parse_rate_f64("5G").is_err());
        assert!(parse_rate_f64("1Gi").is_err());
        assert!(parse_rate_f64("5_000").is_err());

        assert!(parse_supplied_calibration("5B,180B,1").is_ok());
        assert!(parse_supplied_calibration("5B,180B,0").is_ok());
        assert!(parse_supplied_calibration("5G,180G,1").is_err());
        assert!(parse_supplied_calibration("5B,180B,true").is_err());
        assert!(parse_supplied_calibration("5B,180B,nt").is_err());
    }
}
