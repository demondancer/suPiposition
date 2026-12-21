//! Gate 3: Resumable (`DESIGN.md` Section 11 & Section 15.3):
//! - Stop at every checkpoint stage (`Series`, `Finish`, `Convert`) and resume in a new OS process
//!   with SSD members backed by real files (`Text` and `Packed19`).
//! - Resume under the same profile/calibration and under changed ones, including changed SSD/VRAM
//!   rates that regroup stripes.
//! - Resume with the file of any one of 2+ SSDs removed (and remaining SSD files renamed & passed
//!   in reversed order), reconstructing lost checkpoint pieces via `add_n` / `sub_n` parity.
//! - Resume cleanly after stopping mid-record write (`-truncate_record_once`) or mid-output write.
//! - Verify every startup case of Section 11: record from another run (with and without
//!   `-discard`), wrong `format_version`, records where none is whole (with and without
//!   `-discard`), missing output file, shortened output file, unreadable checkpoint beyond parity,
//!   and persisted excluded devices across resume.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use engine::check::{CheckpointRecord, RECORD_FORMAT_VERSION, StageRecord};
use engine::plan::{Calibration, OutputFormat};
use engine::radix::DigitSink;
use engine::refk::Kernels;
use engine::store::{ByteRange, ExtentMember, MemberKind, TestFault, TestMember};
use engine::tier::Profile;
use engine::{
    CheckpointStageKind, EngineConfig, EngineError, OutputSinkFactory, RECORD_REGION_BYTES,
    RECORD_SLOT_BYTES, StopCondition, run,
};

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("supi_gate3_{tag}_{pid}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        Self { path: p }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_cli(args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_suPiposition");
    let cache_dir = std::env::temp_dir().join(format!("supi_gate3_cal_{}", std::process::id()));
    let _ = fs::create_dir_all(&cache_dir);
    Command::new(bin)
        .env("SUPI_CACHE_DIR", &cache_dir)
        .args(args)
        .output()
        .expect("Failed to spawn suPiposition binary")
}

#[test]
fn gate3_stop_and_resume_each_checkpoint_kind_new_process() {
    let dir = TempTestDir::new("stages");
    let digits = "10000";

    // 1. Clean straight-through baselines (`Text` and `Packed19`).
    let base_txt = dir.file("base.txt");
    let out_bt = run_cli(&[digits, "-output", base_txt.to_str().unwrap(), "-vram_off"]);
    assert!(
        out_bt.status.success(),
        "Baseline text run failed: {}",
        String::from_utf8_lossy(&out_bt.stderr)
    );
    let expected_txt = fs::read(&base_txt).unwrap();
    assert_eq!(expected_txt.len(), 10_002);

    let base_p19 = dir.file("base.p19");
    let out_bp = run_cli(&[
        digits,
        "-output",
        base_p19.to_str().unwrap(),
        "-format",
        "packed19",
        "-vram_off",
    ]);
    assert!(
        out_bp.status.success(),
        "Baseline packed19 run failed: {}",
        String::from_utf8_lossy(&out_bp.stderr)
    );
    let expected_p19 = fs::read(&base_p19).unwrap();

    // 2. Stop & resume in a new process at each checkpoint stage (`series`, `finish`, `convert`).
    for stage in ["series", "finish", "convert"] {
        let out_file = dir.file(&format!("pi_{stage}.txt"));
        let ssd0 = dir.file(&format!("ssd0_{stage}.bin"));
        let ssd1 = dir.file(&format!("ssd1_{stage}.bin"));
        let s0_spec = format!("{}@8388608", ssd0.display());
        let s1_spec = format!("{}@8388608", ssd1.display());

        // Process 1: run until first checkpoint of `stage`, then stop cleanly (exit code 75).
        let p1 = run_cli(&[
            digits,
            "-output",
            out_file.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_spec,
            "-ssd",
            &s1_spec,
            "-checkpoint_mult",
            "0.0",
            "-stop_after_stage",
            stage,
        ]);
        assert_eq!(
            p1.status.code(),
            Some(75),
            "Stage '{stage}' process 1 expected exit 75, got {:?}\nstdout: {}\nstderr: {}",
            p1.status.code(),
            String::from_utf8_lossy(&p1.stdout),
            String::from_utf8_lossy(&p1.stderr)
        );
        let p1_stdout = String::from_utf8_lossy(&p1.stdout);
        assert!(
            p1_stdout.contains("STOPPED_FOR_TEST"),
            "Expected STOPPED_FOR_TEST marker: {p1_stdout}"
        );

        // Output file must already exist at full preallocated size (`10,002` bytes).
        let mid_bytes = fs::read(&out_file).unwrap();
        assert_eq!(mid_bytes.len(), expected_txt.len());
        if stage == "convert" {
            // In `Convert`, the left subtree digits (`"3.14159..."`) were flushed before checkpoint,
            // while the trailing leaves remain unwritten zeros!
            assert_eq!(&mid_bytes[..64], &expected_txt[..64]);
            assert_eq!(mid_bytes[mid_bytes.len() - 1], 0u8);
        }

        // Process 2: resume in a brand-new OS process and run to completion!
        let p2 = run_cli(&[
            digits,
            "-output",
            out_file.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_spec,
            "-ssd",
            &s1_spec,
        ]);
        assert!(
            p2.status.success(),
            "Stage '{stage}' process 2 resume failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&p2.stdout),
            String::from_utf8_lossy(&p2.stderr)
        );
        let p2_stdout = String::from_utf8_lossy(&p2.stdout);
        assert!(
            p2_stdout.contains("resumed=Some("),
            "Process 2 must report resumed serial: {p2_stdout}"
        );
        assert_eq!(
            fs::read(&out_file).unwrap(),
            expected_txt,
            "Resumed digits after '{stage}' checkpoint differed from baseline!"
        );

        // Finishing a run must clear its SSD record regions (`[0..131072)` all zeros).
        for ssd_path in [&ssd0, &ssd1] {
            let raw = fs::read(ssd_path).unwrap();
            assert!(
                raw[..(RECORD_REGION_BYTES as usize)].iter().all(|&b| b == 0),
                "SSD record region on {} was not cleared after completion!",
                ssd_path.display()
            );
        }
    }

    // Also test `Packed19` stop & resume across `convert`!
    let out_p19 = dir.file("pi_conv.p19");
    let ssd0_p = dir.file("ssd0_p19.bin");
    let ssd1_p = dir.file("ssd1_p19.bin");
    let sp0 = format!("{}@8388608", ssd0_p.display());
    let sp1 = format!("{}@8388608", ssd1_p.display());
    let pp1 = run_cli(&[
        digits,
        "-output",
        out_p19.to_str().unwrap(),
        "-format",
        "packed19",
        "-vram_off",
        "-ssd",
        &sp0,
        "-ssd",
        &sp1,
        "-checkpoint_mult",
        "0.0",
        "-stop_after_stage",
        "convert",
    ]);
    assert_eq!(pp1.status.code(), Some(75));
    let pp2 = run_cli(&[
        digits,
        "-output",
        out_p19.to_str().unwrap(),
        "-format",
        "packed19",
        "-vram_off",
        "-ssd",
        &sp0,
        "-ssd",
        &sp1,
    ]);
    assert!(pp2.status.success());
    assert_eq!(fs::read(&out_p19).unwrap(), expected_p19);
}

#[test]
fn gate3_resume_under_changed_profile_and_regrouped_stripes() {
    let dir = TempTestDir::new("changed_prof");
    let digits = "12000";

    let base_out = dir.file("base.txt");
    assert!(run_cli(&[digits, "-output", base_out.to_str().unwrap(), "-vram_off"]).status.success());
    let expected = fs::read(&base_out).unwrap();

    // 1. Multi-process: start with 4-core roomy L1/L2/RAM profile, stop at `series`, and resume
    //    under a 1-core tiny-L1/tiny-RAM out-of-core profile!
    for stage in ["series", "finish", "convert"] {
        let out_f = dir.file(&format!("prof_{stage}.txt"));
        let s0 = format!("{}@8388608", dir.file(&format!("s0_{stage}.bin")).display());
        let s1 = format!("{}@8388608", dir.file(&format!("s1_{stage}.bin")).display());

        let r1 = run_cli(&[
            digits,
            "-output",
            out_f.to_str().unwrap(),
            "-vram_off",
            "-profile",
            "4,8,32768,1048576,16777216,67108864",
            "-ssd",
            &s0,
            "-ssd",
            &s1,
            "-checkpoint_mult",
            "0.0",
            "-stop_after_stage",
            stage,
        ]);
        assert_eq!(r1.status.code(), Some(75));

        let r2 = run_cli(&[
            digits,
            "-output",
            out_f.to_str().unwrap(),
            "-vram_off",
            "-profile",
            "1,1,4096,8192,0,65536",
            "-ssd",
            &s0,
            "-ssd",
            &s1,
        ]);
        assert!(
            r2.status.success(),
            "Resume under changed profile failed at '{stage}': {}",
            String::from_utf8_lossy(&r2.stderr)
        );
        assert_eq!(fs::read(&out_f).unwrap(), expected);
    }

    // 2. Regrouped stripe rates + changed calibration figures across resume:
    //    Run 1 stripes 3 SSDs at equal 5 GB/s; Run 2 changes rates to `(9 GB/s, 9 GB/s, 1 GB/s)`
    //    so only 2 stripe together and the 3rd ranks apart, with tiny RAM so `Store` uses the
    //    newly regrouped stripes while reading the 3-SSD checkpoint!
    let (kernels, _) = Kernels::bind_and_verify(kernels::supi_bind);
    let mem_ssd0 = Arc::new(TestMember::new("ssd-a", MemberKind::Ssd, 8 * 1024 * 1024));
    let mem_ssd1 = Arc::new(TestMember::new("ssd-b", MemberKind::Ssd, 8 * 1024 * 1024));
    let mem_ssd2 = Arc::new(TestMember::new("ssd-c", MemberKind::Ssd, 8 * 1024 * 1024));

    let shared_disk = dir.file("regroup.txt");
    let out_fac = platform::make_output_factory(&shared_disk);

    let prof1 = Profile::synthetic(
        4,
        4,
        32 * 1024,
        512 * 1024,
        4 * 1024 * 1024,
        64 * 1024 * 1024,
        &[],
        &[8 * 1024 * 1024; 3],
    );
    let mut rates1 = HashMap::new();
    rates1.insert("ssd-a".to_string(), 5.0e9);
    rates1.insert("ssd-b".to_string(), 5.0e9);
    rates1.insert("ssd-c".to_string(), 5.0e9);

    let mut cfg1 = EngineConfig::new(
        12_000,
        OutputFormat::Text,
        "regroup_id",
        prof1,
        &kernels,
        out_fac.as_ref(),
    );
    cfg1.members = vec![
        Arc::clone(&mem_ssd0) as Arc<dyn ExtentMember>,
        Arc::clone(&mem_ssd1) as Arc<dyn ExtentMember>,
        Arc::clone(&mem_ssd2) as Arc<dyn ExtentMember>,
    ];
    cfg1.supplied_member_rates = Some(rates1);
    cfg1.supplied_calibration = Some(Calibration::synthetic(3.0e9, 60.0e9, true, Vec::new()));
    cfg1.overrides.checkpoint_mult = 0.0;
    cfg1.stop_condition = Some(StopCondition::AfterStageCheckpoint(
        CheckpointStageKind::Series,
    ));
    let stop_err = run(&cfg1).unwrap_err();
    assert!(matches!(stop_err, EngineError::StoppedForTest { .. }));

    // Resume with 2 cores, tiny 16 KiB RAM (forcing out-of-core Store), changed calibration, and
    // skewed SSD rates `(9 GB/s, 9 GB/s, 1 GB/s)` + reversed member order!
    let prof2 = Profile::synthetic(
        2,
        2,
        4 * 1024,
        8 * 1024,
        0,
        16 * 1024,
        &[],
        &[8 * 1024 * 1024; 3],
    );
    let mut rates2 = HashMap::new();
    rates2.insert("ssd-a".to_string(), 9.0e9);
    rates2.insert("ssd-b".to_string(), 9.0e9);
    rates2.insert("ssd-c".to_string(), 1.0e9);

    let mut cfg2 = EngineConfig::new(
        12_000,
        OutputFormat::Text,
        "regroup_id",
        prof2,
        &kernels,
        out_fac.as_ref(),
    );
    cfg2.members = vec![mem_ssd2, mem_ssd0, mem_ssd1];
    cfg2.supplied_member_rates = Some(rates2);
    cfg2.supplied_calibration = Some(Calibration::synthetic(1.2e9, 18.0e9, false, Vec::new()));
    let rep2 = run(&cfg2).expect("Resume with regrouped stripes");
    assert_eq!(rep2.resumed_from_serial, Some(1));
    assert_eq!(fs::read(&shared_disk).unwrap(), expected);
}

#[test]
fn gate3_resume_with_any_one_ssd_file_removed_and_reordered_names() {
    let dir = TempTestDir::new("lost_ssd");
    let digits = "10000";

    let base_out = dir.file("base.txt");
    assert!(run_cli(&[digits, "-output", base_out.to_str().unwrap(), "-vram_off"]).status.success());
    let expected = fs::read(&base_out).unwrap();

    // Test removing EACH of the 3 SSDs (`col = 0` data, `col = 1` data, `col = 2` `add_n` parity)!
    for remove_idx in 0..3usize {
        let out_f = dir.file(&format!("out_rm{remove_idx}.txt"));
        let ssds: [PathBuf; 3] = [
            dir.file(&format!("c{remove_idx}_0.bin")),
            dir.file(&format!("c{remove_idx}_1.bin")),
            dir.file(&format!("c{remove_idx}_2.bin")),
        ];
        let specs: Vec<String> = ssds.iter().map(|p| format!("{}@8388608", p.display())).collect();

        // Process 1: write 3-SSD parity-striped `finish` checkpoint and stop.
        let p1 = run_cli(&[
            digits,
            "-output",
            out_f.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &specs[0],
            "-ssd",
            &specs[1],
            "-ssd",
            &specs[2],
            "-checkpoint_mult",
            "0.0",
            "-stop_after_stage",
            "finish",
        ]);
        assert_eq!(p1.status.code(), Some(75));

        // Delete `ssds[remove_idx]` completely from disk!
        fs::remove_file(&ssds[remove_idx]).unwrap();
        assert!(!ssds[remove_idx].exists());

        // Rename the surviving 2 SSD files and pass them in REVERSED order to Process 2
        // (and for `remove_idx == 1`, also pass a fresh blank replacement file in the middle to
        // verify both 2-arg omission and 3-arg blank replacement!).
        let surv: Vec<usize> = (0..3).filter(|&i| i != remove_idx).collect();
        let ren_hi = dir.file(&format!("renamed_hi_{remove_idx}.bin"));
        let ren_lo = dir.file(&format!("renamed_lo_{remove_idx}.bin"));
        fs::rename(&ssds[surv[1]], &ren_hi).unwrap();
        fs::rename(&ssds[surv[0]], &ren_lo).unwrap();

        let spec_hi = format!("{}@8388608", ren_hi.display());
        let spec_lo = format!("{}@8388608", ren_lo.display());

        let p2 = if remove_idx == 1 {
            let blank_mid = format!("{}@8388608", ssds[1].display());
            run_cli(&[
                digits,
                "-output",
                out_f.to_str().unwrap(),
                "-vram_off",
                "-ssd",
                &spec_hi,
                "-ssd",
                &blank_mid,
                "-ssd",
                &spec_lo,
            ])
        } else {
            run_cli(&[
                digits,
                "-output",
                out_f.to_str().unwrap(),
                "-vram_off",
                "-ssd",
                &spec_hi,
                "-ssd",
                &spec_lo,
            ])
        };

        assert!(
            p2.status.success(),
            "Resume with SSD #{remove_idx} removed failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&p2.stdout),
            String::from_utf8_lossy(&p2.stderr)
        );
        assert_eq!(
            fs::read(&out_f).unwrap(),
            expected,
            "Digits differed when SSD #{remove_idx} was removed!"
        );
    }
}

#[test]
fn gate3_stop_while_writing_record_or_output_file() {
    let dir = TempTestDir::new("partial_writes");
    let digits = "10000";

    let base_out = dir.file("base.txt");
    assert!(run_cli(&[digits, "-output", base_out.to_str().unwrap(), "-vram_off"]).status.success());
    let expected = fs::read(&base_out).unwrap();

    // --- Case A: Interrupted mid-record write (`-truncate_record_once`) falls back to earlier whole record! ---
    let out_rec = dir.file("partial_rec.txt");
    let ssd0 = dir.file("prec_ssd0.bin");
    let ssd1 = dir.file("prec_ssd1.bin");
    let s0 = format!("{}@8388608", ssd0.display());
    let s1 = format!("{}@8388608", ssd1.display());

    // Step 1: Write valid checkpoint serial=1 (into slot 1) and stop.
    let p1 = run_cli(&[
        digits,
        "-output",
        out_rec.to_str().unwrap(),
        "-vram_off",
        "-ssd",
        &s0,
        "-ssd",
        &s1,
        "-checkpoint_mult",
        "0.0",
        "-stop_after_ckpt",
        "1",
    ]);
    assert_eq!(p1.status.code(), Some(75));

    // Step 2: Resume from serial=1 and stop HALFWAY through writing record serial=2 (slot 0)!
    let p2 = run_cli(&[
        digits,
        "-output",
        out_rec.to_str().unwrap(),
        "-vram_off",
        "-ssd",
        &s0,
        "-ssd",
        &s1,
        "-checkpoint_mult",
        "0.0",
        "-truncate_record_once",
    ]);
    assert_eq!(p2.status.code(), Some(75));

    // Confirm slot 0 on whichever SSD was written first now holds a non-zero truncated record
    // while slot 1 holds serial=1.
    let raw_ssd0 = fs::read(&ssd0).unwrap();
    let raw_ssd1 = fs::read(&ssd1).unwrap();
    assert!(
        raw_ssd0[..(RECORD_SLOT_BYTES as usize)]
            .iter()
            .any(|&b| b != 0)
            || raw_ssd1[..(RECORD_SLOT_BYTES as usize)]
                .iter()
                .any(|&b| b != 0),
        "Slot 0 on at least one SSD must contain partial record bytes"
    );

    // Step 3: Start Process 3 normally -> must ignore partial slot 0, resume from whole serial=1,
    // and produce exact digits!
    let p3 = run_cli(&[
        digits,
        "-output",
        out_rec.to_str().unwrap(),
        "-vram_off",
        "-ssd",
        &s0,
        "-ssd",
        &s1,
    ]);
    assert!(
        p3.status.success(),
        "Process 3 failed after truncated record write:\n{}",
        String::from_utf8_lossy(&p3.stderr)
    );
    let p3_out = String::from_utf8_lossy(&p3.stdout);
    assert!(
        p3_out.contains("resumed=Some(1)"),
        "Expected resume from earlier whole serial=1, got: {p3_out}"
    );
    assert_eq!(fs::read(&out_rec).unwrap(), expected);

    // --- Case B: Interrupted while writing output file after a `Convert` checkpoint! ---
    let out_conv = dir.file("partial_out.txt");
    let cs0 = format!("{}@8388608", dir.file("cout_s0.bin").display());
    let cs1 = format!("{}@8388608", dir.file("cout_s1.bin").display());
    let cp1 = run_cli(&[
        digits,
        "-output",
        out_conv.to_str().unwrap(),
        "-vram_off",
        "-ssd",
        &cs0,
        "-ssd",
        &cs1,
        "-checkpoint_mult",
        "0.0",
        "-stop_after_stage",
        "convert",
    ]);
    assert_eq!(cp1.status.code(), Some(75));

    // Simulate the process having partially scribbled un-flushed garbage into the STILL-COVERED
    // trailing region of the output file (`[9800..10002)`) right before losing power!
    {
        let mut bytes = fs::read(&out_conv).unwrap();
        for b in &mut bytes[9800..] {
            *b = b'X';
        }
        fs::write(&out_conv, &bytes).unwrap();
    }

    // Resume in Process 2 -> overwrites all leaves still covered by the checkpoint and restores exact digits!
    let cp2 = run_cli(&[
        digits,
        "-output",
        out_conv.to_str().unwrap(),
        "-vram_off",
        "-ssd",
        &cs0,
        "-ssd",
        &cs1,
    ]);
    assert!(cp2.status.success());
    assert_eq!(fs::read(&out_conv).unwrap(), expected);
}

/// A run whose process is killed cannot close its output file. A file of 32 MiB and more is
/// written past the file cache on Windows, in whole sectors, and has a whole number of them until
/// the writer has flushed. The start after the kill has to take that file as the file of the run.
/// On other systems the file keeps its own length throughout, and a file of another length ends
/// the start with a report (Section 11).
#[test]
fn gate3_resume_after_a_kill_with_a_directly_written_output_file() {
    let dir = TempTestDir::new("killed");
    let digits = "40000000";
    let full: u64 = 40_000_002;
    let under_way = full.next_multiple_of(4096);
    assert!(under_way > full);

    let base = dir.file("base.txt");
    assert!(run_cli(&[digits, "-output", base.to_str().unwrap(), "-vram_off"]).status.success());
    let expected = fs::read(&base).unwrap();
    assert_eq!(expected.len() as u64, full);
    assert_eq!(&expected[..12], b"3.1415926535");

    for stage in ["series", "finish", "convert"] {
        let out = dir.file(&format!("pi_{stage}.txt"));
        let ssd = dir.file(&format!("ssd_{stage}.bin"));
        let p1 = run_cli(&[
            digits,
            "-output",
            out.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            ssd.to_str().unwrap(),
            "-checkpoint_mult",
            "0.0",
            "-stop_after_stage",
            stage,
        ]);
        assert_eq!(
            p1.status.code(),
            Some(75),
            "stage '{stage}': {}\n{}",
            String::from_utf8_lossy(&p1.stdout),
            String::from_utf8_lossy(&p1.stderr)
        );
        // The stop closed the file. A kill leaves it as long as it is while a run is under way.
        assert_eq!(fs::metadata(&out).unwrap().len(), full);
        fs::OpenOptions::new().write(true).open(&out).unwrap().set_len(under_way).unwrap();

        let p2 = run_cli(&[
            digits,
            "-output",
            out.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            ssd.to_str().unwrap(),
        ]);
        let (p2_out, p2_err) = (String::from_utf8_lossy(&p2.stdout), String::from_utf8_lossy(&p2.stderr));
        if cfg!(windows) {
            assert!(p2.status.success(), "stage '{stage}' did not resume:\n{p2_out}\n{p2_err}");
            assert!(p2_out.contains("resumed=Some("), "stage '{stage}': {p2_out}");
            assert!(fs::read(&out).unwrap() == expected, "stage '{stage}': other digits after the resume");
        } else {
            assert!(!p2.status.success(), "stage '{stage}': a file of another length was taken");
            assert!(p2_err.contains("output file invalid"), "stage '{stage}': {p2_err}");
            assert_eq!(fs::metadata(&out).unwrap().len(), under_way);
        }
    }
}

/// A run that is resumed in the series and stopped once more goes on from all that its checkpoint
/// saved. A resumed series once offered a checkpoint after the frontier, which it had not
/// computed, while nodes that its record held at a higher level still waited for their level. The
/// record written there held fewer nodes, or none, and a run that went on from it computed the
/// rest of the series again.
#[test]
fn gate3_a_series_stopped_twice_keeps_what_its_checkpoint_saved() {
    const CAL: &str = "20B,60B,1,1B,32,128,2B,1B";
    let (kernels, _) = Kernels::bind_and_verify(kernels::supi_bind);
    let dir = TempTestDir::new("twice");
    // The newest record of an SSD file: its serial, whether it is of the series, and the leaves
    // of the tree, as its lowest level counts them, that its nodes cover.
    let newest = |ssd: &Path| -> (u64, bool, std::collections::BTreeSet<u64>) {
        use std::io::Read;
        let slot = RECORD_SLOT_BYTES as usize;
        let mut img = vec![0u8; 2 * slot];
        fs::File::open(ssd).unwrap().read_exact(&mut img).unwrap();
        let rec = (0..2)
            .filter_map(|i| CheckpointRecord::decode(&img[i * slot..(i + 1) * slot], &kernels).ok())
            .max_by_key(|r| r.serial)
            .expect("a whole record");
        assert_eq!(rec.overflow_meta_limbs, 0, "the table of the record lies in the record");
        let mut leaves = std::collections::BTreeSet::new();
        for n in &rec.numbers {
            let (lv, idx) = ((n.tag >> 56) as u32, (n.tag >> 2) & ((1u64 << 54) - 1));
            leaves.extend((idx << lv)..((idx + 1) << lv));
        }
        (rec.serial, matches!(rec.stage, StageRecord::Series { .. }), leaves)
    };
    // (digits, MiB of memory, the checkpoint at which the first process stops)
    let cases: &[(&str, u64, &str)] = &[
        ("1000000", 24, "1"),
        ("1000000", 4096, "2"),
        ("100000", 4096, "2"),
        ("100000", 4096, "3"),
    ];
    let mut expected: HashMap<&str, Vec<u8>> = HashMap::new();
    for (n, &(digits, ram_mib, nth)) in cases.iter().enumerate() {
        let case = format!("{digits} digits in {ram_mib} MiB, stopped at checkpoint {nth}");
        let profile = format!("8,16,49152,1048576,100663296,{}", ram_mib * 1024 * 1024);
        if !expected.contains_key(digits) {
            let base = dir.file(&format!("base_{digits}.txt"));
            let out = run_cli(&[digits, "-output", base.to_str().unwrap(), "-vram_off"]);
            assert!(out.status.success(), "{case}: the undisturbed run failed");
            expected.insert(digits, fs::read(&base).unwrap());
        }
        let out = dir.file(&format!("pi_{n}.txt"));
        let ssd = dir.file(&format!("ssd_{n}.bin"));
        let ssd_spec = format!("{}@1073741824", ssd.display());
        let start = |extra: &[&str]| -> Output {
            let mut args = vec![
                digits,
                "-output",
                out.to_str().unwrap(),
                "-vram_off",
                "-calibration",
                CAL,
                "-profile",
                profile.as_str(),
                "-ssd",
                ssd_spec.as_str(),
            ];
            args.extend_from_slice(extra);
            run_cli(&args)
        };
        let text = |o: &Output| {
            format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
        };

        let p1 = start(&["-checkpoint_mult", "0.0", "-stop_after_ckpt", nth]);
        assert_eq!(p1.status.code(), Some(75), "{case}, the first stop: {}", text(&p1));
        let (serial_1, series_1, before) = newest(&ssd);
        assert!(series_1 && !before.is_empty(), "{case}: the first stop was not in the series");

        let p2 = start(&["-checkpoint_mult", "0.0", "-stop_after_ckpt", "1"]);
        assert_eq!(p2.status.code(), Some(75), "{case}, the second stop: {}", text(&p2));
        let (serial_2, series_2, after) = newest(&ssd);
        assert!(serial_2 > serial_1, "{case}: the resumed run wrote no record");
        assert!(
            !series_2 || after.is_superset(&before),
            "{case}: the record of the resumed run covers {} of the {} leaves that the record before it covered",
            after.intersection(&before).count(),
            before.len()
        );

        let p3 = start(&[]);
        assert!(p3.status.success(), "{case}: the last start failed: {}", text(&p3));
        assert!(text(&p3).contains("resumed=Some("), "{case}: the last start did not resume: {}", text(&p3));
        assert!(fs::read(&out).unwrap() == expected[digits], "{case}: other digits");
        let _ = fs::remove_file(&ssd);
    }
}

/// A resumed run out of core takes the numbers of its record into the store while it reads them,
/// and a device of the store may fail then. The run goes back to the record as it does from any
/// other point, and a device whose write failed or that has stopped answering is left out
/// (Section 11).
#[test]
fn gate3_a_store_device_fails_while_a_resumed_run_takes_its_record_back() {
    struct FileFac(PathBuf);
    impl OutputSinkFactory for FileFac {
        fn create_full_size(&self, n: u64) -> Result<Box<dyn DigitSink>, String> {
            platform::make_output_factory(&self.0).create_full_size(n)
        }
        fn open_existing_exact(&self, n: u64) -> Result<Box<dyn DigitSink>, String> {
            platform::make_output_factory(&self.0).open_existing_exact(n)
        }
    }
    let (kernels, _) = Kernels::bind_and_verify(kernels::supi_bind);
    let dir = TempTestDir::new("load_fault");
    let digits = 25_000u64;
    let base = dir.file("base.txt");
    assert!(run_cli(&["25000", "-output", base.to_str().unwrap(), "-vram_off"]).status.success());
    let expected = fs::read(&base).unwrap();

    // 4 KiB of memory place the run out of core.
    let prof = Profile::synthetic(
        2,
        2,
        4 * 1024,
        4 * 1024,
        0,
        4 * 1024,
        &[4 * 1024 * 1024],
        &[8 * 1024 * 1024, 8 * 1024 * 1024],
    );
    let mut cal = Calibration::synthetic(2.0e9, 40.0e9, true, Vec::new());
    cal.basecase_max_limbs = 8;
    cal.karatsuba_max_limbs = 16;
    let rates: HashMap<String, f64> = [("gpu-0", 50.0e9), ("ssd-0", 5.0e9), ("ssd-1", 5.0e9)]
        .into_iter()
        .map(|(id, rate)| (id.to_string(), rate))
        .collect();

    for (n, (what, fault)) in [
        ("fails a write", TestFault::FailNextWrite),
        ("stops answering", TestFault::StopAnswering),
    ]
    .into_iter()
    .enumerate()
    {
        let out = dir.file(&format!("pi_{n}.txt"));
        let fac = FileFac(out.clone());
        let gpu = Arc::new(TestMember::new("gpu-0", MemberKind::Vram, 4 * 1024 * 1024));
        let ssd0 = Arc::new(TestMember::new("ssd-0", MemberKind::Ssd, 8 * 1024 * 1024));
        let ssd1 = Arc::new(TestMember::new("ssd-1", MemberKind::Ssd, 8 * 1024 * 1024));
        let config = || {
            let mut cfg =
                EngineConfig::new(digits, OutputFormat::Text, "load_fault", prof.clone(), &kernels, &fac);
            cfg.members = vec![
                Arc::clone(&gpu) as Arc<dyn ExtentMember>,
                Arc::clone(&ssd0) as Arc<dyn ExtentMember>,
                Arc::clone(&ssd1) as Arc<dyn ExtentMember>,
            ];
            cfg.supplied_calibration = Some(cal.clone());
            cfg.supplied_member_rates = Some(rates.clone());
            cfg
        };
        let mut first = config();
        first.overrides.checkpoint_mult = 0.0;
        first.stop_condition =
            Some(StopCondition::AfterStageCheckpoint(CheckpointStageKind::Series));
        let stop = run(&first).unwrap_err();
        assert!(
            matches!(stop, EngineError::StoppedForTest { stage: CheckpointStageKind::Series, .. }),
            "a GPU that {what}: the first run ended with {stop:?}"
        );

        gpu.inject_fault(fault);
        let rep = match run(&config()) {
            Ok(rep) => rep,
            Err(e) => panic!("a GPU that {what}: the resumed run ended with {e:?}"),
        };
        assert!(rep.resumed_from_serial.is_some(), "a GPU that {what}: the run did not resume");
        assert!(
            rep.event_reports.iter().any(|r| r.starts_with("Return point=0xc000001 ")),
            "a GPU that {what}: the run did not go back from taking its record: {:?}",
            rep.event_reports
        );
        assert!(
            rep.excluded_devices.contains(&"gpu-0".to_string()),
            "a GPU that {what}: left out are {:?}",
            rep.excluded_devices
        );
        assert!(fs::read(&out).unwrap() == expected, "a GPU that {what}: other digits");
    }
}

/// A run stopped after any one of its checkpoints goes on to the same digits and reports the same
/// check word of them. The digits that the last kept leaf drops go into that word, and no
/// checkpoint holds them: a run resumed from a checkpoint written once that leaf was converted
/// wrote the right digits and reported another check word. No checkpoint is written there now.
#[test]
fn gate3_a_run_stopped_after_any_checkpoint_reports_the_same_check_word() {
    const CAL: &str = "20B,60B,1,1B,32,128,2B,1B";
    let dir = TempTestDir::new("every");
    let figure_after = |text: &str, key: &str| -> Option<u64> {
        let at = text.find(key)? + key.len();
        text[at..].chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok()
    };
    // (digits, MiB of memory): the last leaf drops digits, drops none, and a run out of core
    let cases: &[(&str, u64)] = if cfg!(debug_assertions) {
        &[("10000", 4096), ("9500", 4096)]
    } else {
        &[("10000", 4096), ("95000", 4096), ("1000000", 24)]
    };
    for &(digits, ram_mib) in cases {
        let case = format!("{digits} digits in {ram_mib} MiB");
        let profile = format!("8,16,49152,1048576,100663296,{}", ram_mib * 1024 * 1024);
        let out = dir.file(&format!("pi_{digits}.txt"));
        let ssd = dir.file(&format!("ssd_{digits}.bin"));
        let ssd_spec = format!("{}@1073741824", ssd.display());
        let start = |extra: &[&str]| -> (Option<i32>, String) {
            let mut args = vec![
                digits,
                "-output",
                out.to_str().unwrap(),
                "-vram_off",
                "-calibration",
                CAL,
                "-profile",
                profile.as_str(),
                "-ssd",
                ssd_spec.as_str(),
            ];
            args.extend_from_slice(extra);
            let o = run_cli(&args);
            let text =
                format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
            (o.status.code(), text)
        };

        // An undisturbed run that writes every checkpoint it is offered.
        let (code, text) = start(&["-checkpoint_mult", "0.0"]);
        assert_eq!(code, Some(0), "{case}, undisturbed: {text}");
        let expected = fs::read(&out).unwrap();
        let word = figure_after(&text, "Dec Hash = ").expect("the check word of the digits");
        let total = figure_after(&text, "ckpts=").expect("the count of checkpoints");
        assert!(total >= 3, "{case}: {total} checkpoints: {text}");
        let _ = fs::remove_file(&out);
        let _ = fs::remove_file(&ssd);

        for n in 1..=total {
            let (code, text) = start(&["-checkpoint_mult", "0.0", "-stop_after_ckpt", &n.to_string()]);
            assert_eq!(code, Some(75), "{case}, the stop after checkpoint {n}: {text}");
            let (code, text) = start(&[]);
            assert_eq!(code, Some(0), "{case}, resumed after checkpoint {n}: {text}");
            assert!(text.contains("resumed=Some("), "{case}, after checkpoint {n}: no resume: {text}");
            assert!(fs::read(&out).unwrap() == expected, "{case}, after checkpoint {n}: other digits");
            assert_eq!(
                figure_after(&text, "Dec Hash = "),
                Some(word),
                "{case}, resumed after checkpoint {n}: another check word of the same digits: {text}"
            );
            let _ = fs::remove_file(&out);
            let _ = fs::remove_file(&ssd);
        }
    }
}

#[test]
fn gate3_every_startup_case_of_section_11() {
    let dir = TempTestDir::new("startup_cases");
    let (kernels, _) = Kernels::bind_and_verify(kernels::supi_bind);

    let base_out = dir.file("base5k.txt");
    assert!(run_cli(&["5000", "-output", base_out.to_str().unwrap(), "-vram_off"]).status.success());
    let expected_5k = fs::read(&base_out).unwrap();

    // Helper to create a stopped checkpoint for `5000` digits on `(ssd0, ssd1, out_path)`.
    let make_stopped = |tag: &str| -> (PathBuf, PathBuf, PathBuf, String, String) {
        let out_p = dir.file(&format!("{tag}.txt"));
        let s0_p = dir.file(&format!("{tag}_s0.bin"));
        let s1_p = dir.file(&format!("{tag}_s1.bin"));
        let s0_arg = format!("{}@8388608", s0_p.display());
        let s1_arg = format!("{}@8388608", s1_p.display());
        let r = run_cli(&[
            "5000",
            "-output",
            out_p.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
            "-checkpoint_mult",
            "0.0",
            "-stop_after_stage",
            "finish",
        ]);
        assert_eq!(r.status.code(), Some(75));
        (out_p, s0_p, s1_p, s0_arg, s1_arg)
    };

    // -------------------------------------------------------------------------
    // Case 1: Record left by another run -> fails without `-discard`, succeeds with `-discard`!
    // -------------------------------------------------------------------------
    {
        let (out_p, _s0_p, _s1_p, s0_arg, s1_arg) = make_stopped("mismatch");

        // Different `<digits>` without `-discard` -> fails!
        let bad_digits = run_cli(&[
            "6000",
            "-output",
            out_p.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
        ]);
        assert!(!bad_digits.status.success());
        assert!(
            String::from_utf8_lossy(&bad_digits.stderr).contains("belongs to another run"),
            "stderr: {}",
            String::from_utf8_lossy(&bad_digits.stderr)
        );

        // Different `-format` without `-discard` -> fails!
        let bad_fmt = run_cli(&[
            "5000",
            "-output",
            out_p.to_str().unwrap(),
            "-format",
            "packed19",
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
        ]);
        assert!(!bad_fmt.status.success());

        // Different `-output` without `-discard` -> fails!
        let other_out = dir.file("other_name.txt");
        let bad_out = run_cli(&[
            "5000",
            "-output",
            other_out.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
        ]);
        assert!(!bad_out.status.success());

        // Same SSDs WITH `-discard` -> discards old record and completes fresh run cleanly!
        let ok_discard = run_cli(&[
            "5000",
            "-output",
            other_out.to_str().unwrap(),
            "-discard",
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
        ]);
        assert!(ok_discard.status.success());
        assert_eq!(fs::read(&other_out).unwrap(), expected_5k);
    }

    // -------------------------------------------------------------------------
    // Case 2: Record of another format version -> fails with `WrongRecordVersion`!
    // -------------------------------------------------------------------------
    {
        let ssd_ver = Arc::new(TestMember::new("ssd-ver", MemberKind::Ssd, 4 * 1024 * 1024));
        let wrong_rec = CheckpointRecord {
            format_version: RECORD_FORMAT_VERSION + 9,
            serial: 1,
            ssd_member_id: "0:ssd-ver".to_string(),
            digits: 5000,
            output_path: "ver.txt".to_string(),
            format_text: true,
            piece_limbs: 512,
            stripe_width: 1,
            data_offset_bytes: RECORD_REGION_BYTES,
            excluded_devices: Vec::new(),
            stage: StageRecord::Finish {
                precision_limbs: 64,
                step_index: 0,
            },
            numbers: Vec::new(),
            overflow_meta_limbs: 0,
            overflow_meta_w0: 0,
        };
        let enc = wrong_rec.encode(&kernels);
        let mut slot = vec![0u8; RECORD_SLOT_BYTES as usize];
        slot[..enc.len()].copy_from_slice(&enc);
        ssd_ver
            .write(
                &[ByteRange {
                    device_offset: 0,
                    host_offset: 0,
                    len: slot.len(),
                }],
                &slot,
            )
            .unwrap();

        // Also test via real file in CLI!
        let ver_ssd_path = dir.file("ver_ssd.bin");
        let mut file_img = vec![0u8; 4 * 1024 * 1024];
        file_img[..enc.len()].copy_from_slice(&enc);
        fs::write(&ver_ssd_path, &file_img).unwrap();
        let ver_out = dir.file("ver.txt");
        let cli_ver = run_cli(&[
            "5000",
            "-output",
            ver_out.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &format!("{}@4194304", ver_ssd_path.display()),
        ]);
        assert!(!cli_ver.status.success());
        assert!(
            String::from_utf8_lossy(&cli_ver.stderr).contains("incompatible format version"),
            "stderr: {}",
            String::from_utf8_lossy(&cli_ver.stderr)
        );

        let fac = platform::make_output_factory(&ver_out);
        let prof = Profile::synthetic(2, 2, 32 * 1024, 512 * 1024, 0, 32 * 1024 * 1024, &[], &[4 * 1024 * 1024]);
        let mut cfg = EngineConfig::new(5000, OutputFormat::Text, "ver.txt", prof, &kernels, fac.as_ref());
        cfg.members = vec![ssd_ver];
        assert_eq!(
            run(&cfg).unwrap_err(),
            EngineError::WrongRecordVersion(RECORD_FORMAT_VERSION + 9)
        );
    }

    // -------------------------------------------------------------------------
    // Case 3: Records of which none is whole -> fails without `-discard`, succeeds with `-discard`!
    // -------------------------------------------------------------------------
    {
        let corrupt_ssd = dir.file("corrupt_rec.bin");
        let mut img = vec![0u8; 8 * 1024 * 1024];
        img[0..16].copy_from_slice(b"CORRUPT_SLOT_0!!");
        img[(RECORD_SLOT_BYTES as usize)..(RECORD_SLOT_BYTES as usize + 16)]
            .copy_from_slice(b"CORRUPT_SLOT_1!!");
        fs::write(&corrupt_ssd, &img).unwrap();

        let out_c = dir.file("corrupt_out.txt");
        let spec_c = format!("{}@8388608", corrupt_ssd.display());
        let res_fail = run_cli(&[
            "5000",
            "-output",
            out_c.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &spec_c,
        ]);
        assert!(!res_fail.status.success());
        assert!(
            String::from_utf8_lossy(&res_fail.stderr).contains("none is whole"),
            "stderr: {}",
            String::from_utf8_lossy(&res_fail.stderr)
        );

        let res_ok = run_cli(&[
            "5000",
            "-output",
            out_c.to_str().unwrap(),
            "-discard",
            "-vram_off",
            "-ssd",
            &spec_c,
        ]);
        assert!(res_ok.status.success());
        assert_eq!(fs::read(&out_c).unwrap(), expected_5k);
    }

    // -------------------------------------------------------------------------
    // Case 4 & 5: Missing output file and shortened output file on resume -> fail!
    // -------------------------------------------------------------------------
    {
        let (out_p, _s0_p, _s1_p, s0_arg, s1_arg) = make_stopped("out_checks");

        // Shorten output file to 100 bytes -> must fail!
        fs::write(&out_p, vec![b'3'; 100]).unwrap();
        let short_res = run_cli(&[
            "5000",
            "-output",
            out_p.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
        ]);
        assert!(!short_res.status.success());
        assert!(
            String::from_utf8_lossy(&short_res.stderr).contains("output file invalid"),
            "stderr: {}",
            String::from_utf8_lossy(&short_res.stderr)
        );

        // Remove output file completely -> must fail!
        fs::remove_file(&out_p).unwrap();
        let miss_res = run_cli(&[
            "5000",
            "-output",
            out_p.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
        ]);
        assert!(!miss_res.status.success());
        assert!(
            String::from_utf8_lossy(&miss_res.stderr).contains("output file invalid"),
            "stderr: {}",
            String::from_utf8_lossy(&miss_res.stderr)
        );
    }

    // -------------------------------------------------------------------------
    // Case 6: Checkpoint that cannot be read whole (both SSDs' data banks wiped beyond 1-limb
    //         correction while records stay whole) -> Rung 4 `CheckpointUnreadable`!
    // -------------------------------------------------------------------------
    {
        let (out_p, s0_p, s1_p, s0_arg, s1_arg) = make_stopped("unreadable_ckpt");
        for sp in [&s0_p, &s1_p] {
            let mut bytes = fs::read(sp).unwrap();
            let bank_start = RECORD_REGION_BYTES as usize;
            for b in &mut bytes[bank_start..] {
                *b ^= 0xFF;
            }
            fs::write(sp, &bytes).unwrap();
        }
        let unrd = run_cli(&[
            "5000",
            "-output",
            out_p.to_str().unwrap(),
            "-vram_off",
            "-ssd",
            &s0_arg,
            "-ssd",
            &s1_arg,
        ]);
        assert!(!unrd.status.success());
        assert!(
            String::from_utf8_lossy(&unrd.stderr).contains("Checkpoint could not be read whole"),
            "stderr: {}",
            String::from_utf8_lossy(&unrd.stderr)
        );
    }

    // -------------------------------------------------------------------------
    // Case 7: Device left out in Run 1 is recorded in the checkpoint record and stays left out
    //         when Run 2 resumes!
    // -------------------------------------------------------------------------
    {
        struct MemOutFac(PathBuf);
        impl OutputSinkFactory for MemOutFac {
            fn create_full_size(&self, n: u64) -> Result<Box<dyn DigitSink>, String> {
                platform::make_output_factory(&self.0).create_full_size(n)
            }
            fn open_existing_exact(&self, n: u64) -> Result<Box<dyn DigitSink>, String> {
                platform::make_output_factory(&self.0).open_existing_exact(n)
            }
        }
        let _ = Path::new(".");
        let ex_out = dir.file("excl_resume.txt");
        let fac = MemOutFac(ex_out.clone());

        let flaky_gpu = Arc::new(TestMember::new("gpu-flaky", MemberKind::Vram, 4 * 1024 * 1024));
        flaky_gpu.inject_fault(TestFault::StopAnswering);
        let ssd0 = Arc::new(TestMember::new("ssd-0", MemberKind::Ssd, 8 * 1024 * 1024));
        let ssd1 = Arc::new(TestMember::new("ssd-1", MemberKind::Ssd, 8 * 1024 * 1024));

        let prof = Profile::synthetic(
            2,
            2,
            16 * 1024,
            64 * 1024,
            0,
            32 * 1024 * 1024,
            &[4 * 1024 * 1024],
            &[8 * 1024 * 1024, 8 * 1024 * 1024],
        );
        let mut cfg1 = EngineConfig::new(5000, OutputFormat::Text, "excl_res", prof.clone(), &kernels, &fac);
        cfg1.members = vec![
            Arc::clone(&flaky_gpu) as Arc<dyn ExtentMember>,
            Arc::clone(&ssd0) as Arc<dyn ExtentMember>,
            Arc::clone(&ssd1) as Arc<dyn ExtentMember>,
        ];
        cfg1.overrides.checkpoint_mult = 0.0;
        cfg1.stop_condition = Some(StopCondition::AfterStageCheckpoint(
            CheckpointStageKind::Finish,
        ));
        // Startup probe excludes `gpu-flaky`, writes `Finish` checkpoint with `excluded_devices = ["gpu-flaky"]`, and stops!
        let err1 = run(&cfg1).unwrap_err();
        assert!(matches!(err1, EngineError::StoppedForTest { .. }));

        // Even if a fresh `gpu-flaky` device appears healthy in Run 2, the record keeps it excluded!
        let healthy_gpu_same_id =
            Arc::new(TestMember::new("gpu-flaky", MemberKind::Vram, 4 * 1024 * 1024));
        let mut cfg2 = EngineConfig::new(5000, OutputFormat::Text, "excl_res", prof, &kernels, &fac);
        cfg2.members = vec![healthy_gpu_same_id, ssd0, ssd1];
        let rep2 = run(&cfg2).expect("Resume with persisted excluded GPU");
        assert!(
            rep2.excluded_devices.contains(&"gpu-flaky".to_string()),
            "Excluded GPU from checkpoint record must stay excluded on resume: {:?}",
            rep2.excluded_devices
        );
        assert_eq!(fs::read(&ex_out).unwrap(), expected_5k);
    }
}

#[test]
fn gate3_checkpoint_rate_striping_whole_readback_and_series_divform_replan() {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use engine::plan::{Calibration, DivForm, PlanOverrides};
    use engine::select_checkpoint_ssds;
    use engine::store::StoreError;

    let (kernels, _) = Kernels::bind_and_verify(kernels::supi_bind);

    // -------------------------------------------------------------------------
    // 1. Section 10 checkpoint rate striping: drops slow outlier SSD while keeping >= 2 SSD parity!
    // -------------------------------------------------------------------------
    let s_fast0: Arc<dyn ExtentMember> =
        Arc::new(TestMember::new("nvme-0", MemberKind::Ssd, 8 * 1024 * 1024));
    let s_fast1: Arc<dyn ExtentMember> =
        Arc::new(TestMember::new("nvme-1", MemberKind::Ssd, 8 * 1024 * 1024));
    let s_slow: Arc<dyn ExtentMember> =
        Arc::new(TestMember::new("usb-slow", MemberKind::Ssd, 8 * 1024 * 1024));

    // 2 fast (6 GB/s) + 1 slow (0.4 GB/s): k=2 gives 12 GB/s vs k=3 giving 1.2 GB/s -> picks 2 fast!
    let picked_2 = select_checkpoint_ssds(&[
        (Arc::clone(&s_fast0), 6.0e9),
        (Arc::clone(&s_fast1), 6.0e9),
        (Arc::clone(&s_slow), 0.4e9),
    ]);
    assert_eq!(picked_2.len(), 2);
    assert_eq!(picked_2[0].id(), "nvme-0");
    assert_eq!(picked_2[1].id(), "nvme-1");

    // 2 unequal SSDs (10 GB/s + 2 GB/s): still takes both so `add_n`/`sub_n` parity holds!
    let picked_pair =
        select_checkpoint_ssds(&[(Arc::clone(&s_fast0), 10.0e9), (Arc::clone(&s_slow), 2.0e9)]);
    assert_eq!(picked_pair.len(), 2);

    // -------------------------------------------------------------------------
    // 2. Whole-checkpoint readback catches cross-round corruption & excludes bad SSD!
    // -------------------------------------------------------------------------
    struct CrossRoundAliasSsd {
        inner: TestMember,
        writes: AtomicUsize,
    }
    impl ExtentMember for CrossRoundAliasSsd {
        fn id(&self) -> &str {
            self.inner.id()
        }
        fn kind(&self) -> MemberKind {
            MemberKind::Ssd
        }
        fn alignment(&self) -> u64 {
            4096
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
            self.inner.write(ranges, host_buf)?;
            let w = self.writes.fetch_add(1, Ordering::Relaxed);
            // When round >= 1 is written (either in a subsequent write or within a multi-round
            // batch covering >1 slot) in the checkpoint bank (`>= 131072`), silently clobber
            // round 0 of that bank so whole-checkpoint readback catches it!
            if let Some(first_bank) = ranges
                .iter()
                .find(|r| r.device_offset >= 131_072 && (w >= 1 || r.len > 4096))
            {
                self.inner.corrupt_u64_at(
                    (first_bank.device_offset + 16) as usize,
                    0xDEAD_BEEF_CAFE_BABE,
                );
            }
            Ok(())
        }
        fn free(&self, device_offset: u64, bytes: u64) {
            self.inner.free(device_offset, bytes);
        }
    }

    struct SharedMemSink(Arc<Mutex<Vec<u8>>>);
    impl DigitSink for SharedMemSink {
        fn write_at(&self, offset: u64, bytes: &[u8]) -> Result<(), String> {
            let mut g = self.0.lock().unwrap();
            let off = offset as usize;
            g[off..(off + bytes.len())].copy_from_slice(bytes);
            Ok(())
        }
        fn flush(&self) -> Result<(), String> {
            Ok(())
        }
    }
    struct SharedMemFactory(Arc<Mutex<Vec<u8>>>);
    impl OutputSinkFactory for SharedMemFactory {
        fn create_full_size(&self, n: u64) -> Result<Box<dyn DigitSink>, String> {
            *self.0.lock().unwrap() = vec![0u8; n as usize];
            Ok(Box::new(SharedMemSink(Arc::clone(&self.0))))
        }
        fn open_existing_exact(&self, n: u64) -> Result<Box<dyn DigitSink>, String> {
            let len = self.0.lock().unwrap().len() as u64;
            if len != n {
                return Err(format!("size {len} != {n}"));
            }
            Ok(Box::new(SharedMemSink(Arc::clone(&self.0))))
        }
    }

    let digits = 15_000u64;
    let base_buf = Arc::new(Mutex::new(Vec::new()));
    let base_fac = SharedMemFactory(Arc::clone(&base_buf));
    let prof = Profile::synthetic(
        2,
        2,
        32 * 1024,
        512 * 1024,
        4 * 1024 * 1024,
        64 * 1024 * 1024,
        &[],
        &[8 * 1024 * 1024, 8 * 1024 * 1024, 8 * 1024 * 1024],
    );
    let base_rep = run(&EngineConfig::new(
        digits,
        OutputFormat::Text,
        "g3_base",
        prof.clone(),
        &kernels,
        &base_fac,
    ))
    .unwrap();
    let expected_pi = base_buf.lock().unwrap().clone();

    let bad_alias_ssd: Arc<dyn ExtentMember> = Arc::new(CrossRoundAliasSsd {
        inner: TestMember::new("ssd-alias", MemberKind::Ssd, 8 * 1024 * 1024),
        writes: AtomicUsize::new(0),
    });
    let good_ssd_a: Arc<dyn ExtentMember> =
        Arc::new(TestMember::new("ssd-good-a", MemberKind::Ssd, 8 * 1024 * 1024));
    let good_ssd_b: Arc<dyn ExtentMember> =
        Arc::new(TestMember::new("ssd-good-b", MemberKind::Ssd, 8 * 1024 * 1024));
    let alias_buf = Arc::new(Mutex::new(Vec::new()));
    let alias_fac = SharedMemFactory(Arc::clone(&alias_buf));
    let mut cfg_alias = EngineConfig::new(
        digits,
        OutputFormat::Text,
        "g3_alias",
        prof.clone(),
        &kernels,
        &alias_fac,
    );
    cfg_alias.members = vec![bad_alias_ssd, good_ssd_a, good_ssd_b];
    let mut alias_rates = HashMap::new();
    alias_rates.insert("ssd-alias".to_string(), 6.0e9);
    alias_rates.insert("ssd-good-a".to_string(), 6.0e9);
    alias_rates.insert("ssd-good-b".to_string(), 6.0e9);
    cfg_alias.supplied_member_rates = Some(alias_rates);
    cfg_alias.overrides.checkpoint_mult = 0.0;
    let rep_alias = run(&cfg_alias).expect("whole-checkpoint readback excludes aliasing SSD");
    assert!(
        rep_alias.excluded_devices.contains(&"ssd-alias".to_string()),
        "Whole-checkpoint readback must catch round-0 clobber and exclude ssd-alias: {:?}",
        rep_alias.excluded_devices
    );
    assert_eq!(*alias_buf.lock().unwrap(), expected_pi);

    // -------------------------------------------------------------------------
    // 3. Resumed Series checkpoint keeps `dividing_mask` while re-planning `DivForm`!
    // -------------------------------------------------------------------------
    let run_series_resume_with_cal = |resumed_cal: Calibration| -> (DivForm, Vec<u8>, u64) {
        let ck_s0 = Arc::new(TestMember::new("ck-0", MemberKind::Ssd, 8 * 1024 * 1024));
        let ck_s1 = Arc::new(TestMember::new("ck-1", MemberKind::Ssd, 8 * 1024 * 1024));
        let ck_slow = Arc::new(TestMember::new("ck-slow", MemberKind::Ssd, 8 * 1024 * 1024));
        let mut rates = HashMap::new();
        rates.insert("ck-0".to_string(), 6.0e9);
        rates.insert("ck-1".to_string(), 6.0e9);
        rates.insert("ck-slow".to_string(), 0.4e9);

        let out_buf = Arc::new(Mutex::new(Vec::new()));
        let fac = SharedMemFactory(Arc::clone(&out_buf));

        let mut cfg1 = EngineConfig::new(
            digits,
            OutputFormat::Text,
            "replan_div",
            prof.clone(),
            &kernels,
            &fac,
        );
        cfg1.members = vec![
            Arc::clone(&ck_s0) as Arc<dyn ExtentMember>,
            Arc::clone(&ck_s1) as Arc<dyn ExtentMember>,
            Arc::clone(&ck_slow) as Arc<dyn ExtentMember>,
        ];
        cfg1.supplied_member_rates = Some(rates.clone());
        cfg1.overrides = PlanOverrides {
            checkpoint_mult: 0.0,
            force_dividing_levels: Some(vec![(4, DivForm::SingleProduct)]),
            ..PlanOverrides::default()
        };
        cfg1.stop_condition = Some(StopCondition::AfterStageCheckpoint(
            CheckpointStageKind::Series,
        ));
        let stop_err = run(&cfg1).unwrap_err();
        assert!(matches!(stop_err, EngineError::StoppedForTest { stage: CheckpointStageKind::Series, .. }));

        // Verify slow 3rd SSD (`0.4 GB/s`) was NOT included in the checkpoint stripe!
        let mut slow_hdr = vec![0u8; 4096];
        ck_slow
            .read(
                &[ByteRange {
                    device_offset: 0,
                    host_offset: 0,
                    len: 4096,
                }],
                &mut slow_hdr,
            )
            .unwrap();
        assert!(
            slow_hdr.iter().all(|&b| b == 0),
            "Slow outlier SSD must be left out of checkpoint stripe by Section 10 rate rule"
        );

        // Resume with ONLY `ck_s1` (proving `ck_s0`+`ck_s1` 2-way parity recovers with `ck_s0` missing!)
        // and NO `force_dividing_levels` override, supplying `resumed_cal` so `Plan::build` re-prices `DivForm`!
        let resume_prof = Profile::synthetic(
            2,
            2,
            32 * 1024,
            512 * 1024,
            4 * 1024 * 1024,
            64 * 1024 * 1024,
            &[],
            &[8 * 1024 * 1024],
        );
        let mut cfg2 = EngineConfig::new(
            digits,
            OutputFormat::Text,
            "replan_div",
            resume_prof,
            &kernels,
            &fac,
        );
        cfg2.members = vec![ck_s1];
        cfg2.supplied_calibration = Some(resumed_cal);
        let rep2 = run(&cfg2).expect("resume Series with re-planned DivForm");
        assert_eq!(rep2.resumed_from_serial, Some(1));
        assert_eq!(
            rep2.plan.dividing_levels.len(),
            1,
            "Resumed Series plan must preserve checkpoint dividing_mask"
        );
        assert_eq!(rep2.plan.dividing_levels[0].level, 4);
        let chosen_form = rep2.plan.dividing_levels[0].form;
        let final_bytes = out_buf.lock().unwrap().clone();
        (chosen_form, final_bytes, rep2.dec_hash_w0)
    };

    // Calibration A: very fast sequential limb division relative to transforms -> chooses `SequentialHensel`!
    let mut cal_seq = Calibration::synthetic(1.0e7, 60.0e9, true, Vec::new());
    cal_seq.basecase_limbs_sq_per_sec = 5.0e11;
    let (form_seq, bytes_seq, hash_seq) = run_series_resume_with_cal(cal_seq);
    assert_eq!(
        form_seq,
        DivForm::SequentialHensel,
        "Resumed Series run must re-plan DivForm to SequentialHensel when limb rate dominates"
    );
    assert_eq!(hash_seq, base_rep.dec_hash_w0);
    assert_eq!(bytes_seq, expected_pi);

    // Calibration B: fast transforms relative to basecase -> chooses `SingleProduct`!
    let mut cal_sp = Calibration::synthetic(2.5e10, 200.0e9, true, Vec::new());
    cal_sp.basecase_limbs_sq_per_sec = 2.0e6;
    cal_sp.basecase_max_limbs = 4;
    cal_sp.karatsuba_max_limbs = 8;
    let (form_sp, bytes_sp, hash_sp) = run_series_resume_with_cal(cal_sp);
    assert_eq!(
        form_sp,
        DivForm::SingleProduct,
        "Resumed Series run must re-plan DivForm to SingleProduct when transform rate dominates"
    );
    assert_eq!(hash_sp, base_rep.dec_hash_w0);
    assert_eq!(bytes_sp, expected_pi);
}

/// Phase 2 verification:
/// 1. Checkpoint metadata exceeding the 64 KiB record slot (`> 1,150` saved numbers) spills into
///    the parity-protected data bank (`overflow_meta_limbs > 0`), writes in parallel across SSDs,
///    and reconstructs both the overflow metadata table and all saved numbers after losing an SSD!
/// 2. Out-of-core Series checkpoints stream parked triples directly from `Store` without bulk
///    unparking and preserve per-block `factor_removed_level` across dividing-level resumes!
#[test]
fn gate3_phase2_overflow_metadata_parity_and_parked_series_checkpoint() {
    use engine::check::SavedNumberMeta;
    use engine::plan::{DivForm, PlanOverrides};

    let (kernels, _) = Kernels::bind_and_verify(kernels::supi_bind);

    // 1. Direct round-trip unit check of > 64 KiB overflow metadata encoding (2,500 entries = 140 KiB).
    let synthetic_metas: Vec<SavedNumberMeta> = (0..2500u64)
        .map(|i| SavedNumberMeta {
            tag: 0x0100_0000 | i,
            neg: (i & 1) != 0,
            shift: i * 3,
            w0: (i * 0x9E37_79B9) & ((1u64 << 61) - 1),
            factor_removed_level: (i % 7) as u32,
            limb_len: 16,
        })
        .collect();
    let encoded_limbs = CheckpointRecord::encode_meta_limbs(&synthetic_metas);
    assert!(encoded_limbs.len() * 8 > RECORD_SLOT_BYTES as usize);
    let decoded_metas =
        CheckpointRecord::decode_meta_limbs(&encoded_limbs).expect("decode overflow metadata limbs");
    assert_eq!(decoded_metas, synthetic_metas);

    // 2. End-to-end Series checkpoint with 512 frontier nodes (1,536 saved numbers > 86 KiB > 64 KiB
    //    slot!) spilling metadata to the parity-protected data bank, followed by total loss of SSD 0
    //    and clean parity recovery + completion on SSD 1 alone!
    let digits = 25_000u64;
    let out_len = (digits as usize) + 2;
    let cal = Calibration::synthetic(4.0e9, 100.0e9, true, Vec::new());

    struct MemFac(Arc<std::sync::Mutex<Vec<u8>>>);
    struct MemSink(Arc<std::sync::Mutex<Vec<u8>>>);
    impl DigitSink for MemSink {
        fn write_at(&self, off: u64, bytes: &[u8]) -> Result<(), String> {
            let mut g = self.0.lock().unwrap();
            let o = off as usize;
            g[o..(o + bytes.len())].copy_from_slice(bytes);
            Ok(())
        }
        fn flush(&self) -> Result<(), String> {
            Ok(())
        }
    }
    impl OutputSinkFactory for MemFac {
        fn create_full_size(&self, full: u64) -> Result<Box<dyn DigitSink>, String> {
            let mut g = self.0.lock().unwrap();
            if g.len() != full as usize {
                g.resize(full as usize, 0);
            }
            Ok(Box::new(MemSink(Arc::clone(&self.0))))
        }
        fn open_existing_exact(&self, expected: u64) -> Result<Box<dyn DigitSink>, String> {
            let g = self.0.lock().unwrap();
            if g.len() as u64 != expected {
                return Err("size mismatch".to_string());
            }
            Ok(Box::new(MemSink(Arc::clone(&self.0))))
        }
    }

    // Reference Pi digits.
    let ref_buf = Arc::new(std::sync::Mutex::new(vec![0u8; out_len]));
    let ref_fac = MemFac(Arc::clone(&ref_buf));
    let ref_prof = Profile::synthetic(
        2,
        2,
        32 * 1024,
        512 * 1024,
        4 * 1024 * 1024,
        64 * 1024 * 1024,
        &[],
        &[],
    );
    let mut ref_cfg =
        EngineConfig::new(digits, OutputFormat::Text, "p2_ov_ref", ref_prof, &kernels, &ref_fac);
    ref_cfg.supplied_calibration = Some(cal.clone());
    let ref_rep = run(&ref_cfg).expect("reference run");
    let expected_pi = ref_buf.lock().unwrap().clone();

    // 32+ active workers -> `max_steal_nodes = 512`, `force_series_shape = (2048, 1)` ->
    // `frontier_level = 2` has 512 frontier nodes (1,536 saved numbers = 61,440 bytes). Pair with
    // a 4,500-byte output identifier so the serialized record exceeds the 65,536-byte slot even on
    // a 16-thread host, exercising the full >64 KiB overflow-metadata data-bank + parity path!
    let long_id = format!("p2_ov_{}", "x".repeat(4500));
    let ov_s0 = Arc::new(TestMember::new("ov-s0", MemberKind::Ssd, 16 * 1024 * 1024));
    let ov_s1 = Arc::new(TestMember::new("ov-s1", MemberKind::Ssd, 16 * 1024 * 1024));
    let ov_buf = Arc::new(std::sync::Mutex::new(vec![0u8; out_len]));
    let ov_fac = MemFac(Arc::clone(&ov_buf));
    let ov_prof = Profile::synthetic(
        32,
        32,
        32 * 1024,
        256 * 1024,
        4 * 1024 * 1024,
        64 * 1024 * 1024,
        &[],
        &[16 * 1024 * 1024, 16 * 1024 * 1024],
    );
    let mut cfg_stop =
        EngineConfig::new(digits, OutputFormat::Text, &long_id, ov_prof, &kernels, &ov_fac);
    cfg_stop.members = vec![
        Arc::clone(&ov_s0) as Arc<dyn ExtentMember>,
        Arc::clone(&ov_s1) as Arc<dyn ExtentMember>,
    ];
    cfg_stop.supplied_calibration = Some(cal.clone());
    cfg_stop.overrides = PlanOverrides {
        checkpoint_mult: 0.0,
        force_series_shape: Some((2048, 1)),
        force_dividing_levels: Some(vec![(4, DivForm::SingleProduct)]),
        ..PlanOverrides::default()
    };
    cfg_stop.stop_condition = Some(StopCondition::AfterStageCheckpoint(
        CheckpointStageKind::Series,
    ));
    let err = run(&cfg_stop).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::StoppedForTest {
                stage: CheckpointStageKind::Series,
                ..
            }
        ),
        "expected stop after Series checkpoint, got {err:?}"
    );

    // Inspect both alternating record slots on `ov_s1` (serial 1 lands in slot 1) and confirm
    // metadata spilled to the parity-protected overflow bank!
    let mut slot_buf = vec![0u8; RECORD_SLOT_BYTES as usize];
    let mut found_rec: Option<CheckpointRecord> = None;
    for slot_idx in 0..2u64 {
        ov_s1
            .read(
                &[ByteRange {
                    device_offset: slot_idx * RECORD_SLOT_BYTES,
                    host_offset: 0,
                    len: slot_buf.len(),
                }],
                &mut slot_buf,
            )
            .unwrap();
        if let Ok(r) = CheckpointRecord::decode(&slot_buf, &kernels) {
            found_rec = Some(r);
            break;
        }
    }
    let rec = found_rec.expect("valid checkpoint record in slot 0 or slot 1");
    assert!(
        rec.overflow_meta_limbs > 0 && rec.numbers.is_empty(),
        "1,536-number Series checkpoint must spill metadata to overflow bank (overflow_meta_limbs={}, inline={})",
        rec.overflow_meta_limbs,
        rec.numbers.len()
    );

    // Delete `ov_s0` completely and resume on a 2-worker profile with ONLY `ov_s1`!
    drop(ov_s0);
    let res_prof = Profile::synthetic(
        2,
        2,
        16 * 1024,
        64 * 1024,
        256 * 1024,
        1024 * 1024,
        &[],
        &[16 * 1024 * 1024],
    );
    let mut cfg_res =
        EngineConfig::new(digits, OutputFormat::Text, &long_id, res_prof, &kernels, &ov_fac);
    cfg_res.members = vec![ov_s1];
    cfg_res.supplied_calibration = Some(cal.clone());
    let rep_res = run(&cfg_res).expect("resume overflow-metadata Series checkpoint after SSD 0 loss");
    assert_eq!(rep_res.resumed_from_serial, Some(1));
    assert_eq!(rep_res.dec_hash_w0, ref_rep.dec_hash_w0);
    assert_eq!(
        *ov_buf.lock().unwrap(),
        expected_pi,
        "Resumed digits after overflow-metadata + single-SSD parity recovery must match bit-for-bit"
    );

    // 3. Out-of-core parked Series checkpoint + dividing-level resume (`120_000` digits in `1 MiB` RAM).
    let ooc_digits = 120_000u64;
    let ooc_out_len = (ooc_digits as usize) + 2;
    let ooc_ref_buf = Arc::new(std::sync::Mutex::new(vec![0u8; ooc_out_len]));
    let ooc_ref_fac = MemFac(Arc::clone(&ooc_ref_buf));
    let ooc_ref_prof = Profile::synthetic(
        2,
        2,
        32 * 1024,
        512 * 1024,
        4 * 1024 * 1024,
        128 * 1024 * 1024,
        &[],
        &[],
    );
    let mut ooc_ref_cfg = EngineConfig::new(
        ooc_digits,
        OutputFormat::Text,
        "p2_ooc_ref",
        ooc_ref_prof,
        &kernels,
        &ooc_ref_fac,
    );
    ooc_ref_cfg.supplied_calibration = Some(cal.clone());
    let ooc_ref_rep = run(&ooc_ref_cfg).expect("120k reference run");
    let ooc_expected_pi = ooc_ref_buf.lock().unwrap().clone();

    let pk_s0 = Arc::new(TestMember::new("pk-s0", MemberKind::Ssd, 32 * 1024 * 1024));
    let pk_s1 = Arc::new(TestMember::new("pk-s1", MemberKind::Ssd, 32 * 1024 * 1024));
    let pk_buf = Arc::new(std::sync::Mutex::new(vec![0u8; ooc_out_len]));
    let pk_fac = MemFac(Arc::clone(&pk_buf));
    let pk_prof = Profile::synthetic(
        2,
        2,
        16 * 1024,
        64 * 1024,
        256 * 1024,
        1024 * 1024,
        &[],
        &[32 * 1024 * 1024, 32 * 1024 * 1024],
    );
    let mut pk_stop = EngineConfig::new(
        ooc_digits,
        OutputFormat::Text,
        "p2_pk_ooc",
        pk_prof.clone(),
        &kernels,
        &pk_fac,
    );
    pk_stop.members = vec![
        Arc::clone(&pk_s0) as Arc<dyn ExtentMember>,
        Arc::clone(&pk_s1) as Arc<dyn ExtentMember>,
    ];
    pk_stop.supplied_calibration = Some(cal.clone());
    pk_stop.overrides = PlanOverrides {
        checkpoint_mult: 0.0,
        force_dividing_levels: Some(vec![(4, DivForm::SingleProduct)]),
        ..PlanOverrides::default()
    };
    pk_stop.stop_condition = Some(StopCondition::AfterStageCheckpoint(
        CheckpointStageKind::Series,
    ));
    let pk_err = run(&pk_stop).unwrap_err();
    assert!(matches!(
        pk_err,
        EngineError::StoppedForTest {
            stage: CheckpointStageKind::Series,
            ..
        }
    ));

    let mut pk_res = EngineConfig::new(
        ooc_digits,
        OutputFormat::Text,
        "p2_pk_ooc",
        pk_prof,
        &kernels,
        &pk_fac,
    );
    pk_res.members = vec![pk_s0, pk_s1];
    pk_res.supplied_calibration = Some(cal);
    let pk_rep = run(&pk_res).expect("resume OOC parked Series checkpoint");
    assert_eq!(pk_rep.resumed_from_serial, Some(1));
    assert!(pk_rep.plan.out_of_core);
    assert!(pk_rep.store_parked_peak_bytes > 0);
    assert_eq!(pk_rep.store_parked_live_bytes, 0);
    assert_eq!(pk_rep.dec_hash_w0, ooc_ref_rep.dec_hash_w0);
    assert_eq!(*pk_buf.lock().unwrap(), ooc_expected_pi);
}
