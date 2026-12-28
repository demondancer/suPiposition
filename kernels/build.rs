use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// The text of a kernel file under names of its own. Each file stands alone: it exports
/// `supi_bind`, and it names its labels, kernels, and macros without regard to the others. A
/// build that optimizes the whole program as one hands all of them to the assembler as one text,
/// so the file's tag goes into its labels and symbols, and its macros are dropped where it ends.
/// The file begins on a cache line, so that its layout does not depend on the file before it.
fn with_own_names(text: &str, tag: &str) -> String {
    let mut own = String::from(".text\n.p2align 6\n");
    own.push_str(
        &text
            .replace(".L", &format!(".L{tag}_"))
            .replace("supi_", &format!("supi_{tag}_")),
    );
    for line in text.lines() {
        if let Some(rest) = line.trim_start().strip_prefix(".macro ") {
            let name = rest.split_whitespace().next().unwrap();
            own.push_str(&format!(".purgem {name}\n"));
        }
    }
    own
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let profile = env::var("PROFILE").unwrap_or_default();
    let opt_level = env::var("OPT_LEVEL").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // The kernel files of the target architecture, the one that asks most of the processor
    // first. All of them go into the program, and the first that the processor can run serves it.
    let asm_names = match target_arch.as_str() {
        "x86_64" => vec!["gr.s".to_string(), "x86-64-v4.s".to_string()],
        other => vec![format!("{other}.s")],
    };

    // Cargo leaves the settings of .cargo/config.toml out without a word when RUSTFLAGS is set, or
    // when it is started outside this folder.
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |feature: &str| features.split(',').any(|f| f == feature);
    if (target_arch == "x86_64" && !has("fma")) || (target_arch == "aarch64" && !has("lse")) {
        println!("cargo:warning=slower code: the settings of .cargo/config.toml are not in use");
        println!("cargo:warning=unset RUSTFLAGS, and start cargo in the folder of suPiposition");
    }

    let mut build_id: u64 = 0xcbf2_9ce4_8422_2325;
    build_id = fnv1a_update(build_id, target_arch.as_bytes());
    build_id = fnv1a_update(build_id, &[0xFF]);
    build_id = fnv1a_update(build_id, target_os.as_bytes());
    build_id = fnv1a_update(build_id, &[0xFF]);
    build_id = fnv1a_update(build_id, profile.as_bytes());
    build_id = fnv1a_update(build_id, &[0xFF]);
    build_id = fnv1a_update(build_id, opt_level.as_bytes());
    // The figures kept under this number are measured on the engine's code too, so its text, the
    // compiler, its flags, and the profiles in Cargo.toml are part of the number.
    let rustc = Command::new(env::var_os("RUSTC").unwrap()).arg("-vV").output().unwrap();
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    for bytes in [&rustc.stdout[..], flags.as_bytes()] {
        build_id = fnv1a_update(build_id, &[0xFD]);
        build_id = fnv1a_update(build_id, bytes);
    }
    // The files are named one by one: the folder itself changes with every temporary file of an
    // editor, and a new module comes with a new line in the engine's lib.rs.
    let mut sources: Vec<String> = fs::read_dir(manifest_dir.join("../engine"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".rs") && !name.starts_with('.'))
        .map(|name| format!("../engine/{name}"))
        .collect();
    sources.sort();
    sources.extend(["build.rs", "lib.rs", "Cargo.toml", "../Cargo.toml"].map(String::from));
    for name in sources {
        println!("cargo:rerun-if-changed={name}");
        build_id = fnv1a_update(build_id, &[0xFE]);
        build_id = fnv1a_update(build_id, &fs::read(manifest_dir.join(name)).unwrap());
    }

    let supi_os: u32 = match target_os.as_str() {
        "linux" => 0,
        "windows" => 1,
        "macos" => 2,
        _ => 255,
    };

    let mut glue = format!("pub const SUPI_BUILD_ID: u64 = {build_id:#018x};\n");
    let mut entries = String::new();
    for name in &asm_names {
        println!("cargo:rerun-if-changed={name}");
        let path = manifest_dir.join(name);
        if !path.is_file() {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        let tag = name
            .trim_end_matches(".s")
            .replace(|c: char| !c.is_ascii_alphanumeric(), "_");
        let file_id = fnv1a_update(fnv1a_update(build_id, &[0xFE]), text.as_bytes());
        fs::write(out_dir.join(name), with_own_names(&text, &tag)).unwrap();
        glue.push_str(&format!(
            "std::arch::global_asm!(\n    \".set SUPI_OS, {supi_os}\",\n    include_str!(\"{name}\"),\n    options(raw),\n);\nunsafe extern \"C\" {{\n    fn supi_{tag}_bind(table: *mut usize, abi: u64);\n}}\n"
        ));
        entries.push_str(&format!(
            "    KernelFile {{ name: \"{name}\", build_id: {file_id:#018x}, bind: supi_{tag}_bind }},\n"
        ));
    }
    glue.push_str(&format!(
        "pub static KERNEL_FILES: &[KernelFile] = &[\n{entries}];\n"
    ));

    fs::write(out_dir.join("glue.rs"), glue).unwrap();
}
