//! Contract:
//! - Inputs: `table: *mut usize` pointing to 24 kernel function pointers, and `abi: u64` layout version.
//! - Outputs: Overwrites supported entries in `table` in place with the kernels of one file of
//!   `KERNEL_FILES`: the first whose requirements the CPU and OS satisfy and whose layout version
//!   is `abi` (leaves `table` untouched when no file qualifies). `selected_file` names that file,
//!   whose `build_id` keys the static calibration cache; `SUPI_BUILD_ID` does when there is none.
//! - Data format: C ABI function pointer array of length 24 and 64-bit build identifiers, which
//!   are deterministic and fixed at compile time.
//! - Work & bytes moved: One startup CPU probe per file tried and one to bind; moves at most 192
//!   bytes into `table`.

include!(concat!(env!("OUT_DIR"), "/glue.rs"));

/// One assembly file of the target architecture. `KERNEL_FILES` holds them in the order in which
/// they are tried, the one that asks most of the processor first.
pub struct KernelFile {
    pub name: &'static str,
    /// Identifies the build and this file: the calibration figures of one file's kernels do not
    /// describe another's.
    pub build_id: u64,
    /// The file's own `supi_bind`. Its probe examines the CPU, and it binds nothing on one that
    /// lacks any of the file's instruction sets.
    pub bind: unsafe extern "C" fn(table: *mut usize, abi: u64),
}

impl KernelFile {
    /// Whether the file's probe binds any of its kernels on this processor.
    pub fn serves(&self, abi: u64) -> bool {
        let mut table = [0usize; 24];
        unsafe { (self.bind)(table.as_mut_ptr(), abi) };
        table.iter().any(|&entry| entry != 0)
    }
}

fn first_that_serves(files: &'static [KernelFile], abi: u64) -> Option<&'static KernelFile> {
    files.iter().find(|file| file.serves(abi))
}

/// The file from which `supi_bind` takes its kernels on this processor.
pub fn selected_file(abi: u64) -> Option<&'static KernelFile> {
    first_that_serves(KERNEL_FILES, abi)
}

/// # Safety
/// `table` is null or points to 24 entries that may be written.
pub unsafe extern "C" fn supi_bind(table: *mut usize, abi: u64) {
    if let Some(file) = selected_file(abi) {
        unsafe { (file.bind)(table, abi) };
    }
}

#[cfg(test)]
mod tests {
    use super::{KernelFile, first_that_serves};

    unsafe extern "C" fn binds_nothing(_table: *mut usize, _abi: u64) {}
    unsafe extern "C" fn binds_one(table: *mut usize, abi: u64) {
        if abi == 7 {
            unsafe { *table.add(3) = 1 };
        }
    }

    /// What `supi_bind` does on a processor without the instructions of the first file.
    #[test]
    fn a_file_the_processor_cannot_run_gives_way_to_the_next() {
        const fn file(
            name: &'static str,
            bind: unsafe extern "C" fn(*mut usize, u64),
        ) -> KernelFile {
            KernelFile { name, build_id: 0, bind }
        }
        static FIRST_SERVES: [KernelFile; 2] = [file("a", binds_one), file("b", binds_one)];
        static SECOND_SERVES: [KernelFile; 2] = [file("a", binds_nothing), file("b", binds_one)];
        static NONE_SERVES: [KernelFile; 2] = [file("a", binds_nothing), file("b", binds_nothing)];
        let chosen = |files, abi| first_that_serves(files, abi).map(|f| f.name);
        assert_eq!(chosen(&FIRST_SERVES, 7), Some("a"));
        assert_eq!(chosen(&SECOND_SERVES, 7), Some("b"));
        assert_eq!(chosen(&NONE_SERVES, 7), None);
        assert_eq!(chosen(&SECOND_SERVES, 6), None);
        assert_eq!(chosen(&[], 7), None);
    }
}
