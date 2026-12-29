<p align="center">
  <img src="logo.jpg" alt="suPiposition" width="280">
</p>

# suPiposition

**A multithreaded π calculator for shared-memory systems, in memory or out of core.**

suPiposition computes π with the Chudnovsky series [1] and reduced binary splitting [2, 3], using cache-blocked FFT and multi-prime NTT multiplication [4, 5, 6], a single Newton–Raphson inverse square root [12], and divide-and-conquer radix conversion [7]. Every block size, crossover, memory allocation, and thread count is derived at startup from the hardware profile and a short calibration run [8, 9] — nothing is sized for a particular machine. Inner loops live in 24 hand-written x86-64-v4 assembly kernels (`kernels/gr.s` with AVX-512 IFMA/VBMI/VBMI2 by default, `kernels/x86-64-v4.s` baseline, or portable Rust reference fallback), all validated against their reference at startup. Every product, stored block, and conversion node is continuously verified by residue checksums [10] with single-word in-place error correction and multi-SSD parity checkpoints. Runs larger than RAM spill cleanly to NVMe SSDs and discrete GPU VRAM (storage only; zero GPU compute).

## Usage

Requires **Rust 1.101.0+** on **Windows 11** or **Linux** (no other dependencies). Best on an **x86-64-v4 + ADX** processor; runs portably via vectorized Rust reference kernels on **x86-64-v3+** and modern **ARM64** CPUs.

```sh
# Build
cargo build --release

# Compute 1 billion digits in memory
target/release/suPiposition 1e9 -output pi.txt

# Compute out of core with SSD storage (and discrete GPU VRAM if present)
target/release/suPiposition 1e10 -output pi.txt -ssd /scratch/supi.store

# Resume an interrupted out-of-core run (repeat the same command)
target/release/suPiposition 1e10 -output pi.txt -ssd /scratch/supi.store
```

Options use a single `-`. Numbers accept digits (`1000000000`), commas (`1,000,000,000`), scientific notation (`1e9`, `1.5E9`), and English suffixes (`M`/`B`/`T`/`Q` for million/billion/trillion/quadrillion, with optional decimals such as `2.5B`), all case-insensitive.

| Option | Description |
|---|---|
| `-output <path>` | Output file for digits (default: `pi.txt`) |
| `-format <text\|packed19>` | Output format (default: `text`; `packed19` stores 19 digits per 64-bit word) |
| `-ssd <path>[@<size>]` | SSD file or raw block device for out-of-core data and checkpoints (repeatable) |
| `-discard` | Discard existing checkpoint records on attached SSDs and start fresh |
| `-vram_off` | Disable discrete GPU VRAM as storage |
| `-checkpoint_mult <f>` | Checkpoint when planned work exceeds `f` × checkpoint write time (default: `10.0`) |
| `-plan_only` | Print discovered profile, execution plan, and minimum in-memory RAM without running |
| `-profile <c,t,l1,l2,l3,ram[,vram,ssd]>` | Plan and run for a synthetic hardware profile (`l3` accepts `<n>x<size>`) |
| `-calibration <...>` | Supply calibration figures instead of measuring (deterministic plan) |
| `-ref_kernels` | Force portable Rust reference kernels |
| `-help` | Print usage and exit |

Each run prints stage timings, y-cruncher-compatible 64-bit `Dec Hash`, huge-page/pinning/storage/fault counts, and peak memory against the planned cap. Processor-only calibration figures are cached in `calibration_v3.bin` (`%LOCALAPPDATA%\suPiposition` on Windows, `$XDG_CACHE_HOME/suPiposition` or `~/.cache/suPiposition` on Linux; override with `SUPI_CACHE_DIR`).

## Performance

Evaluated on an **AMD Ryzen 7 9850X3D** (8 cores / 16 threads, 96 MiB L3), 48 GB RAM, Samsung SSD 9100 PRO NVMe, NVIDIA GeForce RTX 5070 (12 GB VRAM, 10.91 GiB available, storage only), Windows 11 26H2 (`VBS=0`), Rust 1.100.1–1.101.0, against **y-cruncher v0.8.7.9547b** [11] (`24-ZN5 ~ Komari`, locked 2 MiB pages, digit output disabled). suPiposition writes full digit output and verifies every product and conversion node; all digits and `Dec Hash` values match identically through `10¹⁰` digits.

### In Memory (3 cooled runs each, 20 s rest, bounded 2 MiB `Transforms` large pages)

| Digits | suPiposition Wall (med / best) | y-cruncher Wall (med) | Wall Ratio | suPiposition Compute (med) | y-cruncher Compute (med) | Compute Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 10⁹ | **12.777 s** / **12.725 s** | 18.159 s | **1.421×** | **12.735 s** | 17.214 s | **1.352×** |
| 5 × 10⁹ | **80.750 s** / **79.216 s** | 111.227 s | **1.377×** | **80.659 s** | 106.678 s | **1.323×** |

Across `10⁶`–`5 × 10⁹` digits, start-to-end speedup reaches **≥ 1.37×** from `5 × 10⁸` upward (`1.04–1.29×` at `10⁷–2.5 × 10⁸`).

### Out of Core (rested NVMe drive, both programs verifying base conversion)

| Digits | Host RAM | suPiposition (VRAM+SSD) | suPiposition (SSD only) | y-cruncher Swap Mode | Wall Ratio |
|---:|---:|---:|---:|---:|---:|
| 5 × 10⁸ | 1 GiB | 8.426 s | 8.364 s | 12.948 s | **1.54× / 1.55×** |
| 5 × 10⁸ | 2 GiB | 7.215 s | 7.288 s | 11.499 s | **1.59× / 1.58×** |
| 5 × 10⁸ | 3 GiB | 6.919 s | 6.843 s | 11.090 s | **1.60× / 1.62×** |
| 10⁹ | 1 GiB | 20.303 s | 20.413 s | 32.982 s | **1.62× / 1.62×** |
| 10⁹ | 2 GiB | 16.676 s | 17.334 s | 27.491 s | **1.65× / 1.59×** |
| 10⁹ | 3 GiB | 15.280 s | 15.627 s | 24.567 s | **1.61× / 1.57×** |
| 10¹⁰ | 48 GB host (31.94 GiB cap) | **192.737 s** best / **193.791 s** med | 202.768 s (`v4`) | 306.308 s (35 GiB) | **1.59×** (1.58× med) |

- **Memory discipline:** Every run above held `over_cap = 0 B` and `system = 0 B`. In memory, runs need ~4.9–5.3 GiB per 10⁹ digits. Out of core at `10¹⁰` digits, peak store residency is **20.11 GB** (vs. y-cruncher's 47.5 GiB disk footprint) with 184,989 live scrubs. Under Linux WSL 3 hard cgroup v2 `memory.max` limits with swap disabled, out-of-core runs pass from **64 MiB** (`10⁷` digits) to **2 GiB** (`10⁹` digits) with `oom_kill = 0`.
- **Scaling:** Strong scaling on 8c/16t at `10⁹` digits reaches **7.31×** on Windows (`101.5 s → 13.9 s`) and **7.35×** on Linux WSL 3 (`105.6 s → 14.4 s`). Linux cgroup `cpu.max` and Windows Job Object CPU-rate caps are honored automatically.
- **Fault tolerance & restart:** 3-SSD parity recovery reconstructs a deleted 2 GiB stripe at `2.5 × 10⁸` digits with exact `Dec Hash`; 329 single/double-checkpoint resume runs, 30 random-kill runs, and 74 fault-injected runs all produced exact digits within planned memory.

## Verification & Architecture

```sh
cargo test             # contracts and overflow checks on
cargo test --release   # the program as shipped
```

The test suite comprises **174 tests on Windows** and **171 on Linux** across four gates (kernel & digit correctness, scale/memory/fault-ladder verification, crash-safe checkpoint/resume, and deterministic performance/scale-invariance accounting), plus 16 ignored timing/build-profile tests. All platforms build in `--release` with zero warnings.

Full architecture, math, error-correction model, and analytical server projections are documented in [DESIGN.md](DESIGN.md).

| Path | Contents |
|---|---|
| `engine/` | Portable Rust arithmetic, planner [13], work-stealing scheduler [14], arenas, store, and checkpoints (zero OS/ISA code, enforced by test) |
| `kernels/` | `gr.s` (default x86-64-v4 + ADX + IFMA/VBMI/VBMI2), `x86-64-v4.s` (baseline x86-64-v4 + ADX), and runtime selection glue |
| `platform/` | Windows 11 and Linux topology, NUMA/huge-page mapping, direct I/O, and transfer-only Vulkan 1.4 VRAM storage |
| `cli/` | Command-line interface and four verification gates |
| `DESIGN.md` | Design specification |

## Limitations

- **Hardware scope:** Physical runs above 16 threads, > 48 GB RAM (`10¹⁰–10¹¹` in memory), multi-NUMA / multi-SSD servers, raw unmounted NVMe partitions, bare-metal Linux, and pre-IFMA x86-64-v4 silicon (validated via CPUID masking) remain unmeasured.
- **Extreme scales:** Runs with `< 64 MiB` RAM or `< 4 MiB/worker` complete accurately but can exceed described commit by a few MiB; products above `1.82 × 10¹⁵` bits (`~3 × 10¹⁴` digits) use the split-transform path tested at small scale with restricted prime counts.
- **Privileges:** Windows 2 MiB large pages require `SeLockMemoryPrivilege` and `VBS=0` (otherwise falls back to 4 KiB pages).

## License

Copyright (C) 2026 Bijoy Ghosh.

suPiposition is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE).

## References

1. D. V. Chudnovsky and G. V. Chudnovsky, "Approximations and complex multiplication according to Ramanujan," in *Ramanujan Revisited*, Academic Press, 1988, pp. 375–472.
2. R. P. Brent, "Fast multiple-precision evaluation of elementary functions," *Journal of the ACM*, vol. 23, no. 2, pp. 242–251, 1976.
3. B. Haible and T. Papanikolaou, "Fast multiprecision evaluation of series of rational numbers," in *ANTS-III*, LNCS 1423, Springer, 1998, pp. 338–350.
4. A. Schönhage and V. Strassen, "Schnelle Multiplikation großer Zahlen," *Computing*, vol. 7, no. 3–4, pp. 281–292, 1971.
5. J. M. Pollard, "The fast Fourier transform in a finite field," *Mathematics of Computation*, vol. 25, no. 114, pp. 365–374, 1971.
6. D. H. Bailey, "FFTs in external or hierarchical memory," *The Journal of Supercomputing*, vol. 4, no. 1, pp. 23–35, 1990.
7. R. P. Brent and P. Zimmermann, *Modern Computer Arithmetic*, Cambridge University Press, 2010.
8. M. Frigo and S. G. Johnson, "The design and implementation of FFTW3," *Proceedings of the IEEE*, vol. 93, no. 2, pp. 216–231, 2005.
9. J. Demmel et al., "Self-adapting linear algebra algorithms and software," *Proceedings of the IEEE*, vol. 93, no. 2, pp. 293–312, 2005.
10. K.-H. Huang and J. A. Abraham, "Algorithm-based fault tolerance for matrix operations," *IEEE Transactions on Computers*, vol. C-33, no. 6, pp. 518–528, 1984.
11. A. J. Yee, "y-cruncher: a multi-threaded pi program," https://www.numberworld.org/y-cruncher/.
12. A. H. Karp and P. Markstein, "High-precision division and square root," *ACM Transactions on Mathematical Software*, vol. 23, no. 4, pp. 561–589, 1997.
13. S. Williams, A. Waterman, and D. Patterson, "Roofline: an insightful visual performance model for multicore architectures," *Communications of the ACM*, vol. 52, no. 4, pp. 65–76, 2009.
14. R. D. Blumofe and C. E. Leiserson, "Scheduling multithreaded computations by work stealing," *Journal of the ACM*, vol. 46, no. 5, pp. 720–748, 1999.
