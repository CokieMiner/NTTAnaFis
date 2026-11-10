# NTTAnaFis

Exact multi-prime number-theoretic transforms for large native-limb integers, bounded integer convolutions, and 50-bit modular arithmetic in stable Rust.

`ntt_anafis` targets operands above the schoolbook and Karatsuba crossovers, where transform arithmetic dominates. Short big-integer operands belong in caller-managed basecase routines; short convolutions fall back internally to direct column summation.

- **Exact:** every admitted operation produces the exact integer result with zero rounding error.
- **Portable SIMD:** dedicated vector kernels across `x86`/`x86_64`, `aarch64`, `s390x`, `loongarch64`, `powerpc64`, `riscv64`, and `wasm32` on stable Rust, with `no_std` + `alloc` support.
- **Two execution models:** zero-allocation execution in caller-owned scratch (`MulPlan`, `ConvPlan`) or retained arenas and root tables (`MulWorkspace`, `ConvWorkspace`).
- **Minimal:** depends only on `core_anafis` (plus optional `rayon` for multi-core execution).

## Performance

![Line charts of multiplication time per limb and per coefficient on AVX-512 IFMA and AVX2 targets against FLINT 3.6 and GMP 6.3.](docs/multiplication.svg)

Single-threaded wall times on identical operands, with each library built for the target ISA and retaining its transform tables across calls:

### Integer Multiplication

| Limbs (`64`-bit) | `ntt_anafis` (IFMA) | `ntt_anafis` (AVX2) | FLINT 3.6 (AVX2) | GMP 6.3 | `ntt_anafis` (8 cores) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 5.3 µs | 6.2 µs | 7.6 µs | 7.7 µs | — |
| 1,024 | 22.8 µs | 27.0 µs | 37.0 µs | 53.9 µs | 13.1 µs |
| 16,384 | 466 µs | 540 µs | 681 µs | 1.6 ms | 104 µs |
| 262,144 | 10.0 ms | 11.2 ms | 13.7 ms | 46.9 ms | 2.91 ms |
| 1,048,576 | 43.3 ms | 49.8 ms | 61.3 ms | 216 ms | 18.7 ms |
| 16,777,216 | 865 ms | 1.03 s | 1.18 s | 4.28 s | 409 ms |

### Dense Polynomial Convolutions (16-bit Coefficients)

| Coefficients | `ntt_anafis` (IFMA) | `ntt_anafis` (AVX2) | FLINT 3.6 (AVX2) | `ntt_anafis` (8 cores) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 6.3 µs | 7.3 µs | 9.8 µs | — |
| 65,536 | 574 µs | 680 µs | 824 µs | 178 µs |
| 1,048,576 | 28.6 ms | 31.9 ms | 38.5 ms | 12.6 ms |
| 4,194,304 | 125 ms | 144 ms | 172 ms | 59.5 ms |

- **Integer products:** faster than FLINT starting around 192 limbs, taking 68–73% of FLINT's time with AVX-512 IFMA and 80–87% with AVX2. From 256K limbs upward, products run 4.5–5× faster than GMP.
- **Squaring:** skips the second forward transform per prime, running in ~69% of multiplication time (3.9 µs at 256 limbs, 16.4 µs at 1K, 29.7 ms at 1M on IFMA).
- **Convolutions:** scales prime count to the declared coefficient bound rather than full limb width, beating FLINT `fmpz_poly_mul` by 16–36% across 16-bit and 32-bit workloads.
- **Parallelism (`rayon`):** achieves 3.2–4.5× speedups on cache-resident shapes (16K–262K limbs) and 2.1–2.3× on DRAM-bandwidth-bound 1M–16M transforms across 8 cores.

*Setup: AMD Ryzen AI 7 350 (Zen 5 at 5.09 GHz), FLINT 3.6.0 and GMP 6.3.0 compiled with GCC 16. FLINT's `fft_small` module uses AVX2 on all x86 targets; the `AVX2` column builds `ntt_anafis` for `x86-64-v3` to compare identical vector widths.*

## Usage

```toml
[dependencies]
ntt_anafis = "0.1"
```

Limbs are native words (`usize`), ordered least-significant limb first. Multiplying `a` and `b` writes `a.len() + b.len()` limbs; squaring `a` (passing `&a, &a`) writes `2 * a.len()` limbs. `MulPlan::new` and `ConvPlan::new` require non-empty lengths (`>= 1`), whereas `MulWorkspace::mul` also accepts empty slices (writing zero). Fallible execution methods return `bool`: `false` rejects mismatched shapes, exceeded bounds, or short buffers while leaving `dst` untouched; `true` writes the exact output prefix and preserves any trailing limbs in `dst`.

| Type | Purpose | Storage model |
| :--- | :--- | :--- |
| `MulWorkspace` | Exact native-limb products and squares | Retains growing root tables and arenas across calls |
| `MulPlan` | Exact native-limb products and squares | Zero heap allocation in caller-supplied scratch |
| `ConvWorkspace` | Bounded unsigned or two's complement convolutions | Retains growing root tables and arenas across calls |
| `ConvPlan`, `Sign` | Bounded unsigned or two's complement convolutions | Zero heap allocation in caller-supplied scratch |
| `PrimeField`, `Residue` | 50-bit modular arithmetic, evaluation, and `F_p[x]` convolution | Copyable value types (`2^49 < p < 2^50`) |
| `CrtPair` | Two-prime Garner reconstruction | Signed `i128` lifting up to `~99` bits |

### Integer Products and Squares (`MulWorkspace`, `MulPlan`)

`MulWorkspace::mul` plans automatically whenever operand lengths change, retaining root tables and arenas that serve any shorter subsequent shape without reallocating (`prepare` optionally pre-warms storage ahead of hot loops). `MulPlan::mul` executes in caller-owned scratch with zero heap allocations, and passing `&a, &a` runs the single-spectrum square path:

```rust
use ntt_anafis::{MulPlan, MulWorkspace};

let (a, b) = (vec![42_usize; 1024], vec![7_usize; 1024]);
let mut dst = vec![0; a.len() + b.len()];

// Reusable workspace (auto-plans across varying shapes)
let mut workspace = MulWorkspace::new();
assert!(workspace.mul(&mut dst, &a, &b));

// Allocation-free scratch execution & single-spectrum squaring
let sqr_plan = MulPlan::new(a.len(), a.len()).expect("admitted shape");
let mut sqr_dst = vec![0; 2 * a.len()];
let mut scratch = vec![0; sqr_plan.sqr_scratch_len()];
assert!(sqr_plan.mul(&mut sqr_dst, &a, &a, &mut scratch));
```

### Bounded Convolutions (`ConvPlan`, `ConvWorkspace`, `Sign`)

`ConvPlan::new(len_a, len_b, max_a, max_b, sign)` selects the fewest primes covering `min(len_a, len_b) * max_a * max_b` (plus a sign bit for `Sign::Signed`). Each output coefficient occupies `plan.stride()` limbs. Passing the same slice twice runs a single forward transform per prime:

```rust
use ntt_anafis::{ConvPlan, Sign};

let (a, b) = ([1_usize, 2, 3], [4_usize, 5]);
let plan = ConvPlan::new(a.len(), b.len(), 3, 5, Sign::Unsigned).expect("admitted shape");
let mut dst = vec![0; plan.output_len()];
let mut scratch = vec![0; plan.scratch_len()];

assert!(plan.convolve(&mut dst, &a, &b, &mut scratch));
assert_eq!(dst, [4, 13, 22, 15]);

// Single-spectrum squaring in reduced scratch
let sqr_plan = ConvPlan::new(a.len(), a.len(), 3, 3, Sign::Unsigned).expect("admitted shape");
let mut sqr_dst = vec![0; sqr_plan.output_len()];
let mut sqr_scratch = vec![0; sqr_plan.sqr_scratch_len()];
assert!(sqr_plan.convolve(&mut sqr_dst, &a, &a, &mut sqr_scratch));
assert_eq!(sqr_dst, [1, 4, 10, 12, 9]);
```

### Modular Arithmetic, `F_p[x]` Convolution, and CRT (`PrimeField`, `CrtPair`)

```rust
use ntt_anafis::{CrtPair, PrimeField, Residue};

let mut catalog = PrimeField::catalog();
let (f0, f1) = (catalog.next().unwrap(), catalog.next().unwrap());

let (r0, r1) = (f0.reduce(-123_456), f1.reduce(-123_456));
let pair = CrtPair::new(f0, f1).unwrap();
assert_eq!(pair.combine(r0, r1), -123_456);

let poly = [f0.reduce(2), f0.reduce(3)];
let mut product = [Residue::ZERO; 3];
assert!(f0.convolve(&mut product, &poly, &poly));
assert_eq!(product, [f0.reduce(4), f0.reduce(12), f0.reduce(9)]);
```

## Architecture

- **Exact `binary64` residues:** residues are stored as integer-valued `f64`. Hardware FMA recovers exact modular products via error-free transformations (Ogita, Rump, and Oishi 2005; van der Hoeven, Lecerf, and Quintin 2016), with wrapping 64-bit integer or Dekker split fallbacks (Dekker 1971) on targets without FMA.
- **Eight 50-bit NTT primes:** every catalog prime lies in `(2^49, 2^50)` with two-adic root order at least `2^41`. Integer plans score prime prefixes by transform plus CRT work; convolutions pick the shortest prefix covering the output bound (1 prime below `2^49`, 2 primes below `2^99`).
- **Composite transform lengths (`2^k`, `3*2^k`, `5*2^k`, `7*2^k`):** a polynomial remainder tree splits `x^N - 1` alongside cyclic/negacyclic tail factors without requiring factors of 3, 5, or 7 in `p - 1`, avoiding 2× zero-padding jumps past powers of two.
- **Cache-blocked butterflies:** outer radix-8, radix-4, and fused radix-16 stages recurse into L1-resident 256-point subtrees (`2 KiB`) ending at register-scheduled 16-point leaves.
- **Spectrum-sharing splits:** unbalanced products partition the longer operand into blocks that reuse the shorter operand's forward spectrum across worker waves.
- **Vectorized CRT:** x86 reconstructs eight coefficients in parallel in radix `2^52` using AVX-512 IFMA or AVX2/AVX-512F FMA; other targets reconstruct in radix `2^64` with fast 1- and 2-prime paths.

Proofs of residue bounds, exact floating-point products, and admitted geometries live beside their implementations in [`src/arch/contract.rs`](src/arch/contract.rs), [`src/arch/scalar/product.rs`](src/arch/scalar/product.rs), and [`src/profile/planner.rs`](src/profile/planner.rs). See [AGENTS.md](AGENTS.md) for internal invariants.

## Supported Targets

| Architecture | Vector extensions | `f64` lanes | Dispatch (`std`) |
| :--- | :--- | ---: | :--- |
| `x86`, `x86_64` | AVX2 + FMA, AVX-512F, AVX-512 IFMA | 4, 8 | Runtime |
| `aarch64` | NEON | 2 | Compile time |
| `s390x` | Vector facility, Vector Enhancements 1 | 2 | Runtime |
| `loongarch64` | LSX, LASX | 2, 4 | Runtime |
| `powerpc64`, `powerpc64le` | VSX | 2 | Compile time |
| `riscv64` | `V` (`VLEN` 128, 256, 512) | 2, 4, 8 | Runtime |
| `wasm32` | `simd128` | 2 | Compile time |

All other targets fall back to portable scalar kernels. Without `std`, active target features select kernels at compile time. Requires **Rust 1.96** or newer.

## Cargo Features

- **`std`** *(default)*: enables runtime CPU feature detection and memoized kernel selection.
- **`rayon`**: enables work-stealing parallel transforms, packing, and CRT reconstruction inside the active Rayon pool.

## Benchmarks

Benchmark dependencies (`divan`, `gmp-mpfr-sys`, `rug`) are isolated in [`bench/`](bench/Cargo.toml):

```sh
cargo bench --manifest-path bench/Cargo.toml
```

To benchmark head-to-head against FLINT and GMP built for the host CPU under `$PREFIX`:

```sh
RUSTFLAGS="-C target-cpu=native" REFERENCE_PREFIX=$PREFIX \
    cargo bench --manifest-path bench/Cargo.toml --features reference --bench reference
```

## Citation

```bibtex
@software{ntt_anafis,
  author       = {Martins, Pedro},
  orcid        = {0009-0001-8170-2930},
  title        = {NTTAnaFis: Exact multi-prime number-theoretic transforms and native-limb multiplication in pure Rust},
  year         = {2026},
  url          = {https://github.com/CokieMiner/NTTAnaFis},
  version      = {0.1.0}
}
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
