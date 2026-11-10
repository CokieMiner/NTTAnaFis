//! Exact multi-prime number-theoretic transforms for native-limb multiplication.
//!
//! Operands and results are slices of native unsigned words ([`usize`]) stored
//! least-significant limb first. A planned product is exact and occupies exactly
//! `a.len() + b.len()` limbs; a square occupies exactly `2 * a.len()` limbs.
//!
//! # Execution models
//!
//! * [`MulPlan`] proves the transform geometry and sizes caller-owned scratch.
//!   [`MulPlan::mul`] executes without retained state; root tables are regenerated
//!   in the scratch buffer on every call.
//! * [`MulWorkspace`] retains transform tables and coefficient arenas across
//!   calls, planning automatically whenever operand lengths change. Its tables
//!   serve every shorter transform and grow only when a longer shape arrives.
//! * [`ConvPlan`], [`ConvWorkspace`], and [`Sign`] compute exact dense convolutions
//!   of nonnegative or two's complement coefficient vectors, using the fewest primes
//!   that hold the caller's coefficient bound. Each result coefficient occupies a
//!   whole number of native limbs, so coefficient blocks never carry into one
//!   another. A short operand is summed directly and needs no scratch.
//!
//! Every model rejects unsupported shapes and short buffers with `false` and
//! leaves the destination unchanged on failure. Success writes only the output
//! prefix, preserving any additional destination limbs. Passing the same slice
//! as both operands runs a single forward transform per prime.
//!
//! # Modular arithmetic and Chinese remaindering
//!
//! * [`PrimeField`] exposes 50-bit prime-field arithmetic (`2^49 < p < 2^50`),
//!   Horner evaluation, and NTT-backed polynomial convolution ([`PrimeField::convolve`]).
//! * [`Residue`] represents canonical integers in `0..p`.
//! * [`CrtPair`] reconstructs signed 128-bit integers from two distinct prime fields
//!   using Garner's algorithm.
//!
//! # Planning
//!
//! [`MulPlan::new`] and [`ConvPlan::new`] validate positive operand lengths (`>= 1`)
//! and return `None` when a shape exceeds prime-catalog capacity or addressable
//! buffer geometry. [`MulWorkspace::mul`] additionally accepts empty slices and
//! writes zero.
//!
//! # Examples
//!
//! Caller-owned scratch multiplication and squaring:
//!
//! ```
//! use ntt_anafis::MulPlan;
//!
//! let a: Vec<usize> = vec![0xFFFF_FFFF; 64];
//! let b: Vec<usize> = vec![0x1234_5678; 48];
//! let mut dst = vec![0usize; a.len() + b.len()];
//!
//! let plan = MulPlan::new(a.len(), b.len()).expect("admitted shape");
//! let mut scratch = vec![0usize; plan.scratch_len()];
//! assert!(plan.mul(&mut dst, &a, &b, &mut scratch));
//!
//! let sqr_plan = MulPlan::new(a.len(), a.len()).expect("admitted shape");
//! let mut sqr_dst = vec![0usize; 2 * a.len()];
//! let mut sqr_scratch = vec![0usize; sqr_plan.sqr_scratch_len()];
//! assert!(sqr_plan.mul(&mut sqr_dst, &a, &a, &mut sqr_scratch));
//! ```
//!
//! Retained workspace for repeated or varying shapes:
//!
//! ```
//! use ntt_anafis::MulWorkspace;
//!
//! let a: Vec<usize> = vec![42; 128];
//! let b: Vec<usize> = vec![7; 128];
//! let mut dst = vec![0usize; a.len() + b.len()];
//!
//! let mut workspace = MulWorkspace::new();
//! assert!(workspace.mul(&mut dst, &a, &b));
//! ```
//!
//! Exact dense convolution:
//!
//! ```
//! use ntt_anafis::{ConvPlan, Sign};
//!
//! let a: Vec<usize> = vec![1, 2, 3];
//! let b: Vec<usize> = vec![4, 5];
//! let plan = ConvPlan::new(a.len(), b.len(), 3, 5, Sign::Unsigned).expect("admitted shape");
//! let mut dst = vec![0usize; plan.output_len()];
//! let mut scratch = vec![0usize; plan.scratch_len()];
//!
//! assert!(plan.convolve(&mut dst, &a, &b, &mut scratch));
//! assert_eq!(dst, [4, 13, 22, 15]);
//! ```
//!
//! Modular arithmetic, polynomial convolution, and Chinese remaindering:
//!
//! ```
//! use ntt_anafis::{CrtPair, PrimeField, Residue};
//!
//! let mut catalog = PrimeField::catalog();
//! let f1 = catalog.next().expect("catalog prime");
//! let f2 = catalog.next().expect("catalog prime");
//!
//! let r1 = f1.reduce(12345);
//! let r2 = f2.reduce(12345);
//! let pair = CrtPair::new(f1, f2).expect("distinct catalog primes");
//! assert_eq!(pair.combine(r1, r2), 12345);
//!
//! let p = [f1.reduce(2), f1.reduce(3)];
//! let mut prod = [Residue::ZERO; 3];
//! assert!(f1.convolve(&mut prod, &p, &p));
//! assert_eq!(prod, [f1.reduce(4), f1.reduce(12), f1.reduce(9)]);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod arch;
mod convolve;
mod field;
mod limb;
mod multiply;
mod partition;
mod plan;
mod profile;
mod transform;

pub(crate) use core_anafis::{Budgeted, DoubleLimb, Executor, LIMB_BITS, Limb, Sequential};
pub(crate) use field::{
    FloatField, MAX_PRIMES, MAX_ROOT_ORDER, MODULUS_BITS, PRIME_CATALOG, Prime, PrimePrefix,
};
pub(crate) use limb::{
    CRT_LANES, Cofactors, DigitTile, MAX_PARTS, PACKING_DATA, PACKING_TILE, PART_BITS, Packing,
    WORDS,
};
pub(crate) use partition::{PARALLEL_MIN_WORK, Partition};
pub(crate) use profile::{Geometry, Operand, Split};

// Stable public surface
pub use convolve::{ConvPlan, ConvWorkspace, Sign};
pub use field::{CrtPair, PrimeField, Residue};
pub use plan::{MulPlan, MulWorkspace};

#[cfg(test)]
mod tests;
