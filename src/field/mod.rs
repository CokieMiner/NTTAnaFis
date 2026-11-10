//! Prime fields: the transform's prime catalog and public modular arithmetic.

use super::{Budgeted, Executor, Geometry, LIMB_BITS, PARALLEL_MIN_WORK, Sequential};

mod catalog;
mod convolve;
mod prime_field;

pub use catalog::{
    FloatField, MAX_MODULUS, MAX_PRIMES, MAX_ROOT_ORDER, MIN_MODULUS, MODULUS_BITS, PRIME_CATALOG,
    Prime, PrimePrefix, WITNESSES,
};
pub use prime_field::{CrtPair, PrimeField, Residue, Shoup};

#[cfg(test)]
mod tests;
