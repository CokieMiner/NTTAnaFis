//! Profile catalog and selection for multi-modulus floating-point NTT.

use crate::arch::{COLUMN_ALIGN, Columns, MIN_TRANSFORM_LEN};

use super::{
    Cofactors, LIMB_BITS, MAX_PARTS, MAX_PRIMES, MAX_ROOT_ORDER, PARALLEL_MIN_WORK, PART_BITS,
    PrimePrefix, WORDS,
};

mod catalog;
mod planner;
mod split;

pub use catalog::{MAX_CHUNK_BITS, PROFILES, Profile};
pub use planner::{Geometry, Operand};
pub use split::Split;
