//! Profile catalog and selection for multi-modulus floating-point NTT.

mod catalog;
mod planner;
mod split;

pub use catalog::{MAX_CHUNK_BITS, PROFILES, Profile};
pub use planner::{Geometry, Operand};
pub use split::Split;
