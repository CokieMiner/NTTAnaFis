//! Kernels as macros over a backend's load, store, arithmetic, and exact-product
//! operations; `schedule_backend!` instantiates all of them.
//!
//! The portable kernels and the backends of intrinsic functions use it. A target
//! whose guaranteed backend is block text does not compile it in production, and
//! `arch/tests` includes it to build the portable reference.

#[macro_use]
mod finish;
#[cfg(any(ntt_neon, ntt_zvector, ntt_vxe, ntt_simd128))]
#[macro_use]
mod leaf_pairs;
#[cfg(any(ntt_avx2, ntt_avx512))]
#[macro_use]
mod leaf_rows;
#[macro_use]
mod packing;
#[macro_use]
mod root;
#[macro_use]
mod stages;
#[macro_use]
mod tail;
#[cfg(any(ntt_avx2, ntt_avx512, ntt_neon, ntt_zvector, ntt_vxe))]
#[macro_use]
mod vector;
