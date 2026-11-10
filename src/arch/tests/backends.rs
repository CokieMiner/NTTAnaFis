extern crate std;

use core::ptr::fn_addr_eq;
#[cfg(all(ntt_lsx, feature = "std"))]
use std::arch::is_loongarch_feature_detected;
#[cfg(all(ntt_zvector, feature = "std"))]
use std::arch::is_s390x_feature_detected;
#[cfg(all(ntt_avx2, feature = "std"))]
use std::is_x86_feature_detected;

use alloc::{vec, vec::Vec};

use crate::arch::Kernels;

pub fn admitted() -> Vec<Kernels> {
    let mut backends = vec![Kernels::SCALAR];
    let mut push = |candidate: Kernels| {
        if !backends.iter().any(|existing| {
            fn_addr_eq(existing.dif16, candidate.dif16) && existing.crt_cost == candidate.crt_cost
        }) {
            backends.push(candidate);
        }
    };
    if !cfg!(miri) {
        push(*Kernels::get());
    }
    #[cfg(all(ntt_avx2, feature = "std"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        use crate::arch::backend::Avx2;

        push(Avx2::KERNELS);
    }
    #[cfg(all(ntt_lsx, feature = "std"))]
    if is_loongarch_feature_detected!("lsx") {
        use crate::arch::backend::Lsx;

        push(Lsx::KERNELS);
    }
    #[cfg(all(ntt_zvector, feature = "std"))]
    if is_s390x_feature_detected!("vector") {
        use crate::arch::backend::Zvector;

        push(Zvector::KERNELS);
    }
    #[cfg(all(ntt_runtime_selection, target_arch = "riscv64"))]
    if let Some(bytes) = crate::arch::backend::Rvv128::register_bytes() {
        use crate::arch::backend::{Rvv128, Rvv256, Rvv512};

        push(Rvv128::KERNELS);
        if bytes >= 32 {
            push(Rvv256::KERNELS);
        }
        if bytes >= 64 {
            push(Rvv512::KERNELS);
        }
    }
    backends
}
