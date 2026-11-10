//! Dense univariate polynomial convolution in `F_p[x]`.
//!
//! Short operands sum directly with Shoup's precomputed quotient. Longer
//! operands over a catalog prime run a single-prime NTT directly in `F_p`.
//! Arbitrary primes in `(2^49, 2^50)` evaluate the exact integer convolution
//! modulo the first three catalog primes (`p_0*p_1*p_2 > 3*2^146`, exceeding
//! `min(len_a, len_b)*(p-1)^2 < 2^141` for every admitted transform length) and
//! reduce the three-prime Garner sum modulo `p`.

#![expect(
    unsafe_code,
    reason = "Admitted single-prime geometry bounds spectrum slices, twiddle tables, and canonical residue outputs"
)]

use core::{mem::size_of, num::NonZeroUsize, ptr::eq, slice::from_ref};

use alloc::{vec, vec::Vec};

use core_anafis::{Budgeted, Executor, LIMB_BITS, Sequential};

use crate::{
    arch::Kernels,
    multiply::{PARALLEL_PRODUCT_FUSION_MIN_LEN, PRODUCT_FUSION_MIN_LEN},
    partition::PARALLEL_MIN_WORK,
    profile::Geometry,
    transform::{Normalization, PARALLEL_MIN_LEN, Transform, Twiddles},
};

use super::{PRIME_CATALOG, Prime, PrimeField, Residue, Shoup};

/// Longest shorter operand summed directly in `F_p[x]` without allocating NTT
/// buffers.
const MODULAR_SCHOOLBOOK_MAX_TERMS: usize = 32;

/// Reusable single-prime NTT buffers for one or three modular convolutions.
struct NttBuffers {
    left: Vec<f64>,
    right: Vec<f64>,
    forward: Vec<f64>,
    inverse: Vec<f64>,
}

/// Immutable parameters of one single-prime NTT evaluation.
struct NttJob<'job> {
    geometry: &'job Geometry,
    prime: &'job Prime,
    kernels: &'job Kernels,
    square: bool,
}

impl PrimeField {
    /// Writes the polynomial product `a * b` in `F_p[x]` (ascending degree) to
    /// the first `a.len() + b.len() - 1` elements of `dst`, or writes nothing
    /// when either operand is empty.
    ///
    /// Returns `false` when `dst` is shorter than `a.len() + b.len() - 1` or
    /// the transform geometry is unaddressable, leaving `dst` untouched.
    /// Success preserves any trailing elements of `dst`. Passing the same slice
    /// as both operands runs a single forward transform per active prime.
    #[must_use]
    pub fn convolve(self, dst: &mut [Residue], a: &[Residue], b: &[Residue]) -> bool {
        if a.is_empty() || b.is_empty() {
            return true;
        }
        let Some(conv_len) = a.len().checked_add(b.len()).and_then(|n| n.checked_sub(1)) else {
            return false;
        };
        let Some(out) = dst.get_mut(..conv_len) else {
            return false;
        };
        if a.len().min(b.len()) <= MODULAR_SCHOOLBOOK_MAX_TERMS {
            self.convolve_schoolbook(out, a, b);
            return true;
        }
        let (Some(len_a), Some(len_b)) = (NonZeroUsize::new(a.len()), NonZeroUsize::new(b.len()))
        else {
            return false;
        };
        let Some(geometry) = Geometry::for_residues(
            (len_a, len_b),
            (NonZeroUsize::MIN, NonZeroUsize::MIN),
            (1, LIMB_BITS),
            false,
        ) else {
            return false;
        };
        let square = eq(a, b);
        if let Some(prime) = PRIME_CATALOG
            .iter()
            .find(|prime| prime.modulus() == self.modulus())
        {
            return self.convolve_catalog(out, (a, b), square, &geometry, prime);
        }
        self.convolve_arbitrary(out, (a, b), square, &geometry)
    }

    fn convolve_schoolbook(self, out: &mut [Residue], a: &[Residue], b: &[Residue]) {
        let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        out.fill(Residue::ZERO);
        for (shift, &factor) in short.iter().enumerate() {
            if factor == Residue::ZERO {
                continue;
            }
            let Some(window) = out.get_mut(shift..) else {
                break;
            };
            if factor == Residue::ONE {
                for (slot, &term) in window.iter_mut().zip(long) {
                    *slot = self.add(*slot, term);
                }
            } else {
                let shoup = Shoup::new(self, factor);
                for (slot, &term) in window.iter_mut().zip(long) {
                    *slot = self.add(*slot, shoup.mul(term));
                }
            }
        }
    }

    fn convolve_arbitrary(
        self,
        out: &mut [Residue],
        (a, b): (&[Residue], &[Residue]),
        square: bool,
        geometry: &Geometry,
    ) -> bool {
        let conv_len = out.len();
        if conv_len
            .checked_mul(size_of::<u64>())
            .is_none_or(|bytes| bytes > isize::MAX.cast_unsigned())
        {
            return false;
        }
        let Some(mut buffers) = ntt_buffers(geometry, square) else {
            return false;
        };
        let [p0, p1, p2, ..] = PRIME_CATALOG else {
            return false;
        };
        let mut cat = Self::catalog();
        let (Some(f0), Some(f1), Some(f2)) = (cat.next(), cat.next(), cat.next()) else {
            return false;
        };
        let (m0, m1, m2, mp) = (f0.modulus(), f1.modulus(), f2.modulus(), self.modulus());
        let (Some(inv_p0_p1), Some(p01_inv_p2)) = (
            f1.inv(f1.reduce_u64(m0)),
            f2.inv(f2.mul(f2.reduce_u64(m0), f2.reduce_u64(m1))),
        ) else {
            return false;
        };
        let mut r0 = vec![0_u64; conv_len];
        let mut r1 = vec![0_u64; conv_len];
        let mut r2 = vec![0_u64; conv_len];
        let kernels = Kernels::get();
        Budgeted::resolve(|executor| {
            let run = |prime: &Prime, target: &mut [u64], bufs: &mut NttBuffers| {
                let job = NttJob {
                    geometry,
                    prime,
                    kernels,
                    square,
                };
                if executor.budget().get() > 1 && conv_len.saturating_mul(3) >= PARALLEL_MIN_WORK {
                    executor.on_workers(|| eval_prime_ntt(target, (a, b), &job, executor, bufs));
                } else {
                    eval_prime_ntt(target, (a, b), &job, &Sequential::new(), bufs);
                }
            };
            run(p0, &mut r0, &mut buffers);
            run(p1, &mut r1, &mut buffers);
            run(p2, &mut r2, &mut buffers);
        });
        let shoup_1 = Shoup::new(f1, inv_p0_p1);
        let shoup_p0_p2 = Shoup::new(f2, f2.reduce_u64(m0));
        let shoup_2 = Shoup::new(f2, p01_inv_p2);
        let r_p0 = self.reduce_u64(m0);
        let shoup_rp0 = Shoup::new(self, r_p0);
        let shoup_rp01 = Shoup::new(self, self.mul(r_p0, self.reduce_u64(m1)));
        // Every modulus lies in (2^49, 2^50), so reducing a canonical residue of
        // one prime modulo another is a single conditional subtraction.
        let mod_in = |field: Self, val: u64, m: u64| {
            field
                .residue(val.min(val.wrapping_sub(m)))
                .unwrap_or(Residue::ZERO)
        };
        for (((slot, &c0), &c1), &c2) in out.iter_mut().zip(&r0).zip(&r1).zip(&r2) {
            let r1_res = f1.residue(c1).unwrap_or(Residue::ZERO);
            let r2_res = f2.residue(c2).unwrap_or(Residue::ZERO);
            let v1 = shoup_1.mul(f1.sub(r1_res, mod_in(f1, c0, m1)));
            let low_p2 = f2.add(
                mod_in(f2, c0, m2),
                shoup_p0_p2.mul(mod_in(f2, v1.get(), m2)),
            );
            let v2 = shoup_2.mul(f2.sub(r2_res, low_p2));
            let term1 = shoup_rp0.mul(mod_in(self, v1.get(), mp));
            let term2 = shoup_rp01.mul(mod_in(self, v2.get(), mp));
            *slot = self.add(mod_in(self, c0, mp), self.add(term1, term2));
        }
        true
    }

    fn convolve_catalog(
        self,
        out: &mut [Residue],
        (a, b): (&[Residue], &[Residue]),
        square: bool,
        geometry: &Geometry,
        prime: &Prime,
    ) -> bool {
        let Some(mut buffers) = ntt_buffers(geometry, square) else {
            return false;
        };
        let job = NttJob {
            geometry,
            prime,
            kernels: Kernels::get(),
            square,
        };
        let conv_len = out.len();
        Budgeted::resolve(|executor| {
            if executor.budget().get() > 1 && conv_len >= PARALLEL_MIN_WORK {
                executor.on_workers(|| {
                    eval_prime_into_residues(self, out, (a, b), &job, executor, &mut buffers);
                });
            } else {
                eval_prime_into_residues(self, out, (a, b), &job, &Sequential::new(), &mut buffers);
            }
        });
        true
    }
}

fn ntt_buffers(geometry: &Geometry, square: bool) -> Option<NttBuffers> {
    let transform_len = geometry.transform_len().get();
    let table_len = geometry.table_len().get();
    let max_bytes = isize::MAX.cast_unsigned();
    if transform_len
        .checked_mul(size_of::<f64>())
        .is_none_or(|b| b > max_bytes)
        || table_len
            .checked_mul(size_of::<f64>())
            .is_none_or(|b| b > max_bytes)
    {
        return None;
    }
    Some(NttBuffers {
        left: vec![0.0; transform_len],
        right: if square {
            Vec::new()
        } else {
            vec![0.0; transform_len]
        },
        forward: vec![0.0; table_len],
        inverse: vec![0.0; table_len],
    })
}

fn eval_prime_into_residues<E: Executor>(
    field: PrimeField,
    out: &mut [Residue],
    operands: (&[Residue], &[Residue]),
    job: &NttJob<'_>,
    executor: &E,
    buffers: &mut NttBuffers,
) {
    eval_prime_core(operands, job, executor, buffers);
    for (slot, &bits) in out.iter_mut().zip(&buffers.left) {
        *slot = field.residue(bits.to_bits()).unwrap_or(Residue::ZERO);
    }
}

fn eval_prime_ntt<E: Executor>(
    out: &mut [u64],
    operands: (&[Residue], &[Residue]),
    job: &NttJob<'_>,
    executor: &E,
    buffers: &mut NttBuffers,
) {
    eval_prime_core(operands, job, executor, buffers);
    for (slot, &bits) in out.iter_mut().zip(&buffers.left) {
        *slot = bits.to_bits();
    }
}

fn eval_prime_core<E: Executor>(
    (a, b): (&[Residue], &[Residue]),
    job: &NttJob<'_>,
    executor: &E,
    buffers: &mut NttBuffers,
) {
    let (geometry, prime, kernels, square) = (job.geometry, job.prime, job.kernels, job.square);
    let modulus = prime.modulus();
    let cyclic_len = geometry.cyclic_len();
    let (left_cols, right_cols) = (geometry.left().columns, geometry.right().columns);
    pack_residues(&mut buffers.left, a, left_cols, modulus);
    if !square {
        pack_residues(&mut buffers.right, b, right_cols, modulus);
    }
    let budget = executor.budget();
    // SAFETY: `buffers.forward` and `buffers.inverse` each hold `table_len`
    // floats, and `Geometry::for_residues` validated `log2(2*table_len) <= MAX_ROOT_ORDER`.
    unsafe {
        Twiddles::prepare(
            &mut buffers.forward,
            &mut buffers.inverse,
            geometry.table_len(),
            from_ref(prime),
            kernels,
            executor,
        );
    }
    let transform = Transform::new(prime, kernels, executor, false);
    if !square && budget.get() > 1 && geometry.transform_len().get() >= PARALLEL_MIN_LEN {
        // SAFETY: `budget > 1` guarantees `0 < left_workers < budget`.
        let (left_workers, right_workers) = unsafe {
            let half = budget.get() >> 1;
            (
                NonZeroUsize::new_unchecked(half),
                NonZeroUsize::new_unchecked(budget.get().unchecked_sub(half)),
            )
        };
        let (left_buf, right_buf, fwd) = (&mut buffers.left, &mut buffers.right, &buffers.forward);
        executor.join(
            // SAFETY: `left_buf` holds `transform_len` floats with canonical
            // prefix `left_cols <= cyclic_len`, and `fwd` covers `table_len`.
            || unsafe {
                transform.forward_row(left_buf, fwd, (cyclic_len, left_cols), left_workers);
            },
            // SAFETY: `right_buf` holds `transform_len` floats with canonical
            // prefix `right_cols <= cyclic_len`, disjoint from `left_buf`.
            || unsafe {
                transform.forward_row(right_buf, fwd, (cyclic_len, right_cols), right_workers);
            },
        );
    } else {
        // SAFETY: `buffers.left` (and `buffers.right` when `!square`) hold
        // `transform_len` floats packed below `p` up to their column counts.
        unsafe {
            let fwd = &buffers.forward;
            transform.forward_row(&mut buffers.left, fwd, (cyclic_len, left_cols), budget);
            if !square {
                let one = NonZeroUsize::MIN;
                transform.forward_row(&mut buffers.right, fwd, (cyclic_len, right_cols), one);
            }
        }
    }
    let shift = cyclic_len.trailing_zeros();
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "N^-1 mod p lies in 0..p < 2^50, which binary64 represents without rounding"
    )]
    // SAFETY: `cyclic_len` is a power of two dividing `p - 1`.
    let factor =
        unsafe { modulus.unchecked_sub(modulus.unchecked_sub(1).unchecked_shr(shift)) as f64 };
    let norm = Normalization::new(geometry.output_columns(), factor, prime);
    let min_fusion = if budget.get() > 1 {
        PARALLEL_PRODUCT_FUSION_MIN_LEN
    } else {
        PRODUCT_FUSION_MIN_LEN
    };
    let inv_roots = (&buffers.inverse[..], cyclic_len);
    // SAFETY: forward stages left complete spectra below `3*p/2` in `buffers.left`
    // (and disjoint `buffers.right` when `!square`), `buffers.inverse` covers
    // `table_len`, and `output_columns` fits `transform_len`.
    unsafe {
        if geometry.transform_len().get() >= min_fusion {
            let pair = (&mut buffers.left[..], &buffers.right[..]);
            if square {
                transform.finish_row::<true, true>((pair.0, &[]), inv_roots, norm, budget);
            } else {
                transform.finish_row::<true, false>(pair, inv_roots, norm, budget);
            }
        } else {
            let pointwise = if square {
                kernels.square
            } else {
                kernels.multiply
            };
            pointwise(
                buffers.left.as_mut_ptr(),
                buffers.right.as_ptr(),
                geometry.row_columns(),
                prime.float_field(),
            );
            transform.finish_row::<false, false>((&mut buffers.left, &[]), inv_roots, norm, budget);
        }
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "Canonical residues below 2^50 convert to binary64 exactly"
)]
fn pack_residues(target: &mut [f64], source: &[Residue], columns: usize, modulus: u64) {
    for (slot, &residue) in target.iter_mut().zip(source) {
        let raw = residue.get();
        let canonical = raw.min(raw.wrapping_sub(modulus));
        *slot = canonical as f64;
    }
    if let Some(padding) = target.get_mut(source.len()..columns) {
        padding.fill(0.0);
    }
}
