//! Exact dense convolution of bounded nonnegative or two's complement
//! native-limb sequences.
//!
//! With input bounds `A` and `B` and `t = min(len_a, len_b)`, every result
//! coefficient is at most `C = t*A*B` in magnitude. The transform runs directly
//! on the coefficients modulo the fewest catalog primes whose capacity reaches
//! the bit length of `C`, plus a sign bit for signed coefficients, so the cost
//! follows the coefficient size. Each coefficient is written to its own block of
//! whole limbs, and blocks never carry into one another. A short operand costs
//! less by summing products directly, and a much longer operand by running in
//! pieces that share one spectrum.

use core::{num::NonZeroUsize, ptr::eq};

use core_anafis::{Budgeted, DoubleLimb, Executor, LIMB_BITS, Limb};

use crate::{
    arch::Kernels,
    multiply::{Layout, Retained},
    partition::PARALLEL_MIN_WORK,
    profile::Geometry,
};

/// Longest shorter operand summed directly for single-limb (`columns_1`) and
/// multi-limb (`columns_2`, `columns_3`) output blocks.
const SCHOOLBOOK_SINGLE_MAX_TERMS: usize = 24;
const SCHOOLBOOK_WIDE_MAX_TERMS: usize = 16;

/// Coefficient signedness of a [`ConvPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Sign {
    /// Nonnegative coefficients in `0..=max`, written as unsigned whole-limb blocks.
    Unsigned,
    /// Two's complement coefficients of magnitude `0..=max` (`max < 2^(LIMB_BITS-1)`),
    /// written as sign-extended whole-limb blocks.
    Signed,
}

/// Exact convolution plan for native-limb coefficient vectors, nonnegative or in
/// two's complement.
///
/// The plan admits positive operand lengths and caller-supplied bounds on the
/// magnitude of every input coefficient. It chooses the smallest whole-limb
/// block width that holds the bound of every convolution coefficient, with its
/// sign for [`Sign::Signed`]. A successful convolution writes its
/// `len_a + len_b - 1` coefficients to the first
/// [`output_len`](Self::output_len) limbs of the destination: coefficient `k`
/// occupies the [`stride`](Self::stride) limbs starting at `k * stride()`,
/// least-significant limb first, in two's complement when signed.
///
/// # Examples
///
/// ```
/// use ntt_anafis::{ConvPlan, Sign};
///
/// let (a, b) = ([1_usize, 2, 3], [4_usize, 5]);
/// let plan = ConvPlan::new(a.len(), b.len(), 3, 5, Sign::Unsigned).expect("admitted shape");
/// let mut dst = vec![0; plan.output_len()];
/// let mut scratch = vec![0; plan.scratch_len()];
///
/// assert!(plan.convolve(&mut dst, &a, &b, &mut scratch));
/// assert_eq!(dst, [4, 13, 22, 15]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvPlan {
    max_a: Limb,
    max_b: Limb,
    schoolbook: bool,
    layout: Layout,
}

impl ConvPlan {
    /// Plans an exact convolution of nonnegative ([`Sign::Unsigned`]) or two's
    /// complement ([`Sign::Signed`]) coefficient vectors.
    ///
    /// `max_a` and `max_b` must bound the magnitude of every coefficient in the
    /// corresponding operand; signed bounds lie below `2^(LIMB_BITS-1)`, because
    /// a signed coefficient and a signed result need a sign bit beyond their
    /// magnitude. Each result coefficient is written over its stride, in two's
    /// complement when signed. Returns `None` for an empty operand, an
    /// unaddressable shape, a transform order outside the prime catalog, or a
    /// wider signed bound.
    ///
    /// The plan suits the worker pool active when it is built: an operand at least
    /// twice as long as the other may run in blocks sized for the pool. It stays
    /// exact in any other pool.
    #[must_use]
    pub fn new(len_a: usize, len_b: usize, max_a: Limb, max_b: Limb, sign: Sign) -> Option<Self> {
        let signed = matches!(sign, Sign::Signed);
        let limbs = (NonZeroUsize::new(len_a)?, NonZeroUsize::new(len_b)?);
        let short = limbs.0.min(limbs.1);
        let sign_bit = usize::from(signed);
        let bound_bits = bound_bits(short, max_a, max_b)?.checked_add(sign_bit)?;
        let stride = bound_bits.div_ceil(LIMB_BITS).max(1);
        let max_schoolbook = if stride == 1 {
            SCHOOLBOOK_SINGLE_MAX_TERMS
        } else {
            SCHOOLBOOK_WIDE_MAX_TERMS
        };
        let schoolbook = short.get() <= max_schoolbook;
        let value_bits = |max: Limb| {
            usize::try_from(Limb::BITS.saturating_sub(max.leading_zeros()))
                .ok()?
                .checked_add(sign_bit)
                .and_then(NonZeroUsize::new)
                .or(Some(NonZeroUsize::MIN))
                .filter(|bits| bits.get() <= LIMB_BITS)
        };
        let (bits_a, bits_b) = (value_bits(max_a)?, value_bits(max_b)?);
        let stride_bits = stride.checked_mul(LIMB_BITS)?;
        let whole =
            Geometry::for_residues(limbs, (bits_a, bits_b), (bound_bits, stride_bits), signed)?;
        let planned = if schoolbook {
            whole
        } else {
            let budget = Budgeted::resolve(Executor::budget);
            let crt_cost = if budget.get() > 1
                && whole.prefix().count().saturating_mul(whole.conv_len()) >= PARALLEL_MIN_WORK
            {
                1
            } else {
                Kernels::get().crt_cost
            };
            whole.cheapest_blocks(limbs, (stride, budget), crt_cost, |block| {
                let bits = if len_a < len_b {
                    (bits_b, bits_a)
                } else {
                    (bits_a, bits_b)
                };
                Geometry::for_residues((block, short), bits, (bound_bits, stride_bits), signed)
            })
        };
        let output_len = len_a
            .checked_add(len_b)?
            .wrapping_sub(1)
            .checked_mul(stride)?;
        Some(Self {
            max_a,
            max_b,
            schoolbook,
            layout: Layout::new(planned, (len_a, len_b), output_len)?,
        })
    }

    /// Returns the limbs of one output coefficient, the distance between
    /// consecutive coefficients.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.layout.geometry().output_stride().get() >> LIMB_BITS.trailing_zeros()
    }

    /// Returns the limbs written to the destination, `(len_a + len_b - 1) * stride()`.
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.layout.output_len()
    }

    /// Returns the caller-owned scratch length in native limbs.
    ///
    /// A shape short enough to sum directly needs none.
    #[must_use]
    pub const fn scratch_len(&self) -> usize {
        if self.schoolbook {
            0
        } else {
            self.layout.scratch_limbs(false)
        }
    }

    /// Returns the caller-owned scratch length in native limbs when passing the
    /// same slice for both operands (`len_a == len_b`).
    #[must_use]
    pub const fn sqr_scratch_len(&self) -> usize {
        if self.schoolbook {
            0
        } else {
            self.layout.scratch_limbs(true)
        }
    }

    /// Writes the exact convolution using caller-owned scratch storage.
    ///
    /// Returns `false` when an operand length differs, an actual coefficient
    /// exceeds its admitted bound, the destination is shorter than
    /// [`Self::output_len`], or scratch is too short. Failure preserves
    /// `dst`. Success preserves any destination suffix. Passing the same slice
    /// as both operands runs one forward transform per prime and needs only
    /// [`Self::sqr_scratch_len`] scratch limbs.
    #[must_use]
    pub fn convolve(&self, dst: &mut [Limb], a: &[Limb], b: &[Limb], scratch: &mut [Limb]) -> bool {
        if !self.admits(a, b) {
            return false;
        }
        if self.schoolbook {
            return self.sum_columns(dst, a, b);
        }
        Budgeted::resolve(|executor| {
            if eq(a, b) {
                self.layout.run::<true, _>(dst, (a, a), scratch, executor)
            } else {
                self.layout.run::<false, _>(dst, (a, b), scratch, executor)
            }
        })
    }
}

/// Reusable storage for repeated exact convolutions.
///
/// The workspace retains a prepared plan, the root tables, and a coefficient
/// arena. Call [`Self::prepare`] once for an operand shape and coefficient
/// bound, then call [`Self::convolve`] for every matching pair. Root tables
/// serve every shorter transform and smaller prime prefix, so preparing a
/// smaller plan later regenerates nothing.
///
/// # Examples
///
/// ```
/// use ntt_anafis::{ConvPlan, ConvWorkspace, Sign};
///
/// let (a, b) = ([1_usize, 2, 3], [4_usize, 5]);
/// let plan = ConvPlan::new(a.len(), b.len(), 3, 5, Sign::Unsigned).expect("admitted shape");
/// let mut dst = vec![0; plan.output_len()];
///
/// let mut workspace = ConvWorkspace::new();
/// workspace.prepare(plan);
/// assert!(workspace.convolve(&mut dst, &a, &b));
/// assert_eq!(dst, [4, 13, 22, 15]);
/// ```
#[derive(Clone, Debug)]
pub struct ConvWorkspace {
    plan: Option<ConvPlan>,
    retained: Retained,
}

impl ConvWorkspace {
    /// Creates an empty workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            plan: None,
            retained: Retained::new(),
        }
    }

    /// Retains a plan and prepares its root tables and coefficient arena.
    ///
    /// A shape short enough to sum directly prepares nothing.
    pub fn prepare(&mut self, plan: ConvPlan) {
        if !plan.schoolbook {
            self.retained.prepare(&plan.layout, false);
        }
        self.plan = Some(plan);
    }

    /// Writes the exact convolution to `dst`.
    ///
    /// The destination and result layout match [`ConvPlan::convolve`]. Returns
    /// `false` when no plan has been prepared, an operand length differs, an
    /// actual coefficient exceeds its admitted bound, or the destination is
    /// shorter than the prepared plan's output. Failure preserves `dst`. Passing
    /// the same slice as both operands runs one forward transform per prime.
    #[must_use]
    pub fn convolve(&mut self, dst: &mut [Limb], a: &[Limb], b: &[Limb]) -> bool {
        let Some(plan) = self.plan.as_ref().filter(|plan| plan.admits(a, b)) else {
            return false;
        };
        if plan.schoolbook {
            return plan.sum_columns(dst, a, b);
        }
        let layout = &plan.layout;
        let retained = &mut self.retained;
        Budgeted::resolve(|executor| {
            if eq(a, b) {
                retained.run::<true, _>(layout, dst, (a, a), executor)
            } else {
                retained.run::<false, _>(layout, dst, (a, b), executor)
            }
        })
    }
}

impl Default for ConvWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl ConvPlan {
    /// Tests the operand lengths and the admitted coefficient bounds in a single
    /// branchless pass per distinct slice.
    fn admits(&self, a: &[Limb], b: &[Limb]) -> bool {
        if !self.layout.matches(a.len(), b.len()) {
            return false;
        }
        let signed = self.layout.geometry().sign_bit().is_some();
        let within = |values: &[Limb], max: Limb| {
            if signed {
                values.iter().fold(0, |peak, &value| {
                    peak.max(value.cast_signed().unsigned_abs())
                }) <= max
            } else {
                max == Limb::MAX || values.iter().copied().fold(0, Limb::max) <= max
            }
        };
        if eq(a, b) {
            within(a, self.max_a.min(self.max_b))
        } else {
            within(a, self.max_a) && within(b, self.max_b)
        }
    }

    /// Writes the convolution by direct summation, or returns `false` for a
    /// short destination.
    fn sum_columns(&self, dst: &mut [Limb], a: &[Limb], b: &[Limb]) -> bool {
        let Some(output) = dst.get_mut(..self.output_len()) else {
            return false;
        };
        match (self.stride(), self.layout.geometry().sign_bit().is_some()) {
            (1, _) => columns_1(output, a, b),
            (2, false) => columns_2::<false>(output, a, b),
            (2, true) => columns_2::<true>(output, a, b),
            (_, false) => columns_3::<false>(output, a, b),
            (_, true) => columns_3::<true>(output, a, b),
        }
        true
    }
}

/// Returns the bit length of `terms*max_a*max_b`.
fn bound_bits(terms: NonZeroUsize, max_a: Limb, max_b: Limb) -> Option<usize> {
    let product = u128::try_from(max_a)
        .ok()?
        .checked_mul(u128::try_from(max_b).ok()?)?;
    let bits = match product.checked_mul(u128::try_from(terms.get()).ok()?) {
        Some(bound) => u128::BITS.checked_sub(bound.leading_zeros())?,
        None => u128::BITS
            .checked_sub(product.leading_zeros())?
            .checked_add(usize::BITS.checked_sub(terms.get().saturating_sub(1).leading_zeros())?)?,
    };
    usize::try_from(bits).ok()
}

/// Sums single-limb products directly into `output`, iterating the shorter
/// operand outer and unit-stride windows of the longer operand inner.
fn columns_1(output: &mut [Limb], a: &[Limb], b: &[Limb]) {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    output.fill(0);
    for (shift, &factor) in short.iter().enumerate() {
        if factor == 0 {
            continue;
        }
        if let Some(window) = output.get_mut(shift..shift.saturating_add(long.len())) {
            for (slot, &value) in window.iter_mut().zip(long) {
                *slot = slot.wrapping_add(value.wrapping_mul(factor));
            }
        }
    }
}

/// Sums two-limb products directly into `output`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Limb products widen exactly into DoubleLimb; each output limb takes its own half of the sum"
)]
fn columns_2<const SIGNED: bool>(output: &mut [Limb], a: &[Limb], b: &[Limb]) {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let half: DoubleLimb = 1 << (LIMB_BITS - 1);
    let widen = |value: Limb| {
        if SIGNED {
            ((value as DoubleLimb) ^ half).wrapping_sub(half)
        } else {
            value as DoubleLimb
        }
    };
    output.fill(0);
    let chunks = output.as_chunks_mut::<2>().0;
    for (shift, &factor) in short.iter().enumerate() {
        if factor == 0 {
            continue;
        }
        let wide_factor = widen(factor);
        if let Some(window) = chunks.get_mut(shift..shift.saturating_add(long.len())) {
            for (block, &value) in window.iter_mut().zip(long) {
                let [low, high] = *block;
                let cur = (low as DoubleLimb) | ((high as DoubleLimb) << LIMB_BITS);
                let sum = cur.wrapping_add(widen(value).wrapping_mul(wide_factor));
                *block = [sum as Limb, (sum >> LIMB_BITS) as Limb];
            }
        }
    }
}

/// Sums three-limb products directly into `output`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Limb products widen exactly into DoubleLimb; each output limb takes its own part of the sum"
)]
fn columns_3<const SIGNED: bool>(output: &mut [Limb], a: &[Limb], b: &[Limb]) {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let half: DoubleLimb = 1 << (LIMB_BITS - 1);
    let widen = |value: Limb| {
        if SIGNED {
            ((value as DoubleLimb) ^ half).wrapping_sub(half)
        } else {
            value as DoubleLimb
        }
    };
    output.fill(0);
    let chunks = output.as_chunks_mut::<3>().0;
    for (shift, &factor) in short.iter().enumerate() {
        if factor == 0 {
            continue;
        }
        let wide_factor = widen(factor);
        if let Some(window) = chunks.get_mut(shift..shift.saturating_add(long.len())) {
            for (block, &value) in window.iter_mut().zip(long) {
                let [low, mid, top] = *block;
                let product = widen(value).wrapping_mul(wide_factor);
                let cur = (low as DoubleLimb) | ((mid as DoubleLimb) << LIMB_BITS);
                let (sum, carry) = cur.overflowing_add(product);
                let mut high = top.wrapping_add(Limb::from(carry));
                if SIGNED {
                    high = high.wrapping_sub((product >> (DoubleLimb::BITS - 1)) as Limb);
                }
                *block = [sum as Limb, (sum >> LIMB_BITS) as Limb, high];
            }
        }
    }
}
