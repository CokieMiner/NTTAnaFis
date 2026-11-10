//! Native-limb multiplication: plan admission, caller-owned scratch, and retained workspaces.
//!
//! Native multiplication packs binary digits below `chunk_bits`, so every
//! product limb is recovered from its residues modulo the selected primes.

use core::{num::NonZeroUsize, ptr::eq};

use core_anafis::{Budgeted, Executor, Limb};

use crate::{
    arch::Kernels,
    multiply::{Layout, Retained},
    profile::Geometry,
};

/// An admitted product of two operand lengths and the scratch it needs.
///
/// A plan sizes caller-owned scratch and multiplies (or squares when both slices
/// alias) in it through [`Self::mul`]. The same plan serves every call with
/// matching operand lengths.
///
/// # Examples
///
/// ```
/// use ntt_anafis::MulPlan;
///
/// let (a, b) = (vec![u32::MAX as usize; 64], vec![0x1234_5678_usize; 48]);
/// let mut dst = vec![0; a.len() + b.len()];
///
/// let plan = MulPlan::new(a.len(), b.len()).expect("admitted shape");
/// let mut scratch = vec![0; plan.scratch_len()];
/// assert!(plan.mul(&mut dst, &a, &b, &mut scratch));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulPlan {
    layout: Layout,
}

impl MulPlan {
    /// Plans positive operand lengths, rejecting zero lengths and unavailable
    /// or unaddressable geometry.
    ///
    /// Lengths count native limbs. Leading zero limbs are permitted, but an
    /// empty operand has no plan. Returns `None` when either length is zero,
    /// the coefficient geometry cannot be admitted, or the required buffers
    /// exceed the addressable range.
    ///
    /// The plan suits this CPU and the worker pool active when it is built.
    /// Candidates that reach the parallel work threshold weigh the CRT as one
    /// transform point, since primes split across workers; smaller shapes weigh
    /// it by the CPU's single-threaded CRT cost. An operand at least twice as
    /// long as the other may run in blocks sized for the pool. The plan stays
    /// exact in any other pool.
    #[must_use]
    pub fn new(len_a: usize, len_b: usize) -> Option<Self> {
        let workers = Budgeted::resolve(Executor::budget);
        Self::for_budget(len_a, len_b, workers)
    }

    /// Returns the multiplication scratch length in native limbs, including alignment padding.
    #[must_use]
    pub const fn scratch_len(&self) -> usize {
        self.layout.scratch_limbs(false)
    }

    /// Returns the square scratch length in native limbs, including alignment padding.
    ///
    /// Used when passing the same slice twice to [`Self::mul`] on an equal-length plan.
    #[must_use]
    pub const fn sqr_scratch_len(&self) -> usize {
        self.layout.scratch_limbs(true)
    }

    /// Writes `a*b` to the first `a.len()+b.len()` limbs using caller-owned scratch.
    ///
    /// The operand lengths must match this plan. Plans have positive lengths, so
    /// empty operands are rejected. Returns `false` if either length differs or
    /// the destination or scratch is too short; failure preserves `dst`.
    /// Success preserves its suffix. Passing the same slice as both operands
    /// runs a single forward transform per prime and needs only
    /// [`Self::sqr_scratch_len`] limbs. Root tables are regenerated in `scratch`
    /// on each call.
    #[must_use]
    pub fn mul(&self, dst: &mut [Limb], a: &[Limb], b: &[Limb], scratch: &mut [Limb]) -> bool {
        Budgeted::resolve(|executor| {
            if eq(a, b) {
                self.layout.run::<true, _>(dst, (a, a), scratch, executor)
            } else {
                self.layout.run::<false, _>(dst, (a, b), scratch, executor)
            }
        })
    }
}

/// Reusable native-limb multiplication workspace.
///
/// Retains transform root tables and coefficient arenas across calls. [`Self::mul`]
/// plans automatically whenever operand lengths change; tables serve every shorter
/// transform and grow only when a larger shape arrives. [`Self::prepare`] optionally
/// pre-sizes storage ahead of latency-sensitive loops.
///
/// # Examples
///
/// ```
/// use ntt_anafis::MulWorkspace;
///
/// let (a, b) = (vec![42_usize; 128], vec![7_usize; 128]);
/// let mut dst = vec![0; a.len() + b.len()];
///
/// let mut workspace = MulWorkspace::new();
/// assert!(workspace.mul(&mut dst, &a, &b));
/// ```
#[derive(Clone, Debug)]
pub struct MulWorkspace {
    plan: Option<MulPlan>,
    retained: Retained,
}

impl MulWorkspace {
    /// Creates empty reusable storage.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            plan: None,
            retained: Retained::new(),
        }
    }

    /// Pre-allocates transform tables and coefficient arenas for `plan` ahead of
    /// [`Self::mul`]. Optional: [`Self::mul`] plans and grows storage automatically
    /// when called without prior preparation or with new operand lengths.
    pub fn prepare(&mut self, plan: MulPlan) {
        self.retained.prepare(&plan.layout, false);
        self.plan = Some(plan);
    }

    /// Writes `a*b` to the first `a.len()+b.len()` limbs, planning automatically
    /// when operand lengths differ from the last call.
    ///
    /// Returns `false` for a short destination or unavailable plan, preserving
    /// `dst`. Success preserves the suffix. An empty operand writes zero to the
    /// `a.len()+b.len()` prefix. Passing the same slice as both operands runs a
    /// single forward transform per prime.
    #[must_use]
    pub fn mul(&mut self, dst: &mut [Limb], a: &[Limb], b: &[Limb]) -> bool {
        if a.is_empty() || b.is_empty() {
            let output = a
                .len()
                .checked_add(b.len())
                .and_then(|output_len| dst.get_mut(..output_len));
            return output.is_some_and(|limbs| {
                limbs.fill(0);
                true
            });
        }
        Budgeted::resolve(|executor| {
            if !self
                .plan
                .as_ref()
                .is_some_and(|plan| plan.layout.matches(a.len(), b.len()))
            {
                let Some(plan) = MulPlan::for_budget(a.len(), b.len(), executor.budget()) else {
                    return false;
                };
                self.plan = Some(plan);
            }
            let Some(plan) = self.plan.as_ref() else {
                return false;
            };
            if eq(a, b) {
                self.retained
                    .run::<true, _>(&plan.layout, dst, (a, a), executor)
            } else {
                self.retained
                    .run::<false, _>(&plan.layout, dst, (a, b), executor)
            }
        })
    }
}

impl Default for MulWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl MulPlan {
    fn for_budget(len_a: usize, len_b: usize, budget: NonZeroUsize) -> Option<Self> {
        let limbs = (NonZeroUsize::new(len_a)?, NonZeroUsize::new(len_b)?);
        let planned = Geometry::select(limbs.0, limbs.1, budget, Kernels::get().crt_cost)?;
        let layout = Layout::new(planned, (len_a, len_b), len_a.checked_add(len_b)?)?;
        Some(Self { layout })
    }
}
