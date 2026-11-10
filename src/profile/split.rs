//! Block-splitting policies for unbalanced operands sharing one spectrum.

use core::num::NonZeroUsize;

use core_anafis::LIMB_BITS;

use super::Geometry;

/// Least spectrum floats of a block per task that shares one prime's row, under
/// several workers. Each phase of a block ends with its slowest task, so shorter
/// blocks leave workers waiting. Measured: six primes at two tasks per prime need
/// rows of 4096 points, and one prime at eight tasks needs 98304.
const BLOCK_SHARE_FLOATS: usize = 12_288;

/// Split of the longer operand into blocks that share one spectrum of the shorter.
///
/// The result is the sum of the products of each block with the shorter operand,
/// each added at the offset of its block. A geometry with a split describes one
/// block, whose left operand is the block and whose right operand is the shorter
/// operand. A split has at least two blocks.
///
/// The first block forms the spectra of the shorter operand. The blocks after it
/// run in up to `slots` runs of consecutive blocks at once, each run with its own
/// left spectra. A run that ends before the output does keeps the high limbs of
/// its last window, `step_limbs + overlap_limbs` long, until the next run is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Split {
    /// Limbs of the longer operand in each block, at least the shorter length.
    pub block_limbs: usize,
    /// Blocks of the longer operand, at least two; the last may be shorter.
    pub blocks: NonZeroUsize,
    /// Output limbs between the windows of consecutive blocks.
    pub step_limbs: usize,
    /// Output limbs that consecutive windows share.
    pub overlap_limbs: usize,
    /// Whether the right operand of the operation is the longer one.
    pub swapped: bool,
    /// Runs of blocks that may run at once, each with one left spectrum per prime.
    pub slots: NonZeroUsize,
    /// Floats of the right spectra and of every slot's left spectra.
    pub arena_floats: usize,
    /// Limbs of the first block's overlap, one overlap per slot, and a window
    /// per slot but the last.
    pub kept_limbs: usize,
}

impl Split {
    /// Selects the cheapest block split and its per-block [`Geometry`], or returns
    /// `None` when the unsplit geometry is cheaper or no split is admissible.
    #[must_use]
    pub fn choose(
        whole: &Geometry,
        (len_a, len_b): (NonZeroUsize, NonZeroUsize),
        (output_scale, workers): (usize, NonZeroUsize),
        crt_cost: u8,
        plan_block: impl Fn(NonZeroUsize) -> Option<Geometry>,
    ) -> Option<(Self, Geometry)> {
        let short = len_a.min(len_b);
        let long = len_a.max(len_b);
        let (block, block_limbs, slots) =
            search_blocks(whole, long, short, (crt_cost, workers), plan_block)?;
        let step_limbs = block_limbs.get().checked_mul(output_scale)?;
        let overlap_limbs = short.get().checked_mul(output_scale)?;
        let window = step_limbs.checked_add(overlap_limbs)?;
        let spectra = slots.get().checked_add(1)?;
        Some((
            Self {
                block_limbs: block_limbs.get(),
                blocks: long.div_ceil(block_limbs),
                step_limbs,
                overlap_limbs,
                swapped: len_a < len_b,
                slots,
                arena_floats: block.arena_floats(true).checked_mul(spectra)?,
                kept_limbs: overlap_limbs
                    .checked_mul(spectra)?
                    .checked_add(window.checked_mul(slots.get().checked_sub(1)?)?)?,
            },
            block,
        ))
    }
}

/// Returns the block geometry, its length, and its slots, whose estimated work
/// is smallest and at most three quarters of the whole plan's.
///
/// A split has at least two blocks. It runs `2*transform + crt` per block and
/// one forward pass of the shorter operand. The estimate omits packing, stage
/// setup, and adding each window, which the required margin covers. Candidates
/// double from the shorter length up to half of the longer one. One worker runs
/// the blocks in turn. Several workers split the primes and stages of each
/// block when it holds [`BLOCK_SHARE_FLOATS`] per task that shares a prime's
/// row. Otherwise they run the blocks after the first in one slot per worker,
/// in waves of one block per worker, when those blocks fill more than three
/// quarters of their waves: a partial wave leaves workers idle.
fn search_blocks(
    whole: &Geometry,
    long: NonZeroUsize,
    short: NonZeroUsize,
    (crt_cost, workers): (u8, NonZeroUsize),
    plan_block: impl Fn(NonZeroUsize) -> Option<Geometry>,
) -> Option<(Geometry, NonZeroUsize, NonZeroUsize)> {
    let (whole_transform, whole_crt) = whole.work(crt_cost)?;
    let whole_score = whole_transform.checked_mul(3)?.checked_add(whole_crt)?;
    let mut cost = whole_score.checked_sub(whole_score >> 2)?;
    let mut best = None;
    let mut limbs = short;
    while limbs.get().checked_mul(2)? <= long.get() {
        let seed = plan_block(limbs)?;
        let room = seed
            .transform_len()
            .get()
            .checked_add(1)?
            .checked_sub(seed.right().digits.get())?
            .min(seed.cyclic_len());
        let filled = NonZeroUsize::new(
            room.checked_mul(seed.chunk_bits().get())?
                .div_euclid(LIMB_BITS),
        )
        .map_or(limbs, |grown| grown.max(limbs));
        let block = if filled == limbs {
            seed
        } else {
            plan_block(filled)?
        };
        let (transform, crt) = block.work(crt_cost)?;
        let blocks = long.div_ceil(filled).get();
        let split = transform
            .checked_mul(2)?
            .checked_add(crt)?
            .checked_mul(u128::try_from(blocks).ok()?)?
            .checked_add(transform)?;
        let shares = block
            .prefix()
            .tasks(workers)
            .get()
            .div_euclid(block.prefix().count());
        let admitted = if workers.get() == 1
            || block.arena_floats(true) >= BLOCK_SHARE_FLOATS.saturating_mul(shares)
        {
            Some(NonZeroUsize::MIN)
        } else {
            let later = blocks.checked_sub(1)?;
            let capacity = later.div_ceil(workers.get()).checked_mul(workers.get())?;
            (later.checked_mul(4)? > capacity.checked_mul(3)?).then_some(workers)
        };
        if blocks > 1
            && split < cost
            && let Some(slots) = admitted
        {
            cost = split;
            best = Some((block, filled, slots));
        }
        limbs = limbs.checked_add(limbs.get())?;
    }
    best
}
