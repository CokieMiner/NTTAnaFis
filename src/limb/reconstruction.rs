//! Native-limb output blocks from exact coefficients.
//!
//! Cofactor reconstruction supplies each nonnegative convolution coefficient
//! `c_i`. For output stride `w`, the result is `sum(c_i*2^(i*w))`: with capacity
//! `c < 64*words` (`words = ceil(c/64)`), the shifted coefficient and partial-sum
//! carry stay in `words+1` words. Direct convolutions write disjoint whole-limb
//! blocks without carry propagation; signed convolutions offset residues by `2^s`
//! and subtract `2^s` inside each block, leaving two's complement limbs.

#![expect(
    unsafe_code,
    reason = "Admitted geometry proves residue indices, accumulator widths, and output window spans"
)]

use core::{mem::take, num::NonZeroUsize};

use core_anafis::{Executor, LIMB_BITS, Limb};

use crate::{
    arch::{CoefficientKernel, Kernels},
    field::{MAX_PRIMES, PRIME_CATALOG},
    partition::Partition,
    profile::Geometry,
};

use super::{CRT_LANES, Cofactors, PART_BITS, WORDS};

/// Coefficients of the smallest parallel multi-prime and fast-disjoint tasks.
const PARALLEL_GRAIN: usize = 256;
const DISJOINT_GRAIN: usize = 1024;

/// Coefficients between task cuts: a multiple of them occupies a whole native limb
/// count on every pointer width.
const PARALLEL_UNIT: usize = 64;

/// Native limbs per coefficient word.
const WORD_LIMBS: usize = 64 >> LIMB_BITS.trailing_zeros();

/// Largest window of a shifted coefficient, in limbs.
const WINDOW_LIMBS: usize = (WORDS + 1) * WORD_LIMBS;

/// `2^49`, below every catalog prime.
const PART_POWER: u64 = 1 << PART_BITS;

/// Exact reconstruction for any admitted prefix of the prime catalog.
#[derive(Debug)]
pub struct Crt;

struct Reconstruction<'residues> {
    residues: &'residues [&'residues [f64]; MAX_PRIMES],
    count: usize,
    width: NonZeroUsize,
    disjoint_limbs: Option<NonZeroUsize>,
    signed: bool,
    carry_words: usize,
    kernel: Option<CoefficientKernel>,
}

impl Crt {
    /// Reconstructs cofactor-weighted residues into the admitted native product span.
    ///
    /// Signed geometries of three or more primes add the weighted residue of
    /// `2^s` before reconstruction and subtract `2^s` inside each output block;
    /// one- and two-prime disjoint convolutions decode directly in `store_disjoint`.
    ///
    /// # Safety
    /// `geometry` is admitted by an immutable plan, `rows` holds `transform_len`
    /// slots per prime with canonical weighted residue bits in `0..conv_len`,
    /// `dst` is the plan's native output span, and `kernels` admits the CPU.
    pub unsafe fn reconstruct<E: Executor>(
        dst: &mut [Limb],
        rows: &mut [f64],
        geometry: &Geometry,
        kernels: &Kernels,
        executor: &E,
    ) {
        let (width, prefix) = (geometry.output_stride(), geometry.prefix());
        let (count, length) = (prefix.count(), geometry.transform_len().get());
        let direct_signed = geometry.disjoint_limbs().is_some() && count <= 2;
        let mut residues: [&[f64]; MAX_PRIMES] = [&[]; MAX_PRIMES];
        let mut rest = rows;
        for ((slot, prime), &inv) in residues
            .iter_mut()
            .zip(prefix.primes())
            .zip(&Cofactors::of(prefix).inverses)
        {
            // SAFETY: `rows` holds one row of `length` slots per prime of the prefix.
            let (row, tail) = unsafe { take(&mut rest).split_at_mut_unchecked(length) };
            rest = tail;
            if !direct_signed && let Some(sign_bit) = geometry.sign_bit() {
                let modulus = prime.modulus();
                // SAFETY: 2^s splits into canonical factors below every catalog prime.
                let offset = unsafe {
                    let mut power =
                        1_u64.unchecked_shl(u32::try_from(sign_bit % PART_BITS).unwrap_unchecked());
                    for _ in 0..sign_bit.div_euclid(PART_BITS) {
                        power = prime.mul_mod(power, PART_POWER);
                    }
                    prime.mul_mod(power, inv)
                };
                for value in row.iter_mut().take(geometry.conv_len()) {
                    let sum = value.to_bits().wrapping_add(offset);
                    *value = f64::from_bits(sum.min(sum.wrapping_sub(modulus)));
                }
            }
            *slot = row;
        }
        // SAFETY: admission bounds stream bits, array word counts, and disjoint sign blocks.
        unsafe {
            let terms = geometry.left().digits.min(geometry.right().digits);
            let term_bits = usize::BITS.unchecked_sub(terms.get().unchecked_sub(1).leading_zeros());
            let carry_words = width
                .get()
                .unchecked_add(usize::try_from(term_bits).unwrap_unchecked())
                .div_ceil(64);
            let coefficients = geometry
                .conv_len()
                .min(dst.len().unchecked_mul(LIMB_BITS).div_ceil(width.get()));
            let context = Reconstruction {
                residues: &residues,
                count,
                width,
                disjoint_limbs: geometry.disjoint_limbs(),
                signed: geometry.sign_bit().is_some(),
                carry_words,
                kernel: kernels
                    .coefficients
                    .as_ref()
                    .map(|table| *prefix.select(table)),
            };
            let carry =
                reconstruct_blocks(dst, 0, coefficients, &context, executor.budget(), executor);
            debug_assert!(
                carry.iter().all(|&word| word == 0),
                "the product fits its native span"
            );
            if !direct_signed
                && let (Some(sign_bit), Some(stride_limbs)) =
                    (geometry.sign_bit(), geometry.disjoint_limbs())
            {
                let block = stride_limbs.get();
                let (limb, bit) = (sign_bit.div_euclid(LIMB_BITS), sign_bit % LIMB_BITS);
                for coefficient in 0..coefficients {
                    let start = coefficient.unchecked_mul(block);
                    let mut borrow = Limb::unchecked_shl(1, u32::try_from(bit).unwrap_unchecked());
                    for slot in
                        dst.get_unchecked_mut(start.unchecked_add(limb)..start.unchecked_add(block))
                    {
                        let (difference, wrapped) = slot.overflowing_sub(borrow);
                        *slot = difference;
                        borrow = Limb::from(wrapped);
                    }
                }
            }
        }
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Each shifted u64 supplies its low native limb on 16-, 32-, and 64-bit targets"
)]
fn reconstruct_blocks<E: Executor>(
    dst: &mut [Limb],
    first: usize,
    coefficients: usize,
    context: &Reconstruction<'_>,
    budget: NonZeroUsize,
    executor: &E,
) -> [u64; WORDS] {
    let fast_disjoint = context.disjoint_limbs.is_some() && context.count <= 2;
    let grain_split = if fast_disjoint {
        Partition::range::<PARALLEL_UNIT, DISJOINT_GRAIN>(0, coefficients, budget)
    } else {
        Partition::range::<PARALLEL_UNIT, PARALLEL_GRAIN>(0, coefficients, budget)
    };
    if let Some(split) = grain_split {
        // Each child keeps at least a grain of coefficients, so its output also
        // contains the complete carry.
        let middle = split.middle;
        let cut = middle
            .saturating_mul(context.width.get())
            .div_euclid(LIMB_BITS);
        // SAFETY: the cut is a whole limb count inside the coefficient span, and
        // admission bounds its bits.
        let (left, right) = unsafe { dst.split_at_mut_unchecked(cut) };
        let (incoming, mut outgoing) = executor.join(
            || reconstruct_blocks(left, first, middle, context, split.left, executor),
            // SAFETY: middle lies inside this admitted coefficient span.
            || unsafe {
                let next = first.unchecked_add(middle);
                let rem = coefficients.unchecked_sub(middle);
                reconstruct_blocks(right, next, rem, context, split.right, executor)
            },
        );
        if context.disjoint_limbs.is_some() {
            return [0; WORDS];
        }
        // The local polynomial has value low + 2^output_bits*outgoing.
        // Adding the preceding block's carry changes low and increments
        // outgoing exactly when that addition crosses the output boundary.
        let mut carry = false;
        // SAFETY: each right child has at least 191*width output bits. Its
        // incoming carry uses at most width + usize::BITS bits, rounded to u64
        // words, and 191*width >= 64*ceil((width + 64)/64) for every positive
        // width; this prefix therefore fits the right output slice.
        unsafe {
            let native_words = context.carry_words.unchecked_mul(WORD_LIMBS);
            for (index, slot) in right
                .get_unchecked_mut(..native_words)
                .iter_mut()
                .enumerate()
            {
                let position = index.unchecked_mul(LIMB_BITS);
                let word = *incoming.get_unchecked(position >> 6) >> (position % 64);
                (*slot, carry) = slot.carrying_add(word as Limb, carry);
            }
            for slot in right.get_unchecked_mut(native_words..) {
                if !carry {
                    break;
                }
                (*slot, carry) = slot.overflowing_add(1);
            }
            for word in &mut outgoing {
                if !carry {
                    break;
                }
                (*word, carry) = word.overflowing_add(1);
            }
            debug_assert!(
                !carry,
                "the admitted carry bound fits the fixed accumulator"
            );
        }
        outgoing
    } else {
        const { assert!(MAX_PRIMES == 8, "dispatch covers every catalog prefix") };
        if let Some(block) = context.disjoint_limbs
            && context.count <= 2
        {
            // SAFETY: a disjoint output holds one block per coefficient, and
            // active rows cover every index in `first..first+coefficients`.
            unsafe {
                if context.count == 1 {
                    store_disjoint::<false>(dst, first, coefficients, block, context);
                } else {
                    store_disjoint::<true>(dst, first, coefficients, block, context);
                }
            }
            return [0; WORDS];
        }
        match context.count {
            1 => reconstruct_range::<1>(dst, first, coefficients, context),
            2 => reconstruct_range::<2>(dst, first, coefficients, context),
            3 => reconstruct_range::<3>(dst, first, coefficients, context),
            4 => reconstruct_range::<4>(dst, first, coefficients, context),
            5 => reconstruct_range::<5>(dst, first, coefficients, context),
            6 => reconstruct_range::<6>(dst, first, coefficients, context),
            7 => reconstruct_range::<7>(dst, first, coefficients, context),
            _ => reconstruct_range::<8>(dst, first, coefficients, context),
        }
    }
}

/// Adds the coefficients of one block at their bit positions and returns the
/// value above the block's limbs.
fn reconstruct_range<const COUNT: usize>(
    dst: &mut [Limb],
    first: usize,
    coefficients: usize,
    context: &Reconstruction<'_>,
) -> [u64; WORDS] {
    let window = const {
        let capacity = Cofactors::of_count(COUNT).capacity;
        assert!(
            !capacity.is_multiple_of(64),
            "a partial sum stays below its coefficient window"
        );
        (capacity.div_ceil(64) + 1) * WORD_LIMBS
    };
    let width = context.width.get();
    let length = dst.len();
    dst.fill(0);
    // SAFETY: the driver partitions admitted coefficient and output spans. A
    // coefficient starting at word k occupies limbs k*WORD_LIMBS..+window. It
    // lies in dst while k*WORD_LIMBS+window <= length, which the direct count
    // establishes. The tail buffer holds the remaining dst limbs, shorter than
    // one window, and each later coefficient starts below the end of dst, so
    // its window fits 2*WINDOW_LIMBS limbs. Packet kernels write words+1
    // columns of complete packets inside the coefficient range, and scalar
    // coefficients write words entries of residue rows covering every index.
    unsafe {
        let direct = if length >= window {
            length
                .unchecked_sub(window)
                .div_euclid(WORD_LIMBS)
                .unchecked_add(1)
                .unchecked_mul(64)
                .div_ceil(width)
                .min(coefficients)
        } else {
            0
        };
        let output = dst.as_mut_ptr();
        let mut index = 0;
        if let Some(kernel) = context.kernel {
            #[repr(C, align(64))]
            struct AlignedColumns([[u64; CRT_LANES]; WORDS + 1]);
            let mut columns = AlignedColumns([[0_u64; CRT_LANES]; WORDS + 1]);
            while direct.unchecked_sub(index) >= CRT_LANES {
                let bit = index.unchecked_mul(width);
                kernel(
                    context.residues,
                    first.unchecked_add(index),
                    bit,
                    width,
                    &mut columns.0,
                );
                for lane in 0..CRT_LANES {
                    let position = bit.unchecked_add(lane.unchecked_mul(width)) >> 6;
                    add_words::<COUNT>(output.add(position.unchecked_mul(WORD_LIMBS)), |word| {
                        *columns.0.get_unchecked(word).get_unchecked(lane)
                    });
                }
                index = index.unchecked_add(CRT_LANES);
            }
        }
        let mut value = [0_u64; WORDS + 1];
        while index < direct {
            Cofactors::bounded::<COUNT>(context.residues, first.unchecked_add(index), &mut value);
            add_shifted::<COUNT>(output, index.unchecked_mul(width), &value);
            index = index.unchecked_add(1);
        }
        let base = if index < coefficients {
            (index.unchecked_mul(width) >> 6).unchecked_mul(WORD_LIMBS)
        } else {
            length
        };
        let mut tail = [0; 2 * WINDOW_LIMBS];
        let kept = length.unchecked_sub(base);
        tail.get_unchecked_mut(..kept)
            .copy_from_slice(dst.get_unchecked(base..));
        while index < coefficients {
            Cofactors::bounded::<COUNT>(context.residues, first.unchecked_add(index), &mut value);
            add_shifted::<COUNT>(
                tail.as_mut_ptr(),
                index
                    .unchecked_mul(width)
                    .unchecked_sub(base.unchecked_mul(LIMB_BITS)),
                &value,
            );
            index = index.unchecked_add(1);
        }
        dst.get_unchecked_mut(base..)
            .copy_from_slice(tail.get_unchecked(..kept));
        let mut outgoing = [0; WORDS];
        for (place, &limb) in tail.get_unchecked(kept..).iter().enumerate() {
            let position = place.unchecked_mul(LIMB_BITS);
            if let Some(word) = outgoing.get_mut(position >> 6) {
                #[expect(
                    clippy::as_conversions,
                    reason = "Native limbs have at most 64 bits, so widening to u64 is exact"
                )]
                {
                    *word |= (limb as u64) << (position % 64);
                }
            }
        }
        outgoing
    }
}

/// Writes one- or two-prime coefficients directly to their disjoint blocks and
/// zeros any trailing limbs.
///
/// # Safety
/// `dst` holds at least `coefficients` blocks of `width/LIMB_BITS` limbs, and
/// active residue rows cover `first..first+coefficients`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Each shifted u128 supplies its low native limb on 16-, 32-, and 64-bit targets"
)]
unsafe fn store_disjoint<const PAIR: bool>(
    dst: &mut [Limb],
    first: usize,
    coefficients: usize,
    stride_limbs: NonZeroUsize,
    context: &Reconstruction<'_>,
) {
    let (p0, p1) = const {
        let [first_prime, second_prime, ..] = PRIME_CATALOG else {
            panic!("catalog holds at least two primes");
        };
        (
            first_prime.modulus() as u128,
            second_prime.modulus() as u128,
        )
    };
    let modulus = if PAIR { p0.wrapping_mul(p1) } else { p0 };
    let half = modulus >> 1;
    let block = stride_limbs.get();
    // SAFETY: the caller bounds the block span and the active residue rows.
    unsafe {
        let (blocks, rest) = dst.split_at_mut_unchecked(coefficients.unchecked_mul(block));
        rest.fill(0);
        let end = first.unchecked_add(coefficients);
        let row0 = context.residues.get_unchecked(0).get_unchecked(first..end);
        let row1 = if PAIR {
            context.residues.get_unchecked(1).get_unchecked(first..end)
        } else {
            &[]
        };
        let decode = |index: usize| -> u128 {
            let unsigned = if PAIR {
                let r0 = u128::from(row0.get_unchecked(index).to_bits());
                let r1 = u128::from(row1.get_unchecked(index).to_bits());
                let sum = p1.unchecked_mul(r0).unchecked_add(p0.unchecked_mul(r1));
                sum.checked_sub(modulus).unwrap_or(sum)
            } else {
                u128::from(row0.get_unchecked(index).to_bits())
            };
            if context.signed && unsigned > half {
                unsigned.wrapping_sub(modulus)
            } else {
                unsigned
            }
        };
        let low = |word: u128| (word as u64) as Limb;
        if block == 1 {
            for (index, slot) in blocks.iter_mut().enumerate() {
                *slot = low(decode(index));
            }
        } else if block == 2 {
            for (index, target) in blocks.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let word = decode(index);
                *target = [low(word), low(word >> LIMB_BITS)];
            }
        } else {
            for index in 0..coefficients {
                let start = index.unchecked_mul(block);
                let word = decode(index);
                let extension = low((word.cast_signed() >> 127).cast_unsigned());
                for (part, slot) in blocks
                    .get_unchecked_mut(start..start.unchecked_add(block))
                    .iter_mut()
                    .enumerate()
                {
                    let shift = u32::try_from(part.saturating_mul(LIMB_BITS)).ok();
                    *slot = shift
                        .and_then(|b| word.checked_shr(b))
                        .map_or(extension, low);
                }
            }
        }
    }
}

/// Adds one coefficient of the prefix of `COUNT` primes, `words = ceil(c/64)`
/// words for its capacity `c`, to the output at bit `bit`.
///
/// # Safety
/// The window of `words+1` shifted words lies in the output, and the sum fits
/// that window.
#[inline]
unsafe fn add_shifted<const COUNT: usize>(output: *mut Limb, bit: usize, value: &[u64; WORDS + 1]) {
    let words = const { Cofactors::of_count(COUNT).capacity.div_ceil(64) };
    // SAFETY: bit%64 is below 64, so both shift amounts are below 64, and a
    // zero offset shifts the previous word out completely. The caller bounds
    // the window, and word indices stay in `words+1 <= WORDS+1`.
    unsafe {
        let offset = u32::try_from(bit & 63).unwrap_unchecked();
        let inverse = 63_u32.unchecked_sub(offset);
        let mut shifted = [0_u64; WORDS + 1];
        let mut previous = 0_u64;
        for word in 0..words {
            let current = *value.get_unchecked(word);
            *shifted.get_unchecked_mut(word) =
                current.unchecked_shl(offset) | (previous >> 1).unchecked_shr(inverse);
            previous = current;
        }
        *shifted.get_unchecked_mut(words) = (previous >> 1).unchecked_shr(inverse);
        add_words::<COUNT>(output.add((bit >> 6).unchecked_mul(WORD_LIMBS)), |word| {
            *shifted.get_unchecked(word)
        });
    }
}

/// Adds the shifted words of a coefficient of the prefix of `COUNT` primes.
///
/// # Safety
/// The output covers those words as limbs, and the sum fits them.
#[inline]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Each shifted u64 supplies its low native limb on 16-, 32-, and 64-bit targets"
)]
unsafe fn add_words<const COUNT: usize>(output: *mut Limb, word: impl Fn(usize) -> u64) {
    let words = const { Cofactors::of_count(COUNT).capacity.div_ceil(64) + 1 };
    let mut carry = false;
    // SAFETY: the caller bounds every limb. Shift amounts stay below 64.
    unsafe {
        for index in 0..words {
            let current = word(index);
            for part in 0..WORD_LIMBS {
                let slot = output.add(index.unchecked_mul(WORD_LIMBS).unchecked_add(part));
                let limb = current
                    .unchecked_shr(u32::try_from(part.unchecked_mul(LIMB_BITS)).unwrap_unchecked());
                (*slot, carry) = (*slot).carrying_add(limb as Limb, carry);
            }
        }
    }
    debug_assert!(!carry, "partial sums stay below their coefficient window");
}
