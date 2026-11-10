//! Remainder-tree tail folding and odd-order radix-2 stages in assembly text.

macro_rules! assembly_tail {
    ($name:ident, $isa:ident, $run:ident, $lanes:literal, $pointer:ident) => {
        impl $name {
            /// Writes `a + w*b` for two packed input spans to a third span.
            ///
            /// # Safety
            /// The kernel contract holds for two packed spans and a third writable
            /// span that need not be initialized, with one root.
            pub unsafe fn fold(
                values: *mut f64,
                twiddles: *const f64,
                span: usize,
                columns: $crate::arch::Columns,
                field: $crate::field::FloatField,
            ) {
                // SAFETY: the block runs complete vectors inside the three
                // disjoint spans. The root product has a residue below 15*p/16, so
                // the output stays below 31*p/16, inside the forward bound of 3*p.
                unsafe {
                    let (start, end) = columns.complete::<$lanes>();
                    let constants = [field.p(), field.pinv(), *twiddles];
                    $run!(
                        $isa!(enter),
                        $isa!(splat 22, "{c}", 0),
                        $isa!(splat 23, "{c}", 8),
                        $isa!(splat 12, "{c}", 16),
                        "2:",
                        $isa!(load 0, "{r0}", 0),
                        $isa!(load 1, "{r1}", 0),
                        asm_multiply!($isa, 1, 1, 12),
                        $isa!(add 0, 0, 1),
                        $isa!(store 0, "{r2}", 0),
                        $isa!(step "{r0}"),
                        $isa!(step "{r1}"),
                        $isa!(step "{r2}"),
                        $isa!(next "{n}"),
                        $isa!(leave),
                        c = in($pointer) constants.as_ptr(),
                        r0 = inout($pointer) values.add(start) => _,
                        r1 = inout($pointer) values.add(span.unchecked_add(start)) => _,
                        r2 = inout($pointer) values.add(span.unchecked_mul(2).unchecked_add(start)) => _,
                        n = inout($pointer) end.unchecked_sub(start) => _
                    );
                }
            }

            /// Writes `(a0 + r1*a2) + r2*(a1 + r1*a3)` for four packed input
            /// spans to span `TARGET`.
            ///
            /// # Safety
            /// The kernel contract holds for four packed spans and a writable
            /// span at `TARGET * span` that need not be initialized, with two
            /// roots.
            pub unsafe fn fold4<const TARGET: usize>(
                values: *mut f64,
                twiddles: *const f64,
                span: usize,
                columns: $crate::arch::Columns,
                field: $crate::field::FloatField,
            ) {
                const { assert!(matches!(TARGET, 4 | 6), "four-span fold target") };
                // SAFETY: the block runs complete vectors inside the five
                // disjoint spans and performs the arithmetic of the shared
                // schedule, whose proof bounds every output below 3*p.
                unsafe {
                    let (start, end) = columns.complete::<$lanes>();
                    let constants = [field.p(), field.pinv(), *twiddles, *twiddles.add(1)];
                    let row = |index: usize| {
                        values.add(index.unchecked_mul(span).unchecked_add(start))
                    };
                    $run!(
                        $isa!(enter),
                        $isa!(splat 22, "{c}", 0),
                        $isa!(splat 23, "{c}", 8),
                        $isa!(splat 12, "{c}", 16),
                        $isa!(splat 13, "{c}", 24),
                        "2:",
                        $isa!(load 0, "{r0}", 0),
                        $isa!(load 1, "{r1}", 0),
                        $isa!(load 2, "{r2}", 0),
                        $isa!(load 3, "{r3}", 0),
                        asm_multiply2!($isa, 2, 2, 12, 3, 3, 12),
                        $isa!(add 0, 0, 2),
                        $isa!(add 1, 1, 3),
                        asm_multiply!($isa, 1, 1, 13),
                        $isa!(add 0, 0, 1),
                        $isa!(store 0, "{rt}", 0),
                        $isa!(step "{r0}"),
                        $isa!(step "{r1}"),
                        $isa!(step "{r2}"),
                        $isa!(step "{r3}"),
                        $isa!(step "{rt}"),
                        $isa!(next "{n}"),
                        $isa!(leave),
                        c = in($pointer) constants.as_ptr(),
                        r0 = inout($pointer) row(0) => _,
                        r1 = inout($pointer) row(1) => _,
                        r2 = inout($pointer) row(2) => _,
                        r3 = inout($pointer) row(3) => _,
                        rt = inout($pointer) row(TARGET) => _,
                        n = inout($pointer) end.unchecked_sub(start) => _
                    );
                }
            }

            /// Executes a radix-2 stage with one root.
            ///
            /// # Safety
            /// The kernel contract holds for two halves below `3*p`, or `2*p` for
            /// the inverse, with the node root or its inverse.
            pub unsafe fn radix2_node<const INVERSE: bool>(
                values: *mut f64,
                twiddles: *const f64,
                half: usize,
                columns: $crate::arch::Columns,
                field: $crate::field::FloatField,
            ) {
                // SAFETY: the block runs complete vectors inside both disjoint
                // halves and performs the arithmetic of the shared schedule,
                // whose proof gives the same output bounds.
                unsafe {
                    let (start, end) = columns.complete::<$lanes>();
                    let constants = [field.p(), field.pinv(), *twiddles];
                    $run!(
                        $isa!(enter),
                        $isa!(splat 22, "{c}", 0),
                        $isa!(splat 23, "{c}", 8),
                        $isa!(splat 12, "{c}", 16),
                        "2:",
                        $isa!(load 0, "{r0}", 0),
                        $isa!(load 1, "{r1}", 0),
                        ".if {inverse}",
                        $isa!(add 2, 0, 1),
                        $isa!(sub 1, 0, 1),
                        asm_reduce!($isa, 2),
                        asm_multiply!($isa, 1, 1, 12),
                        $isa!(store 2, "{r0}", 0),
                        $isa!(store 1, "{r1}", 0),
                        ".else",
                        asm_multiply!($isa, 1, 1, 12),
                        asm_reduce!($isa, 0),
                        $isa!(add 2, 0, 1),
                        $isa!(sub 0, 0, 1),
                        $isa!(store 2, "{r0}", 0),
                        $isa!(store 0, "{r1}", 0),
                        ".endif",
                        $isa!(step "{r0}"),
                        $isa!(step "{r1}"),
                        $isa!(next "{n}"),
                        $isa!(leave),
                        inverse = const if INVERSE { 1 } else { 0 },
                        c = in($pointer) constants.as_ptr(),
                        r0 = inout($pointer) values.add(start) => _,
                        r1 = inout($pointer) values.add(half.unchecked_add(start)) => _,
                        n = inout($pointer) end.unchecked_sub(start) => _
                    );
                }
            }
        }
    };
}
