#!/usr/bin/env bash
# Cross-target Clippy and assembly checks for every backend configuration.
set -uo pipefail

failures=0

check() {
    local target=$1
    local features=$2
    local flags=$3
    local -a feature_args=()
    if [[ -n $features ]]; then
        feature_args=("$features")
    fi

    printf '::group::%s %s %s\n' "$target" "$features" "$flags"
    if RUSTFLAGS="$flags" cargo clippy -p ntt_anafis --lib --target "$target" \
            "${feature_args[@]}" -- -D warnings \
        && RUSTFLAGS="$flags" cargo build -p ntt_anafis --lib --target "$target" \
            "${feature_args[@]}"; then
        printf '::endgroup::\n'
    else
        printf '::endgroup::\n'
        printf '::error::%s %s %s\n' "$target" "$features" "$flags"
        failures=$((failures + 1))
    fi
}

for target in x86_64-unknown-linux-gnu i686-unknown-linux-gnu \
    aarch64-unknown-linux-gnu armv7-unknown-linux-gnueabihf s390x-unknown-linux-gnu \
    loongarch64-unknown-linux-gnu powerpc64le-unknown-linux-gnu \
    powerpc64-unknown-linux-gnu riscv64gc-unknown-linux-gnu wasm32-unknown-unknown; do
    check "$target" "" ""
    check "$target" --no-default-features ""
done
check x86_64-unknown-linux-gnu --no-default-features "-C target-feature=+avx2,+fma"
check x86_64-unknown-linux-gnu --no-default-features "-C target-feature=+avx512f"
check x86_64-unknown-linux-gnu --no-default-features "-C target-feature=+avx512f,+avx512ifma,+avx512dq"
check i686-unknown-linux-gnu --no-default-features "-C target-feature=+avx2,+fma"
check armv7-unknown-linux-gnueabihf "" "-C target-feature=+vfp4,+fp-armv8"
check s390x-unknown-linux-gnu --no-default-features "-C target-feature=+vector"
check s390x-unknown-linux-gnu --no-default-features "-C target-feature=+vector,+vector-enhancements-1"
check loongarch64-unknown-linux-gnu --no-default-features "-C target-feature=+lsx"
check loongarch64-unknown-linux-gnu --no-default-features "-C target-feature=+lsx,+lasx"
check riscv64gc-unknown-linux-gnu "" "-C target-feature=+zfa"
check riscv64gc-unknown-linux-gnu --no-default-features "-C target-feature=+v"
check powerpc64-unknown-linux-gnu --no-default-features "-C target-feature=+vsx"
check wasm32-unknown-unknown "" "-C target-feature=+simd128"
check wasm32-unknown-unknown --no-default-features "-C target-feature=+simd128"

printf 'failures=%d\n' "$failures"
test "$failures" -eq 0
