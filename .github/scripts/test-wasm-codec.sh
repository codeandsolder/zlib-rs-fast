#!/usr/bin/env bash
# Exercise the SIMD mask lowering and real codec under Wasmtime, not merely
# cross-compile the tests. Keep this in the existing routine Linux job.
set -euo pipefail

version=50.0.1
archive="wasmtime-v${version}-x86_64-linux.tar.xz"
sha256=685466455dd42a14774a86c36c8f2e45cbb9bd6d92a850139315df60a75498a5
# The managed Cargo runtime sees the target directory but has a private /tmp.
# Keep the verified runner in the build scope, not the host's temporary root.
target_dir=$(cargo metadata --locked --no-deps --format-version 1 | jq -er .target_directory)
mkdir -p "$target_dir"
work=$(mktemp -d "$target_dir/wasm-validation.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
curl --fail --location --retry 3 --proto '=https' \
    "https://github.com/bytecodealliance/wasmtime/releases/download/v${version}/${archive}" \
    --output "$work/$archive"
printf '%s  %s\n' "$sha256" "$work/$archive" | sha256sum --check
tar -xJf "$work/$archive" -C "$work"
runner=$(jq -cn --arg wasmtime "$work/wasmtime-v${version}-x86_64-linux/wasmtime" \
    '[$wasmtime, "run", "--dir", ".", "--dir", "/tmp"]')
cargo test --locked -p zlib-rs --lib --features __internal-api,near-optimal \
    --target wasm32-wasip1 \
    --config 'target.wasm32-wasip1.rustflags=["-Ctarget-feature=+simd128"]' \
    --config "target.wasm32-wasip1.runner=$runner" \
    -- match_compare:: shifted_periods_round_trip_at_every_level nearby_simd_mask_matches_every_scalar_candidate
