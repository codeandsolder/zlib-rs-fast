[![checks](https://github.com/codeandsolder/zlib-rs-fast/actions/workflows/checks.yaml/badge.svg?branch=main)](https://github.com/codeandsolder/zlib-rs-fast/actions/workflows/checks.yaml)

# zlib-rs-fast

A performance-focused fork of [zlib-rs](https://github.com/trifectatechfoundation/zlib-rs), a Rust implementation of DEFLATE, zlib and gzip with native Rust and zlib-compatible C interfaces.

## Packages

- [`zlib-rs`](zlib-rs): codec, streaming I/O and bounded whole-buffer operations. Optional features provide parallel batch scheduling, near-optimal compression and GPU acceleration.
- [`libz-rs-sys`](libz-rs-sys): C ABI and optional `gz*` file interfaces.
- [`flate2`](flate2): Flate2 API facade backed exclusively by this codec.
- [`libz-rs-sys-cdylib`](libz-rs-sys-cdylib): standalone shared/static C library package.

The fork retains package names for Cargo dependency replacement. It is not the upstream crates.io release; these packages are intentionally not publishable to a registry. Use the fork's Git source at an explicit revision or a local checkout.

## Rust projects

Use `zlib_rs::stream::{read, write, bufread}` for streaming raw DEFLATE, zlib and gzip. The I/O adapters require `std`. The same public streaming types are re-exported by the workspace's `flate2` package.

For dependency graphs that require the Flate2 package name, patch `flate2` and `zlib-rs` together at the same Git source and revision. The facade has no alternate compression backend; external backend feature names satisfy Cargo resolution without selecting a different engine. See the stream module's [provenance and licenses](zlib-rs/src/stream/PROVENANCE.md).

## C projects

Build the [shared or static library](libz-rs-sys-cdylib) and use the bundled headers. The C ABI supports explicit allocator selection and caller-supplied callbacks. See the package README for build instructions and the [C API crate](libz-rs-sys) for allocator and feature details.

## Development and benchmarking

All Rust packages use Edition 2024. The checked-in [toolchain file](rust-toolchain.toml) selects the nightly compiler used by CI. Portable SIMD requires nightly; this fork does not claim a stable Rust MSRV. Use the configured managed sccache on the project build fleet.

```sh
cargo fmt --all --check
cargo test --locked --workspace --lib --features gzprintf
```

Optional features and supported targets have additional CI checks. See [benchmarking](docs/benchmarking.md) for controlled comparisons. Compression levels differ in quality and speed across implementations, so compare actual compressed size as well as throughput on representative input. See [release policy](docs/release.md) for Git-based releases and [security reporting](SECURITY.md) for private vulnerability reports.

## Provenance

Upstream zlib-rs is part of Trifecta Tech Foundation's [Data compression initiative](https://trifectatech.org/initiatives/data-compression/) and builds on [zlib](https://github.com/madler/zlib) and [zlib-ng](https://github.com/zlib-ng/zlib-ng). Its initial development was started and funded by the [Internet Security Research Group](https://www.abetterinternet.org/) as part of the [Prossimo project](https://www.memorysafety.org/). This fork is independently maintained; upstream licenses and attribution are retained.
