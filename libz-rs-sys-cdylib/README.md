# `libz-rs-sys-cdylib`

Build the zlib-rs-fast fork as a zlib-compatible dynamic or static library. The following example targets Linux; library filenames and linker options differ on other platforms.

Run from this package directory using the repository-pinned nightly:

```sh
# Export the final library explicitly, including with ephemeral intermediates.
cargo build --locked --release -Z unstable-options --artifact-dir ./build-artifacts
cc -o build-artifacts/zpipe zpipe.c -Iinclude -Lbuild-artifacts -lz_rs -Wl,-rpath,'$ORIGIN'
./build-artifacts/zpipe < Cargo.toml | ./build-artifacts/zpipe -d | cmp Cargo.toml -
```

Remove the dedicated build-artifacts directory after collecting the outputs.

By default this build uses libc `malloc`/`free` to (de)allocate memory and enables Rust `std` for runtime CPU feature detection. Disable default features and select `c-allocator` for a core-only build.
See below for the available feature flags.

The cdylib enables `panic="abort"`, meaning that when the rust code runs into a panic (e.g. from an assert), the program is aborted.
Panics indicate bugs, and we'd appreciate a bug report for them if they ever appear in the wild.

The `include/` directory points to the bundled C headers and version script. Use these headers to compile against the selected ABI.

## Feature Flags

### Allocators

We provide three options for the default allocator

**`c-allocator`**

```sh
cargo build --release --no-default-features --features "c-allocator"
```

Uses the libc `malloc` and `free` functions for memory allocation.

**`rust-allocator`**

```sh
cargo build --release --no-default-features --features "std,rust-allocator"
```
Uses the rust standard library global allocator for memory allocation.

**no allocator**

```sh
cargo build --release --no-default-features
```

No allocator is configured automatically. This means that, before [`inflateInit_`] or [`deflateInit_`] are called,
the user must set the `zalloc` and `zfree` fields of the `z_stream` to valid allocation and deallocation functions,
and the `opaque` field to either `NULL` or a pointer expected by the (de)allocation functions.

If neither default nor a complete custom allocator pair is configured, streaming initialization returns `Z_STREAM_ERROR`.

### Symbol Prefix

Symbols in C programs all live in the same namespace. A common solution to prevent names from clashing is to prefix
all of a library's symbols with a prefix. We support prefixing the name at build time with the `custom-prefix` feature
flag. When enabled, the value of the `LIBZ_RS_SYS_PREFIX` is used as a prefix for all exported symbols. For example:

```sh
LIBZ_RS_SYS_PREFIX="MY_CUSTOM_PREFIX_" cargo build --locked --release --features custom-prefix \
  -Z unstable-options --artifact-dir ./build-artifacts
objdump -T build-artifacts/libz_rs.so | rg "MY_CUSTOM_PREFIX_uncompress$"
```

### `#![no_std]`

The dynamic library can be built without the rust `std` crate, e.g. for embedded devices that don't support it. Disabling
the standard library has the following limitations:

- Runtime CPU feature detection is unavailable. Portable SIMD and code supported by the compilation target still work; runtime-dispatched ISA-specific paths are not selected.
- The cdylib’s `rust-allocator` feature enables `std`, so do not select it for a core-only build. Using `c-allocator`
    or not providing an allocator at build time is still supported. On embedded it is most common to provide a custom allocator
    that "allocates" into a custom array.

## Build for Distribution

A `cargo build` currently does not set some fields that are required or useful when using a dynamic library from C.
For instance, the soname and version are not set by a standard `cargo build`.

For an installable library with SONAME, headers and pkg-config metadata, use a provisioned version of [`cargo-c`](https://github.com/lu-zero/cargo-c) with the pinned Rust toolchain. The package metadata in `Cargo.toml` configures the C library name, version and headers. Build from this directory:

```sh
cargo cbuild --locked --release
```

Use the configured build output directory for the resulting library and pkg-config files.

## Performance

Use the [fork benchmarking procedure](../docs/benchmarking.md). Compare actual
compressed size and elapsed time on the same target and input; upstream
measurements do not describe the fork.

## Symbol versioning

Rust does not natively support symbol versioning. Because the rust compiler does version its own symbols, and most linkers only consider the first version script, applying custom versions to symbols requires post-processing of the binary. Here we use the rust compiler to build a static library, which is then converted by the linker to a dynamic library with versioned symbols.

```sh
cargo build --locked --release --features=gz,gzprintf \
  -Z unstable-options --artifact-dir ./build-artifacts

cc -shared \
  -Wl,--gc-sections \
  -Wl,--whole-archive build-artifacts/libz_rs.a \
  -Wl,--no-whole-archive \
  -Wl,--version-script=include/zlib.map \
  -Wl,--undefined-version \
  -Wl,-soname,libz_rs.so.1 \
  -lc \
  -o build-artifacts/libz_rs.versioned.so

# To see that it worked:
objdump -T build-artifacts/libz_rs.versioned.so | rg "ZLIB"
objdump -T build-artifacts/libz_rs.versioned.so | rg "ZLIB_1\.2\.2\.3.*deflateTune$"
```

The `zlib.map` version script is bundled just like the `zlib.h` header file.
