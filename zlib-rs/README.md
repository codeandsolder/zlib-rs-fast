A Rust implementation of [zlib](https://www.zlib.net/manual.html).

This is the codec crate of the [zlib-rs-fast fork](https://github.com/codeandsolder/zlib-rs-fast). For high-level streaming I/O, use `zlib_rs::stream` with the `std` feature or the fork’s [Flate2 facade](https://github.com/codeandsolder/zlib-rs-fast/tree/main/flate2).

For the zlib-compatible C API, see [`libz-rs-sys`](https://github.com/codeandsolder/zlib-rs-fast/tree/main/libz-rs-sys). For the shared or static C library, see [`libz-rs-sys-cdylib`](https://github.com/codeandsolder/zlib-rs-fast/tree/main/libz-rs-sys-cdylib).

## Checksum CPU selection

With `std`, the checksum implementation detects CPU and OS capabilities at
runtime. Without `std`, it uses only instruction sets guaranteed by the
compilation target (for example `AArch64` CRC or x86-64 AVX2/PCLMULQDQ); generic
builds retain the portable implementations. Whole-program target features must
be supported by every CPU on which that binary runs.

## Example

```rust
use zlib_rs::ReturnCode;
use zlib_rs::{DeflateConfig, compress_bound, compress_slice};
use zlib_rs::{InflateConfig, decompress_slice};

let input = b"Hello World";

// --- compress ---
let mut compressed_buf = vec![0u8; compress_bound(input.len())];
let (compressed, rc) =
    compress_slice(&mut compressed_buf, input, DeflateConfig::default());
assert_eq!(rc, ReturnCode::Ok);

// --- decompress ---
let mut decompressed_buf = vec![0u8; input.len()];
let (decompressed, rc) =
    decompress_slice(&mut decompressed_buf, compressed, InflateConfig::default());
assert_eq!(rc, ReturnCode::Ok);

assert_eq!(decompressed, input);
```


## Whole-stream vector destinations

With the `std` feature, `BatchJob::with_vec` reserves a bounded output
capacity without initializing the unused bytes. A completed or failed
operation replaces the vector with exactly the initialized output prefix.
Use a single job directly when no batch scheduling is needed:

```rust
# #[cfg(feature = "std")]
# fn main() -> Result<(), std::collections::TryReserveError> {
use zlib_rs::{BatchJob, DeflateConfig, InflateConfig, ReturnCode, compress_bound};

let input = b"Hello World";
let mut encoded = Vec::new();
let result = BatchJob::with_vec(input, &mut encoded, compress_bound(input.len()))
    ?
    .compress(DeflateConfig::default());
assert_eq!(result.code, ReturnCode::Ok);

let mut decoded = Vec::new();
let result = BatchJob::with_vec(&encoded, &mut decoded, input.len())
    ?
    .decompress(InflateConfig::default());
assert_eq!(result.code, ReturnCode::Ok);
assert_eq!(result.read, encoded.len());
assert_eq!(decoded, input);
# Ok(())
# }
# #[cfg(not(feature = "std"))]
# fn main() {}
```

For multiple independent streams, pass the same jobs to
`compress_slices_batch` or `decompress_slices_batch`; the optional
`BatchCodec` executes jobs concurrently on a caller-owned pool.

### GPU backend features

Select `vulkan` for Vulkan-only builds or `cuda` for CUDA-only builds. These features are independent: CUDA-only builds do not compile wgpu, Vulkan shaders, or pollster; Vulkan-only builds do not compile cudarc. The `gpu` aggregate enables both backends and the GPU benchmark/example targets. Select CUDA explicitly with `cuda:N` or `cuda-match:N`; unqualified adapter selection requires `vulkan`.

### Native CUDA match search

The optional `cuda` feature enables the same GPU match-search API on NVIDIA CUDA devices, including WSL2. Select a device explicitly with `GpuMatchSearcher::new(Some("cuda:0"))`. A CUDA driver and NVRTC runtime compatible with the selected toolkit ABI are required at runtime; Vulkan is the default backend when the `vulkan` feature is enabled. The CUDA batch backend builds predecessor chains on-device, reconciles independent lazy-parse segments, groups them into entropy blocks by token count, and performs Huffman construction, bit emission, checksums and output compaction entirely on-device. Only decoded window bytes, compact compressed bytes and four metadata words cross the bus. The default resident window is 16 MiB (explicit windows are bounded to 64 MiB); history is retained across windows. Capped outputs return the initialized prefix and stop at the first exhausted window. Default, filtered and fixed LZ strategies are supported with raw, zlib and gzip framing. For benchmarking the older dense match-table path, select `cuda-match:0`. Vulkan retains the match-table backend.

### Compressed-input CUDA transcoding

With `cuda`, `GpuMatchSearcher::recompress_zlib` accepts a complete RFC 1950
member without a preset dictionary. Decoded data stays on the device. The
optional device entropy index handles eligible compressed sources; the same
GPU decode/encode pipeline uses a bounded host structural scanner when the
speculative index exceeds its resource limits. Sources larger than 8 MiB use
that scanner directly. Trailing bytes are rejected when the whole source is
validated.

`GpuTranscodeOptions` sets the output and decoded-size limits, minimum decoded
size for GPU routing, compression configuration, search budget, and window
size (at most 64 MiB per window). Check `supports_zlib_transcode` for supported
configurations. `Ok(None)` means the source is below the routing threshold;
`Ok(Some(result))` carries the codec return code and initialized output prefix.
`ReturnCode::Ok` means the complete source Adler-32 was checked. `BufError`
may return a capped prefix without validating the unprocessed tail; `DataError`
reports invalid input. A `GpuMatchError` indicates a device or configuration
failure, rather than a codec return code.

With `parallel`, `BatchCodec::recompress_zlib_batch` schedules independent
members on its existing worker pool and returns results in input order. The
searcher's dense matcher and resident lanes share one VRAM admission budget.
`cuda_stats` exposes current and peak reservations, lane counts, dense
workspace state, and the initial free-memory ceiling. The normal budget
is 75% of free memory at backend initialization; an oversized request may
run exclusively if it fits that ceiling. Requests exceeding it return a
typed `CudaMemoryLimit` error. Admission is FIFO, and idle resources of
either kind can be reclaimed to admit the next request. Growth retires the
previous scratch allocation on its owning stream before requesting the
replacement. If the optional whole-source entropy index cannot fit, use the
bounded streaming index instead. Reservations bound the retained logical
allocation sizes, not driver memory-pool retention, allocation granularity,
or VRAM used by other searchers or processes.
