# GPU codec and runtime evaluation for native CAS (2026-12-01)

## Decision

Use a bounded, shared codec executor at the existing CAS frame boundary (sccache-deduplicated #623). Preserve independent 256 KiB standard Zstd frames, decoded content identities, raw bypass and the existing representation. Start with native CUDA/nvCOMP, reusing the measured persistent DMA implementation. Port the MIT DirectStorage Zstd decoder to Vulkan for portable decoding. Do not introduce CubeCL as a mandatory dependency merely to call nvCOMP; revisit its kernel language and fork only where buffer/stream interop or demonstrated portable kernel work warrants it. ZFS is outside this evaluation.

## Matched real CAS corpus

SHA256-verified surviving original blobs; original object boundaries retained. Acer: 244 objects, 108345917 bytes, 596 frames. Asus: 435 objects, 260111683 bytes, 1305 frames. Independent 256 KiB chunks, raw bypass, 32 bytes/object and 8 bytes/frame accounting. Three measured rounds after an unmeasured byte-exact round-trip verification of each frame. Times are medians, CPU time includes the process's host orchestration, driver and entropy work, excludes corpus load/JIT/setup and validation. Loaded fleet, so wall time varies. No production service changes.

| Host | Codec | MB/s | CPU ms | Encoded bytes |
|---|---|---:|---:|---:|
| Acer | CPU Zstd level 1 | 442.1 | 241.326 | 36736639 |
| Acer | OpenCL match + CPU entropy | 98.5 | 344.298 | 42164523 |
| Asus | CPU Zstd level 1 | 175.0 | 1092.942 | 82405586 |
| Asus | OpenCL match + CPU entropy | 99.3 | 1602.995 | 95181115 |

Hybrid transfers 131930720 / 305997824 bytes of compact ZSTD_Sequence records on Acer/Asus, respectively. The GPU sequence finder and assembly preserve exact per-subchunk lengths; CPU entropy uses validated external sequences and minimum match length 3. This implementation is not competitive, even though its blocking copy path could still be optimized. Full GPU entropy is the more promising direction.

## Runtime comparison

Reversible XOR transform, same host corpus, 8 MiB allocations, three rounds after validation. Logical throughput excludes padding in numerator. Resident repeatedly transforms an already uploaded input; other modes include host-device operations and validation is outside timed rounds. OpenCL imported mode uses CL_MEM_USE_HOST_PTR and page-aligned mmap; pointer aliasing on map is not proof of physical zero-copy, especially on discrete GPUs. Neither this nor the previous native Vulkan experiment is a complete codec benchmark.

| Mode | Acer MB/s | Acer CPU ms | Asus MB/s | Asus CPU ms |
|---|---:|---:|---:|---:|
| Resident | 6178.1 | 2.3 | 11893.0 | 21.5 |
| Copy | 2473.5 | 21.5 | 930.2 | 202.2 |
| Mapped | 1360.9 | 40.8 | 819.1 | 196.2 |
| Imported | 1195.9 | 38.7 | 854.9 | 199.4 |

Full 1/8/24 MiB results and verified object manifests are under results/. CubeCL 0.11.4 managed CUDA and Vulkan builds were stopped after about 20 minutes without a benchmark binary. No runtime comparison against CubeCL is claimed. The attempted full WGSL encoder build on Acer also did not reach a runnable binary. Build logs retained; temporary source downloads/build trees removed.

## Portable codec candidates

- Microsoft DirectStorage Zstd, MIT, revision 1a68f632f0c88cb69d393b02343d0f5bddc932a7: all 33 shaders compiled on Linux to Vulkan 1.2 and passed spirv-val. Host-side dispatch, resource bindings, synchronization, correctness on actual frames and performance still need implementation/testing. No GPU decode run claimed.
- AMD hipCOMP-core, 03df9f7369211ee15d370817165224c73fdc9a46: experimental Zstd decoding, no complete Zstd encoder; device/runtime compatibility on Renoir unverified.
- halgari/gpu-zstd-comp, 655fb68b77b9ad01cd402817a526c2a2ebf4ace2: complete portable GPU encoder, 64 KiB frames, no decoder; no redistribution license located. Do not vendor/fork for distribution without permission.
- AMDcompressor, c08e98343abe094e912b1dd9dfadfc5523dfb299, MIT: benchmark above adapts its OpenCL match kernels.
- bea4dev/cozip, 85a1e17b74882506c2f2f12a2b092ee72e9a3d7f, MIT: custom PDeflate and hybrid work; does not provide equivalent Zstd frames.
- Rihoj/gpusqz, 7f006fda1a8831512776da18f2140649f23fad77: custom CUDA/Vulkan codec; packaging license explicitly not open source.
- BinSquare/lz4_gpu, 292add428454443bbabad70ebed226aeae7eba9b: GPU decode, CPU encode; lower compression ratio than measured Zstd.

## Reproduction

Use the verified manifest to export matching local CAS objects. Run with uv:

    uv run --no-project --offline --no-cache --python /usr/bin/python3 bench.py transform MANIFEST 8 3
    uv run --no-project --offline --no-cache --python /usr/bin/python3 bench.py hybrid MANIFEST 32 3 PATH/AMDcompressor/src/kernels.cl

DXC Linux release v1.9.2609, archive SHA256 96faadc7f5c282d2ffda49804beb4c3ee38127bc252b723234e3c5cdf7aa39a1. From DirectStorage zstd/zstdgpu directory, for each Shaders/*.hlsl:

    dxc -spirv -fspv-target-env=vulkan1.2 -fvk-use-dx-layout -fvk-t-shift 100 0 -fvk-u-shift 200 0 -T cs_6_0 -E main -I srt_headers -Fo OUTPUT.spv INPUT.hlsl
    spirv-val --target-env vulkan1.2 OUTPUT.spv

See results/asus/spirv-status.csv. Shader compilation alone is not validation of host descriptors or decoder behavior.

## Integration gates

Batch independent frames across concurrent transfers, use bounded read-ahead, pinned buffers and explicit ownership leases; separate CPU and GPU admission by queue delay, work and memory. Preserve ordering, cancellation, integrity checks and no-GPU operation. Measure p50/p95/p99 queue/response time, throughput, CPU and memory. Existing raw bypass and opaque archive behavior stay unchanged. nvCOMP Zstd decode requires valid inputs; do not send unvalidated remote compressed frames to it. Verify exact physical representations before trusted GPU decoding or use a robust bounded decoder. The content hash after decode is not an input validity check.

Tracking: https://github.com/codeandsolder/sccache-deduplicated/issues/623 .
