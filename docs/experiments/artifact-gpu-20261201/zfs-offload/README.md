# GPU offload for OpenZFS — prior art and integration boundary (2026-12-01)

## Verified prior art

- [OpenZFS ZIA PR #13628](https://github.com/openzfs/zfs/pull/13628), open as of 2026-12-01. LANL's ZFS Interface for Accelerators extends the write pipeline across compression, checksum, RAIDZ and write, retaining accelerator-owned data. Decompression hooks exist; the full read pipeline is not offloaded. Onload/restart fallback exists. The proposal disables encryption/dedup and disables aggregation for offloaded ABDs; not a drop-in production solution. Original tests used Linux 5.13/5.14.
- [DPUSM](https://github.com/hpc/dpusm), inspected revision beb999eb52ddbeaa0cb796b7a27db5fd7dc746ff. Provider API uses opaque allocation handles, optional scatterlist transfers, synchronous compress/decompress/checksum callbacks, RAID generation/recovery and block-device write/flush completion callbacks. Defines Zstd levels, LZ4, gzip, Fletcher and SHA variants. Examples are software stub providers, not CUDA/Vulkan.
- [zalgo RFC #19129](https://github.com/openzfs/zfs/pull/19129), open; alternate algorithm registration, benchmarking and selection. Prototype checksum/cipher/MAC; compression is proposed, not implemented there. Not a replacement for ZIA's device-resident pipeline.
- Intel QAT and QZFS are existing precedents for dedicated hardware acceleration, distinct from general-purpose GPU execution.
- NVIDIA GPUDirect Storage's ZFS compatibility path is not a native ZFS-to-VRAM P2P DMA implementation. Direct storage DMA and filesystem compute offload are different problems.

## Local systems and disk format

Acer and Asus run OpenZFS 2.4.4. Relevant datasets have 128 KiB recordsize; Acer zstd, Asus native CAS zstd-1. In [module/zstd/zfs_zstd.c at zfs-2.4.4](https://github.com/openzfs/zfs/blob/zfs-2.4.4/module/zstd/zfs_zstd.c), compression uses magicless Zstd, no checksum or content-size fields, and an 8-byte ZFS wrapper (big-endian compressed length and version/level). Physical block padding and checksum, compression level semantics, compressed ARC/L2ARC and allocation must remain correct. nvCOMP's fixed encoder must not be represented as arbitrary high Zstd levels. On-disk compatibility is essential; use existing formats.

## Proposed experiment, not yet implemented

Start with libzpool or a disposable pool, never the active root/cache pools. A kernel-side provider with bounded preallocated shared buffers and a userspace GPU executor can use CUDA or Vulkan without embedding either userspace runtime into ZFS. Evaluate shared ownership and page mapping, batched submission and blocking completion, exact CPU/GPU codec interoperability, per-block CPU fallback, cancellation/reset/timeout, boot and memory-reclaim dependencies. No synchronous dependency on allocations or filesystem I/O by the daemon while the filesystem waits for it. No novel on-disk format.

Replay realistic 128 KiB and smaller blocks and report queue depth, end-to-end latency quantiles, compression ratio, CPU use and throughput. Prior sccache GPU DMA result (267/948 MB/s at 96 x 256 KiB frames) does not establish ZFS performance: 96 x 128 KiB batches can take ~126 ms to fill at 100 MB/s. Dispatch by deadlines, not mandatory full batches. Evaluate individual compression/checksum paths before chaining on-device RAIDZ/checksum/compression. CPU fallback is essential for filesystem availability when GPU or service is absent, especially boot/reclaim.
