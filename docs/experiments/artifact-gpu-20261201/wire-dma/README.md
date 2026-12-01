# Persistent pinned DMA for native CAS wire Zstd — 2026-12-01

RTX 2060 Max-Q, CUDA 13, nvCOMP 5.3.0.16. Same 436 native CAS objects
(360,163,795 bytes, 1687 independent 256 KiB frames) as the exact
[previous CPU/GPU audit](../wire-offload/README.md). Every exported object
matched the previous SHA256. No cache payloads are committed.
CPU Zstd1 reference 102,609,660 wire bytes, 1500/602 ms encode/decode
thread CPU time. GPU Zstd 99,078,226 wire bytes. All modes validate
CPU decoding GPU frames and GPU decoding CPU frames across the whole
corpus before timing. Timings exclude validation, initial allocations,
CPU reference frame generation, TLS, BLAKE3, and actual network I/O.
CPU time is process CPU time including CUDA helpers. Variable shared
fleet workload; comparisons across runs are not controlled peak rates.

## Final comparison: persistent arenas, 96 frames, 2 streams
Median of three rounds on final code (dma-final-96-2.csv).
| Mode | Encode MB/s | Decode MB/s | Encode CPU ms | Decode CPU ms |
| --- | ---: | ---: | ---: | ---: |
| Fixed slots | 248.6 | 817.1 | 78.83 | 28.67 |
| Per-frame DMA | 257.7 | 959.6 | 92.02 | 30.46 |
| GPU packing | 258.2 | 908.2 | 75.55 | 26.28 |
| Batched DMA | 266.6 | 948.3 | 64.55 | 30.02 |

Batched DMA is the best balanced implementation. Approximately 95.7%
encode and 95.0% decode CPU time avoided compared to earlier CPU-only
codec baseline. Earlier independent run batched 265.7/999.7 MB/s,
93.3/33.3 CPU ms; first preliminary run had comparable throughput.
Payload DMA bytes encode fixed slots 884,527,840 vs exact-size
459,214,604; decode 884,527,840 vs 462,746,076. Metadata DMA separate.
GPU compressed output copies include actual compressed frames, even if
the wire framing would choose a raw frame; raw bypass is modeled in
stored_bytes. First preliminary CSV decode stored_bytes counted decoded
bytes, not the input wire length; subsequent CSVs correct it. First
preliminary per-frame submission interleaved writes and DMA of disjoint
regions; final code fills pinned input before DMA. Use final comparison.

## Batch and stream sensitivity
| Batch | Streams | Encode MB/s | Decode MB/s | Encode CPU ms | Decode CPU ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 10.4 | 41.8 | 799.8 | 482.2 |
| 4 | 2 | 38.6 | 121.6 | 241.1 | 164.9 |
| 16 | 2 | 105.7 | 366.1 | 130.5 | 64.5 |
| 96 | 1 | 215.3 | 721.5 | 97.2 | 33.0 |
| 96 | 2 | 266.6 | 948.3 | 64.6 | 30.0 |
| 96 | 3 | 249.4 | 1161.7 | 102.3 | 31.7 |

1 and 4 one measured round; 16 and 96 three. Redundant single-frame
per-copy decode variant was stopped after batched encode/decode and
per-copy encode completed. Persistent workspace sizes at 96 frames:
1 stream 50.34 MB pinned / 262.59 MB device; 2 streams 100.68 / 525.17;
3 streams 151.02 / 787.76. Device workspace includes vendor codec scratch.
Small batches remain poor latency/throughput choices. Production queue
should use deadline-aware coalescing, reusable bounded allocations,
CPU admission for latency-sensitive small transfers, sleeping completion.

Direct file pread into pinned buffers also validated. Under heavy load,
96-frame two-stream encode with actual file reads: 103–148 MB/s depending
on mode, ~0.89–0.94 seconds process CPU for 360 MB, including filesystem
read costs. No separate user-space staging copy, but ZFS logical reads
still require filesystem work. No GPUDirect storage or NIC-to-VRAM claim.
Decode used CPU-generated frame input in memory in both modes. Actual
sccache hashing/TLS/I/O pipeline still needs profiling.

## Architecture / reproduction

Rust prototype in ../zstd-prefix/src/bin/nvcomp_batch/dma.rs. Persistent
cudaHostAlloc and device allocations, nonblocking streams and blocking
events. Exact contiguous H2D/D2H plus GPU pack/unpack, per-frame
cudaMemcpyAsync or CUDA 13 cudaMemcpyBatchAsync. The packed output length
and statuses are checked before data download; frame bytes verified in
both directions outside timing. Two waves of transfers/codec can
overlap. This is a trusted-input benchmark, not a production remote
decoder or a fully integrated transport. NVRTC packs/unpacks on sm_75.
Use managed cargo build --locked --offline --release --bin nvcomp_batch
and run nvcomp_batch dma LIB MANIFEST 262144 BATCH STREAMS ROUNDS
slots,precise,packed,batched [memory|file]. Source corpus identities in
../wire-offload/samples.csv. Vendor archive checksum in native-cas README.
Renoir host allocations verified separately: [Vulkan results](../vulkan-host/README.md).
