# GPU wire codec CPU offload — 2026-12-01

RTX 2060 Max-Q, nvCOMP 5.3.0.16 CUDA13, the same 436 independent native
scheduler CAS objects as the sccache wire-compression CPU audit. All
360,163,795 raw bytes re-exported and SHA256-verified against the earlier
sample; no raw artifact bytes retained in this repository. 1687 independent
256 KiB frames, with standard 32-byte blob and 8-byte frame metadata, raw
frame bypass if compressed size is not smaller. No reference or delta
encoding. Standard CPU libzstd independently decoded every GPU Zstd frame;
GPU decoded CPU Zstd L1 frames and every output compared byte-exact.

CPU reference libzstd 1.5.7 level 1: 102,609,660 bytes, 240.1 MB/s encode,
598.2 MB/s decode (CPU thread time; ~1500 ms and 602 ms). GPU result
99,078,226 bytes for all runs. CPU time now measures the process including
CUDA driver helper threads, not just calling thread; independent validation
and generation of CPU comparison frames excluded. Host-boundary wall encode
includes prepack, allocations, fixed-stride copies and synchronization;
decode reuploads compressed slots and frame lengths, reuses decode buffers,
includes D2H raw. CUDA cleanup CPU counted separately. No persistent device
allocation pool yet. Heavy variable fleet load; throughput is observed
wall rate, not controlled isolated GPU peak. CPU times do not include
the surrounding sccache BLAKE3, TLS, I/O or scheduler.

| Batch cap frames | Sync | Encode host MB/s | Decode host MB/s | Encode CPU ms | Decode CPU ms | Cleanup CPU ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 96 | blocking | 99.4 | 162.1 | 674.8 | 428.0 | 24.0 |
| 16 | blocking | 50.1 | 121.0 | 855.1 | 445.5 | 121.4 |
| 4 | blocking | 17.5 | 47.3 | 2100.9 | 678.9 | 378.1 |
| 1 | blocking | 5.4 | 16.2 | 3827.3 | 1293.1 | 1226.4 |
| 96 | auto | 165.2 | 417.6 | 1780.9 | 694.1 | 20.3 |

Median for 16/96 (three rounds), single round 1/4. GPU execution alone
96 blocking ~253 MB/s encode and 1035 MB/s decode; GPU decoding CPU frames
177.6 MB/s host-boundary and 427.2 ms CPU. Relative to CPU codec baseline,
96 blocking reduces encoding CPU by ~55%, decoding by ~29% (cleanup
separate). Default CUDA synchronization burns more CPU than native CPU
codec on this host. Batch-1/4 offload as implemented is counterproductive.

Earlier 137 MB Acer artifact corpus GPU results (different workload/load)
~188 MB/s encode and 481 MB/s decode including transfers/allocation, 240
and 1061 MB/s kernel. Acer Renoir previous Vulkan independent packed
DEFLATE used GPU matching only: 137.09 MB / (91.946 + 3451.032 ms) =
38.7 MB/s preparation+encode, CPU match/entropy pipeline ~171 MB/s.
No full GPU entropy codec/decode on Renoir tested.

## Practical direction

Retain the existing Zstd wire format. Offload on a process-wide asynchronous
GPU codec service with reusable bounded device and pinned host arenas, a
short deadline-aware coalescing queue across concurrent transfers, blocking
or event-driven completion (no busy-poll), raw/incompressible bypass, and
byte-exact CPU/GPU interoperability. Measure realistic queue dwell,
per-frame p50/p95 latency, CPU usage and malformed-frame failure behavior.
Use CPU for small/latency-critical queues or unsupported adapters. The
decompression API needs careful bounded input/output and failure isolation
before admitting remote frames. GPU offload does not change content IDs,
storage layout, or require GPUs on both hosts. No production GPU backend
enabled. Native missing upload directions tracked separately in
https://github.com/codeandsolder/sccache-deduplicated/pull/609.

## Reproduction

Build the existing nvcomp_batch experiment with managed Cargo, supply
official nvCOMP library path and sample paths TSV (one path per line).
Arguments after chunk size and rounds: zstd independent MAX_FRAMES
blocking|auto. Use exact sample identities from samples.csv and benchmark
CPU and GPU on those same raw bytes. See ../native-cas/README.md for vendor
archive checksum and prior results. The vendor library is not committed.
