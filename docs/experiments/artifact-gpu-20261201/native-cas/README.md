# Native CAS, Renoir Vulkan and NVIDIA nvCOMP — 2026-12-01

## Corpus and verification

Read-only native CAS sampling as root via cold-storage SSH; worker on Acer,
scheduler on Asus. Every base and target independently matched the native
BLAKE3 content ID and exported SHA-256. No cache permissions, indexes or
payloads changed. 120 candidate pairs per host; Acer 137,089,874 target bytes
(33 rlib, 87 rmeta), Asus 158,350,808 (65 rlib, 55 rmeta). Acer's sample was
also copied to Asus for hardware comparisons. Baseline is fresh Zstd L3 over
raw blobs, not ZFS physical allocation or an existing wire encoding.

Metadata family validation: archive member crate names for rlib; rustc
-Zls=root on rmeta with the installed compiler matching the metadata version,
using an .rmeta filename. Nine Acer and two Asus rmeta candidate pairs had
different crate names and were excluded from the final family-controlled
runs. Matching names do not prove adjacent versions or identical compilation
configuration. JSON manifests record original candidate identities and the
verified family status. No actual blob contents committed.

## Final matching-family results (median bytes, three rounds)

| Host | Pairs | Raw | Independent Zstd L3 | CPU hash4 | GPU hash4 | GPU hash4 patch | CPU prefix LDM3 | CPU prefix LDM6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Acer | 111 | 135081441 | 48483887 | 32106025 | 31774366 | 26765056 | 29004553 | 27958692 |
| Asus | 118 | 158147597 | 40108743 | 16289563 | 16178290 | 14882294 | 14463922 | 13749838 |

GPU patch encode (preparation + CPU entropy coding) median total on Acer
1323.707 ms, Asus 1169.592 ms; CPU prefix LDM3 507.585 / 273.613 ms,
LDM6 1120.688 / 841.596 ms. CPU hash4 preparation median 2985.874 / 2835.415
ms; GPU hash4 preparation 1063.784 / 732.700 ms.
All tested transforms decoded and restored exactly. Shared fleet load varies.

## Same Acer 120-candidate corpus on both GPUs

Reference-matching preparation (ms), CPU hash4 Acer / Vulkan Acer /
CUDA Asus: rlib 3041.5 / 1270.3 / 236.1; rmeta 1977.2 / 1594.4 / 395.8.
GPU patch plus CPU codec stored rlib 6.236 MB and rmeta 21.485 MB on
Acer, 6.237 and 21.490 MB on Asus. These are exploratory candidate
results, distinct from the final family-controlled runs above.
Renoir uses 32-bit atomic reference indexes via portable WGSL, with exact
CPU match verification. CPU entropy and restoration. Within-stream GPU
DEFLATE matching did not improve Acer throughput. No GPU entropy decoder
implemented for Vulkan.

## NVIDIA comparison

Official nvCOMP 5.3.0.16 CUDA 13 redistributable tested on RTX 2060 Max-Q.
Archive:
https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/linux-x86_64/nvcomp-linux-x86_64-5.3.0.16_cuda13-archive.tar.xz
SHA256 2c36f5af63c37e4afe13d14f912e84130e6a05f07b066547b3e028c4ca54c866.
Dynamic C ABI harness in ../zstd-prefix/src/bin/nvcomp_batch.rs.
No vendor binaries committed. nvCOMP Zstd has a fixed compression mode;
CPU libzstd cross-decoded every generated frame.

On the exact same 58.83 MB exported packed sparse-patch residuals, medians:

| Codec | Chunk KiB | Stored MB | Encode kernel ms | Decode kernel ms | Host-boundary encode ms | Host-boundary decode ms |
|---|---:|---:|---:|---:|---:|---:|
| Zstd | 64 | 28.162 | 305 | 41 | 356 | 88 |
| Zstd | 256 | 27.711 | 281 | 62 | 329 | 106 |
| GDeflate 1 | 64 | 32.326 | 230 | 21 | 307 | 81 |
| Deflate 1 | 64 | 32.146 | 247 | 43 | 325 | 108 |

These measurements are residual codec stages only. Host-boundary encode
includes allocation, transfers and synchronization but not prepacking host
buffers. Decode reuploads compressed slots but reuses workspace/metadata.
Fixed-stride copies overtransfer compared with optimal packed transfers.
Modeled stored bytes include eight bytes per frame, excluding object-level
reference metadata (6240 bytes for 120 objects). Excludes base lifetime,
lookup, physical storage costs, I/O and context startup. Independent full
blob nvCOMP results and slower level-4 GDeflate/Deflate controls in CSVs.
All codecs checked against original input, Zstd also independently decoded
by CPU libzstd. Optional third-party halgari/gpu-zstd-comp (655fb68) build
was blocked in managed runtime package preparation and cancelled, no
performance claim.

## Reproduction and direction

Build the example with managed sccache and features gpu,parallel. Use
--batch with cpu+vulkan:renoir or cpu+cuda:0; profile gpu-hash4-patch.
For packed residual export, append output directory to the packed command
after frame size, with one round; the directory must not already exist.
Each profile's TSV lists exported raw residual batch files. The nvcomp_batch
binary accepts vendor library path, manifest, chunk size, rounds, packing and
codec list (see source). Rebuild with managed sccache. Use the recorded
CAS content IDs to reconstruct samples when still retained.

Prefer CPU prefix Zstd L3 as the initial practical codec; GPU patch is
promising for metadata-heavy inputs but is not a universal improvement over
prefix LDM. GPU offload only where CPU demand or device residency justifies
it. Improve integrated multi-member dispatch and transfer packing before
production consideration. No production deployment.
