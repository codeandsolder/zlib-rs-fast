# GPU artifact-version compression experiment

2026-12-01, Asus, RTX 2060 Max-Q 6 GB, CUDA 13.4. Base revision a3dfd07.
Experimental code, not a production storage format or deployment.

## Actual compiler-cache corpus

Read-only scan of /home/jan/.cache/sccache on Asus, retained legacy
ZIP cache entries with Zstd object and dependency members. 3031 archives,
2650 with obj/d members. Matched by dependency-file output path and
first source token, giving 1323 repeated groups; oldest and newest
entry by mtime and key, distinct decoded object SHA-256 for each pair.
Two NVIDIA driver builds, not established to be successive source
revisions (compiler/configuration differences may contribute).
34,062,352 reference bytes, 27,722,528 target bytes, 13,470,516
existing compressed target object bytes. Source/target cache keys
and decoded hashes in cache-sample/corpus-identities.csv.
No object data committed. Current root-owned native CAS (including
Rust outputs) is not part of this sample.

Initial 19-pair size-stratified screen: largest ten by compressed
object size and nine quantiles of the remaining sorted population.
Full batch uses all 1323 pairs, three batches capped at 24 MiB combined
base/target data, persistent GPU context and disjoint per-pair hash
tables. Four CPU workers, DEFLATE L6, GPU search budget 32, independent
1 MiB zlib members. CPU+CUDA denotes GPU reference matching with CPU
codec. Three rounds per profile. No dedicated isolation from other
fleet load; timings noisy. All tested reconstructed objects and all
CUDA-produced zlib members cross-checked byte for byte with CPU decode.

## Full corpus (median stored bytes)

| Profile | Stored bytes |
|---|---:|
| Existing Zstd object members | 13470516 |
| CPU independent DEFLATE | 14055719 |
| Fine CDC + CPU DEFLATE | 5621981 |
| GPU content anchors 1/8 + CPU DEFLATE | 5064971 |
| GPU content anchors 1/4 + CPU DEFLATE | 5043816 |
| Independent CUDA DEFLATE | 13907501 |
| GPU content anchors 1/8 + CUDA DEFLATE | 4923819 |

Storage savings assume an already available base; the largest object
dominates (8,119,746 existing bytes; 14,629 bytes for 1/4 anchors + CPU
DEFLATE in the 19-pair test). Excluding it, the 19-pair CUDA delta
screen saved 15.25% over existing Zstd. The full-corpus savings are
not a prediction for current native Rust CAS or a fleet hit-rate model.

Current CUDA codec is launch/latency limited for many small members:
full batch encode is seconds versus hundreds of milliseconds on CPU.
Hybrid GPU matching reduces storage but its index/build/transfer/host
extension costs must be included; no consistent throughput win over
fine CDC or independent CPU DEFLATE. GPU sparse content-selected
anchors avoid most random table probes; exact host verification is
mandatory. The same bytes may be represented by different valid
anchor matches due to atomic index construction order.

## Reproduction

Build with managed sccache (do not override cache wrapper):

    cargo build --locked --release -p zlib-rs --features cuda,parallel --example artifact_gpu_profile -Z unstable-options --artifact-dir <artifact-directory>

For a single decoded base/target object:

    artifact_gpu_profile BASE TARGET 4 6 32 cpu+cuda:0 3 full,aligned,cdc-small,gpu-hash8,gpu-hash4
    artifact_gpu_profile BASE TARGET 4 6 32 cuda:0 3 full,gpu-hash8

For the corpus, reconstruct local raw files from the cached ZIP obj
members using the recorded cache keys (first and second hex chars
are directory shards) and zstd -dc. Check decoded SHA-256. Supply a
tab-separated manifest of base raw path, target raw path, existing
target Zstd payload byte count:

    artifact_gpu_profile --batch MANIFEST.tsv 4 6 32 cpu+cuda:0 3 full,cdc-small,gpu-hash8,gpu-hash4
    artifact_gpu_profile --batch MANIFEST.tsv 4 6 32 cuda:0 3 full,gpu-hash8

Raw CSVs are in cache-sample/. Release-binary controls from earlier
experiments are kept separately and are not compiler-cache evidence.

## Limitations and next design

The modeled byte count includes 8 bytes per member, 8 bytes target
length and 32 bytes reference ID for dependent representations. No
persistent delta container or retention mechanism is implemented.
Reference lifetime, dependency accounting, full output digest, repair,
materialization, selection and independent decoder error coverage
are production prerequisites. Reference bytes must be charged when
not already retained; no delta chains initially. Current native ZFS
CAS can expose raw immutable bytes, so compression should be evaluated
separately for storage and transport. CUDA anchor and codec contexts
do not share a single admission budget yet. Small-object GPU codec
should not be enabled without a real batched multi-member kernel.

Native CAS, Radeon and nvCOMP follow-up: [native-cas results](native-cas/README.md).

GPU wire-offload and CPU-time experiment: [wire-offload results](wire-offload/README.md).

Persistent pinned DMA and shared host memory: [RTX wire DMA](wire-dma/README.md) · [Renoir import](vulkan-host/README.md).
