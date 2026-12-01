# Follow-up: Rust artifact families, native Zstd reference mode, and packed residual frames

Asus RTX 2060 Max-Q, 4 CPU workers, three rounds per profile, median wall-clock phase totals; shared fleet load varies, so timings from separate processes/runs are not controlled microbenchmarks. All reconstructed bytes compared exactly; GPU zlib members also decoded independently by CPU. Compression includes preparation and encode; read includes decode and restore, excludes storage I/O and GPU session startup.

## Corpus

The same 1323 actual cached C/C++ object pairs (27,722,528 target bytes, 13,470,516 existing Zstd member bytes) were re-extracted and SHA-256 verified against the original manifest. All 1323 remained available. Also sampled retained Rust build outputs under /home/jan/build/sccache-async-cas-response-20261126/target/debug/build: 431 distinct earlier/later same-crate/extension pairs discovered; selected up to six per log-size bucket and kept base+target <=24 MiB. 67 rlib pairs (89,361,550 target bytes), 68 rmeta pairs (69,125,884 target bytes). The JSON manifest records exact paths, sizes and decoded SHA-256. These are real compiler outputs, not verified live native CAS exports. Existing-size column for Rust means newly measured Zstd CLI level 3 rather than an observed physical cache size. Selection by nearest earlier size can bias toward similar artifacts. Source revision/configuration identity is not proven. The Rust corpus and legacy C/C++ corpus are separate.

## Results: Rust (stored MB, compression ms, decode/reconstruct ms)

| Profile | rlib MB | rlib enc | rlib dec | rmeta MB | rmeta enc | rmeta dec |
|---|---:|---:|---:|---:|---:|---:|
| Independent CPU DEFLATE L6 | 14.572 | 357 | 78 | 31.921 | 650 | 94 |
| CPU sparse anchors 1/4 + CPU DEFLATE | 9.190 | 1929 | 49 | 23.108 | 2168 | 65 |
| GPU sparse anchors 1/4 + CPU DEFLATE | 9.115 | 658 | 54 | 22.937 | 791 | 73 |
| Compact control/literal streams | 8.667 | 831 | 87 | 22.154 | 1086 | 109 |
| Compact short exact anchors | 9.605 | 884 | 124 | 21.552 | 1170 | 215 |
| Compact short anchors + sparse XOR patches | 9.682 | 924 | 148 | 20.637 | 1108 | 130 |
| Independent native Zstd L3 | 12.852 | 406 | 61 | 29.026 | 639 | 55 |
| Native Zstd prefix L3 + LDM | 7.297 | 393 | 43 | 21.747 | 615 | 33 |
| Native Zstd prefix L6 + LDM | 6.212 | 1508 | 86 | 21.162 | 1001 | 29 |

GPU anchor preparation on rlib 426 ms vs CPU 1697 ms, rmeta 356 vs 1788 ms for quarter sampling. GPU scatter cold readback was slower than CPU restore: hash8 total decode+restore 243 vs 64 ms for rlib, 238 vs 69 ms for rmeta. GPU copy kernels themselves take low single-digit ms per batch. Do not send host-resident base/output to GPU solely for copying.

Compact transforms use variable-length control words, zigzag relative displacement, separate literal/control streams; optional short changed gaps between same-displacement anchors become sparse XOR patches. Patch variant improved rmeta but regressed rlib versus compact32. Shorter exact matches are not inherently better.

## Actual cache corpus: native Zstd benchmark and packed CUDA

Zstd 1.5.7 dynamic library, 4 workers with per-worker reused contexts; prefix mode resets and attaches the complete earlier blob on each frame, window sized to cover base+target, optional LDM. All frames restored byte-exact. Model framing counts 16 bytes per independent frame, 48 for dependent prefix frames. Existing cache sizes exclude archive framing. CPU prefix LDM3 stored 4,466,337 B in 70.92 ms with 13.55 ms decode; LDM6 stored 4,101,277 B in 219.81 ms with 11.63 ms decode. Excluding the huge bindata object LDM3 stored 4,439,906 B vs 5,350,770 existing bytes. Independent GPU anchor+CPU patch profile stored 4,837,018 B in 279.94 ms, 42.97 ms read. Excluding bindata it stored 4,824,275 B. Native prefix is the stronger host-side baseline.

Packed mode concatenates multiple residual payloads before independent DEFLATE frames and records per-object logical arena offsets and lengths (52 bytes for dependent representation, 20 for independent; 8 bytes framing per frame). It verifies all objects independently after decoding. Total storage charges each shared frame once; per-object choose-smaller is not meaningful. Random read amplification is decoded frame bytes, not compressed I/O bytes; final base materialization and eviction lifecycle are not modeled.

| Frame size | Frames | GPU storage B | GPU enc ms | GPU read ms | CPU codec storage B | CPU enc ms | CPU read ms | p50/p95 inflated bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 64 KiB | 179 | 4409859 | 423.30 | 225.87 | 4541471 | 211.21 | 20.76 | 65536/131072 |
| 256 KiB | 46 | 4341126 | 296.00 | 105.70 | 4476464 | 209.97 | 21.91 | 262144/262144 |
| 1 MiB | 13 | 4326867 | 278.17 | 82.75 | 4464090 | 227.04 | 23.03 | 1048576/1048576 |

Compared with first-pass independent CUDA delta codec (2701 ms compression and 2404 ms read), batching removes much dispatch overhead, although profile and host load also changed. 256 KiB nearly preserves 1 MiB ratio. For randomly accessed small blobs, even 64 KiB can amplify decode substantially. Current host-resident CPU Zstd prefix LDM3 wins on practical throughput; GPU packed compression is more plausible for bulk transfers where device-resident data or CPU offload matters.

Sweep CSVs originally omitted the frame-size value despite a matching header. The recorded invocation value was restored from each filename; all measured values unchanged. Writer corrected and tests exercised compact stream exact reconstruction, truncation, and varint bounds.

## Reproduction

Build the main research example with CUDA and parallel features as in the parent README. --batch supports cpu-hash8, cpu-hash4, gpu-hash8-scatter, gpu-hash4-compact, gpu-hash4-short, gpu-hash4-patch. --packed accepts the same positional arguments plus optional frame size in bytes after profile names (power of two 4096..1048576); scatter is not supported in packed mode.

    artifact_gpu_profile --packed MANIFEST.tsv 4 6 32 cuda:0 3 gpu-hash4-patch 262144

Build the separate native Zstd prefix comparison with the managed compiler wrapper:

    cargo build --locked --offline --release --manifest-path docs/experiments/artifact-gpu-20261201/zstd-prefix/Cargo.toml --target-dir BUILD_DIR
    BUILD_DIR/release/artifact-zstd-prefix-experiment MANIFEST.tsv 4 3 3,6 full,prefix,prefix-ldm

The comparator uses libloading to load libzstd.so.1 at execution time, avoiding a native link-time dependency in the managed runtime. No production dependency changes.

## Native CAS next sample

Live native CAS remains service-account private. A bounded read-only exporter is prepared at ../export-native-sample.py; tested on 270 retained real Rust blobs in a synthetic content-addressed directory, exported 40 distinct candidate pairs (63.5 MB). It recognizes raw rlib/rmeta, groups rlibs by archive-member crate names and rmeta via heuristic token-sketch candidates (not authoritative family identity). It does not open the index, stop services, alter live permissions or mutate cache. It copies at most 512 MiB by default, exports SHA-256 and source CAS IDs plus Zstd L3 baselines; raw-only, compressed physical envelopes excluded. On Asus, run the following as root (destination must not already exist):

    sudo /usr/bin/uv run --no-project --no-cache --offline --python /usr/bin/python3 /home/jan/build/zlib-rs-fast/artifact-gpu-profile-20261201/docs/experiments/artifact-gpu-20261201/export-native-sample.py /var/cache/sccache-native/live/scheduler/blobs /home/jan/build/zlib-rs-fast/native-cas-sample-20261201 --limit-mib 512 --pairs 120

The exported sample belongs to jan. Verify candidate families from result metadata if available. Compare base retention, hot reference cost and random retrieval before selecting a production format; current prototype is a research branch, not deployed.
