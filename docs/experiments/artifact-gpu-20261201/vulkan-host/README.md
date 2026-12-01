# Renoir imported-host-memory experiment

Acer: AMD Renoir 7-CU integrated GPU, Mesa RADV 26.3.1.
VK_EXT_external_memory_host, minimum alignment 4096 bytes, external host
allocation storage buffers IMPORTABLE. Allocation imported via
vkGetMemoryHostPointerPropertiesEXT and VkImportMemoryHostPointerInfoEXT.
Selected memory type 5, HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (0xe).
No vkMapMemory on imported allocations; ordinary aligned CPU-owned memory
is read from files and used directly by the shader. The GPU writes into
a second CPU-owned imported buffer. Explicit host→shader and shader→host
memory barriers, blocking fence before CPU accesses, no transfer/staging
buffer. Conventional persistently mapped coherent Vulkan memory used as
a comparison.

332 of 440 Acer sample identities from native CAS audit still existed,
all SHA256-verified; 146,139,781 bytes. Actual input files read directly
into host allocation (not generated synthetic test data). GPU performs
a reversible XOR transformation and output is compared byte-exact
across the entire corpus in a separate validation pass for each mode.
This measures direct host-memory compute access and submission/fence
overhead, not a Zstd compressor or decompressor. Each mode uses three
measured rounds; host read and shader dispatch/fence timings separate.

| Mode | Buffer | Median GPU ms | MB/s logical | GPU process CPU ms |
| --- | ---: | ---: | ---: | ---: |
| Imported | 1 MiB | 302.034 | 483.9 | 24.257 |
| Imported | 8 MiB | 39.155 | 3732.4 | 4.191 |
| Imported | 24 MiB | 27.690 | 5277.7 | 2.259 |
| Mapped | 1 MiB | 145.424 | 1004.9 | 17.806 |
| Mapped | 8 MiB | 36.008 | 4058.5 | 2.672 |
| Mapped | 24 MiB | 27.439 | 5326.0 | .670 |

Rates count original bytes processed, shader reads and writes each byte
(roughly twice the logical rate in memory traffic). Host file-read timing
varies substantially under shared system load and warmup; order was
imported then mapped, not a controlled filesystem comparison.
The sample is not a request-weighted live network trace. Native cache
contents are not committed. Input identities and raw measurements are.

## Reproduce

From the experiment directory, compile the shader into a scoped scratch
directory with glslangValidator -V transform.comp -o PATH/transform.spv.
Use the managed Rust toolchain: cargo build --locked --offline --release
--target-dir PATH/target. Run the binary with transform.spv,
manifest.tsv (one absolute sample path per line), buffer MiB (1, 8, 24),
rounds (3). Use the sample IDs in results/verified.csv. Keep test artifacts
outside the source tree and remove them after collecting results.
