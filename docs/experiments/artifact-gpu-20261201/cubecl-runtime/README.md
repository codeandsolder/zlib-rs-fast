# CubeCL runtime evaluation (2026-12-01)

Pinned released CubeCL 0.11.4 (upstream tag d092bd99b1323d58c3c58c042da237b46bb17dfd), MIT/Apache-2.0. Standalone benchmark uses the same Rust XOR kernel for CUDA and Vulkan, reusable device allocations, three modes: resident (kernel plus completion, same resident input), normal (host clone, upload, kernel, readback), staged (explicit staging before upload). No compression benchmark is implied by these modes. Host elapsed/process CPU time include runtime overhead; raw versus padded bytes reported separately. CAS files re-exported read-only and SHA256-verified; some original blobs were evicted.

## Source audit

- CUDA storage uses pooled pinned host memory and asynchronous H2D/D2H (and pitched copies). Public staging is blocking, copies existing Bytes into pinned storage, skips already-pinned Bytes; automatic staging may fall back to heap. Custom Bytes AllocationController can represent pinned storage, but ownership interoperability needs validation.
- Vulkan native buffer allocation maps coherent host-visible device-local memory for integrated GPUs. Idle-queue write_mapped avoids a transfer buffer but still copies input bytes into the mapped allocation. Standard read_resources always copies to a staging buffer, then maps it. Public Vulkan staging is unsupported; no upstream public caller-owned VK_EXT_external_memory_host import path found.
- Client get_resource obtains a managed device resource with protected lifetime, but does not expose an ordered external CUDA stream to safely submit host library operations. CUDA uses the primary context. Upstream [direct buffer passing #291](https://github.com/tracel-ai/cubecl/issues/291) remains open; [external CUDA stream #1443](https://github.com/tracel-ai/cubecl/pull/1443) closed unmerged. External PTX kernel support is not equivalent to nvCOMP host library interop.
- CUDA events use CU_EVENT_DEFAULT; source alone does not establish low process CPU consumption while waiting.
- Cargo lock resolves 514 packages (including optional backends); CUDA depends on cubecl-llvm/tracel-llvm-bundler even when C++ backend is selected. This is a substantial compute framework, not a tiny DMA layer.

## Decision

Promising portable kernel frontend. Do not replace the proven native CUDA DMA/UMA buffer paths with standard CubeCL I/O until caller-owned memory and stream interoperability are implemented and measured. Keep a thin shared job/ownership/deadline layer separate from kernel DSL and vendor codecs. The benchmark is intentionally standalone and adds no dependency to production zlib-rs-fast.

Source locations at the pinned revision: crates/cubecl-runtime/src/client.rs, crates/cubecl-wgpu/src/backend/vulkan.rs and compute/stream.rs, crates/cubecl-cuda/src/compute/events.rs and runtime.rs.

See [ZFS offload prior art](../zfs-offload/README.md) for a separate filesystem-level integration investigation.

## Build and sample status

On 2026-12-01, re-exported 292 verified Acer CAS blobs (116,668,397 bytes) and 435 verified Asus CAS blobs (260,111,683 bytes); exact sample identities in samples/. Managed CUDA build initially failed with scheduler HTTP 409. Managed retry reached CUDA/LLVM dependencies; Vulkan retry reached WGPU/SPIR-V dependencies. Neither completed within the evaluation session. Both scoped build containers stopped; temporary exports/build directories removed. No measured CubeCL runtime performance or completed kernel validation yet.

Reproduce with nightly-2026-11-26 and the existing managed compiler: build this standalone crate with --locked --release --no-default-features --features vulkan (Acer) or cuda (Asus). Export verified samples and a text manifest of file paths; run cubecl-runtime-experiment integrated|cuda MANIFEST 1|8|24 3.
