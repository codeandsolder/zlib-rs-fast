#!/usr/bin/env bash
# Independent GPU feature builds must not pull the other backend's dependency graph.
set -euo pipefail
cuda_tree=$(cargo tree --locked --no-default-features -p zlib-rs --features cuda --edges normal,build --prefix none --format '{p}')
vulkan_tree=$(cargo tree --locked --no-default-features -p zlib-rs --features vulkan --edges normal,build --prefix none --format '{p}')
case "$cuda_tree" in
    *'wgpu v'*|*'wgpu-core v'*|*'wgpu-hal v'*|*'naga v'*|*'ash v'*|*'pollster v'*)
        printf 'CUDA-only dependency graph contains Vulkan dependencies:\n%s\n' "$cuda_tree" >&2
        exit 1 ;;
esac
case "$vulkan_tree" in
    *'cudarc v'*)
        printf 'Vulkan-only dependency graph contains CUDA dependencies:\n%s\n' "$vulkan_tree" >&2
        exit 1 ;;
esac
[[ "$cuda_tree" == *'cudarc v'* && "$vulkan_tree" == *'wgpu v'* ]]
printf 'GPU feature isolation: PASS\n'
