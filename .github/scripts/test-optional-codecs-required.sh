#!/usr/bin/env bash
set -euo pipefail
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
git -C "$fixture" init -q -b main
git -C "$fixture" config user.name 'Codec classifier test'
git -C "$fixture" config user.email 'fixture@example.invalid'
git -C "$fixture" config commit.gpgsign false
mkdir -p "$fixture/src" "$fixture/docs"
printf 'code\n' > "$fixture/src/lib.rs"
printf 'docs\n' > "$fixture/README.md"
git -C "$fixture" add .
git -C "$fixture" commit -qm initial
initial=$(git -C "$fixture" rev-parse HEAD)
check() {
  local expected="$1" event="$2" before="${3:-}"
  local actual
  actual=$(bash .github/scripts/optional-codecs-required.sh "$event" "$before" "$fixture")
  [[ "$actual" == "$expected" ]] || {
    printf 'Expected %s, got %s: %s\n' "$expected" "$actual" "$*" >&2
    exit 1
  }
}
check false push "$initial"
check true push 0000000000000000000000000000000000000000
check true push
check true pull_request
check true schedule
check true merge_group
check true workflow_dispatch
git -C "$fixture" switch -qc docs-pr
printf 'changed docs\n' >> "$fixture/README.md"
git -C "$fixture" commit -qam 'documentation'
check false push "$initial"
git -C "$fixture" switch -q main
printf 'base code\n' >> "$fixture/src/lib.rs"
git -C "$fixture" commit -qam 'base advancement'
git -C "$fixture" merge -q --no-ff docs-pr -m 'PR merge'
check false pull_request
base=$(git -C "$fixture" rev-parse HEAD)
git -C "$fixture" switch -qc source-pr
mkdir -p "$fixture/future-member"
printf 'new source\n' > "$fixture/future-member/lib.rs"
git -C "$fixture" add .
git -C "$fixture" commit -qm 'new workspace member code'
check true push "$base"
git -C "$fixture" switch -q main
git -C "$fixture" merge -q --no-ff source-pr -m 'PR merge'
check true pull_request
base=$(git -C "$fixture" rev-parse HEAD)
git -C "$fixture" mv src/lib.rs docs/retired.md
git -C "$fixture" commit -qm 'rename source to docs'
check true push "$base"
printf 'Codec classification fixtures: PASS\n'
