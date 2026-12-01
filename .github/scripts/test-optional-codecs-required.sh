#!/usr/bin/env bash
set -euo pipefail
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
mkdir -p "$fixture/.github/scripts"
cp .github/scripts/optional-codecs-required.sh "$fixture/.github/scripts/optional-codecs-required.sh"
cd "$fixture"
git init -q -b main
git config user.name 'Codec classifier test'
git config user.email 'fixture@example.invalid'
git config commit.gpgsign false
mkdir -p src docs
printf 'code\n' > src/lib.rs
printf 'docs\n' > README.md
git add .
git commit -qm initial
initial=$(git rev-parse HEAD)
check() {
  local expected="$1"
  shift
  local actual
  actual=$(bash .github/scripts/optional-codecs-required.sh "$@")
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
git switch -qc docs-pr
printf 'changed docs\n' >> README.md
git commit -qam 'documentation'
check false push "$initial"
git switch -q main
printf 'base code\n' >> src/lib.rs
git commit -qam 'base advancement'
git merge -q --no-ff docs-pr -m 'PR merge'
check false pull_request
base=$(git rev-parse HEAD)
git switch -qc source-pr
mkdir -p future-member
printf 'new source\n' > future-member/lib.rs
git add .
git commit -qm 'new workspace member code'
check true push "$base"
git switch -q main
git merge -q --no-ff source-pr -m 'PR merge'
check true pull_request
base=$(git rev-parse HEAD)
git mv src/lib.rs docs/retired.md
git commit -qm 'rename source to docs'
check true push "$base"
printf 'Codec classification fixtures: PASS\n'
