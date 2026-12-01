#!/usr/bin/env bash
# Only a proved documentation/metadata-only tree change may skip codec tests.
# Unknown history, other event types, and diff failures require the tests.
set -euo pipefail
repo="${3:-.}"

case "${1:-}" in
  pull_request)
    # The checked-out PR merge commit's first parent is the actual tested base.
    parents=$(git -C "$repo" show -s --format=%P HEAD) || { echo true; exit 0; }
    read -r base second extra <<< "$parents"
    if [[ -z "$second" || -n "$extra" ]]; then
      echo true
      exit 0
    fi
    ;;
  push) base="${2:-}" ;;
  *) echo true; exit 0 ;;
esac
if [[ ! "$base" =~ ^[0-9a-f]{40}$ ]] || ! git -C "$repo" cat-file -e "$base^{commit}" 2>/dev/null; then
  echo true
  exit 0
fi
# Do not follow renames: moving a source file to documentation still changes code.
# Unknown paths (including any future workspace member) are never exempted.
if git -C "$repo" diff --quiet --no-ext-diff --no-renames --ignore-submodules=none "$base" HEAD -- . \
  ':(top,exclude,literal)README.md' \
  ':(top,exclude,literal)ROADMAP.md' \
  ':(top,exclude,literal)SECURITY.md' \
  ':(top,exclude,glob)docs/**' \
  ':(top,exclude,literal).github/FUNDING.yml' \
  ':(top,exclude,literal)renovate.json'; then
  echo false
else
  echo true
fi
