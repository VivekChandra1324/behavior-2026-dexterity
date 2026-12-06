#!/bin/bash
# Set up the training code: the BEHAVIOR fork of openpi at the exact commit we trained on, plus our overlay.
#
#   bash scripts/setup_openpi.sh [target_dir]        (default: ./openpi-b1k)
#
# Afterwards:  cd <target_dir> && GIT_LFS_SKIP_SMUDGE=1 uv sync   (installs JAX/CUDA, the lerobot fork, ...)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DST=${1:-openpi-b1k}
BASE=$(cat "$HERE/openpi/BASE_COMMIT")

if [ -d "$DST/.git" ]; then
  # re-running on an existing checkout resets it to the base commit + overlay; refuse if that would lose your work
  ORIGIN=$(git -C "$DST" remote get-url origin 2>/dev/null || true)
  case "$ORIGIN" in
    *wensi-ai/openpi*) ;;
    *) echo "error: $DST is not a clone of wensi-ai/openpi (origin: ${ORIGIN:-none}); use a new directory" >&2; exit 1 ;;
  esac
  OURS=$(cd "$HERE/openpi/overlay" && find . -type f | sed 's#^\./##')
  OTHER=$(git -C "$DST" status --porcelain --untracked-files=no | cut -c4- | grep -vxF "$OURS" || true)
  if [ -n "$OTHER" ]; then
    echo "error: $DST has local changes outside our overlay; commit or stash them, or use a new directory:" >&2
    echo "$OTHER" >&2; exit 1
  fi
else
  GIT_LFS_SKIP_SMUDGE=1 git clone -q -b behavior https://github.com/wensi-ai/openpi.git "$DST"
fi
git -C "$DST" fetch -q origin "$BASE" 2>/dev/null || true
git -C "$DST" checkout -q "$BASE"
git -C "$DST" checkout -q -- .                      # start from a clean tree at the base commit (only overlay files differ)
cp -r "$HERE/openpi/overlay/." "$DST/"              # our modified files (see openpi/CHANGES.md)
echo "openpi at $BASE + overlay -> $DST"
git -C "$DST" status --short
echo
echo "Next: cd $DST && GIT_LFS_SKIP_SMUDGE=1 uv sync"
