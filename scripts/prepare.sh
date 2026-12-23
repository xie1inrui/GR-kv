#!/usr/bin/env bash
# One-time preparation on the Linux host (or a compatible online build machine).
set -euo pipefail
cd "$(dirname "$0")/.."
REV=4aaaaeca81d05def8962e1ac951f78291eb24efe
export GR_ROOT=${GR_ROOT:-"$PWD/assets"}
image=${GR_IMAGE:-gr4-ascend:4aaaaeca}
mode=${1:-all}
if [[ "$mode" == all || "$mode" == image ]]; then
  [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    echo 'The pinned upstream image targets Linux aarch64. Use a compatible ARM64 builder.' >&2
    exit 1
  }
  docker buildx version
  source_dir="$GR_ROOT/upstream/vllm-gr-$REV"
  if [[ ! -e "$source_dir" ]]; then
    git init "$source_dir"
    git -C "$source_dir" remote add origin https://github.com/vllm-project/vllm-gr.git
  fi
  if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$source_dir" fetch --depth 1 origin "$REV"
    git -C "$source_dir" checkout --detach "$REV"
  fi
  [[ $(git -C "$source_dir" rev-parse HEAD) == "$REV" && -z $(git -C "$source_dir" status --porcelain) ]] || {
    echo 'Expected a clean pinned GR checkout. Leave existing work intact and use a fresh GR_ROOT.' >&2
    exit 1
  }
  (cd "$source_dir" && docker buildx bake -f docker/npu-ci.hcl --load --set "npu.tags=$image" npu)
  docker image inspect --format '{{.Id}} {{.Architecture}}' "$image"
fi
if [[ "$mode" == all || "$mode" == data ]]; then
  python3 scripts/assets.py qwen17
  python3 scripts/assets.py games
  python3 scripts/assets.py qwen17 --check
  python3 scripts/assets.py games --check
elif [[ "$mode" != image ]]; then
  echo 'Usage: bash scripts/prepare.sh [all|image|data]' >&2
  exit 2
fi
