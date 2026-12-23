#!/usr/bin/env bash
# Host terminal A. One assigned physical NPU; no exposed HTTP port.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NPU_ID:?Set NPU_ID to a single physical card assigned to this job}"
[[ "$NPU_ID" =~ ^[0-9]+$ ]] || { echo 'Invalid NPU_ID' >&2; exit 2; }
image=${GR_IMAGE:-gr4-ascend:4aaaaeca}
name=${GR_CONTAINER:-gr4-$(id -u)}
assets=${GR_ROOT:-"$PWD/assets"}
out=${GR_RESULTS:-"$PWD/runs"}
apc=${1:-on}
mode=${2:-observe}
[[ "$apc" == on || "$apc" == off || "$apc" == onerec ]] || exit 2
[[ "$mode" == observe || "$mode" == plain || "$mode" == profile ]] || exit 2
[[ -d "$assets/models" ]] || { echo 'Prepare the model in GR_ROOT first.' >&2; exit 1; }
assets=$(cd "$assets" && pwd -P)
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
job="gr17-$apc-$mode-$(date -u +%Y%m%dT%H%M%SZ)-$$"
image_id=$(docker image inspect --format '{{.Id}}' "$image")
args=(--rm --name "$name" --init --shm-size=4g --workdir /gr4
      -e "GR4_SERVER_DIR=/results/$job" -e "GR4_IMAGE_ID=$image_id"
      -e GR_ROOT=/assets -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
      -v "$PWD/scripts:/gr4/scripts:ro" -v "$PWD/configs:/gr4/configs:ro"
      -v "$PWD/grbench:/gr4/grbench:ro" -v "$assets/models:/assets/models:ro"
      -v "$out:/results")
if [[ -d "$assets/datasets" ]]; then
  args+=(-v "$assets/datasets:/assets/datasets:ro")
fi
for node in "/dev/davinci$NPU_ID" /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
  [[ -c "$node" ]] || { echo "Missing $node. Check the host driver and container mapping." >&2; exit 1; }
  args+=(--device "$node")
done
for path in /usr/local/dcmi /usr/local/bin/npu-smi /usr/local/Ascend/driver/lib64 /usr/local/Ascend/driver/version.info /etc/ascend_install.info; do
  [[ -e "$path" ]] || { echo "Missing $path. Adapt driver mounts to this host." >&2; exit 1; }
  args+=(-v "$path:$path:ro")
done
echo "Container: $name. Results: $out/$job. Use Ctrl+C to stop."
if [[ "$apc" == onerec ]]; then
  source_dir="$assets/upstream/vllm-gr-4aaaaeca81d05def8962e1ac951f78291eb24efe"
  [[ -d "$assets/models/OneRec-1.7B" && -f "$source_dir/examples/online_serving/beam_search/quickstart.py" ]] || {
    echo 'Optional check requires the pinned checkout and models/OneRec-1.7B' >&2; exit 1;
  }
  args+=(-v "$source_dir:/gr-source:ro" -e GR_SOURCE=/gr-source
         -e ONEREC_MODEL=/assets/models/OneRec-1.7B)
  exec docker run "${args[@]}" "$image_id" bash scripts/gr.sh onerec
fi
exec docker run "${args[@]}" "$image_id" bash scripts/gr.sh serve "$apc" "/results/$job" "$mode"
