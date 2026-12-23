#!/usr/bin/env bash
# Run on a single allocated Ascend NPU inside the matching vLLM-GR environment.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export VLLM_GR_TARGET_DEVICE=npu VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
REV=4aaaaeca81d05def8962e1ac951f78291eb24efe
ACTION=${1:-help}
PORT=${PORT:-8000}
if [[ "$ACTION" == help ]]; then
  echo 'Usage: bash scripts/gr.sh check | onerec | serve on|off RUN_DIR [observe|plain|profile]'
  exit 0
fi
check_gr() {
  python3 -m vllm_gr.entrypoints.cli.main check-env --gr --npu
  vllm check-env --gr --npu
}
case "$ACTION" in
  check)
    python3 scripts/ascend_info.py --device 0
    check_gr
    ;;
  onerec)
    : "${GR_SOURCE:?Set GR_SOURCE to the pinned vllm-gr checkout}"
    : "${ONEREC_MODEL:?Set ONEREC_MODEL to a trusted local OneRec-1.7B snapshot}"
    [[ -d "$ONEREC_MODEL" && -f "$GR_SOURCE/examples/online_serving/beam_search/quickstart.py" ]]
    [[ "$(git -c safe.directory="$GR_SOURCE" -C "$GR_SOURCE" rev-parse HEAD)" == "$REV" ]] || { echo 'Unexpected GR revision' >&2; exit 1; }
    check_gr
    python3 "$GR_SOURCE/examples/online_serving/beam_search/quickstart.py" \
      --model "$ONEREC_MODEL" --constraint-backend npu --workdir "${GR4_SERVER_DIR:-runs/onerec}"
    ;;
  serve)
    case "${2:-}" in
      on) APC=--enable-prefix-caching ;;
      off) APC=--no-enable-prefix-caching ;;
      *) echo 'Specify on or off for prefix caching' >&2; exit 2 ;;
    esac
    : "${3:?Supply a new local run directory}"
    MODE=${4:-observe}
    MODEL=$(python3 scripts/assets.py qwen17 --check)
    mkdir -p "$(dirname "$3")"
    mkdir "$3"
    RUN=$(cd "$3" && pwd)
    echo "Server directory: $RUN"
    exec > >(tee "$RUN/server.log") 2>&1
    python3 scripts/ascend_info.py --device 0 > "$RUN/device.json"
    check_gr
    printf '%s\n' "$REV" "$APC" "$MODE" > "$RUN/server-settings.txt"
    cp configs/gr-qwen17.yaml "$RUN/gr.yaml"
    case "$MODE" in
      observe)
        python3 -m grbench.observe "$RUN/overlay"
        export GR4_LOOKUPS="$RUN/lookups.jsonl"
        export PYTHONPATH="$RUN/overlay:$PYTHONPATH"
        python3 -c 'import os, pathlib, vllm_gr; assert pathlib.Path(vllm_gr.__file__).resolve().parent == pathlib.Path(os.environ["GR4_LOOKUPS"]).parent / "overlay/vllm_gr"'
        ;;
      plain) ;;
      profile)
        # msprof follows the server launch; stop this short run separately.
        command -v msprof >/dev/null
        ;;
      *) echo 'Expected observe, plain or profile' >&2; exit 2 ;;
    esac
    CMD=(vllm serve "$MODEL" --gr --config "$RUN/gr.yaml" --served-model-name gr17
         --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 1 --dtype bfloat16
         --max-model-len 2048 --max-num-seqs 128 --max-num-batched-tokens 2048
         --max-logprobs 128 --block-size 128 --no-enable-chunked-prefill
         --kv-cache-memory-bytes 23622320128 --async-scheduling --enforce-eager "$APC")
    if [[ "$MODE" == profile ]]; then
      printf -v APP '%q ' "${CMD[@]}"
      exec msprof --output="$RUN/profile" --application="$APP"
    fi
    exec "${CMD[@]}"
    ;;
  *) echo 'Unknown action. See bash scripts/gr.sh help' >&2; exit 2 ;;
esac
