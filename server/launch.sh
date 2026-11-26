#!/usr/bin/env bash
# Launch the native (non-container) vLLM ROCm embedding server.
#
# Prerequisites:
#   * ROCm installed and /dev/kfd + /dev/dri accessible by your user
#   * vLLM built/installed for ROCm (see server/README.md)
#   * the model weights downloadable (or pre-downloaded) from Hugging Face
#
# Usage:
#   ./launch.sh [--port 8000] [--model Qwen/Qwen3-VL-Embedding-2B]
set -euo pipefail

MODEL="${RECALL_MODEL:-Qwen/Qwen3-VL-Embedding-2B}"
PORT="${RECALL_EMBEDDING_PORT:-8000}"
HOST="${RECALL_EMBEDDING_HOST:-127.0.0.1}"
DTYPE="${VLLM_DTYPE:-float16}"
MAX_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
GPU_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

command -v vllm >/dev/null 2>&1 || {
  echo "error: vllm is not installed in PATH." >&2
  echo "       Install a ROCm-compatible vLLM build (see server/README.md)." >&2
  exit 1
}
[[ -e /dev/kfd ]] || { echo "error: /dev/kfd missing (ROCm kernel driver not loaded)" >&2; exit 1; }
[[ -d /dev/dri ]] || { echo "error: /dev/dri missing" >&2; exit 1; }

echo "ROCm devices:"
ls -l /dev/kfd /dev/dri 2>/dev/null || true
python3 - <<'PY' || true
try:
    import torch
    print(f"torch {torch.__version__}, hip={torch.version.hip}, cuda_available={torch.cuda.is_available()}")
except Exception as exc:  # noqa: BLE001
    print(f"warning: torch not importable: {exc}")
PY

ARGS=(
  serve "$MODEL"
  --runner pooling
  --dtype "$DTYPE"
  --host "$HOST"
  --port "$PORT"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_LEN"
)
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  ARGS+=(--api-key "$VLLM_API_KEY")
fi
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  ARGS+=(${VLLM_EXTRA_ARGS})
fi

echo "Launching: vllm ${ARGS[*]}"
exec vllm "${ARGS[@]}"
