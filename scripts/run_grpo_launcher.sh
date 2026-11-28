#!/usr/bin/env bash
# Hardware-aware single-GPU launcher. Default is a dry plan: no installs, no grader call.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="dry-run"
BACKEND="auto"
LIVE_GRADER=0

usage() {
  cat <<'EOF'
Usage: scripts/run_grpo_launcher.sh [--dry-run] [--mode MODE] [--backend BACKEND] [--live-grader]

  --mode       dry-run (default) | offline-score | prep-rocm | train-blackwell
  --backend    auto (default) | cuda | rocm
  --dry-run    same as --mode dry-run
  --live-grader  require WHITE_CIRCLE_API_KEY to be set. The value is never printed.

CUDA Blackwell 96GB uses configs/qwen3_4b_single_gpu_grpo.yaml (flash_attention_2).
AMD MI300X 192GB uses configs/qwen3_8b_rocm_sdpa.yaml (sdpa).
ROCm checkpoints stay on /mnt/workspace/halo-grpo. Other backends use ./runs/halo-grpo.
This script never pip-installs flash-attn on ROCm and never replaces a ROCm torch with CUDA wheels.

offline-score runs scripts/dry_run_pipeline.py. It does not call the events API.
Interpreter order: PYTHON_BIN if set, then .venv/bin/python, then python3.12, then python3.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --mode)
      MODE="${2:?--mode needs a value}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --backend)
      BACKEND="${2:?--backend needs a value}"
      shift 2
      ;;
    --backend=*)
      BACKEND="${1#*=}"
      shift
      ;;
    --live-grader)
      LIVE_GRADER=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  dry-run|offline-score|prep-rocm|train-blackwell) ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac

case "$BACKEND" in
  auto|cuda|rocm) ;;
  *)
    echo "unknown backend: $BACKEND" >&2
    exit 2
    ;;
esac

detect_backend() {
  if [[ -n "${ROCM_PATH:-}" || -d /opt/rocm ]]; then
    printf '%s\n' rocm
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    printf '%s\n' cuda
    return
  fi
  printf '%s\n' none
}

if [[ "$BACKEND" == "auto" ]]; then
  RESOLVED="$(detect_backend)"
else
  RESOLVED="$BACKEND"
fi

# A ROCm process must not be handed a CUDA wheel or a flash-attn build.
refuse_rocm_cuda_overwrite() {
  if [[ "$RESOLVED" != "rocm" ]]; then
    return 0
  fi
  echo "refusing to overwrite ROCm torch with CUDA wheels" >&2
  echo "refusing to install flash-attn on ROCm" >&2
  exit 4
}

if [[ "$MODE" == "train-blackwell" && "$RESOLVED" == "rocm" ]]; then
  refuse_rocm_cuda_overwrite
fi
if [[ "$MODE" == "train-blackwell" && "$RESOLVED" != "cuda" ]]; then
  echo "train-blackwell requires backend cuda (resolved: $RESOLVED)" >&2
  exit 3
fi
if [[ "$MODE" == "prep-rocm" && "$RESOLVED" != "rocm" ]]; then
  echo "prep-rocm requires backend rocm (resolved: $RESOLVED)" >&2
  exit 3
fi

if [[ "$RESOLVED" == "rocm" ]]; then
  CONFIG_REL="configs/qwen3_8b_rocm_sdpa.yaml"
  ATTN="sdpa"
  CKPT="/mnt/workspace/halo-grpo"
  CUDA_WHEELS="refused"
  FLASH_INSTALL="refused"
else
  CONFIG_REL="configs/qwen3_4b_single_gpu_grpo.yaml"
  ATTN="flash_attention_2"
  CKPT="./runs/halo-grpo"
  CUDA_WHEELS="not-installed"
  FLASH_INSTALL="not-installed"
fi

CONFIG_PATH="$ROOT/$CONFIG_REL"
if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "missing config: $CONFIG_REL" >&2
  exit 2
fi

if [[ "$LIVE_GRADER" -eq 1 ]]; then
  if [[ -z "${WHITE_CIRCLE_API_KEY:-}" ]]; then
    echo "WHITE_CIRCLE_API_KEY is required with --live-grader" >&2
    exit 2
  fi
  LIVE_LABEL="on"
else
  LIVE_LABEL="off"
fi

# Create the checkpoint dir only for a real prep or train step.
# Dry-run and offline-score only name the path, so a laptop without /mnt/workspace still exits 0.
if [[ "$MODE" == "prep-rocm" || "$MODE" == "train-blackwell" ]]; then
  if [[ "$CKPT" == ./runs/* ]]; then
    mkdir -p "$ROOT/runs/halo-grpo"
  elif [[ -d /mnt/workspace && -w /mnt/workspace ]]; then
    mkdir -p "$CKPT"
  else
    echo "checkpoint_parent_not_writable=$CKPT" >&2
  fi
fi

printf 'mode=%s\n' "$MODE"
printf 'backend=%s\n' "$RESOLVED"
printf 'config=%s\n' "$CONFIG_REL"
printf 'attn=%s\n' "$ATTN"
printf 'checkpoint=%s\n' "$CKPT"
printf 'live_grader=%s\n' "$LIVE_LABEL"
printf 'cuda_torch_wheels=%s\n' "$CUDA_WHEELS"
printf 'flash_attn_install=%s\n' "$FLASH_INSTALL"

# Prefer an explicit interpreter, then the repo venv. System python3 on this
# laptop is 3.9 and rejects zip(..., strict=True).
resolve_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    return 0
  fi
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
    return 0
  fi
  if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.12)"
    return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
    return 0
  fi
  echo "no Python interpreter: set PYTHON_BIN, or install python3.12" >&2
  exit 2
}

if [[ "$MODE" == "offline-score" ]]; then
  resolve_python
  "$PYTHON_BIN" "$ROOT/scripts/dry_run_pipeline.py"
fi
