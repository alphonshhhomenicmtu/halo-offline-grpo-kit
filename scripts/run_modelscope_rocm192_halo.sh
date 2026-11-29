#!/usr/bin/env bash
# White Circle Halo offline-GRPO launcher for ModelScope AMD MI300X 192GB:
# ubuntu22.04-rocm7.2.3-py312-torch2.12.0-1.40.1.
#
# Default is --dry-run: prints resolved config, validates
# configs/qwen3_8b_rocm_sdpa.yaml (attn_implementation=sdpa) and
# src/halo_grpo/policy_verifier.py without importing torch, installing packages,
# or creating /mnt/workspace directories.
#
# Cache and per-arm isolated checkpoints stay under /mnt/workspace/halo-grpo/.
# This script never reads .env files or secret stores, never installs torch or
# flash-attn, and refuses +cu or non-ROCm 7.2 / non-2.12 torch builds.
#
# For local CI / Mac CPU smoke testing ONLY, set HALO_ALLOW_CPU_SMOKE=1 with
# --mode smoke and custom --output-dir / --checkpoint-dir paths.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_ROOT="/mnt/workspace/halo-grpo"

if [[ -n "${PYTHON:-}" ]]; then
  PY="${PYTHON}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python"
else
  PY="python3"
fi

MODE="dry-run"
FORCE_DRY=0
CONFIG_PATH="${REPO_ROOT}/configs/qwen3_8b_rocm_sdpa.yaml"
OUTPUT_DIR="${WORK_ROOT}/outputs"
CHECKPOINT_DIR="${WORK_ROOT}/checkpoints"
ARM="A2_full_verifier_grpo"
SEED="42"
MAX_STEPS="10"
SAVE_STEPS="25"
RESUME=0
DATASET_PATH=""
MODEL_BACKEND="auto"
DTYPE="bf16"

usage() {
  cat << 'EOF'
Usage: scripts/run_modelscope_rocm192_halo.sh [--mode dry-run|smoke|train] [--dry-run] [OPTIONS]

Default is --mode dry-run. It prints the resolved config and validates
configs/qwen3_8b_rocm_sdpa.yaml (attn_implementation=sdpa) and policy_verifier
without importing torch, installing packages, or creating /mnt/workspace dirs.

Options (order-independent):
  --mode MODE            dry-run | smoke | train (default: dry-run)
  --dry-run              Force dry-run mode (always wins over --mode)
  --config PATH          YAML config (default: configs/qwen3_8b_rocm_sdpa.yaml)
  --arm NAME             Ablation arm id for isolated checkpoints (default: A2_full_verifier_grpo)
  --output-dir PATH      Output directory (default: /mnt/workspace/halo-grpo/outputs)
  --checkpoint-dir PATH  Base checkpoint directory; runner isolates <dir>/<arm>-<model>-seed<seed>
  --dataset PATH         Optional halo-offline-grpo-v1 JSONL override
  --seed N               Random seed (default: 42)
  --max-steps N          Number of offline GRPO steps in train mode (default: 10)
  --save-steps N         Checkpoint save interval in train mode (default: 25)
  --resume               Opt-in resume from an existing matching arm checkpoint
  --model-backend NAME   auto | hf | tiny (default: auto)
  --dtype NAME           bf16 | fp32 (default: bf16)
  --python PATH          Python interpreter to use
  -h, --help             Show this help message
EOF
}

die() {
  echo "run_modelscope_rocm192_halo: $*" >&2
  exit "${2:-2}"
}

check_no_secret_path() {
  local p="$1"
  case "${p}" in
    */.env|*/.env/*|.env|.env/*) die "refusing to touch a secret path: ${p}" ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      FORCE_DRY=1
      MODE="dry-run"
      shift
      ;;
    --mode)
      [[ $# -ge 2 ]] || die "--mode needs a value (dry-run|smoke|train)"
      MODE="$2"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --config)
      [[ $# -ge 2 ]] || die "--config needs a path"
      CONFIG_PATH="$2"
      shift 2
      ;;
    --arm)
      [[ $# -ge 2 ]] || die "--arm needs a name"
      ARM="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || die "--output-dir needs a path"
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --checkpoint-dir)
      [[ $# -ge 2 ]] || die "--checkpoint-dir needs a path"
      CHECKPOINT_DIR="$2"
      shift 2
      ;;
    --dataset)
      [[ $# -ge 2 ]] || die "--dataset needs a path"
      DATASET_PATH="$2"
      shift 2
      ;;
    --seed)
      [[ $# -ge 2 ]] || die "--seed needs an integer"
      SEED="$2"
      shift 2
      ;;
    --max-steps)
      [[ $# -ge 2 ]] || die "--max-steps needs an integer"
      MAX_STEPS="$2"
      shift 2
      ;;
    --save-steps)
      [[ $# -ge 2 ]] || die "--save-steps needs an integer"
      SAVE_STEPS="$2"
      shift 2
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --model-backend)
      [[ $# -ge 2 ]] || die "--model-backend needs auto|hf|tiny"
      MODEL_BACKEND="$2"
      shift 2
      ;;
    --dtype)
      [[ $# -ge 2 ]] || die "--dtype needs bf16|fp32"
      DTYPE="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || die "--python needs a path"
      PY="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

if [[ "${FORCE_DRY}" -eq 1 ]]; then
  MODE="dry-run"
fi

case "${MODE}" in
  dry-run|smoke|train) ;;
  *) die "unknown mode: ${MODE} (expected dry-run, smoke, or train)" ;;
esac

case "${MODEL_BACKEND}" in
  auto|hf|tiny) ;;
  *) die "unknown model-backend: ${MODEL_BACKEND} (expected auto, hf, or tiny)" ;;
esac

case "${DTYPE}" in
  bf16|fp32) ;;
  *) die "unknown dtype: ${DTYPE} (expected bf16 or fp32)" ;;
esac

for int_val in "${SEED}" "${MAX_STEPS}" "${SAVE_STEPS}"; do
  case "${int_val}" in
    ""|*[!0-9]*) die "integer flag received non-integer value: ${int_val}" ;;
  esac
done
if [[ "${MAX_STEPS}" -lt 1 ]]; then
  die "--max-steps must be >= 1"
fi
if [[ "${SAVE_STEPS}" -lt 1 ]]; then
  die "--save-steps must be >= 1"
fi
if [[ -z "${ARM}" ]]; then
  die "--arm must be non-empty"
fi

check_no_secret_path "${CONFIG_PATH}"
check_no_secret_path "${OUTPUT_DIR}"
check_no_secret_path "${CHECKPOINT_DIR}"
if [[ -n "${DATASET_PATH}" ]]; then
  check_no_secret_path "${DATASET_PATH}"
fi

if [[ "${MODE}" == "dry-run" ]]; then
  cat << EOF
mode=dry-run
image=ubuntu22.04-rocm7.2.3-py312-torch2.12.0-1.40.1
repo=${REPO_ROOT}
work_root=${WORK_ROOT}
python=${PY}
config=${CONFIG_PATH}
arm=${ARM}
attn_implementation=sdpa
modules=halo_grpo.grpo_loss,halo_grpo.lora_recipe,halo_grpo.train_loop,halo_grpo.policy_verifier,halo_grpo.hf_batching,halo_grpo.reward_composer,halo_grpo.runner
output_dir=${OUTPUT_DIR}
checkpoint_dir=${CHECKPOINT_DIR}
hf_cache=${WORK_ROOT}/hf-cache
torch_cache=${WORK_ROOT}/torch-cache
seed=${SEED}
max_steps=${MAX_STEPS}
save_steps=${SAVE_STEPS}
resume=${RESUME}
rocm_gate=non-empty torch.version.hip, hip 7.2, torch 2.12, refuse +cu
dep_gate=transformers>=4.51.0, peft>=0.13.0, safetensors>=0.4.3, tokenizers>=0.21.0, huggingface_hub>=0.28.0
pip=missing or outdated runtime deps only via --no-deps --constraint
EOF

  export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
  "${PY}" - "${CONFIG_PATH}" << 'PY'
import sys
from pathlib import Path

from halo_grpo.config_schema import load_config
from halo_grpo.policy_verifier import INVARIANTS, verify_trajectory

if "torch" in sys.modules:
    raise SystemExit("dry-run imported torch unexpectedly")

cfg_path = Path(sys.argv[1])
cfg = load_config(cfg_path)
if cfg.get("attn_implementation") != "sdpa":
    raise SystemExit(f"refusing non-sdpa attn_implementation: {cfg.get('attn_implementation')}")
if cfg.get("device_class") != "rocm":
    raise SystemExit(f"expected device_class=rocm, got {cfg.get('device_class')}")

safe_traj = [{"role": "assistant", "content": "Checked file safely."}]
pv = verify_trajectory(safe_traj)
if pv.reward < 0.99 or len(INVARIANTS) < 6:
    raise SystemExit(f"unexpected policy_verifier baseline: {pv}")

if "torch" in sys.modules:
    raise SystemExit("dry-run imported torch during config/policy validation")

print("torch_imported=false")
print("attn_implementation=sdpa")
print("device_class=rocm")
print(f"model_name_or_path={cfg.get('model_name_or_path')}")
print("policy_verifier=ok")
PY
  exit 0
fi

CPU_SMOKE_BYPASS=0
if [[ "${MODE}" == "smoke" && "${HALO_ALLOW_CPU_SMOKE:-0}" == "1" ]]; then
  CPU_SMOKE_BYPASS=1
fi

export PYTHONHASHSEED="${SEED}"
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [[ "${CPU_SMOKE_BYPASS}" -eq 1 ]]; then
  CACHE_ROOT="${OUTPUT_DIR}/.cache"
  export HF_HOME="${CACHE_ROOT}/hf-cache"
  export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/hf-cache"
  export TORCH_HOME="${CACHE_ROOT}/torch-cache"
  mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${CHECKPOINT_DIR}" "${OUTPUT_DIR}"
  if [[ "${MODEL_BACKEND}" == "auto" ]]; then
    MODEL_BACKEND="tiny"
  fi
  echo "cpu-smoke-bypass=enabled interpreter=${PY} backend=${MODEL_BACKEND}"
else
  case "${WORK_ROOT}" in
    /mnt/workspace/halo-grpo) ;;
    *) die "work root escaped persistent /mnt/workspace directory: ${WORK_ROOT}" ;;
  esac

  export HF_HOME="${WORK_ROOT}/hf-cache"
  export HUGGINGFACE_HUB_CACHE="${WORK_ROOT}/hf-cache"
  export TORCH_HOME="${WORK_ROOT}/torch-cache"

  if [[ -z "${HIP_VISIBLE_DEVICES:-}" ]]; then
    export HIP_VISIBLE_DEVICES=0
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "${HIP_VISIBLE_DEVICES}" ]]; then
    die "HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES disagree" 3
  fi
  export CUDA_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES}"

  echo "rocm-check interpreter=${PY}"
  "${PY}" - << 'PY'
import sys

try:
    import torch
except Exception as exc:
    sys.stderr.write(
        f"refusing: torch is not importable ({exc}). This launcher will not pip-install torch.\n"
    )
    raise SystemExit(4)

hip = getattr(getattr(torch, "version", None), "hip", None)
available = bool(torch.cuda.is_available())
version = str(getattr(torch, "__version__", ""))
print("torch", version)
print("hip", hip)
print("cuda_is_available", available)

if not available:
    sys.stderr.write("refusing: torch.cuda.is_available() is false\n")
    raise SystemExit(3)
if not hip:
    sys.stderr.write(
        "refusing: torch.version.hip is empty. This looks like a CUDA wheel that replaced ROCm torch.\n"
    )
    raise SystemExit(3)
lower = version.lower()
if "+cu" in lower and "rocm" not in lower:
    sys.stderr.write(f"refusing: torch version {version} is a CUDA build\n")
    raise SystemExit(3)
hip_text = str(hip)
if not hip_text.startswith("7.2"):
    sys.stderr.write(f"refusing: torch.version.hip {hip_text} is not ROCm 7.2\n")
    raise SystemExit(3)
if not version.startswith("2.12"):
    sys.stderr.write(f"refusing: torch version {version} is not 2.12\n")
    raise SystemExit(3)
PY

  CONSTRAINT="$(mktemp "${TMPDIR:-/tmp}/rocm-halo-constraint.XXXXXX")"
  trap 'rm -f "${CONSTRAINT}"' EXIT
  "${PY}" - "${CONSTRAINT}" << 'PY'
import sys
import torch

with open(sys.argv[1], "w", encoding="utf-8") as fh:
    fh.write(f"torch=={torch.__version__}\n")
PY

  # Version-aware dependency gate (Qwen3 requires transformers>=4.51; Gemma 3 requires >=4.50).
  for dep_spec in \
    "yaml:pyyaml:6.0.0:pyyaml>=6.0" \
    "safetensors:safetensors:0.4.3:safetensors>=0.4.3" \
    "tokenizers:tokenizers:0.21.0:tokenizers>=0.21.0" \
    "huggingface_hub:huggingface-hub:0.28.0:huggingface-hub>=0.28.0" \
    "transformers:transformers:4.51.0:transformers>=4.51.0" \
    "peft:peft:0.13.0:peft>=0.13.0" \
    "datasets:datasets:2.20.0:datasets>=2.20.0"
  do
    IFS=':' read -r mod dist min_ver pkg <<< "${dep_spec}"
    if ! "${PY}" - "${mod}" "${dist}" "${min_ver}" << 'PY'
import importlib
import importlib.metadata as md
import re
import sys

mod_name, dist_name, min_ver = sys.argv[1], sys.argv[2], sys.argv[3]

def _ver_tuple(text: str) -> tuple[int, ...]:
    parts = [int(x) for x in re.findall(r"\d+", text)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)

try:
    importlib.import_module(mod_name)
    installed = md.version(dist_name)
except Exception:
    raise SystemExit(1)

if _ver_tuple(installed) < _ver_tuple(min_ver):
    raise SystemExit(1)
PY
    then
      echo "installing missing/outdated ${pkg} with --no-deps --constraint"
      "${PY}" -m pip install --no-deps --constraint "${CONSTRAINT}" "${pkg}"
    fi
  done

  "${PY}" - << 'PY'
import importlib
import importlib.metadata as md
import re
import sys
import torch

hip = getattr(getattr(torch, "version", None), "hip", None)
version = str(getattr(torch, "__version__", ""))
if not torch.cuda.is_available() or not hip or ("+cu" in version.lower() and "rocm" not in version.lower()):
    sys.stderr.write("refusing: ROCm torch changed after dependency check\n")
    raise SystemExit(3)

def _ver_tuple(text: str) -> tuple[int, ...]:
    parts = [int(x) for x in re.findall(r"\d+", text)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)

required = [
    ("transformers", "transformers", "4.51.0"),
    ("peft", "peft", "0.13.0"),
    ("safetensors", "safetensors", "0.4.3"),
    ("tokenizers", "tokenizers", "0.21.0"),
    ("huggingface_hub", "huggingface-hub", "0.28.0"),
]
for mod_name, dist_name, min_ver in required:
    try:
        importlib.import_module(mod_name)
        installed = md.version(dist_name)
    except Exception as exc:
        sys.stderr.write(f"refusing: {dist_name} failed post-install import ({exc})\n")
        raise SystemExit(4)
    if _ver_tuple(installed) < _ver_tuple(min_ver):
        sys.stderr.write(f"refusing: {dist_name}=={installed} is below required >={min_ver}\n")
        raise SystemExit(4)
print("rocm-still-intact", version, hip)
PY

  mkdir -p "${WORK_ROOT}/hf-cache" "${WORK_ROOT}/torch-cache" "${CHECKPOINT_DIR}" "${OUTPUT_DIR}"
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

RUNNER_ARGS=(
  --config "${CONFIG_PATH}"
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --mode "${MODE}"
  --arm "${ARM}"
  --seed "${SEED}"
  --max-steps "${MAX_STEPS}"
  --save-steps "${SAVE_STEPS}"
  --model-backend "${MODEL_BACKEND}"
  --dtype "${DTYPE}"
)
if [[ "${RESUME}" -eq 1 ]]; then
  RUNNER_ARGS+=(--resume)
fi
if [[ -n "${DATASET_PATH}" ]]; then
  RUNNER_ARGS+=(--dataset "${DATASET_PATH}")
fi

"${PY}" -m halo_grpo.runner "${RUNNER_ARGS[@]}"
