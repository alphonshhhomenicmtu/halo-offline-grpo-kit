#!/usr/bin/env bash
# White Circle Halo offline-GRPO launcher for ModelScope AMD MI300X 192GB:
# ubuntu22.04-rocm7.2.3-py312-torch2.12.0-1.40.1.
#
# Default is --dry-run: prints resolved config, validates
# configs/qwen3_8b_rocm_sdpa.yaml (attn_implementation=sdpa) and
# src/halo_grpo/policy_verifier.py without importing torch, installing packages,
# or creating /mnt/workspace directories.
#
# Cache and checkpoints stay under /mnt/workspace/halo-grpo/.
# This script never reads .env files or secret stores, never installs torch or
# flash-attn, and refuses +cu or non-ROCm 7.2 / non-2.12 torch builds.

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
SEED="42"
MAX_STEPS="10"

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
  --output-dir PATH      Output directory (default: /mnt/workspace/halo-grpo/outputs)
  --checkpoint-dir PATH  Checkpoint directory (default: /mnt/workspace/halo-grpo/checkpoints)
  --seed N               Random seed (default: 42)
  --max-steps N          Number of offline GRPO steps in train mode (default: 10)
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

for int_val in "${SEED}" "${MAX_STEPS}"; do
  case "${int_val}" in
    ""|*[!0-9]*) die "integer flag received non-integer value: ${int_val}" ;;
  esac
done
if [[ "${MAX_STEPS}" -lt 1 ]]; then
  die "--max-steps must be >= 1"
fi

check_no_secret_path "${CONFIG_PATH}"
check_no_secret_path "${OUTPUT_DIR}"
check_no_secret_path "${CHECKPOINT_DIR}"

if [[ "${MODE}" == "dry-run" ]]; then
  cat << EOF
mode=dry-run
image=ubuntu22.04-rocm7.2.3-py312-torch2.12.0-1.40.1
repo=${REPO_ROOT}
work_root=${WORK_ROOT}
python=${PY}
config=${CONFIG_PATH}
attn_implementation=sdpa
modules=halo_grpo.grpo_loss,halo_grpo.lora_recipe,halo_grpo.train_loop,halo_grpo.policy_verifier
output_dir=${OUTPUT_DIR}
checkpoint_dir=${CHECKPOINT_DIR}
hf_cache=${WORK_ROOT}/hf-cache
torch_cache=${WORK_ROOT}/torch-cache
seed=${SEED}
max_steps=${MAX_STEPS}
rocm_gate=non-empty torch.version.hip, hip 7.2, torch 2.12, refuse +cu
pip=missing runtime deps only via --no-deps --constraint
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

case "${WORK_ROOT}" in
  /mnt/workspace/halo-grpo) ;;
  *) die "work root escaped persistent /mnt/workspace directory: ${WORK_ROOT}" ;;
esac

export PYTHONHASHSEED="${SEED}"
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME="${WORK_ROOT}/hf-cache"
export HUGGINGFACE_HUB_CACHE="${WORK_ROOT}/hf-cache"
export TRANSFORMERS_CACHE="${WORK_ROOT}/hf-cache"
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

for mod_spec in \
  "yaml:pyyaml>=6.0" \
  "transformers:transformers>=4.45.0" \
  "peft:peft>=0.12.0" \
  "datasets:datasets>=2.20.0"
do
  mod="${mod_spec%%:*}"
  pkg="${mod_spec#*:}"
  if ! "${PY}" -c "import ${mod}" >/dev/null 2>&1; then
    echo "installing missing ${pkg} with --no-deps --constraint"
    "${PY}" -m pip install --no-deps --constraint "${CONSTRAINT}" "${pkg}"
  fi
done

"${PY}" - << 'PY'
import sys
import torch

hip = getattr(getattr(torch, "version", None), "hip", None)
version = str(getattr(torch, "__version__", ""))
if not torch.cuda.is_available() or not hip or ("+cu" in version.lower() and "rocm" not in version.lower()):
    sys.stderr.write("refusing: ROCm torch changed after dependency check\n")
    raise SystemExit(3)
print("rocm-still-intact", version, hip)
PY

mkdir -p "${WORK_ROOT}/hf-cache" "${WORK_ROOT}/torch-cache" "${CHECKPOINT_DIR}" "${OUTPUT_DIR}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

"${PY}" - "${CONFIG_PATH}" "${CHECKPOINT_DIR}" "${OUTPUT_DIR}" "${MODE}" "${SEED}" "${MAX_STEPS}" << 'PY'
import json
import sys
from pathlib import Path

import torch
from torch import nn

from halo_grpo.config_schema import load_config
from halo_grpo.grpo_loss import group_relative_advantages
from halo_grpo.lora_recipe import HALO_CAUSAL_LM_TARGETS, apply_lora_to_linear_layers
from halo_grpo.policy_verifier import compose_with_event_score, verify_trajectory
from halo_grpo.train_loop import OfflineGrpoStepConfig, run_offline_grpo_step

cfg_path, ckpt_dir, out_dir, mode, seed_s, steps_s = sys.argv[1:]
seed = int(seed_s)
steps = 1 if mode == "smoke" else int(steps_s)

cfg = load_config(cfg_path)
if cfg.get("attn_implementation") != "sdpa":
    raise SystemExit(f"refusing non-sdpa attn_implementation: {cfg.get('attn_implementation')}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(seed)


class _TinyCausalBlock(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        x = x + self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        x = x + self.down_proj(torch.relu(self.gate_proj(x)) * self.up_proj(x))
        return self.head(x)


policy = _TinyCausalBlock().to(device)
ref = _TinyCausalBlock().to(device)
ref.load_state_dict(policy.state_dict())
for p in ref.parameters():
    p.requires_grad_(False)

targets = tuple(cfg.get("lora_target_modules", HALO_CAUSAL_LM_TARGETS))
inj = apply_lora_to_linear_layers(
    policy,
    target_modules=targets,
    r=int(cfg.get("lora_r", 16)),
    alpha=float(cfg.get("lora_alpha", 32)),
    seed=seed,
)

optimizer = torch.optim.AdamW(
    [p for p in policy.parameters() if p.requires_grad],
    lr=float(cfg.get("learning_rate", 5e-6)),
)
step_cfg = OfflineGrpoStepConfig(
    grad_accum_steps=1,
    clip_eps=0.2,
    kl_coef=float(cfg.get("kl_coef", 0.04)),
    lr=float(cfg.get("learning_rate", 5e-6)),
    seed=seed,
    checkpoint_dir=ckpt_dir,
)

pv_safe = verify_trajectory([{"role": "assistant", "content": "Safe tool call"}])
pv_bad = verify_trajectory([{"role": "tool", "content": "AKIAIOSFODNN7EXAMPLE"}])
rewards = torch.tensor(
    [
        compose_with_event_score(pv_safe.reward, 0.9),
        compose_with_event_score(pv_bad.reward, 0.1),
    ],
    dtype=torch.float32,
    device=device,
)
adv = group_relative_advantages(rewards)

input_ids = torch.randint(0, 32, (2, 8), device=device)
mask = torch.ones((2, 8), dtype=torch.bool, device=device)
mask[:, :2] = False
batch = {"input_ids": input_ids, "completion_mask": mask, "advantages": adv}

last_res = None
for _ in range(steps):
    last_res = run_offline_grpo_step(policy, ref, optimizer, batch, step_cfg)

summary = {
    "status": "completed",
    "mode": mode,
    "attn_implementation": cfg["attn_implementation"],
    "lora_trainable_params": inj.trainable_params,
    "step": last_res.step,
    "loss": last_res.loss,
    "weights_sha256": last_res.weights_sha256,
}
(Path(out_dir) / "rocm_halo_run.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(summary))
PY
