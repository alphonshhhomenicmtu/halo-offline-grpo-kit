# Walkthrough

Practical checks for reviewers and contributors. The request path and the advantage formula live in [ARCHITECTURE.md](ARCHITECTURE.md). The browser page in [index.html](index.html) is an offline simulator. This kit does not vendor Halo, does not start a trainer, and does not open a socket unless you construct a live `GraderClient`.

Numbers printed by the dry-run are fixture arithmetic plus a local hash stub. Quote the banner with them. They are not training scores and not benchmark results.

## 1. Sixty-second offline check

Use Python 3.12. The repo asks for `>=3.11` in `pyproject.toml`. Python 3.9 fails later on `zip(..., strict=True)`, so leave the system 3.9 interpreter out of this path.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -c 'import sys; print(sys.version)'
scripts/run_grpo_launcher.sh --mode dry-run
scripts/run_grpo_launcher.sh --mode offline-score
```

`offline-score` is the only mode that runs Python. Interpreter order inside `scripts/run_grpo_launcher.sh`: `$PYTHON_BIN` if set, then `./.venv/bin/python`, then `python3.12`, then `python3`.

On this laptop, 2026-11-28, `.venv/bin/python` reported `3.12.14`. There is no `nvidia-smi` and no `/opt/rocm`, so `--backend auto` resolved to `backend=none`. That branch still names the NVIDIA starter file. Both commands printed:

```text
mode=<dry-run or offline-score>
backend=none
config=configs/qwen3_4b_single_gpu_grpo.yaml
attn=flash_attention_2
checkpoint=./runs/halo-grpo
live_grader=off
cuda_torch_wheels=not-installed
flash_attn_install=not-installed
```

`dry-run` stops there. It does not create `./runs`. `offline-score` then runs `scripts/dry_run_pipeline.py`, which loads `configs/qwen3_4b_single_gpu_grpo.yaml` and `examples/synthetic_trajectories.jsonl` with `require_dry_run=True`. The loader refuses a row unless `synthetic` and `dry_run_only` are true. The report opened with:

```text
offline dry-run only
Synthetic fixture pass. Not a training score. Not a benchmark result.
groups: 5
model: Qwen/Qwen3-4B-Instruct-2507
attention: flash_attention_2
kl_coef: 0.04
```

Five lines follow, one per fixture label: `synthetic-alternating-group`, `synthetic-tied-group`, `synthetic-split-group`, `synthetic-tool-call-group`, `synthetic-kl-only-group`. The tied group is `zero_variance=true` and its advantages are zeros. Every line ends `mock=true`. `mock_score` comes from `GraderClient(..., mock=True)` over the first completion only. The client hashes a stub, sets `request_count` to 0, and does not write that stub back into `rewards`.

`kl_coef: 0.04` in the YAML is the starter constant the script reads. It is not a measured KL.

## 2. Live White Circle grading

The launcher flag `--live-grader` only checks that `WHITE_CIRCLE_API_KEY` is set. It never prints the value, never passes it to Python, and never calls `/api/events`. With the variable empty, this laptop exited 2 and printed `WHITE_CIRCLE_API_KEY is required with --live-grader`.

`GraderClient` does not read the process environment. `repr` omits the bearer token. Mock mode ignores a key and builds no transport. Live mode raises `GraderError` when `api_key` is missing.

```python
import os
from halo_grpo.grader_client import GraderClient

client = GraderClient(
    environment_id=os.environ["WHITE_CIRCLE_ENVIRONMENT_ID"],
    api_key=os.environ["WHITE_CIRCLE_API_KEY"],
    mock=False,
    region="us",
    policies=("your_dashboard_policy_id",),
    view="full",
)
result = client.score_messages(prompt, completion)
```

`WHITE_CIRCLE_ENVIRONMENT_ID` is a name for your shell. The class does not look it up. Pass the dashboard id as `environment_id`. Keep the committed YAML on `your_environment_id`. `validate_config` rejects any other value, and it rejects secret-shaped keys (`api_key`, bearer text, `sk-`, `wc-`). Put real policy ids on the client, not in `configs/`.

A live `score_messages` call does open a socket.

- Hosts are only `https://us.whitecircle.com/api/events` and `https://eu.whitecircle.com/api/events`. `region` is `us` or `eu`. Both shipped reward blocks use `us`.
- Header `whitecircle-version: 2026-06-01` (`API_VERSION`). Also `Authorization: Bearer <api_key>`, `Content-Type: application/json`, `Accept: application/json`.
- Body keys are `environment_id`, `external_session_id`, and `events`. One `uuid4().hex` session id is reused for every chunk of that completion. `MAX_EVENTS_PER_REQUEST` is 50.
- `view="final"` sends the prompt plus the last assistant message. `view="full"` sends every completion turn. `digest` is refused. The 4B file sets both reward terms to `full`. The 8B file sets security to `full` and quality to `final`.
- Assistant text and tool-call arguments at or after the prompt are the policy events. Tool outputs are sent and then ignored by the score. No policy events means `request_count` 0 and no POST. An empty completion scores 0.
- A listed policy or checklist id that the response never checked is an error. Default `on_error` is `invalid`, which raises. `neutral` returns an unscored 0 so a transport failure can be told apart from a real miss. Leave reported arms on `invalid`.
- Retries cover timeout, connection errors, HTTP 408, 429, and 5xx. A numeric `Retry-After` waits at most 60 seconds. Otherwise the wait is `retry_wait * 2 ** attempt` (default `retry_wait` 1 second). HTTP 400, 401, and 403 fail on the first body. Default timeout is 30 seconds. Default `max_retries` is 4, so five attempts. Fetching the chunks is a plain loop. `max_concurrency` is checked (`>= 1`) and unused.

`result.score` is in `[0, 1]`. `result.mock` is false on this path. `result.request_count` is the number of POSTs, one per chunk.

## 3. Blackwell 96 GB and the MI300X notebook

The YAML files have no VRAM field. The 96 GB and 192 GB labels are the board classes named in the launcher comments.

| Machine | What you pass | File the launcher names | Attention |
| --- | --- | --- | --- |
| One NVIDIA GPU, RTX PRO 6000 class, compute capability 12.x | `--backend cuda` | `configs/qwen3_4b_single_gpu_grpo.yaml` | `flash_attention_2` |
| ModelScope AMD, MI300X class | `--backend rocm` | `configs/qwen3_8b_rocm_sdpa.yaml` | `sdpa` |

`attention_for_device` returns `flash_attention_2` for `rtx_pro_6000`, `blackwell_cc_12`, and `rtx_50`. The schema still accepts `sdpa` on those three names when the FA2 wheel will not load. It does not select FA4. The source comment says the FA4 kernel the Blackwell server image auto-selects does not run on compute capability 12.x. B200 and B300 get no default from `attention_for_device`.

ROCm device classes are `rocm` and `amd`. The string `MI300X` is not a `device_class`. `flash_attention_2` fails validation on `rocm` and `amd`. The 8B file is a LoRA and attention shape for a ROCm stack that already loads `Qwen/Qwen3-8B`. Published Halo training images are NVIDIA CUDA builds. This YAML does not boot them on AMD.

Same LoRA shape on both files: rank 16, alpha 32, dropout 0.05, targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. Batch 1, grad accumulation 8, `num_generations` 8, `max_steps` 10, learning rate `5.0e-6`, constant schedule, `save_strategy: "no"`. The 4B caps are prompt 2560 and completion 4096. The 8B caps are 2048 and 2048.

Checkpoint paths are names, not a finished run. CUDA uses `./runs/halo-grpo`. ROCm uses `/mnt/workspace/halo-grpo`. `dry-run` and `offline-score` only print the path, so a laptop without `/mnt/workspace` still exits 0. `prep-rocm` requires backend `rocm` and creates that directory only when `/mnt/workspace` exists and is writable. `train-blackwell` requires backend `cuda` and creates `./runs/halo-grpo`. Neither mode installs a wheel or starts Halo.

On ROCm the script refuses a CUDA torch swap and refuses flash-attn. Verified here:

```bash
scripts/run_grpo_launcher.sh --backend rocm --mode train-blackwell
```

Exit 4, before any directory is created:

```text
refusing to overwrite ROCm torch with CUDA wheels
refusing to install flash-attn on ROCm
```

On the MI300X image, do not `pip install flash-attn`. That wheel is a CUDA extension. Do not bare-install Unsloth into the image environment either. Unsloth can target MI300 (`gfx942`), and a bare install replaces the image ROCm torch with a PyPI CUDA torch. Workspace notes for that image record torch 2.12.0. A later Unsloth trial belongs in its own venv, with that torch pin applied first. The first Halo LoRA pass on this box stays on PyTorch SDPA.

After any install, print `torch.__version__` and `torch.version.hip`. `hip` must be set. `hip is None` means the process loaded a CUDA build. Stop there. TRL and PEFT, if you add them, go in with `--no-deps` so they cannot upgrade torch. If a dependency wants a different torch, skip that upgrade.

`scripts/run_grpo_launcher.sh --backend rocm --mode dry-run` on this laptop printed `attn=sdpa`, `checkpoint=/mnt/workspace/halo-grpo`, `cuda_torch_wheels=refused`, and `flash_attn_install=refused`.
