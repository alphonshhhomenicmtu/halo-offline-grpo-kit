# halo-grpo

Clean-room starter for offline GRPO groups and the White Circle events API.

This repo does not vendor Halo. It does not launch a training job. The numbers it prints come from fixture arithmetic and a local hash stub. They are not training scores and not benchmark results.

## What you can do with it

- Build the `POST /api/events` body the public contract describes: version header `2026-06-01`, at most 50 events per call, one `external_session_id` reused across chunks.
- Turn assistant text and tool-call arguments into a score in `[0, 1]`. Prompt text and tool outputs do not change that score. An empty completion scores 0, because a silent reply is not a pass.
- Load JSONL groups of exactly 8 completions and turn rewards into group-mean advantages, with a zero-variance guard and a KL penalty weight.
- Check two starter YAML files: Qwen3-4B on one NVIDIA GPU, and a Qwen3-8B ROCm file that selects `sdpa`.

Mock mode never reads the environment and never opens a socket. Live mode takes the bearer token as a constructor argument. `repr` on the client does not include it. Do not commit a key.

## Layout

```
docs/ARCHITECTURE.md              module map and the events request path
docs/EXPERIMENT_PLAN.md           Nov 30 - Dec 10 dual-track training schedule
docs/EVAL_PROTOCOL.md             held-out split pinning and paired bootstrap rules
docs/WALKTHROUGH.md               end-to-end offline walkthrough
src/halo_grpo/grader_client.py    events client, mock mode, score parser
src/halo_grpo/offline_grpo.py     JSONL loader and group-mean advantages
src/halo_grpo/config_schema.py    YAML checks and the attention selector
src/halo_grpo/dataset_builder.py  stratified zero-leakage prompt & group builder
src/halo_grpo/rollout_sampler.py  8-completion OpenAI/vLLM sampler with secret scrubbing
src/halo_grpo/trajectory_recorder.py  canonical /api/events JSONL chunker & pre-save redactor
src/halo_grpo/policy_verifier.py  deterministic 6-invariant safety & tool-use verifier
src/halo_grpo/reward_composer.py  S_assert + White Circle reward composer & neutral unscored handler
src/halo_grpo/grpo_loss.py        pure-PyTorch clipped GRPO + Schulman k3 KL loss
src/halo_grpo/lora_recipe.py      pure-PyTorch zero-Unsloth LoRA wrapper, adapter-disable ref & safetensors exporter
src/halo_grpo/hf_batching.py      HF AutoModelForCausalLM / AutoTokenizer loader, JSONL->tensor bridge & tiny CPU smoke model
src/halo_grpo/train_loop.py       deterministic GRPO step, BF16-safe SHA-256 & per-arm trainable-only checkpointer
src/halo_grpo/runner.py           end-to-end ROCm / CPU-smoke training runner with per-step JSONL telemetry
src/halo_grpo/eval_stats.py       unbiased pass@k, paired bootstrap CI & per-family arm deltas
src/halo_grpo/hf_card_builder.py  HuggingFace model-card builder (refuses fake live badges)
configs/day1_multitrack_ablation.yaml
configs/qwen3_4b_single_gpu_grpo.yaml
configs/qwen3_8b_rocm_sdpa.yaml
examples/synthetic_trajectories.jsonl
scripts/dry_run_pipeline.py       local fixture report, no network
scripts/run_full_offline_drill.py end-to-end deterministic offline dry-run CLI
scripts/run_grpo_launcher.sh      hardware plan and offline-score
scripts/run_modelscope_rocm192_halo.sh  ModelScope AMD MI300X 192GB ROCm 7.2.3 SDPA launcher (dry-run, smoke, train)
tests/                            unit, integration & P0-1..P0-5 regression suite
```

The request path and the advantage formula are drawn in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Score rules

The client posts only to `https://us.whitecircle.com/api/events` or `https://eu.whitecircle.com/api/events`.

| Term lists | Score in [0, 1] |
| --- | --- |
| No policy list and no checklist | 1 when no policy-event verdict is flagged, else 0 |
| `policies` | Share of those ids with no flagged verdict |
| `checklist` | 1 minus the share of items flagged. The flagged bit flips at confidence 0.5 |

A listed id the response never checked is an error, not a quiet zero. `on_error: neutral` returns an unscored zero so the caller can keep the other terms. The default `invalid` raises.

Retries cover timeouts, connection errors, HTTP 408, 429, and 5xx. The wait is `Retry-After` when that header is numeric, capped at 60 seconds, otherwise `retry_wait * 2 ** attempt`. HTTP 400, 401, and 403 fail immediately. Default timeout is 30 seconds and the default retry count is 4.

`view: final` sends the prompt plus the last assistant message. `view: full` sends every completion turn. `digest` is refused.

Term contribution, when you want it, is `weight * score ** exponent` with exponent above 0.

## Advantages

For one row, `completions` and `rewards` both have length 8. Optional `kl` has length 8 and every value is `>= 0`.

```
adjusted_i = reward_i - kl_coef * kl_i
advantage_i = 0                        if every adjusted value is equal
advantage_i = adjusted_i - mean       otherwise
```

`kl_coef` is the penalty weight. The shipped configs set it to `0.04`, which is a starter constant, not a measured KL. A tied group is a real outcome: there is nothing to learn from, so the advantages are zeros.

Halo's own offline trainer defaults to a different normalizer (quantile norm). This kit does not reimplement that, and it does not shell out to Halo.

Every fixture row is marked `synthetic: true` and `dry_run_only: true`. The dry-run script refuses anything else.

## Hardware files

`attention_for_device` returns:

- `flash_attention_2` for `rtx_pro_6000`, `blackwell_cc_12`, and `rtx_50`. Published Halo notes say FA4 does not run on compute capability 12.x. `sdpa` remains a legal edit if the FA2 wheel is missing; the schema accepts either value on those names.
- `sdpa` for `rocm` and `amd`.

The 4B file targets `Qwen/Qwen3-4B-Instruct-2507` on one GPU: LoRA rank 16, alpha 32, batch 1, 8 generations, `max_steps: 10`, `save_strategy: "no"`. Swap `attn_implementation` to `sdpa` only if FA2 will not load.

The 8B file targets `Qwen/Qwen3-8B` with `sdpa`. Published Halo images are NVIDIA CUDA builds. This YAML does not boot those images on AMD. Use it as the LoRA and attention shape for a ROCm stack that can already load the Hub weights.

`environment_id` stays `your_environment_id` until you have a real dashboard id. The files ship policy id placeholders, not a live policy set.

## Launcher

`scripts/run_grpo_launcher.sh` prints a hardware plan. It does not install wheels, does not start Halo, and does not call the events API.

```bash
scripts/run_grpo_launcher.sh
scripts/run_grpo_launcher.sh --backend cuda --mode offline-score
scripts/run_grpo_launcher.sh --backend rocm --mode prep-rocm
```

`--mode` is `dry-run` (default), `offline-score`, `prep-rocm`, or `train-blackwell`. `--backend` is `auto`, `cuda`, or `rocm`. `--live-grader` only checks that `WHITE_CIRCLE_API_KEY` is set. The value is never printed.

`offline-score` runs `scripts/dry_run_pipeline.py`. The interpreter is `$PYTHON_BIN` when that variable is set, otherwise `./.venv/bin/python`, then `python3.12`, then `python3`. A system Python 3.9 is skipped when the venv or `python3.12` is present, because 3.9 rejects `zip(..., strict=True)`.

`train-blackwell` on a ROCm backend exits 4. It does not replace a ROCm torch and it does not install flash-attn. Lines from this script are a plan, not a training score.

### ModelScope AMD MI300X 192GB (ROCm 7.2.3 SDPA) & vLLM Rollout Serving

To collect 8-completion rollout groups on the same MI300X 192GB node while leaving ~120 GB of VRAM for BF16 LoRA training, launch vLLM with Qwen3 thinking mode disabled:

```bash
vllm serve Qwen/Qwen3-8B --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.35
```

`HttpChatProvider` sends `chat_template_kwargs={"enable_thinking": false}` by default on every `/v1/chat/completions` request, and `build_events` strips any residual `<think>...</think>` blocks before grading.

To run the ROCm 7.2.3 SDPA launcher (dry-run by default; per-arm isolated checkpoints under `<checkpoint_dir>/<arm>-<model>-seed<seed>`, opt-in `--resume`, trainable-only BF16 checkpoints every `--save-steps 25`, and `adapter_model.safetensors` PEFT export):

```bash
scripts/run_modelscope_rocm192_halo.sh --dry-run
scripts/run_modelscope_rocm192_halo.sh --mode smoke --arm A2_full_verifier_grpo --seed 42
scripts/run_modelscope_rocm192_halo.sh --mode train --arm A2_full_verifier_grpo --max-steps 200 --save-steps 25 --seed 42
```

For local CPU/Mac smoke verification without a ROCm GPU (bypassing only the ROCm HIP gate in `--mode smoke`):

```bash
HALO_ALLOW_CPU_SMOKE=1 scripts/run_modelscope_rocm192_halo.sh \
  --mode smoke --arm A2_smoke --output-dir /tmp/halo-smoke/out --checkpoint-dir /tmp/halo-smoke/ckpt
```

KL regularization is applied in a single place (`clipped_grpo_loss` with Schulman k3 KL; advantages pass `kl=None, kl_coef=0.0`) so KL is never double-counted. When `old_logprobs` are omitted (not re-tokenized with the training tokenizer), the importance ratio is identically 1.0 and the step logs `objective_mode="reinforce_with_group_baseline_and_k3_kl"` honestly in `metrics.jsonl`.

## Dry run

```bash
python3 -m pip install -e ".[dev]"
.venv/bin/python scripts/dry_run_pipeline.py
.venv/bin/pytest -q
```

The dry-run script prints `offline dry-run only` and one line per fixture group. Those lines are fixture arithmetic and a local hash stub. They are not training scores and not benchmark results.

On Python 3.12.14, `.venv/bin/pytest --override-ini addopts= -q` in this tree reports **169 passed, 0 failed**. The suite checks the schema, events client (with concurrent `max_concurrency` batching and `<think>` stripping), trajectory scrubber, 6-invariant policy verifier, `S_assert` + multi-term reward composer (with neutral unscored imputation), rollout sampler, HF tokenization/batching bridge, pure-PyTorch clipped GRPO + Schulman k3 KL loss, zero-Unsloth LoRA adapter safetensors export/reload, BF16-safe trainable-only per-arm checkpointer, real 1-step CPU `--mode smoke` execution, unbiased `pass@k` & per-family paired bootstrap CI, model-card guardrails, and the deterministic offline drill CLI (`scripts/run_full_offline_drill.py`). It does not claim a live competition score.

## License

MIT. See `LICENSE`.
