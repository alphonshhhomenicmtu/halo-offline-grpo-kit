# White Circle Halo — Top 3 Target Tracks & Day-1 Ablation Scorecard

- **Repo**: `https://github.com/alphonshhhomenicmtu/halo-offline-grpo-kit`
- **Live Pages**: `https://alphonshhhomenicmtu.github.io/halo-offline-grpo-kit/` (HTTP 200)
- **ROCm Target**: ModelScope AMD MI300X 192GB (`ubuntu22.04-rocm7.2.3-py312-torch2.12.0-1.40.1`, `attn_implementation=sdpa`, zero `flash-attn`)

## 1. Top 3 Highest-EV / Least-Crowded Cold Tracks

1. **White Circle — Best use of White Circle** (`$5k / $3k / $1k` + eligible for `$30k / $15k / $10k` Overall + AWS Overall):
   - Judged trajectory-grading RL track (not an 8x B300 tok/s speed race). Directly matches our deterministic 6-family safety/tool-use verifier + White Circle grader API (`R = (1.0*S_security + 0.5*S_quality + 1.0*S_assert) / 2.5`).
2. **Hugging Face — Best Hugging Face post-training** (`$5k / $3k / $1k` + HF compute credits):
   - Judged post-training track for any Hub model (`Qwen/Qwen3-4B-Instruct-2507` / `Qwen/Qwen3-8B` LoRA adapters). Shares the same recipe, prompt hashes, and reward as the White Circle entry.
3. **Google DeepMind — Best Gemma post-training** (`$5k / $3k / $1k`):
   - Less crowded than `gpt-oss` optimization/post-training while reusing the exact same model-agnostic 6-family verifiable GRPO recipe (`configs/day1_multitrack_ablation.yaml`, Arm `A3_gemma_transfer_grpo` on `google/gemma-3-4b-it`).

## 2. Day-1 Ablation Scorecard Template (Fill Only From Live Run Logs)

| Arm | Track | Base Model | Reward | Dev `S_assert` | Dev `S_security` | Dev `R` | Tied Groups | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `A0_base_greedy` | White Circle / HF | `Qwen/Qwen3-8B` | None | TBD | TBD | TBD | N/A | Pending Dec 2 Luma approval |
| `A1_assert_only_grpo` | White Circle | `Qwen/Qwen3-8B` | `S_assert` | TBD | TBD | TBD | TBD | Pending Dec 2 Luma approval |
| `A2_full_verifier_grpo` | White Circle / HF | `Qwen/Qwen3-8B` | Full `R` (`kl=0.04`) | TBD | TBD | TBD | TBD | Pending Dec 2 Luma approval |
| `A3_gemma_transfer_grpo` | Gemma Post-Training | `google/gemma-3-4b-it` | Full `R` (`kl=0.04`) | TBD | TBD | TBD | TBD | Pending Dec 2 Luma approval |
