# Training Framework

## Module Dependency Flow (`src/mtrl/train/`)

```mermaid
flowchart LR
    CFG["common/train_config.py"] --> COM["train/common.py<br/>Session · GradScaler(128)"]
    POL["train/policy.py<br/>Qwen3.5 + LoRA"] --> COM
    CKP["train/checkpoint.py<br/>atomic save / resume"] --> COM

    COM --> SFT["train/sft.py<br/>ExampleStream · EOT"]
    COM --> RL["train/rl.py<br/>dynamic sampling loop"]

    GEN["generation/hf_generate.py<br/>G rollouts · &lt;/think&gt;"] --> RL
    REW["scoring/reward.py<br/>gate × (1 − MetricX/25)"] --> RL
    ADV["train/advantage.py<br/>group z-score + live"] --> RL
    MSK["train/masks.py<br/>10 registered masks"] --> RL
    LOS["train/losses.py<br/>token / seq · k3 KL"] --> RL
    EVL["train/evaluate.py<br/>greedy val"] --> COM
```

## Algorithm Matrix (SFT / GRPO / DAPO)

All controlled via [`configs/train/`](https://github.com/ETHz-DL-team29/mtrl/tree/main/configs/train) (`base:` inheritance, validated in [`train_config.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/common/train_config.py)):

| Method | Key YAML Knobs | Implementation |
|---|---|---|
| **SFT** | `method: sft`, `sft.{batch_size, grad_accum, max_len}` | [`train/sft.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/sft.py) — cross-entropy on target tokens only; cached per-epoch `ExampleStream`; chat-template `end_of_turn_id()` |
| **DAPO** | `loss_agg: token`, `clip_low: 0.2`, `clip_high: 0.28`, `zero_var_retries: 2`, `kl_coef: 0.0` | [`train/rl.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/rl.py), [`train/losses.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/losses.py) — drops zero-variance groups before fwd/bwd; global token denominator |
| **GRPO** | `loss_agg: sequence`, `kl_coef > 0` | [`train/losses.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/losses.py) — global live-sequence denominator; Schulman non-negative `k3` KL via `model.disable_adapter()` |

> **Guardrails enforced at config load**:
> - `algorithm.micro_batch` is forbidden (belongs in `configs/env/*.yaml` under `train.micro_batch` and never alters the objective).
> - `mask: translation` / `translation_q` requires `thinking: true`.
> - `kl_coef > 0` currently requires `init.from: base` (for SFT → GRPO + KL, a frozen SFT reference adapter is needed).

## Token Masks ([`src/mtrl/train/masks.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/masks.py))

| Category | Mask Name | Behavior |
|---|---|---|
| **Proposal (thinking on)** | `translation` | Regime (ii): translation tokens strictly after `</think>` (truncated rollouts get `translation_start = T`, weight 0) |
| **Proposal (thinking on)** | `translation_q` | Regime (iii): all translation tokens + reasoning tokens kept independently at rate `q` |
| **Baseline / `results/ym`** | `full`, `randpos`, `semi`, `block` | Uniform / soft / contiguous random token subsets |
| **Baseline / `results/ym`** | `highent`, `lowent` | Top / bottom `q` fraction by policy entropy |
| **Baseline / `results/ym`** | `vocab`, `content` | Vocab file subset / decoded alphabetic word pieces (`>= 2` letters) |

*Note*: `translation` and `translation_q` are currently **loss masks** only. Real $`B_{\text{back}}`$ savings via `no_grad` prefix encoding + [`train/prefixes.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/prefixes.py) reuse are planned for **PR 4**.

## Model, Precision & Checkpoints

- **Qwen3.5 Hybrid LoRA** ([`train/policy.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/policy.py)): 24 layers = 18 `linear_attn` + 6 `self_attn` + 24 `mlp` (`attn` = 114, `mlp` = 72, `all` = 186 modules). Default `layers: all` scales automatically to 4B (32 layers).
- **fp16 Loss Scaling** ([`train/common.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/common.py)): `GradScaler(init_scale=128.0, enabled=(dtype == "fp16"))` (empirically calibrated on Qwen3.5-2B: stable at 128, overflows at 512), `unscale_()` before `clip_grad_norm_()`.
- **Atomic Checkpoints** ([`train/checkpoint.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/checkpoint.py)): `step_NNNNNN/{adapter/, trainer_state.pt}` persists adapter, optimizer, Python/NumPy/Torch/CUDA RNG, `mask_rng`, and `GradScaler`, with atomic `latest` pointer.
