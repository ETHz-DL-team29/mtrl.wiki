# Platforms & Proposal Roadmap

## Execution Platforms (`configs/env/`)

| Env Config | GPU | Dtype | `micro_batch` | Storage / Cache | Status |
|---|---|---|---:|---|---|
| [`local_4070S_12G`](https://github.com/ETHz-DL-team29/mtrl/blob/main/configs/env/local_4070S_12G.yaml) | RTX 4070 SUPER 12 GB | `bf16` | 2 | `~/.cache/huggingface`, `./runs` | Tested (95 tests, SFT/RL, fp16 verified) |
| [`dinfk_1080Ti_11G`](https://github.com/ETHz-DL-team29/mtrl/blob/main/configs/env/dinfk_1080Ti_11G.yaml) | GTX 1080 Ti 11 GB | `fp16` | 1 | `/scratch/users/${USER}/{hf,mtrl/ckpt,venvs}` | Config ready; cluster install script & live test pending |
| [`colab_L4_24G`](https://github.com/ETHz-DL-team29/mtrl/blob/main/configs/env/colab_L4_24G.yaml) | L4 24 GB | `bf16` | 2 | `/content/hf` + Drive `mtrl/{runs,ckpt,data_cache}` | Smoke tested; updated `REF='main'` notebook pending re-run |
| [`colab_A100_40G`](https://github.com/ETHz-DL-team29/mtrl/blob/main/configs/env/colab_A100_40G.yaml) / [`80G`](https://github.com/ETHz-DL-team29/mtrl/blob/main/configs/env/colab_A100_80G.yaml) | A100 40 / 80 GB | `bf16` | 2 | Same (`_colab.yaml`) | Written, untested |
| [`colab_T4_16G`](https://github.com/ETHz-DL-team29/mtrl/blob/main/configs/env/colab_T4_16G.yaml) | T4 16 GB | `fp16` | 2 | Same (`_colab.yaml`) | Written, untested |

- **Speed note**: Token-by-token RL decoding is CPU kernel-launch bound (~3× faster on local 4070S + Ryzen 9700X than Colab L4 + Xeon 2.2 GHz). Prefer local server for RL, Colab for SFT / large-batch eval.
- **Colab cache**: [`scripts/data_cache.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/scripts/data_cache.py) hashes `train_data.yaml`, `languages.yaml`, `prepare_train_data.py`, `src/mtrl/data/*.py`, and `src/mtrl/scoring/rule_gate.py`.

## Proposal Coverage & Next PRs

| Proposal Item | Status | Notes |
|---|---|---|
| **Sec 2 · Compute Budget** ($`B_{\text{test}}`$, $`B_{\text{back}}`$, $`\Delta P`$, $`\eta`$) | Ready | Unified 6N SFT/RL + MetricX + retries/skipped/extra-forward FLOPs |
| **Sec 4 · Data, Gate, Fixed QE Reward** | Ready | 5 directions, 20k/dir cleaned + 8-gram decontaminated, QE default |
| **Sec 4 · Full Evaluation Metrics** | Ready | [`scripts/eval_adapter.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/scripts/eval_adapter.py) → [`scripts/score.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/scripts/score.py) (COMET-22, COMETKiwi22, chrF++, MetricX) |
| **Exp I · SFT vs GRPO vs DAPO Frontier** | Ready | `sft`, `loss_agg: token \| sequence`, `k3` KL, dynamic sampling |
| **Exp II · Selective Token Updates** | Partial | Loss masks (`translation`, `translation_q`) ready; real $`B_{\text{back}}`$ cut in **PR 4** ([#6](https://github.com/ETHz-DL-team29/mtrl/issues/6)) |
| **Exp III · Reasoning-Prefix Reuse** | Planned (**PR 4**) | [`train/prefixes.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/prefixes.py): Qwen3.5 hybrid `linear_attn` + KV cache boundary & $`K < G`$ reuse ([#7](https://github.com/ETHz-DL-team29/mtrl/issues/7)) |
| **Exp IV · WMT26 Doc Eval & Reward Audit** | Planned | Document-level length handling, cESA correlation audit, failure–gain matrix ([#9](https://github.com/ETHz-DL-team29/mtrl/issues/9)) |
| **SFT → GRPO + KL Reference** | Planned | Frozen SFT PEFT adapter (`"ref"`) when combining `init.from != base` with `kl_coef > 0` ([#8](https://github.com/ETHz-DL-team29/mtrl/issues/8)) |
| **Thinking-Mode Token Budget** | Empirical note | Qwen3.5-2B emits 400–2000+ reasoning tokens per sentence; add `max_reasoning_tokens` cap ([#5](https://github.com/ETHz-DL-team29/mtrl/issues/5)) |
