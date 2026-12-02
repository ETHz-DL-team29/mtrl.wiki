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
| **Exp I · SFT vs GRPO vs DAPO Frontier** | Running (v0) | v0 running on 4070S ([`configs/train/exp1/`](https://github.com/ETHz-DL-team29/mtrl/tree/main/configs/train/exp1)); v1 multi-prompt `B=4-8` + `zero_var_eps` / Dr. GRPO in [#12](https://github.com/ETHz-DL-team29/mtrl/issues/12) |
| **A1 · Thinking-Mode Decision Gate** | Critical path | Budgeted `thinking: on` ([#5](https://github.com/ETHz-DL-team29/mtrl/issues/5)) vs. `off` on `ntrex_dev` ([#11](https://github.com/ETHz-DL-team29/mtrl/issues/11)) gates #6 & #7 |
| **Exp II · Selective Token Updates** | Partial | Loss masks (`translation`, `translation_q`) ready; real $`B_{\text{back}}`$ cut ([#6](https://github.com/ETHz-DL-team29/mtrl/issues/6)) gated on [#11](https://github.com/ETHz-DL-team29/mtrl/issues/11) |
| **Exp III · Reasoning-Prefix Reuse** | Planned (**PR 4**) | [`train/prefixes.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/prefixes.py): $`K < G`$ reuse + full-group vs. per-prefix advantage ([#7](https://github.com/ETHz-DL-team29/mtrl/issues/7)), gated on [#11](https://github.com/ETHz-DL-team29/mtrl/issues/11) |
| **Exp IV · WMT26 Doc Eval & Reward Audit** | Planned | Doc-level eval, cESA reliability audit, `en-is` PseudoRef gap, paired bootstrap CI, failure–gain matrix ([#9](https://github.com/ETHz-DL-team29/mtrl/issues/9)) |
| **SFT → GRPO + KL Reference** | Planned | Frozen SFT PEFT adapter (`"ref"`) when combining `init.from != base` with `kl_coef > 0` ([#8](https://github.com/ETHz-DL-team29/mtrl/issues/8)) |
| **CI & Infra** | Active | CPU pytest workflow live ([`ci.yml`](https://github.com/ETHz-DL-team29/mtrl/blob/main/.github/workflows/ci.yml)); cluster install & live 1080 Ti / Colab re-run in [#10](https://github.com/ETHz-DL-team29/mtrl/issues/10) |
