# Runtime & Environments

## Three-Environment Architecture

`Qwen3.5` requires `transformers 5.x`, while `MetricX-24` and `COMET` require `transformers 4.x + numpy < 2`. The repo isolates them cleanly and bridges GPU scoring over localhost HTTP.

```mermaid
flowchart LR
    subgraph E1["mtdata env"]
        MT["scripts/prepare_train_data.py<br/>mtdata==0.5.1"]
    end

    subgraph E2["mtrl env (transformers 5.x · PEFT · fla)"]
        TR["train/rl.py &amp; train/sft.py<br/>Qwen3.5-2B + LoRA"]
        EV["scripts/eval_adapter.py<br/>HF greedy"]
        CL["scoring/client.py<br/>free_port / MTRL_SCORER_PORT"]
    end

    subgraph E3["mtrl-score env (transformers 4.x · numpy&lt;2)"]
        SV["scoring/server.py<br/>MetricX-24 QE/ref + OOM backoff"]
        SC["scripts/score.py<br/>COMET-22 · COMETKiwi22 · chrF++"]
    end

    MT -->|"data/processed/*.jsonl"| TR
    TR --> CL
    EV --> CL
    CL <-->|"HTTP 127.0.0.1:&lt;port&gt;<br/>{scores, n_tokens}"| SV
    EV -->|"Rollout jsonl + score.yaml"| SC
```

## Process & Port Isolation

| Mechanism | Source | Purpose |
|---|---|---|
| Per-job free port | [`scoring/client.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/scoring/client.py) | Avoids collisions on shared cluster nodes (no hardcoded port) |
| Shared batch server | [`scripts/run_experiments.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/scripts/run_experiments.py) | Starts one MetricX service, passes `MTRL_SCORER_PORT` to children |
| Shared GPU memory | [`common/env_setup.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/common/env_setup.py), [`scoring/server.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/scoring/server.py) | `expandable_segments:True`, `release_cuda_cache()` per step, batch halving on OOM |
| Multi-GPU NVML | [`common/env_setup.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/common/env_setup.py) | `_visible_handle()` respects `CUDA_VISIBLE_DEVICES` (index or UUID) |

## Compute Budget Accounting ($`B_{\text{test}}`$ & $`B_{\text{back}}`$)

Implemented identically across [`train/sft.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/sft.py), [`train/rl.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/train/rl.py), and [`common/flops_accounting.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/common/flops_accounting.py):

```mermaid
flowchart LR
    subgraph Btest["B_test (Forward / Sampling &amp; Verifier)"]
        R1["All rollout attempts<br/>(incl. retries &amp; skipped steps)<br/>2 · N_policy · rollout_tokens"]
        R2["MetricX calls<br/>(server returns exact mT5 tokens)<br/>2 · N_metricx · metricx_tokens"]
    end

    subgraph Bback["B_back (Parameter Updates · 6N LoRA + GC)"]
        S1["SFT<br/>6 · N_policy · int(att.sum())"]
        S2["RL Updates<br/>6 · N_policy · n_exec · ppo_epochs"]
        S3["Extra no_grad forwards<br/>(old logp / entropy / KL ref)<br/>2 · N_policy · n_exec · n_extra"]
    end
```

- **Why `6N` holds for LoRA + gradient checkpointing**: frozen base weights have no weight gradients ($`dW`$), so executed cost per token is $`2N`$ (forward) + $`2N`$ (checkpoint recompute) + $`2N`$ (activation backward) $`\approx 6N`$. Wall-clock GPU hours are logged alongside FLOPs for cross-checking.
- **No padding bias**: SFT counts `int(att.sum())` (prompt + target without right-padding), matching RL's `n_exec = int(att.sum())`.
