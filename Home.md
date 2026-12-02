# mtrl — Architecture Overview

**Compute-Efficient RL Post-Training for Low-Resource MT** (ETH DL 2026 · Team 29 · `Qwen/Qwen3.5-2B` · `en → hy / kk / be / is + cs`).

## System Layers

```mermaid
flowchart TB
    subgraph Entry["Entrypoints & Orchestration"]
        RE["scripts/run_experiments.py"]
        TR["scripts/train.py"]
        EV["scripts/eval_adapter.py"]
        SC["scripts/score.py"]
        ZS["scripts/run.py (zero-shot)"]
    end

    subgraph Core["Core Engines (mtrl env · transformers 5.x)"]
        direction LR
        SFT["train/sft.py"]
        RL["train/rl.py (GRPO / DAPO)"]
        GEN["generation/hf_generate.py"]
        MSK["train/masks.py (10 regimes)"]
        LOS["train/losses.py (token / seq / k3 KL)"]
        PRE["train/prefixes.py (PR 4)"]
    end

    subgraph Score["Scoring Service (mtrl-score env · transformers 4.x)"]
        direction LR
        SRV["scoring/server.py (HTTP)"]
        GAT["scoring/rule_gate.py"]
        MET["scoring/metrics.py (MetricX / COMET / chrF++)"]
    end

    subgraph Base["Foundation & Data"]
        direction LR
        CFG["configs/ (env/ ⊥ train/)"]
        COM["common/ (config · NVML · records · FLOPs)"]
        DAT["data/ (wmt_train · NTREX · WMT26)"]
    end

    RE --> TR & EV
    TR --> SFT & RL
    RL --> GEN & MSK & LOS
    RL <-->|"HTTP POST /score"| SRV
    EV -->|"Rollout + score.yaml"| SC
    SC --> MET
    SRV --> MET
    RL --> GAT
    Core --> Base
    Score --> Base
```

## Folder Structure

```text
mtrl/
├── configs/
│   ├── env/                 # Hardware & paths (local_4070S_12G, dinfk_1080Ti_11G, _colab → L4/T4/A100)
│   ├── train/               # Experiment YAMLs (_common → _base_{rl,sft} → quick_* / ym/*)
│   ├── pilots/              # Pilot configs (pilot_langs, pilot_ntrex)
│   ├── languages.yaml       # Target names, fastText IDs, scripts, length ratios
│   ├── train_data.yaml      # WMT26 mtdata corpora, filters, 20k cap, decontamination
│   └── zeroshot.yaml        # Zero-shot evaluation pipeline config
├── src/mtrl/
│   ├── common/              # config, train_config, env_setup (NVML), records, flops_accounting
│   ├── data/                # parallel_corpus (clean/8-gram decontam), ntrex, wmt26, flores
│   ├── generation/          # prompting (<think> split), hf_generate (rollouts + </think>), vllm_generate
│   ├── scoring/             # rule_gate, reward, metrics (MetricX/COMET/chrF), HTTP server & client
│   ├── train/               # policy (LoRA), sft, rl, advantage, losses, masks, checkpoint, evaluate, prefixes
│   └── analysis/            # zeroshot_stats
├── scripts/                 # prepare_train_data, train, eval_adapter, score, compare_runs, run_experiments, data_cache
│   └── pilots/              # prepare_{ntrex,wmt24pp}_pilot, check_language_drift, bench_speed
├── setup/                   # install_local_4070S_12G.sh, colab_setup.sh, make_colab_notebooks.py, lock files
├── docs/                    # training.md, data.md, language_selection.md, train_merge_plan.md
└── tests/                   # 95 unit tests (config, FLOPs, losses, masks, LoRA, gate, data, cache)
```

## Quick Commands

```bash
# 1. Build training, dev, and test splits once
conda activate mtrl
python scripts/prepare_train_data.py

# 2. Smoke tests (6 steps, en-is + en-kk)
python scripts/train.py configs/train/quick_sft.yaml
python scripts/train.py configs/train/quick_rl.yaml

# 3. End-to-end batch (shared MetricX service across train + eval + compare)
python scripts/run_experiments.py configs/train/ym/sft_full.yaml configs/train/ym/long_attn.yaml

# 4. Full metrics (COMET-22 / COMETKiwi22) in scoring env
conda activate mtrl-score
python scripts/score.py --config runs/<run_name>/eval/ntrex_dev/score.yaml
```

## Pages

| Page | Focus |
|---|---|
| [Runtime & Environments](Runtime-and-Environments) | Three-env isolation (`mtdata` / `mtrl` / `mtrl-score`), HTTP MetricX bridge, $`B_{\text{test}}`$ / $`B_{\text{back}}`$ FLOPs accounting |
| [Training Framework](Training-Framework) | `src/mtrl/train/` flow, SFT vs GRPO vs DAPO, 10 masks, fp16 `GradScaler`, checkpoints |
| [Data & Evaluation](Data-and-Evaluation) | Language selection, 8-gram decontamination, `eval_adapter.py → score.py` COMET bridge |
| [Platforms & Roadmap](Platforms-and-Roadmap) | 4070S / D-INFK 1080 Ti / Colab matrix and Proposal Experiment I–IV coverage |
