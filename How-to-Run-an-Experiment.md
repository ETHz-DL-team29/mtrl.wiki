# How to Run an Experiment (5 Steps)

You **do not** need to touch `src/` to run a new experiment or analyze results. Every experiment is one small YAML file.

## 1. Copy an existing config
Pick a template under [`configs/train/exp1/`](https://github.com/ETHz-DL-team29/mtrl/tree/main/configs/train/exp1) (e.g. `grpo.yaml`, `dapo.yaml`, `sft.yaml`) and save a copy with a new `run_name`:

```yaml
# configs/train/exp1/my_try.yaml
base: dapo.yaml
run_name: exp1_dapo_lr1e5
optim: {lr: 1.0e-5}
```

Any typo or invalid combination fails immediately before loading the model.

## 2. Run training + evaluation
On the 4070S server (or Colab via [`setup/colab_run.ipynb`](https://github.com/ETHz-DL-team29/mtrl/blob/main/setup/colab_run.ipynb)):

```bash
conda activate mtrl
python scripts/run_experiments.py configs/train/exp1/my_try.yaml --skip-data
```

- Safe to stop & re-run: resumes automatically from the latest checkpoint.
- Runs MetricX in one shared background server, trains, evaluates on `ntrex_dev`, and prints the summary table.

## 3. Score with COMET-22 & COMETKiwi22
```bash
conda activate mtrl-score
python scripts/score.py --config runs/exp1_dapo_lr1e5/eval/ntrex_dev/score.yaml
```

## 4. Compare across runs
```bash
conda activate mtrl
python scripts/compare_runs.py --split ntrex_dev --runs exp1_base exp1_sft exp1_grpo exp1_dapo exp1_dapo_lr1e5
```
Output table is saved to `runs/compare_ntrex_dev.csv`.

## 5. Analyze outputs (no `src/` changes required)
Every run writes clean JSONL files you can load directly in Python / pandas / Jupyter notebooks:

| File | One JSON object per line |
|---|---|
| `runs/<run>/train_log.jsonl` | Per-step `step`, `reward`, `loss`, `kl`, `B_test_flops`, `B_back_flops`, `sec` |
| `runs/<run>/val_log.jsonl` | Periodic validation `step`, `val_chrf`, `val_qe_all`, `val_metricx_ref`, `val_gate_pass`, `by_direction` |
| `runs/<run>/eval/ntrex_dev_segments.jsonl` | Per-sentence `seg_id`, `direction`, `src`, `ref`, `hyp`, `qe`, `metricx_ref`, `chrf`, `gate_ok`, `gate_reason` |
| `runs/<run>/eval/ntrex_dev/scores.jsonl` | Full metrics from `score.py`: `comet22`, `cometkiwi22`, `metricx24_qe`, `metricx24_ref`, `chrf` |

Put analysis notebooks or scripts under `scripts/analysis/` — reproducibility matters, code style does not need to match `src/`.
