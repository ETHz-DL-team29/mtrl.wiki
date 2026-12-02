# Data & Evaluation

## Data Pipeline (`configs/train_data.yaml` → `scripts/prepare_train_data.py`)

```mermaid
flowchart LR
    RAW["WMT26 mtdata corpora<br/>TED2020 · QED · Wikimedia<br/>Tatoeba · News Commentary"] --> CLN["Clean<br/>4–80 EN words · EN LID<br/>target passes RL rule_gate"]
    CLN --> DEC["Dedup &amp; Decontaminate<br/>sentence-split + 8-gram block<br/>(NTREX · FLORES+ · WMT26 test)"]
    DEC --> CAP["Seeded Cap<br/>20,000 pairs / direction"]
    CAP --> OUT["data/processed/{en-xx}/<br/>wmt_train.jsonl + .stats.json"]
```

## Selected Directions & Splits

| Direction | Role | `wmt_train` | `ntrex_val` / `ntrex_dev` | `wmt26_test` (198 docs) | Why Selected |
|---|---|---:|---:|---|---|
| `en-hy` | Low-resource | 20,000 | 200 / 1,797 | PseudoRef | 2B strong signal; Russian drift caught by Armenian script gate |
| `en-kk` | Low-resource | 20,000 | 200 / 1,797 | PseudoRef | 2B strong signal; Russian drift caught by fastText |
| `en-be` | Low-resource | 20,000 | 200 / 1,797 | PseudoRef | 2B strong signal; Russian drift caught by fastText |
| `en-is` | Low-resource (human ref) | 20,000 | 200 / 1,797 | Human ref | Ensures headline results do not rely solely on synthetic refs |
| `en-cs` | Mid-resource control | 20,000 | 200 / 1,797 | Human ref | Control direction where 2B is already competent |

Dropped after pilots ([`docs/language_selection.md`](https://github.com/ETHz-DL-team29/mtrl/blob/main/docs/language_selection.md)): `en-lij`, `en-lld`, `en-sme`, `en-arz` (outputs drift to Italian / Finnish / MSA undetected by MetricX and `lid.176`).

## Rule Gate & Reward ([`scoring/rule_gate.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/scoring/rule_gate.py), [`scoring/reward.py`](https://github.com/ETHz-DL-team29/mtrl/blob/main/src/mtrl/scoring/reward.py))

```text
parse_fail → empty → copy_source (>0.8) → wrong_script (<0.5) → wrong_lang (fastText) → length_ratio ([0.6, 1.8]) → ok
```

- Only `ok` outputs call MetricX; failing outputs receive `reward = 0.0`.
- Default training reward: `reward.mode: qe`. `reward.mode: ref` is isolated for `results/ym` reproduction / ablations only (Proposal Sec. 4 never trains on $`V_{\text{ref}}`$).

## Two-Stage Evaluation Flow

```mermaid
flowchart LR
    CKPT["Checkpoint Adapter"] --> EV["scripts/eval_adapter.py<br/>(mtrl env · greedy HF)"]
    EV --> LIGHT["Light Metrics<br/>eval/{split}_summary.json<br/>chrF++ · MetricX QE/ref · gate<br/>(empty hyp = 25.0)"]
    EV --> ROLL["Standard Bridge<br/>eval/{split}/rollouts.jsonl<br/>+ score.yaml"]
    ROLL --> FULL["scripts/score.py<br/>(mtrl-score env)<br/>COMET-22 · COMETKiwi22"]
    LIGHT --> CMP["scripts/compare_runs.py<br/>runs/compare_{split}.csv"]
```
