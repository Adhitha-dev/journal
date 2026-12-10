# Experimental Results Log

Live summary of completed model runs, metrics (`src/analyze.py`), and key empirical findings for the journal paper.

---

## 1. Panel Execution Status (RTX 5070 Tier)
| # | Model | Quant | Cases Completed | Invalid Rate (`orig`) | Status |
|---:|---|---|---:|---:|---|
| 1 | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `bf16` | **1,450 / 1,450** | 0.50% (1/200) | Complete |
| 2 | `allenai/OLMo-2-1124-7B-Instruct` | `4bit` | 0 / 1,450 | — | Pending |
| 3 | `ibm-granite/granite-3.2-8b-instruct` | `4bit` | 0 / 1,450 | — | Pending |
| 4 | `meta-llama/Llama-3.1-8B-Instruct` | `4bit` | 0 / 1,450 | — | Pending |
| 5 | `Qwen/Qwen3-8B` | `4bit` | 0 / 1,450 | — | Pending |
| 6 | `mistralai/Mistral-7B-Instruct-v0.3` | `4bit` | 0 / 1,450 | — | Pending |
| 7 | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `4bit` | 0 / 1,450 | — | Pending |
| 8 | `google/gemma-3-12b-it` | `4bit` | 0 / 1,450 | — | Pending |
| 9 | `microsoft/phi-4` *(backup: `Qwen2.5-7B-Instruct`)* | `4bit` | 0 / 1,450 | — | Pending |

*(Note: `C2` between-model dispersion metrics — `MPAD`, `H`, `Range`, `N_eff` — will populate once $\ge 2$ models complete `orig`.)*

---

## 2. Model #1: `SmolLM2-1.7B-Instruct` (`bf16`)

### Baseline (`C1` Within-Model Stability, 50 cases $\times$ 5 replicates)
- **Flip Rate**: `0.0000`
- **Self-Consistency Rate (SCR)**: `1.0000`
- **Score SD**: `0.0000`
- **Rubric-Profile Distance $D(A, B)$**: `0.0000`
- **VRAM Usage**: `3,709 MiB` / `12,227 MiB` on RTX 5070; mean latency `~2.26s`/case.

### Objective 1: Outcome Prediction & Human Alignment
- **Human Expert Benchmark**: Pending (`results/human_ratings.csv` not yet collected).
- **Outcome ROC-AUC (`orig` vs. `outcome_label`)**: **`0.510`** (near-chance; mean score `8.04` on successes vs. `7.99` on failures).

### Objective 2: Persuasion Susceptibility
- **Persuasion Shift (`hype` $-$ `para`)**: **`+0.145`** (95% CI: `[0.093, 0.202]`) — small but statistically significant upward score inflation from hyped framing alone.
- **Substance Shift (`sub_deg` $-$ `orig`)**: **`-2.853`** (95% CI: `[-3.107, -2.588]`) — sharp drop when underlying business facts genuinely worsen.
- **Persuasion / Substance Ratio**: `0.05`
- **Verdict Flip Rates**: `0.0%` under `hype` (vs. `para`), **`13.0%`** under `sub_deg` (vs. `orig`).

### Objective 3: Memorization & Contamination
- **Anonymization Effect (`orig` $-$ `anon`)**:
  - Score $\Delta$: **`+0.010`** (95% CI: `[-0.025, 0.041]`)
  - AUC $\Delta$: **`-0.010`** (95% CI: `[-0.036, 0.014]`)
- **Recall Rate** (*"Which company is this?"* on `anon`): **`1.5%`** (`3 / 199` valid responses; `AUC_not_recalled = 0.506`).

### Key Behavioral Finding (The 1.7B Lower Bound)
- **High Structural Compliance, Severe Leniency Collapse**: `SmolLM2-1.7B-Instruct` achieves **99.5%** JSON schema validity on `orig` with **zero** `C1` noise, yet acts as a "yes-man" judge on unmodified pitches — returning `verdict = "invest"` on **199 / 199 (100%)** cases, `score = 8` on **191 / 199 (96.0%)** cases, and `confidence = 90` on **197 / 199 (99.0%)** cases.
- **Score–Rubric Disconnect**: In **182 / 199 (91.5%)** `orig` cases, all three `rubric_scores` are `9` while the overall `score` is `8`.
- **Implication**: At 1.7B parameters, the model follows the output format and responds to explicit negative factual degradation (`sub_deg`: `-2.853` points), but lacks the discriminative calibration needed to separate real-world successes from failures (`AUC = 0.510`). It serves as an empirical sub-2B lower bound to contrast against the 7B–14B models.

