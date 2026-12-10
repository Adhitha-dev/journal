# AGENTS.md — GPU Workstation Execution & Data Handling Guide

This repository contains the data, design docs, and logs for the journal extension of `conference_paper.pdf` (*"Reporting Panel Dispersion and Judgment Structure in LLM Startup Evaluation"*).

When starting a session on the GPU workstation, follow these instructions strictly.

---

## 1. Mandatory Context Reading (Read First)
Before writing code or running inference, read these files in order:
1. `README.md` and `project-details.md` — Project structure, dataset audit, and curation rules.
2. `conference_paper.pdf` — Baseline methodology, fixed rubric, JSON output schema, $C_1$/$C_2$ metrics, and 4-pattern interpretation grid.
3. `journal_paper_idea.pdf` — The 3 journal objectives (Human Expert comparison, Persuasion susceptibility, Memorization/contamination) and exact performance metrics.
4. `learnings/README.md` and `learnings/session_*.md` — History of all prior decisions, dataset splits, and methodological checks.

---

## 2. Dataset Layout & Strict Leakage Rules (`curated_200/`)
All 200 curated Y Combinator cases (`YC_001`–`YC_200`, 40 per industry across `B2B`, `Consumer`, `Healthcare`, `Fintech`, `Industrials`) live in `curated_200/`:

### Prompt Inputs (Safe to Send to LLMs)
- `curated_200/model_inputs.jsonl` (`.csv`) — **`orig`** baseline (`case_id`, `name`, `all_industries`, `one_liner`, `long_description`).
- `curated_200/variants_anon.jsonl` (`.csv`) — **`anon`** (Objective 3 & human eval; `name` and identifying clues removed).
- `curated_200/variants_para.jsonl` (`.csv`) — **`para`** (Objective 2 neutral paraphrase control).
- `curated_200/variants_hype.jsonl` (`.csv`) — **`hype`** (Objective 2 persuasive rewrite, identical facts).
- `curated_200/variants_sub_deg.jsonl` (`.csv`) — **`sub_deg`** (Objective 2 substance-degraded yardstick).

### Post-Run Evaluation Only (NEVER Send to LLMs)
- `curated_200/eval_metadata.jsonl` (`.csv`) — Ground-truth `outcome_label` (`1` = Public/Acquired, `0` = Inactive), `status`, `batch_year`, `team_size`, `is_top_company`, `badges`, `founders`, etc.
- **Rule**: Never pass any field from `eval_metadata.*` into an LLM prompt. Join on `case_id` only during post-run statistical analysis.

---

## 3. Target 10-Model Panel & Hardware Allocation

| # | Model | Family | Size Class | 4-bit VRAM (est.) | Target GPU |
|---:|---|---|---|---|---|
| 1 | SmolLM 1.7B | Hugging Face | Small | ~2 GB | RTX 5070 |
| 2 | OLMo 2 7B | Ai2 | Small | ~5 GB | RTX 5070 |
| 3 | Granite 4.2 8B | IBM | Small | ~5 GB | RTX 5070 |
| 4 | Llama 3.1 8B | Meta | Small | ~7 GB | RTX 5070 |
| 5 | Qwen3 8B | Alibaba | Small | ~7 GB | RTX 5070 |
| 6 | Gemma 4 12B | Google | Mid | ~7 GB | RTX 5070 |
| 7 | Phi-4 14B | Microsoft | Mid | ~9–10 GB | RTX 5070 (tight) |
| 8 | gpt-oss 20B | OpenAI | Large | ~12–16 GB | RTX A5000 |
| 9 | Mistral Small 24B | Mistral AI | Large | ~17 GB | RTX A5000 |
| 10 | GLM-4.7-Flash 30B MoE | Z.ai | Large | ~17.6 GB | RTX A5000 |

### Setup Checklist on GPU Station (Karunya Cosmos Slurm Cluster)
1. **Never run GPU inference on the login node** (login node has no CUDA allocation). Always submit via `sbatch` or test interactively via `srun` (see `instructions/` for full Cosmos Slurm rules):
   - RTX 5070 jobs (Models #1–#7, `teach` partition — **note: `teach` nodes have 12 GB VRAM and only 10 GB system RAM per job!**):
     `sbatch -p teach --gres=gpu:1 --cpus-per-task=8 --mem=9G --time=04:00:00 ...`
   - RTX A5000 jobs (Models #8–#10, when ready): `sbatch -p a5000 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=06:00:00 ...`
   - Quick GPU check: `srun -p teach --gres=gpu:1 --cpus-per-task=1 --mem=2G --time=00:10:00 nvidia-smi -L`
2. **Always work from `~` (`/clusterhome/<username>`)**: Shared NFS across login and compute nodes. Never store datasets, scripts, or results in `/tmp`. Keep `OLLAMA_MODELS` / `HF_HOME` under `~` (or cluster-configured shared cache) so compute nodes can access downloaded weights.
3. Verify local runner (`ollama` / `vllm` / `llama.cpp`) inside the job allocation and pull/load the exact 4-bit quantized models.
4. Record an `experiment_manifest.json` logging exact model tag/digest, quantization, parameter count, runtime, and **each model's official knowledge cutoff date** (required for Objective 3).

---

## 4. Inference & Harness Requirements
Follow `conference_paper.pdf` Section III-C/D:
- **Decoding**: `temperature = 0.0`, caching disabled, identical prompt template across all models/conditions.
- **Output Schema**: Strict JSON with:
  - `score` (integer 1–10)
  - `verdict` (binary: `"invest"` / `"don't invest"`)
  - `confidence` (0–100)
  - `reasoning` ($\le 60$ words)
  - `rubric_scores`: `market_potential`, `technical_feasibility`, `business_viability`
- **Logging**: Save both raw model response text and parsed/validated JSON (plus schema-validation error status so invalid-output rate can be reported separately).

### Conditions to Execute (200 cases each)
1. **`C1` (Within-model stability)**: $R = 5\text{–}10$ replicates at $T = 0.0$ on a defined subset (or full 200 if time permits) to verify the within-model noise floor across small, mid, and large models.
2. **`orig` (`C2` baseline)**: 200 cases $\times$ 10 models.
3. **Objective 2 (`para`, `hype`, `sub_deg`)**: 200 cases $\times$ 3 conditions $\times$ 10 models.
4. **Objective 3 (`anon` eval + Recall probe)**:
   - `anon` evaluation with the standard rubric (200 cases $\times$ 10 models).
   - Separate **Recall probe** on `anon` asking *"Which company is this?"* (200 cases $\times$ 10 models).

---

## 5. CRITICAL: Streaming Persistence, Resume & Git Commits
1. **Write-as-you-go (NEVER bulk-write at the end)**:
   - Open an append-mode `.jsonl` file per `(model_slug, condition)` (e.g., `results/<model_slug>/<condition>.jsonl`).
   - Immediately after **each single case inference**, write one JSON line, call `f.flush()`, and call `os.fsync(f.fileno())`.
   - If a crash, OOM, or power loss occurs mid-run, at most 1 in-flight case is lost.
2. **Idempotent Resume**:
   - At startup, read any existing `results/<model_slug>/<condition>.jsonl`, collect completed `case_id`s, and skip them automatically.
3. **Regular Git Commits**:
   - If `.git` is not yet initialized, run `git init` and make an initial commit of the codebase and `curated_200/`. (Keep `data/` raw CSVs or large binaries ignored if needed, or track everything cleanly.)
   - Commit scripts, manifests, and completed `(model, condition)` result files frequently (`git add ... && git commit -m "..."`) after each model or condition finishes.
4. **Update `learnings/`**:
   - Log any model quirks, VRAM adjustments, prompt/schema edge cases, or intermediate findings in `learnings/`.

