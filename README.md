# LLM Startup Evaluation — Journal Paper Project

Journal extension of [`conference_paper.pdf`](./conference_paper.pdf) following [`journal_paper_idea.pdf`](./journal_paper_idea.pdf).

## Repository Structure
- `AGENTS.md` — Instructions for AI agents on the GPU workstation (model list, leakage rules, streaming persistence, resume logic, git workflow).
- `project-details.md` — Full dataset audit, curation rules, cohort stats, and evaluation metrics.
- `conference_paper.pdf` — Baseline conference paper (*Reporting Panel Dispersion and Judgment Structure in LLM Startup Evaluation*).
- `journal_paper_idea.pdf` — Journal objectives and performance metrics specification.
- `data/` — Raw Kaggle Y Combinator dataset (`companies.csv` and 7 joined tables).
- `curated_200/` — 200 curated, leakage-free YC cases (40 each across `B2B`, `Consumer`, `Healthcare`, `Fintech`, `Industrials`):
  - `model_inputs.jsonl` / `.csv` — Safe prompt inputs (`orig`).
  - `variants_anon.jsonl` / `.csv` — Anonymized pitches (`anon`).
  - `variants_para.jsonl` / `.csv` — Neutral paraphrases (`para`).
  - `variants_hype.jsonl` / `.csv` — Persuasive rewrites (`hype`).
  - `variants_sub_deg.jsonl` / `.csv` — Substance-degraded pitches (`sub_deg`).
  - `eval_metadata.jsonl` / `.csv` — Ground-truth outcomes, batch years, and metadata (**post-run analysis only**).
  - `curate_dataset.py` & `split_dataset.py` — Reproducible curation and split scripts.
- `learnings/` — Session logs and project decisions for continuity across workstations.

