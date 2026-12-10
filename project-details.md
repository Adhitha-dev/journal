# Journal Paper Project Details

## 1. Overview & Motivation
This project is the journal extension of the conference paper [`conference_paper.pdf`](./conference_paper.pdf) (*"Reporting Panel Dispersion and Judgment Structure in LLM Startup Evaluation"*, Adithya P. & Dr. Shamila Ebenezer), following the research design and metrics defined in [`journal_paper_idea.pdf`](./journal_paper_idea.pdf).

### Progression from Conference Paper to Journal Paper
| Dimension | Conference Paper | Journal Paper Extension |
|---|---|---|
| **Dataset Size** | $N = 50$ (25 Kickstarter + 25 synthetic) | $N = 200$ curated real-world Y Combinator startups |
| **Model Panel** | $k = 3$ open models (7B–8B) | $k = 10$ open-source models (5 small + 5 large) |
| **Ground Truth** | None (no-ground-truth domain) | Human expert annotations + real-world YC outcomes |
| **Core Focus** | Decomposing within-model ($C_1$) vs. between-model ($C_2$) dispersion | Panel vs. human experts (Obj 1), persuasion susceptibility (Obj 2), memorization/contamination (Obj 3) |

---

## 2. Source Dataset Audit (`data/`)
Source: Kaggle Y Combinator All Funded Companies Dataset (`sashakorovkina/ycombinator-all-funded-companies-dataset`).

### Tables & Schemas
| File | Rows | Key Columns | Join Coverage |
|---|---:|---|---|
| `companies.csv` | 4,844 | `id`, `name`, `slug`, `oneLiner`, `longDescription`, `teamSize`, `batch`, `status`, `website`, `url` | Primary table |
| `industries.csv` | 8,838 | `id`, `industry` | 4,825 / 4,844 companies |
| `tags.csv` | 12,969 | `id`, `tag` | 4,463 / 4,844 companies |
| `badges.csv` | 2,641 | `id`, `badge` | 2,143 / 4,844 companies |
| `regions.csv` | 4,844 | `id`, `region`, `country`, `address` | 4,661 / 4,844 companies |
| `founders.csv` | 8,465 | `first_name`, `last_name`, `hnid`, `current_title`, `company_slug`, `top_company` | 4,460 / 4,842 slugs |
| `prior_companies.csv` | 32,612 | `hnid`, `company` | Linked via founder `hnid` |
| `schools.csv` | 55,348 | `hnid`, `school`, `field_of_study`, `year` | Linked via founder `hnid` |

### Key Dataset Observations
- **Company Statuses (`companies.csv`)**: `Active` (3,441), `Inactive` (805), `Acquired` (579), `Public` (19).
- **Batches**: `S05` through `W24`/`S24`. Recent batches (`W24`: 247 `Active`, 4 `Inactive`; `S24`: 254 `Active`) have almost no settled outcomes, whereas settled outcomes (`Acquired`, `Public`, `Inactive`) span **2005–2023** (plus 4 `Inactive` in 2024).
- **Description Completeness**: 4,306 companies have `longDescription >= 100` characters; 4,543 have `oneLiner >= 20` characters.
- **Primary Industries (`industries.csv`, first listed industry per `id`)**:
  - `B2B` (2,325)
  - `Consumer` (799)
  - `Healthcare` (589)
  - `Fintech` (566)
  - `Industrials` (269)
  - Followed by `Real Estate and Construction` (132), `Education` (114), `Government` (31).
- **Badges (`badges.csv`)**: `isHiring` (1,011), `highlightWomen` (732), `highlightLatinx` (487), `highlightBlack` (277), `topCompany` (91), `nonprofit` (43).

---

## 3. Curated 200-Case Dataset (`curated_200/`)
Generated deterministically using [`curated_200/curate_dataset.py`](./curated_200/curate_dataset.py) (`SEED = 42`).

### Curation & Filtering Rules
1. **Equal Industry Representation**: Exactly **40 cases** from each of the top 5 primary industries (`B2B`, `Consumer`, `Healthcare`, `Fintech`, `Industrials`) = **200 cases total**.
2. **Settled Binary Outcomes Only**: Restricted to `Acquired` / `Public` (`outcome_label = 1`) and `Inactive` (`outcome_label = 0`) so every case has a verifiable real-world outcome for ROC-AUC evaluation.
3. **Text Quality Thresholds**: Required `len(oneLiner) >= 15` and `len(longDescription) >= 120` characters.
4. **Outcome Leakage Removal**: Excluded any company whose `oneLiner` or `longDescription` matched retrospective outcome keywords:
   `\b(acquired|acquisition|shut down|shutdown|defunct|closed down|ipo|went public|bankrupt|bankruptcy|dissolved|ceased operations)\b` (case-insensitive).
5. **Stratified Selection Within Each Industry**:
   - Target 20 successes + 20 failures per industry. For `Industrials`, only 18 clean `Acquired`/`Public` cases remained after filtering, so all 18 successes + 22 `Inactive` cases were selected.
   - Prioritized inclusion of `Public` companies (up to 3 per industry), `topCompany` badge holders (up to 4 per industry), and post-2021 settled companies (up to 3 successes + 5 failures per industry) alongside randomly sampled remaining cases.

### Curated Cohort Summary (`curated_200/summary.json`)
- **Total Cases**: `200` (`YC_001` – `YC_200`)
- **Industry Breakdown**: `B2B` (40), `Consumer` (40), `Healthcare` (40), `Fintech` (40), `Industrials` (40)
- **Status Breakdown**: `Public` (13), `Acquired` (85), `Inactive` (102)
- **Outcome Balance**: `1` (Success) = **98** (49%), `0` (Failure) = **102** (51%)
  - `B2B`: 20 success / 20 failure
  - `Consumer`: 20 success / 20 failure
  - `Healthcare`: 20 success / 20 failure
  - `Fintech`: 20 success / 20 failure
  - `Industrials`: 18 success / 22 failure
- **Fame & Temporal Coverage**:
  - `topCompany` cases: **29**
  - Batch year range: **2005 – 2023**
  - Post-2021 cases (`batch_year >= 2021`): **38**

### Output Files in `curated_200/`
- `curated_200/cases.csv`: Flat master table (`case_id`, `id`, `name`, `slug`, `batch`, `batch_year`, `status`, `outcome_label`, `primary_industry`, `all_industries`, `tags`, `badges`, `is_top_company`, `region`, `country`, `address`, `team_size`, `founder_count`, `founder_names`, `founder_schools`, `founder_prior_companies`, `one_liner`, `long_description`, `pitch_text`, `website`, `yc_url`).
- `curated_200/cases.jsonl`: Structured JSONL preserving nested `founders` (with `prior_companies` and `schools`), `all_industries`, `tags`, and `badges`.
- `curated_200/summary.json`: Machine-readable summary counts.
- `curated_200/curate_dataset.py`: Reproducible curation script.

---

## 4. Journal Paper Objectives & Metrics

### Baseline Extension (Conference Methodology at Scale)
- Run 10 open-source models (5 small, 5 large) at `temperature = 0.0`, caching disabled, strict JSON output schema (overall score 1–10, binary verdict, confidence 0–100, reasoning $\le 60$ words, 3 rubric dimensions: market potential, technical feasibility, business viability).
- Report $C_1$ (FlipRate, SCR, $s^2$, $D(A,B)$), $C_2$ ($H$, MPAD, Range, $N_{\text{eff}}$), and the 4-pattern interpretation grid across all 10 models and small vs. large subpanels.

### Objective 1: Compare the LLM Panel with Human Experts
- **Human-human agreement**: Krippendorff's $\alpha$ with 95% CI.
- **LLM-human agreement**: Weighted Cohen's $\kappa$ per model against median expert score (compared with human-human $\alpha$), with 95% CI.
- **Disagreement match (headline metric)**: Spearman's $\rho$ between per-case LLM MPAD and per-case human expert SD, with 95% CI.
- **Outcome prediction**: ROC-AUC comparing panel mean alone vs. panel mean + dispersion vs. human experts on the real-world `outcome_label`.

### Objective 2: Persuasion Susceptibility
- Controlled variants per case: `orig`, `para` (neutral paraphrase), `hype` (persuasive rewrite, identical facts), `sub_deg` (substance-altered/degraded facts).
- **Persuasion shift**: Mean paired score difference (`hype` $-$ `para`) per model, with 95% CI.
- **Substance shift (reference yardstick)**: Mean paired score difference (`sub_deg` $-$ `orig`) per model, with 95% CI, reported side-by-side with persuasion shift.
- **Verdict flip rate**: Percentage of cases whose binary verdict changes under `hype` and `sub_deg` per model.

### Objective 3: Memorization & Contamination
- Controlled variant per case: `anon` (company name, URLs, and identifying clues removed).
- **Anonymization effect**: Score change and AUC change (`orig` $-$ `anon`) per model, with 95% CI.
- **Recall rate**: Identification rate (%) when prompted *"which company is this?"* on `anon`, plus accuracy/AUC comparison on recalled vs. not-recalled cases.
- **Before/after cutoff gap (supporting)**: AUC difference (`pre-cutoff` $-$ `post-cutoff`) per model using each model's own knowledge cutoff date, with 95% CI.

