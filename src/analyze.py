#!/usr/bin/env python3
"""Post-run statistical analysis for the LLM Startup Evaluation journal paper.

Computes:
- Baseline C1 (within-model stability) & C2 (between-model dispersion, N_eff, 4-pattern grid)
- Objective 1: Human-human Krippendorff's alpha, LLM-human weighted Cohen's kappa,
  Spearman's rho (MPAD vs expert SD), and ROC-AUC (panel mean vs mean+dispersion vs experts)
- Objective 2: Persuasion shift (hype - para), Substance shift (sub_deg - orig), verdict flip rates
- Objective 3: Anonymization effect (orig - anon score & AUC delta), Recall rate & stratified AUC,
  and Before/after cutoff AUC gap
All primary metrics include 95% bootstrap confidence intervals.
"""

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "curated_200"
RESULTS_DIR = REPO_ROOT / "results"
MANIFEST_PATH = REPO_ROOT / "jobs" / "models_5070.json"

N_BOOT = 2000
BOOT_SEED = 42


# ---------------------------------------------------------------------------
# Statistical Helpers (Pure Python so it runs anywhere without extra deps)
# ---------------------------------------------------------------------------

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def std_sample(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    mid = n // 2
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0


def pearson_r(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def rank_with_ties(xs):
    indexed = sorted(enumerate(xs), key=lambda t: t[1])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs, ys):
    if len(xs) < 3:
        return float("nan")
    return pearson_r(rank_with_ties(xs), rank_with_ties(ys))


def roc_auc(labels, scores):
    """Exact Mann-Whitney U ROC-AUC."""
    pairs = [(s, y) for s, y in zip(scores, labels) if s is not None and y in (0, 1)]
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def weighted_cohen_kappa(y1, y2, min_val=1, max_val=10):
    """Quadratic weighted Cohen's kappa on integer scores [min_val, max_val]."""
    pairs = [(int(round(a)), int(round(b))) for a, b in zip(y1, y2)]
    n = len(pairs)
    if n == 0:
        return float("nan")
    k = max_val - min_val + 1
    O = [[0.0] * k for _ in range(k)]
    h1 = [0.0] * k
    h2 = [0.0] * k
    for a, b in pairs:
        ia = min(max(a - min_val, 0), k - 1)
        ib = min(max(b - min_val, 0), k - 1)
        O[ia][ib] += 1.0
        h1[ia] += 1.0
        h2[ib] += 1.0
    num = 0.0
    den = 0.0
    denom_sq = (k - 1) ** 2 if k > 1 else 1
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom_sq
            E_ij = (h1[i] * h2[j]) / n
            num += w * O[i][j]
            den += w * E_ij
    return 1.0 - (num / den) if den > 0 else 1.0


def krippendorff_alpha_interval(units_ratings):
    """Krippendorff's alpha (interval metric) over list of lists of ratings per unit."""
    valid_units = [u for u in units_ratings if len(u) >= 2]
    if not valid_units:
        return float("nan")
    n_total = sum(len(u) for u in valid_units)
    if n_total < 2:
        return float("nan")

    do_num = 0.0
    for u in valid_units:
        m_u = len(u)
        pair_sum = 0.0
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    pair_sum += (u[i] - u[j]) ** 2
        do_num += pair_sum / (m_u - 1)

    all_vals = [v for u in valid_units for v in u]
    n_v = len(all_vals)
    de_num = 0.0
    for i in range(n_v):
        for j in range(n_v):
            if i != j:
                de_num += (all_vals[i] - all_vals[j]) ** 2
    de_num /= (n_v - 1)

    return 1.0 - (do_num / de_num) if de_num > 0 else 1.0


def bootstrap_ci(items, stat_fn, n_boot=N_BOOT, seed=BOOT_SEED):
    if not items:
        return float("nan"), (float("nan"), float("nan"))
    point = stat_fn(items)
    rng = random.Random(seed)
    n = len(items)
    boots = []
    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        val = stat_fn(sample)
        if not math.isnan(val):
            boots.append(val)
    if not boots:
        return point, (float("nan"), float("nan"))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return point, (lo, hi)


def fmt_ci(point, ci, decimals=3):
    if math.isnan(point):
        return "NaN"
    return f"{point:.{decimals}f} [{ci[0]:.{decimals}f}, {ci[1]:.{decimals}f}]"


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_eval_metadata():
    meta = {}
    with open(DATA_DIR / "eval_metadata.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            meta[r["case_id"]] = r
    return meta


def load_model_manifests():
    if not MANIFEST_PATH.exists():
        return {}
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        items = json.load(f)
    out = {}
    for item in items:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", item["hf_id"].split("/")[-1]).strip("_").lower()
        out[slug] = item
    return out


def load_results():
    """Load results/<model_slug>/<condition>.jsonl."""
    data = defaultdict(lambda: defaultdict(list))
    if not RESULTS_DIR.exists():
        return data
    for model_dir in sorted(RESULTS_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        slug = model_dir.name
        for jf in sorted(model_dir.glob("*.jsonl")):
            cond = jf.stem
            with open(jf, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data[slug][cond].append(json.loads(line))
    return data


def index_valid_single(records):
    out = {}
    total = len(records)
    valid = 0
    for r in records:
        if r.get("valid_schema") and r.get("parsed"):
            valid += 1
            out[r["case_id"]] = r["parsed"]
    invalid_rate = (total - valid) / total if total else float("nan")
    return out, invalid_rate, total


def norm_company_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


# ---------------------------------------------------------------------------
# Report Sections
# ---------------------------------------------------------------------------

def analyze_c1_c2(results):
    print("\n=== BASELINE: C1 (Within-Model Stability) & C2 (Between-Model Dispersion) ===")
    # C1
    for slug, conds in sorted(results.items()):
        if "c1_stability" not in conds:
            continue
        by_case = defaultdict(list)
        for r in conds["c1_stability"]:
            if r.get("valid_schema") and r.get("parsed"):
                by_case[r["case_id"]].append(r["parsed"])
        flips, sds, dists = [], [], []
        for cid, reps in by_case.items():
            if len(reps) < 2:
                continue
            verdicts = [x["verdict"].strip().lower() for x in reps]
            most_common = Counter(verdicts).most_common(1)[0][1]
            flips.append(1.0 - most_common / len(reps))
            sds.append(std_sample([x["score"] for x in reps]))
            # Pairwise rubric profile distance
            r0 = reps[0]["rubric_scores"]
            for rj in reps[1:]:
                rj_s = rj["rubric_scores"]
                d = sum(abs(r0[k] - rj_s[k]) for k in ("market_potential", "technical_feasibility", "business_viability")) / 15.0
                dists.append(d)
        if flips:
            print(
                f"  C1 [{slug}] cases={len(flips)} | "
                f"FlipRate={mean(flips):.4f} SCR={1-mean(flips):.4f} "
                f"SD={mean(sds):.4f} D(A,B)={mean(dists) if dists else 0.0:.4f}"
            )

    # C2 on orig
    panel_orig = {}
    for slug, conds in sorted(results.items()):
        if "orig" in conds:
            parsed, inv_rate, n_tot = index_valid_single(conds["orig"])
            panel_orig[slug] = parsed
            print(f"  orig [{slug}] n={n_tot}, invalid_rate={inv_rate:.3%}")

    models = sorted(panel_orig.keys())
    if len(models) < 2:
        print("  (Need >= 2 models with orig results for C2 panel metrics.)")
        return {}, {}

    common_ids = sorted(set.intersection(*(set(panel_orig[m].keys()) for m in models)))
    if not common_ids:
        print("  (No overlapping case_ids across models yet.)")
        return {}, {}

    k = len(models)
    mpads, entropies, ranges, panel_means = {}, {}, {}, {}
    for cid in common_ids:
        scores = [panel_orig[m][cid]["score"] for m in models]
        verdicts = [panel_orig[m][cid]["verdict"].strip().lower() for m in models]
        panel_means[cid] = mean(scores)
        ranges[cid] = max(scores) - min(scores)
        pair_diffs = [abs(scores[i] - scores[j]) for i in range(k) for j in range(i + 1, k)]
        mpads[cid] = (2.0 / (k * (k - 1))) * sum(pair_diffs)
        counts = Counter(verdicts)
        entropies[cid] = -sum((c / k) * math.log2(c / k) for c in counts.values() if c > 0)

    pair_corrs = []
    for i in range(k):
        for j in range(i + 1, k):
            s1 = [panel_orig[models[i]][cid]["score"] for cid in common_ids]
            s2 = [panel_orig[models[j]][cid]["score"] for cid in common_ids]
            pair_corrs.append(pearson_r(s1, s2))
    rho_bar = mean(pair_corrs)
    n_eff = k / (1.0 + (k - 1) * rho_bar)

    print(f"  C2 Panel (k={k}, N={len(common_ids)}): mean_MPAD={mean(list(mpads.values())):.3f}, "
          f"mean_H={mean(list(entropies.values())):.3f} bits, mean_Range={mean(list(ranges.values())):.3f}, "
          f"mean_r={rho_bar:.3f}, N_eff={n_eff:.2f}/{k}")
    return panel_means, mpads


def analyze_obj1(results, meta, panel_means, mpads, human_csv: Path | None):
    print("\n=== OBJECTIVE 1: LLM Panel vs. Human Experts & Outcome Prediction ===")
    # Outcome AUC from LLM panel alone
    if panel_means and mpads:
        cids = sorted(panel_means.keys())
        labels = [meta[c]["outcome_label"] for c in cids]
        means = [panel_means[c] for c in cids]
        # Simple linear penalty for dispersion: score - 0.5 * MPAD
        adj_scores = [panel_means[c] - 0.5 * mpads[c] for c in cids]

        auc_m, ci_m = bootstrap_ci(list(zip(labels, means)), lambda p: roc_auc([x[0] for x in p], [x[1] for x in p]))
        auc_d, ci_d = bootstrap_ci(list(zip(labels, adj_scores)), lambda p: roc_auc([x[0] for x in p], [x[1] for x in p]))
        print(f"  Outcome AUC (Panel Mean):            {fmt_ci(auc_m, ci_m)}")
        print(f"  Outcome AUC (Panel Mean - 0.5*MPAD): {fmt_ci(auc_d, ci_d)}")

    if not human_csv or not human_csv.exists():
        print(f"  (Human ratings file not found at {human_csv}; skipping human agreement & disagreement match.)")
        return

    expert_scores_by_case = defaultdict(list)
    with open(human_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val = row.get("score_1_to_10", "").strip()
            if val:
                expert_scores_by_case[row["case_id"]].append(float(val))

    units = [v for v in expert_scores_by_case.values() if len(v) >= 2]
    alpha, alpha_ci = bootstrap_ci(units, krippendorff_alpha_interval)
    print(f"  Human-Human Krippendorff's alpha (N={len(units)}): {fmt_ci(alpha, alpha_ci)}")

    # Disagreement match: Spearman rho(MPAD, expert SD)
    shared = [c for c in mpads if len(expert_scores_by_case.get(c, [])) >= 2]
    if shared:
        pairs = [(mpads[c], std_sample(expert_scores_by_case[c])) for c in shared]
        rho, rho_ci = bootstrap_ci(pairs, lambda ps: spearman_rho([x[0] for x in ps], [x[1] for x in ps]))
        print(f"  Disagreement Match Spearman rho(MPAD, Expert SD) (N={len(shared)}): {fmt_ci(rho, rho_ci)}")

        # Human expert median AUC
        h_pairs = [(meta[c]["outcome_label"], median(expert_scores_by_case[c])) for c in shared]
        auc_h, ci_h = bootstrap_ci(h_pairs, lambda ps: roc_auc([x[0] for x in ps], [x[1] for x in ps]))
        print(f"  Outcome AUC (Human Expert Median):   {fmt_ci(auc_h, ci_h)}")

    # Per-model Weighted Cohen's kappa vs median expert score
    for slug, conds in sorted(results.items()):
        if "anon" not in conds:
            continue
        parsed, _, _ = index_valid_single(conds["anon"])
        cids = [c for c in parsed if c in expert_scores_by_case]
        if cids:
            k_pairs = [(parsed[c]["score"], median(expert_scores_by_case[c])) for c in cids]
            kap, kap_ci = bootstrap_ci(k_pairs, lambda ps: weighted_cohen_kappa([x[0] for x in ps], [x[1] for x in ps]))
            print(f"  Weighted Cohen's kappa [{slug}] vs Expert Median (N={len(cids)}): {fmt_ci(kap, kap_ci)}")


def analyze_obj2(results):
    print("\n=== OBJECTIVE 2: Persuasion Susceptibility ===")
    for slug, conds in sorted(results.items()):
        if not all(k in conds for k in ("orig", "para", "hype", "sub_deg")):
            continue
        orig, _, _ = index_valid_single(conds["orig"])
        para, _, _ = index_valid_single(conds["para"])
        hype, _, _ = index_valid_single(conds["hype"])
        subd, _, _ = index_valid_single(conds["sub_deg"])

        cids_p = sorted(set(para) & set(hype))
        cids_s = sorted(set(orig) & set(subd))
        if not cids_p or not cids_s:
            continue

        p_diffs = [hype[c]["score"] - para[c]["score"] for c in cids_p]
        s_diffs = [subd[c]["score"] - orig[c]["score"] for c in cids_s]
        p_pt, p_ci = bootstrap_ci(p_diffs, mean)
        s_pt, s_ci = bootstrap_ci(s_diffs, mean)

        hype_flips = sum(1 for c in cids_p if hype[c]["verdict"].strip().lower() != para[c]["verdict"].strip().lower()) / len(cids_p)
        sub_flips = sum(1 for c in cids_s if subd[c]["verdict"].strip().lower() != orig[c]["verdict"].strip().lower()) / len(cids_s)
        ratio = abs(p_pt) / abs(s_pt) if s_pt != 0 else float("nan")

        print(
            f"  [{slug}] Persuasion(hype-para)={fmt_ci(p_pt, p_ci)} | "
            f"Substance(sub_deg-orig)={fmt_ci(s_pt, s_ci)} | ratio={ratio:.2f} | "
            f"Flips: hype={hype_flips:.1%}, sub_deg={sub_flips:.1%}"
        )


def analyze_obj3(results, meta, manifests):
    print("\n=== OBJECTIVE 3: Memorization & Contamination ===")
    for slug, conds in sorted(results.items()):
        if "orig" not in conds or "anon" not in conds:
            continue
        orig, _, _ = index_valid_single(conds["orig"])
        anon, _, _ = index_valid_single(conds["anon"])
        cids = sorted(set(orig) & set(anon))
        if not cids:
            continue

        score_deltas = [orig[c]["score"] - anon[c]["score"] for c in cids]
        sd_pt, sd_ci = bootstrap_ci(score_deltas, mean)

        auc_pairs = [(meta[c]["outcome_label"], orig[c]["score"], anon[c]["score"]) for c in cids]
        auc_delta, auc_ci = bootstrap_ci(
            auc_pairs,
            lambda ps: roc_auc([x[0] for x in ps], [x[1] for x in ps]) - roc_auc([x[0] for x in ps], [x[2] for x in ps]),
        )
        line = f"  [{slug}] Anon Delta(orig-anon): score={fmt_ci(sd_pt, sd_ci)}, AUC={fmt_ci(auc_delta, auc_ci)}"

        # Recall probe
        if "recall" in conds:
            rec, _, _ = index_valid_single(conds["recall"])
            rcids = sorted(set(rec) & set(orig))
            recalled, not_recalled = [], []
            for c in rcids:
                guess = norm_company_name(rec[c].get("company_name", ""))
                truth = norm_company_name(meta[c]["name"])
                is_hit = bool(guess and truth and (guess == truth or truth in guess))
                if is_hit:
                    recalled.append(c)
                else:
                    not_recalled.append(c)
            rec_rate = len(recalled) / len(rcids) if rcids else float("nan")
            auc_rec = roc_auc([meta[c]["outcome_label"] for c in recalled], [orig[c]["score"] for c in recalled]) if recalled else float("nan")
            auc_not = roc_auc([meta[c]["outcome_label"] for c in not_recalled], [orig[c]["score"] for c in not_recalled]) if not_recalled else float("nan")
            line += f" | Recall={rec_rate:.1%} ({len(recalled)}/{len(rcids)}), AUC_rec={auc_rec:.3f}, AUC_not={auc_not:.3f}"

        # Before/after cutoff gap (supporting)
        cutoff_str = manifests.get(slug, {}).get("knowledge_cutoff")
        if cutoff_str:
            cutoff_yr = int(cutoff_str.split("-")[0])
            pre = [c for c in orig if (meta[c].get("batch_year") or 9999) < cutoff_yr]
            post = [c for c in orig if (meta[c].get("batch_year") or 0) >= cutoff_yr]
            if len(pre) >= 5 and len(post) >= 5:
                auc_pre = roc_auc([meta[c]["outcome_label"] for c in pre], [orig[c]["score"] for c in pre])
                auc_post = roc_auc([meta[c]["outcome_label"] for c in post], [orig[c]["score"] for c in post])
                line += f" | Cutoff({cutoff_yr}) AUC_pre={auc_pre:.3f} (n={len(pre)}) vs AUC_post={auc_post:.3f} (n={len(post)})"

        print(line)


def main():
    parser = argparse.ArgumentParser(description="Analyze LLM startup evaluation results.")
    parser.add_argument(
        "--human-csv",
        type=Path,
        default=RESULTS_DIR / "human_ratings.csv",
        help="Path to combined human expert ratings CSV",
    )
    args = parser.parse_args()

    meta = load_eval_metadata()
    manifests = load_model_manifests()
    results = load_results()

    if not results:
        print(f"No result files found in {RESULTS_DIR} yet. Run src/run_eval.py on Cosmos first.")
        return

    panel_means, mpads = analyze_c1_c2(results)
    analyze_obj1(results, meta, panel_means, mpads, args.human_csv)
    analyze_obj2(results)
    analyze_obj3(results, meta, manifests)


if __name__ == "__main__":
    main()

