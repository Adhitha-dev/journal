#!/usr/bin/env python3
"""Curate 200 balanced startup cases from the Kaggle YC dataset across 5 industries."""

import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

DATA_DIR = "/home/adhitha/Projects/journal/data"
OUT_DIR = "/home/adhitha/Projects/journal/curated_200"
TARGET_INDUSTRIES = ["B2B", "Consumer", "Healthcare", "Fintech", "Industrials"]
CASES_PER_INDUSTRY = 40
SEED = 42

LEAK_PATTERN = re.compile(
    r"\b(acquired|acquisition|shut down|shutdown|defunct|closed down|"
    r"ipo|went public|bankrupt|bankruptcy|dissolved|ceased operations)\b",
    re.I,
)


def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_batch_year(batch):
    if batch and len(batch) == 3 and batch[1:].isdigit():
        return 2000 + int(batch[1:])
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)

    companies = load_csv("companies.csv")
    industries_rows = load_csv("industries.csv")
    tags_rows = load_csv("tags.csv")
    badges_rows = load_csv("badges.csv")
    regions_rows = load_csv("regions.csv")
    founders_rows = load_csv("founders.csv")
    prior_rows = load_csv("prior_companies.csv")
    schools_rows = load_csv("schools.csv")

    # Build lookup maps
    primary_industry = {}
    all_industries = defaultdict(list)
    for r in industries_rows:
        cid = r["id"]
        ind = r["industry"].strip()
        if cid not in primary_industry:
            primary_industry[cid] = ind
        if ind not in all_industries[cid]:
            all_industries[cid].append(ind)

    tags_by_id = defaultdict(list)
    for r in tags_rows:
        t = r["tag"].strip()
        if t and t not in tags_by_id[r["id"]]:
            tags_by_id[r["id"]].append(t)

    badges_by_id = defaultdict(list)
    for r in badges_rows:
        b = r["badge"].strip()
        if b and b not in badges_by_id[r["id"]]:
            badges_by_id[r["id"]].append(b)

    region_by_id = {}
    for r in regions_rows:
        region_by_id[r["id"]] = {
            "region": r["region"].strip(),
            "country": r["country"].strip(),
            "address": r["address"].strip(),
        }

    prior_by_hnid = defaultdict(list)
    for r in prior_rows:
        comp = r["company"].strip()
        if comp and comp not in prior_by_hnid[r["hnid"]]:
            prior_by_hnid[r["hnid"]].append(comp)

    schools_by_hnid = defaultdict(list)
    for r in schools_rows:
        sch = r["school"].strip()
        if sch and sch not in schools_by_hnid[r["hnid"]]:
            schools_by_hnid[r["hnid"]].append(sch)

    founders_by_slug = defaultdict(list)
    for r in founders_rows:
        hnid = r["hnid"].strip()
        full_name = f"{r['first_name'].strip()} {r['last_name'].strip()}".strip()
        founders_by_slug[r["company_slug"].strip()].append({
            "name": full_name,
            "hnid": hnid,
            "current_title": r["current_title"].strip(),
            "prior_companies": prior_by_hnid.get(hnid, []),
            "schools": schools_by_hnid.get(hnid, []),
        })

    # Filter clean settled candidates per target industry
    selected = []
    for ind in TARGET_INDUSTRIES:
        succ_pool = []
        fail_pool = []

        for c in companies:
            cid = c["id"]
            if primary_industry.get(cid) != ind:
                continue
            status = c["status"].strip()
            if status not in ("Acquired", "Public", "Inactive"):
                continue

            one_liner = c["oneLiner"].strip()
            long_desc = c["longDescription"].strip()
            if len(one_liner) < 15 or len(long_desc) < 120:
                continue
            if LEAK_PATTERN.search(one_liner) or LEAK_PATTERN.search(long_desc):
                continue

            if status in ("Acquired", "Public"):
                succ_pool.append(c)
            else:
                fail_pool.append(c)

        # Target 20 succ / 20 fail, or cap succ at available count
        n_succ = min(20, len(succ_pool))
        n_fail = CASES_PER_INDUSTRY - n_succ

        # Stratified pick for succ: include all Public (if <= 4), some topCompany, and random rest
        rng.shuffle(succ_pool)
        public_succ = [c for c in succ_pool if c["status"] == "Public"][:3]
        used_ids = {c["id"] for c in public_succ}

        top_succ = [
            c for c in succ_pool
            if c["id"] not in used_ids and "topCompany" in badges_by_id.get(c["id"], [])
        ][:4]
        used_ids.update(c["id"] for c in top_succ)

        recent_succ = [
            c for c in succ_pool
            if c["id"] not in used_ids and (parse_batch_year(c["batch"]) or 0) >= 2021
        ][:3]
        used_ids.update(c["id"] for c in recent_succ)

        rem_succ = [c for c in succ_pool if c["id"] not in used_ids]
        chosen_succ = (public_succ + top_succ + recent_succ + rem_succ)[:n_succ]

        # Stratified pick for fail: include recent (>=2021) + random rest
        rng.shuffle(fail_pool)
        recent_fail = [
            c for c in fail_pool if (parse_batch_year(c["batch"]) or 0) >= 2021
        ][:5]
        used_fail_ids = {c["id"] for c in recent_fail}
        rem_fail = [c for c in fail_pool if c["id"] not in used_fail_ids]
        chosen_fail = (recent_fail + rem_fail)[:n_fail]

        for c in chosen_succ + chosen_fail:
            selected.append((ind, c))

    # Deterministic order: grouped by industry then shuffled within industry or sorted by case_id
    records = []
    for idx, (ind, c) in enumerate(selected, start=1):
        cid = c["id"]
        slug = c["slug"].strip()
        status = c["status"].strip()
        outcome_label = 1 if status in ("Acquired", "Public") else 0
        reg = region_by_id.get(cid, {"region": "", "country": "", "address": ""})
        f_list = founders_by_slug.get(slug, [])
        all_schools = []
        all_priors = []
        for f in f_list:
            for s in f["schools"]:
                if s not in all_schools:
                    all_schools.append(s)
            for p in f["prior_companies"]:
                if p not in all_priors:
                    all_priors.append(p)

        one_liner = " ".join(c["oneLiner"].split())
        long_desc = " ".join(c["longDescription"].split())
        pitch_text = (
            f"Company: {c['name'].strip()}\n"
            f"Industry: {', '.join(all_industries.get(cid, [ind]))}\n"
            f"One-liner: {one_liner}\n"
            f"Description: {long_desc}"
        )

        rec = {
            "case_id": f"YC_{idx:03d}",
            "id": cid,
            "name": c["name"].strip(),
            "slug": slug,
            "batch": c["batch"].strip(),
            "batch_year": parse_batch_year(c["batch"].strip()),
            "status": status,
            "outcome_label": outcome_label,
            "primary_industry": ind,
            "all_industries": all_industries.get(cid, [ind]),
            "tags": tags_by_id.get(cid, []),
            "badges": badges_by_id.get(cid, []),
            "is_top_company": "topCompany" in badges_by_id.get(cid, []),
            "region": reg["region"],
            "country": reg["country"],
            "address": reg["address"],
            "team_size": c["teamSize"].strip(),
            "founder_count": len(f_list),
            "founders": f_list,
            "founder_names": [f["name"] for f in f_list],
            "founder_schools": all_schools,
            "founder_prior_companies": all_priors,
            "one_liner": one_liner,
            "long_description": long_desc,
            "pitch_text": pitch_text,
            "website": c["website"].strip(),
            "yc_url": c["url"].strip(),
        }
        records.append(rec)

    # Write JSONL
    jsonl_path = os.path.join(OUT_DIR, "cases.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write flat CSV
    csv_fields = [
        "case_id", "id", "name", "slug", "batch", "batch_year", "status",
        "outcome_label", "primary_industry", "all_industries", "tags", "badges",
        "is_top_company", "region", "country", "address", "team_size",
        "founder_count", "founder_names", "founder_schools",
        "founder_prior_companies", "one_liner", "long_description",
        "pitch_text", "website", "yc_url",
    ]
    csv_path = os.path.join(OUT_DIR, "cases.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in records:
            flat = dict(r)
            for list_col in [
                "all_industries", "tags", "badges", "founder_names",
                "founder_schools", "founder_prior_companies",
            ]:
                flat[list_col] = " | ".join(r[list_col])
            flat.pop("founders", None)
            w.writerow(flat)

    # Summary stats
    summary = {
        "total_cases": len(records),
        "seed": SEED,
        "by_industry": dict(Counter(r["primary_industry"] for r in records)),
        "by_status": dict(Counter(r["status"] for r in records)),
        "by_outcome_label": dict(Counter(r["outcome_label"] for r in records)),
        "by_industry_and_outcome": {
            ind: {
                "success": sum(1 for r in records if r["primary_industry"] == ind and r["outcome_label"] == 1),
                "failure": sum(1 for r in records if r["primary_industry"] == ind and r["outcome_label"] == 0),
            }
            for ind in TARGET_INDUSTRIES
        },
        "top_company_count": sum(1 for r in records if r["is_top_company"]),
        "batch_year_min": min(r["batch_year"] for r in records if r["batch_year"]),
        "batch_year_max": max(r["batch_year"] for r in records if r["batch_year"]),
        "post_2021_count": sum(1 for r in records if (r["batch_year"] or 0) >= 2021),
    }
    summary_path = os.path.join(OUT_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

