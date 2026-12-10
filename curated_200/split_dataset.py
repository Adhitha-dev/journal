#!/usr/bin/env python3
"""Split curated_200/cases.jsonl into model_inputs (LLM prompt fields only) and eval_metadata (post-run evaluation)."""

import csv
import json
import os

BASE_DIR = "/home/adhitha/Projects/journal/curated_200"
INPUT_JSONL = os.path.join(BASE_DIR, "cases.jsonl")

MODEL_INPUT_FIELDS = [
    "case_id",
    "name",
    "all_industries",
    "one_liner",
    "long_description",
    "pitch_text",
]

EVAL_CSV_FIELDS = [
    "case_id",
    "id",
    "name",
    "slug",
    "batch",
    "batch_year",
    "status",
    "outcome_label",
    "primary_industry",
    "all_industries",
    "tags",
    "badges",
    "is_top_company",
    "region",
    "country",
    "address",
    "team_size",
    "founder_count",
    "founder_names",
    "founder_schools",
    "founder_prior_companies",
    "website",
    "yc_url",
]


def main():
    with open(INPUT_JSONL, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    # 1. Write model_inputs.jsonl & model_inputs.csv
    mi_jsonl = os.path.join(BASE_DIR, "model_inputs.jsonl")
    mi_csv = os.path.join(BASE_DIR, "model_inputs.csv")

    with open(mi_jsonl, "w", encoding="utf-8") as fj, open(
        mi_csv, "w", newline="", encoding="utf-8"
    ) as fc:
        w = csv.DictWriter(fc, fieldnames=MODEL_INPUT_FIELDS)
        w.writeheader()
        for r in records:
            mi = {k: r[k] for k in MODEL_INPUT_FIELDS}
            fj.write(json.dumps(mi, ensure_ascii=False) + "\n")

            flat = dict(mi)
            flat["all_industries"] = " | ".join(mi["all_industries"])
            w.writerow(flat)

    # 2. Write eval_metadata.jsonl & eval_metadata.csv
    ev_jsonl = os.path.join(BASE_DIR, "eval_metadata.jsonl")
    ev_csv = os.path.join(BASE_DIR, "eval_metadata.csv")

    eval_json_fields = EVAL_CSV_FIELDS + ["founders"]

    with open(ev_jsonl, "w", encoding="utf-8") as fj, open(
        ev_csv, "w", newline="", encoding="utf-8"
    ) as fc:
        w = csv.DictWriter(fc, fieldnames=EVAL_CSV_FIELDS)
        w.writeheader()
        for r in records:
            ev = {k: r[k] for k in eval_json_fields}
            fj.write(json.dumps(ev, ensure_ascii=False) + "\n")

            flat = {k: r[k] for k in EVAL_CSV_FIELDS}
            for list_col in [
                "all_industries",
                "tags",
                "badges",
                "founder_names",
                "founder_schools",
                "founder_prior_companies",
            ]:
                flat[list_col] = " | ".join(r[list_col])
            w.writerow(flat)

    print(f"Split {len(records)} records:")
    print(f"  Model inputs -> {mi_csv} & {mi_jsonl} ({len(MODEL_INPUT_FIELDS)} fields)")
    print(f"  Eval metadata -> {ev_csv} & {ev_jsonl} ({len(EVAL_CSV_FIELDS)} CSV fields)")


if __name__ == "__main__":
    main()

