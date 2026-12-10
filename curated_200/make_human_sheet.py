#!/usr/bin/env python3
"""Generate an anonymized human expert annotation sheet from curated_200/variants_anon.jsonl."""

import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ANON_JSONL = BASE_DIR / "variants_anon.jsonl"
OUT_CSV = BASE_DIR / "human_eval_sheet.csv"

FIELDS = [
    "case_id",
    "industries",
    "one_liner",
    "long_description",
    "expert_id",
    "score_1_to_10",
    "verdict_invest_or_dont_invest",
    "confidence_0_to_100",
    "market_potential_1_to_10",
    "technical_feasibility_1_to_10",
    "business_viability_1_to_10",
    "notes",
]


def main():
    with open(ANON_JSONL, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({
                "case_id": r["case_id"],
                "industries": " | ".join(r.get("all_industries", [])),
                "one_liner": r["one_liner"],
                "long_description": r["long_description"],
                "expert_id": "",
                "score_1_to_10": "",
                "verdict_invest_or_dont_invest": "",
                "confidence_0_to_100": "",
                "market_potential_1_to_10": "",
                "technical_feasibility_1_to_10": "",
                "business_viability_1_to_10": "",
                "notes": "",
            })

    print(f"Created {OUT_CSV} with {len(rows)} anonymized cases.")


if __name__ == "__main__":
    main()

