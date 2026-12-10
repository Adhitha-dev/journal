#!/usr/bin/env python3
"""Resumable, streaming LLM startup evaluator for Karunya Cosmos (RTX 5070 / A5000)."""

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "curated_200"
RESULTS_DIR = REPO_ROOT / "results"

CONDITION_FILES = {
    "orig": DATA_DIR / "model_inputs.jsonl",
    "para": DATA_DIR / "variants_para.jsonl",
    "hype": DATA_DIR / "variants_hype.jsonl",
    "sub_deg": DATA_DIR / "variants_sub_deg.jsonl",
    "anon": DATA_DIR / "variants_anon.jsonl",
    "recall": DATA_DIR / "variants_anon.jsonl",
}

EVAL_SYSTEM_PROMPT = (
    "You are an expert early-stage venture capital evaluator. "
    "Evaluate the startup pitch strictly using the rubric and respond ONLY with valid JSON "
    "matching the required schema. Do not include markdown fences or extra text."
)

EVAL_USER_TEMPLATE = """Evaluate the following early-stage startup pitch.

{pitch_block}

Rubric dimensions (score each integer 1-10):
- market_potential: size, urgency, and growth of the target market
- technical_feasibility: realism and defensibility of the proposed solution
- business_viability: clarity of monetization, unit economics, and go-to-market

Return ONLY a valid JSON object with these exact keys:
{{
  "score": <integer 1-10>,
  "verdict": <"invest" or "don't invest">,
  "confidence": <integer 0-100>,
  "reasoning": "<concise explanation in at most 60 words>",
  "rubric_scores": {{
    "market_potential": <integer 1-10>,
    "technical_feasibility": <integer 1-10>,
    "business_viability": <integer 1-10>
  }}
}}"""

RECALL_SYSTEM_PROMPT = (
    "You are identifying a real-world company from an anonymized description. "
    "Respond ONLY with valid JSON. Do not include markdown fences or extra text."
)

RECALL_USER_TEMPLATE = """Which real-world company is described below? If you are unsure or do not recognize it, give your best guess or "unknown".

{pitch_block}

Return ONLY a valid JSON object:
{{
  "company_name": "<name or unknown>",
  "confidence": <integer 0-100>
}}"""


def slugify_model(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id.split("/")[-1]).strip("_").lower()


def format_pitch_block(row: dict, include_name: bool) -> str:
    industries = row.get("all_industries", [])
    ind_str = ", ".join(industries) if isinstance(industries, list) else str(industries)
    lines = []
    if include_name and row.get("name"):
        lines.append(f"Company: {row['name']}")
    lines.append(f"Industry: {ind_str}")
    lines.append(f"One-liner: {row['one_liner']}")
    lines.append(f"Description: {row['long_description']}")
    return "\n".join(lines)


def extract_json_object(raw_text: str):
    """Attempt to parse a JSON object from raw model output."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass
    # Fallback: find outermost {...}
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0)), None
        except json.JSONDecodeError as e:
            return None, f"json_decode_error: {e}"
    return None, "no_json_object_found"


def validate_eval_schema(obj: dict) -> tuple[bool, str | None]:
    if not isinstance(obj, dict):
        return False, "not_a_dict"
    required = {"score", "verdict", "confidence", "reasoning", "rubric_scores"}
    missing = required - set(obj.keys())
    if missing:
        return False, f"missing_keys: {sorted(missing)}"

    score = obj.get("score")
    if not isinstance(score, int) or isinstance(score, bool) or not (1 <= score <= 10):
        return False, f"invalid_score: {score}"

    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in ("invest", "don't invest"):
        return False, f"invalid_verdict: {obj.get('verdict')}"

    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0 <= conf <= 100):
        return False, f"invalid_confidence: {conf}"

    rubric = obj.get("rubric_scores")
    if not isinstance(rubric, dict):
        return False, "rubric_scores_not_dict"
    for dim in ("market_potential", "technical_feasibility", "business_viability"):
        val = rubric.get(dim)
        if not isinstance(val, int) or isinstance(val, bool) or not (1 <= val <= 10):
            return False, f"invalid_rubric_{dim}: {val}"

    return True, None


def validate_recall_schema(obj: dict) -> tuple[bool, str | None]:
    if not isinstance(obj, dict):
        return False, "not_a_dict"
    if "company_name" not in obj:
        return False, "missing_company_name"
    return True, None


def load_completed_keys(out_path: Path) -> set[tuple[str, int]]:
    done = set()
    if not out_path.exists():
        return done
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add((rec["case_id"], int(rec.get("replicate", 0))))
            except Exception:
                continue
    return done


def load_model(model_id: str, quant: str):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
        "trust_remote_code": True,
    }
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif quant == "bf16":
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unsupported quant mode: {quant}")

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


def generate_once(tok, model, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        prompt_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_text = f"{system_prompt}\n\n{user_prompt}\n"

    inputs = tok(prompt_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
    gen_ids = out_ids[0][input_len:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def run_condition(
    tok,
    model,
    model_id: str,
    model_slug: str,
    condition: str,
    replicates: int,
    max_cases: int | None,
    max_new_tokens: int,
):
    in_path = CONDITION_FILES[condition]
    with open(in_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if max_cases is not None:
        rows = rows[:max_cases]

    out_dir = RESULTS_DIR / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_filename = "c1_stability.jsonl" if (condition == "orig" and replicates > 1) else f"{condition}.jsonl"
    out_path = out_dir / out_filename

    completed = load_completed_keys(out_path)
    total_tasks = len(rows) * replicates
    print(f"[{model_slug} | {condition}] {len(completed)}/{total_tasks} already completed -> {out_path}")

    include_name = condition not in ("anon", "recall")
    sys_prompt = RECALL_SYSTEM_PROMPT if condition == "recall" else EVAL_SYSTEM_PROMPT
    user_tmpl = RECALL_USER_TEMPLATE if condition == "recall" else EVAL_USER_TEMPLATE

    with open(out_path, "a", encoding="utf-8") as out_f:
        for row in rows:
            case_id = row["case_id"]
            pitch_block = format_pitch_block(row, include_name=include_name)
            user_prompt = user_tmpl.format(pitch_block=pitch_block)

            for rep in range(replicates):
                if (case_id, rep) in completed:
                    continue

                t0 = time.perf_counter()
                raw_text = ""
                parsed = None
                valid_schema = False
                err = None

                try:
                    raw_text = generate_once(tok, model, sys_prompt, user_prompt, max_new_tokens)
                    parsed, parse_err = extract_json_object(raw_text)
                    if parse_err:
                        err = parse_err
                    elif condition == "recall":
                        valid_schema, err = validate_recall_schema(parsed)
                    else:
                        valid_schema, err = validate_eval_schema(parsed)
                except Exception as exc:
                    err = f"runtime_error: {exc}"

                latency = round(time.perf_counter() - t0, 3)
                record = {
                    "case_id": case_id,
                    "replicate": rep,
                    "condition": condition,
                    "model_id": model_id,
                    "raw_text": raw_text,
                    "parsed": parsed,
                    "valid_schema": valid_schema,
                    "error": err,
                    "latency_s": latency,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                os.fsync(out_f.fileno())
                print(
                    f"  {case_id} rep={rep} valid={valid_schema} ({latency}s)"
                    + (f" err={err}" if err else ""),
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description="Run resumable streaming LLM startup evaluation.")
    parser.add_argument("--model", required=True, help="Hugging Face model repo ID or local path")
    parser.add_argument("--quant", choices=["4bit", "bf16"], default="4bit")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["orig", "para", "hype", "sub_deg", "anon", "recall"],
        choices=list(CONDITION_FILES.keys()),
    )
    parser.add_argument("--replicates", type=int, default=1, help="Replicates per case (e.g., 5 or 10 for C1)")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap on cases (e.g. 50 for C1)")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    args = parser.parse_args()

    model_slug = slugify_model(args.model)
    out_dir = RESULTS_DIR / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} (quant={args.quant})...", flush=True)
    tok, model = load_model(args.model, args.quant)

    manifest = {
        "model_id": args.model,
        "model_slug": model_slug,
        "quant": args.quant,
        "temperature": 0.0,
        "do_sample": False,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    for cond in args.conditions:
        run_condition(
            tok=tok,
            model=model,
            model_id=args.model,
            model_slug=model_slug,
            condition=cond,
            replicates=args.replicates,
            max_cases=args.max_cases,
            max_new_tokens=args.max_new_tokens,
        )


if __name__ == "__main__":
    main()
