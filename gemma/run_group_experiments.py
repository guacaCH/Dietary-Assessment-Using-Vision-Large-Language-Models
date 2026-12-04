#!/usr/bin/env python3
"""
Group protocol with Gemma 4 31B-it: the same 10 trials, prompts, RAG contexts, decoding and output layout as
the teammate's Qwen3.8-27B results in ../example_results ("agreed CoT v1").

    01_Recognition_Open/{baseline,cot}             Task 1a  open-ended recognition          20 images
    02_Recognition_Closed/{baseline,cot}           Task 1b  closed set (34 categories)      20 images
    03_Nutrition_Image/{baseline,cot,cot_rag}      Task 2   energy + macros, correct labels 20 images
    04_Nutrition_Text/{baseline,cot,cot_rag}                energy + macros from text       50 questions

Every trial folder gets antworten/<ID>.json (raw answer, parsed JSON, prompt messages, validation) and
_details/run_config.json (+ _details/retrieval.json for RAG). Scoring is done by evaluate_group_experiments.py.
The model is loaded once; all 290 answers are produced in one job. Finished answers are skipped on a re-run.

CoT ablation (data/cot_strategies.md): cot_zero_shot, cot_few_shot, cot_structured, cot_least_to_most, each on all
four tasks (4 x 110 answers). These write their reasoning before "FINAL ANSWER: {json}", so they get
ABLATION_MAX_NEW_TOKENS instead of 256; least-to-most uses two turns (decomposition, then solving).

CoT + RAG with a chosen strategy (--cot-strategy zero_shot | few_shot | structured | least_to_most): the strategy's
prompt from data/cot_strategies.md plus the same frozen USDA candidates as cot_rag, for the two nutrition tasks.
Results go to 03_Nutrition_Image/cot_rag_<strategy> and 04_Nutrition_Text/cot_rag_<strategy> (one folder per
strategy, so switching strategy keeps the earlier results). The agreed cot_rag (= the Qwen protocol) is unchanged.

Examples
    python run_group_experiments.py --model /path/to/gemma-4-31B-it              # everything (GPU node!)
    python run_group_experiments.py --tasks image,text --conditions cot_rag
    python run_group_experiments.py --conditions cot_ablation                       # only the 4 CoT strategies
    python run_group_experiments.py --cot-strategy few_shot                         # CoT + RAG with few-shot CoT
    python run_group_experiments.py --dry-run --limit 2                             # fake model, no GPU
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from group_common import (
    ALL_CONDITIONS, ALL_TRIALS, COT_CONDITIONS, COT_STRATEGIES, FROZEN_RETRIEVAL, RAG_COT_CONDITIONS,
    REASONING_CONDITIONS, strategy_of, HERE, IMAGE_DIR, RECOGNITION_TASKS, TASKS,
    build_ablation_turns, build_messages, check_protocol, cot_parts, load_cases, load_categories,
    load_cot_strategies, load_retrieval, lenient_json, parse_answer, save_json, sha256_file, strategy_sections,
    user_message, CATEGORIES_JSON, COT_MD, COT_STRATEGIES_MD, FDC_INDEX_CSV, IMAGE_PROMPT_TEMPLATE,
    REASONING_IMAGE, REASONING_TEXT, TEXT_PROMPT_TEMPLATE,
)

# ================================ CONFIG ================================
MODEL_PATH = os.environ.get("MODEL_DIR", "google/gemma-4-31B-it")
MODEL_NAME = "google/gemma-4-31B-it"
RESULTS_DIR = HERE / "results" / "Gemma-4-31B-it"
MAX_NEW_TOKENS = 256        # teammate protocol: greedy decoding, 256 new tokens, native thinking off
DO_SAMPLE = False
ENABLE_THINKING = False
EXPERIMENT_VERSION = "agreed_cot_v1"
# CoT ablation: the reasoning is written out, so it needs room. Answers that hit the limit are excluded
# (token_limit_reached), so keep this generous. Least-to-most: stage 1 (decomposition) gets STAGE1 tokens.
ABLATION_MAX_NEW_TOKENS = int(os.environ.get("ABLATION_MAX_NEW_TOKENS", 2048))
ABLATION_STAGE1_MAX_NEW_TOKENS = 1024
ABLATION_VERSION = "cot_ablation_v1"
RAG_STRATEGY_VERSION = "cot_rag_strategy_v1"   # cot_rag_<strategy>: ablation strategy prompt + frozen USDA candidates
# =========================================================================

LIMITATIONS = [
    "Prompted CoT with final JSON only. Native thinking is disabled; this is not evidence that the model executed "
    "each requested step.",
    "Prompts, CoT text, RAG contexts, decoding and parsing are identical to the Qwen3.8-27B agreed CoT v1 runs "
    "(checked byte-for-byte against the frozen messages before the run).",
    "Image preprocessing uses the Gemma processor defaults; Qwen used min_pixels=200704 / max_pixels=1003520. "
    "Both are the models' native pipelines, so image resolution is not identical across models.",
    "Only CoT+RAG receives USDA entries (frozen candidates, values from data/fdc_index.csv); other conditions rely "
    "on model knowledge.",
    "Image CoT+RAG keeps the stronger system/final JSON instructions of the historical Qwen image-RAG run "
    "(documented cross-condition confound, kept for comparability).",
    "Recognition (open and closed set) is checked by hand (Richtig / Zu_allgemein in vergleich.csv) before reporting accuracy/F1.",
]


# --------------------------------- Generators ---------------------------------

class GemmaGenerator:
    def __init__(self, model_path: str):
        import torch
        import transformers
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForMultimodalLM as AutoModelCls
        except ImportError:  # older transformers
            from transformers import AutoModelForImageTextToText as AutoModelCls
        from meal_nutrition import resolve_model_path

        if not torch.cuda.is_available():
            sys.exit("No GPU visible. Submit with sbatch (run_group.sbatch) instead of running on the login node.")
        self.torch = torch
        self.model_path = resolve_model_path(model_path)
        print(f"Loading {self.model_path} ...", flush=True)
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = AutoModelCls.from_pretrained(self.model_path, dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        print(f"Model loaded in {time.time() - t0:.0f}s on {self.model.device}", flush=True)

        eos = self.model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        pad = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad is not None:
            self.stop_ids.add(pad)
        self.info = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "dtype": "bfloat16",
            "model_revision": self._revision(),
            "attention": getattr(self.model.config, "_attn_implementation", None),
            "image_preprocessing": "Gemma processor defaults, EXIF orientation applied",
        }

    def _revision(self):
        # local downloads made with "hf download --local-dir" keep the commit hash in .cache
        p = Path(self.model_path)
        for f in p.glob(".cache/huggingface/download/*.metadata"):
            first = f.read_text().splitlines()[:1]
            if first:
                return first[0].strip()
        if "snapshots" in p.parts:
            return p.name
        return None

    def __call__(self, messages: list[dict], image, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
        from meal_nutrition import strip_thinking

        filled = []
        for m in messages:
            if isinstance(m["content"], list):
                content = [{"type": "image", "image": image} if c["type"] == "image" else c for c in m["content"]]
                filled.append({**m, "content": content})
            else:
                filled.append(m)
        inputs = self.processor.apply_chat_template(
            filled, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=ENABLE_THINKING,
        ).to(self.model.device)
        n_in = inputs["input_ids"].shape[-1]
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=DO_SAMPLE,
                                      temperature=None, top_p=None, top_k=None)
        new = out[0][n_in:].tolist()
        stopped, n_gen = False, len(new)
        for i, t in enumerate(new):
            if t in self.stop_ids:
                n_gen, stopped = i, True
                break
        raw = strip_thinking(self.processor.decode(new[:n_gen], skip_special_tokens=False))
        return {"raw_answer": raw, "generated_tokens": n_gen,
                "token_limit_reached": (not stopped) and len(new) >= max_new_tokens}


class MockGenerator:
    """Fake model for --dry-run: checks paths, prompts, parsing and the output layout without a GPU."""

    info = {"torch": None, "transformers": None, "gpu": "dry-run", "dtype": None, "model_revision": None,
            "attention": None, "image_preprocessing": None}
    model_path = "dry-run"

    def __call__(self, messages: list[dict], image, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
        prompt = messages[-1]["content"][-1]["text"]
        if "FINAL ANSWER:" in prompt:   # CoT ablation: reasoning, then the marked final answer
            ans = ('{"energy_kcal": 512, "carbohydrates_g": 48.5, "protein_g": 31, "fat_g": 19}'
                   if "energy_kcal" in prompt else '{"foods": ["Mashed Potato with gravy", "Pork Tenderloin"]}')
            raw = f"Step 1: two components on the plate ...\nStep 2: ...\nFINAL ANSWER: {ans}"
            return {"raw_answer": raw, "generated_tokens": len(raw) // 4, "token_limit_reached": False}
        if "break this problem down" in prompt:   # least-to-most, stage 1
            raw = "1. Which foods are there?\n2. How much of each?\n3. The original problem."
            return {"raw_answer": raw, "generated_tokens": len(raw) // 4, "token_limit_reached": False}
        if "energy_kcal" in prompt:
            raw = '{"energy_kcal": 512, "carbohydrates_g": 48.5, "protein_g": 31, "fat_g": 19}'
        elif "Allowed food categories" in prompt:
            raw = '{"foods": ["Mashed Potato with gravy", "Pork Tenderloin"]}'
        else:
            raw = '{"foods": ["mashed potatoes", "pork"]}'
        if prompt.startswith("Step 1"):
            raw = f"```json\n{raw}\n```"
        return {"raw_answer": raw, "generated_tokens": len(raw) // 4, "token_limit_reached": False}


# ---------------------------------- Runs --------------------------------------

def ablation_config(trial, gen, strategies: dict, n_cases: int) -> dict:
    stages = strategy_sections(strategies, trial.condition, trial.task)
    rag = trial.condition in RAG_COT_CONDITIONS
    inputs = (COT_STRATEGIES_MD, CATEGORIES_JSON) + ((FDC_INDEX_CSV, FROZEN_RETRIEVAL) if rag else ())
    return {
        "model": MODEL_NAME,
        "model_path": gen.model_path,
        **gen.info,
        "experiment_version": RAG_STRATEGY_VERSION if rag else ABLATION_VERSION,
        "task": trial.task,
        "condition": trial.condition,
        "cot_strategy": strategy_of(trial.condition),
        "expected_cases": n_cases,
        "retrieval_used": rag,
        "retrieval_method": ("Frozen USDA candidates of the Qwen runs (same as cot_rag), per-100 g values from "
                             "data/fdc_index.csv; appended to the task text without the 'Return only JSON' sentence."
                             if rag else None),
        "strategy_stage_templates": stages,
        "answer_format": strategies["answer_format"]["recognition" if trial.task in RECOGNITION_TASKS
                                                     else "nutrition"],
        "reasoning_task_templates": {"image": REASONING_IMAGE, "text": REASONING_TEXT},
        "enable_thinking": ENABLE_THINKING,
        "max_new_tokens": ABLATION_MAX_NEW_TOKENS,
        "max_new_tokens_stage1_of_multistage": ABLATION_STAGE1_MAX_NEW_TOKENS if len(stages) > 1 else None,
        "do_sample": DO_SAMPLE,
        "parsing": "group_common.parse_reasoned: JSON after the last 'FINAL ANSWER:' marker; fallback = last JSON "
                   "object in the answer (json_status says which). strict_format_valid = clean JSON after marker.",
        "input_sha256": {p.name: sha256_file(p) for p in inputs},
        "limitations": ([
            "CoT + RAG with an ablation strategy: compare with cot_<strategy> (same prompt without USDA entries) for "
            "the effect of RAG. The agreed cot_rag uses the JSON-only v1 prompt, so it differs in more than RAG.",
        ] if rag else []) + [
            "Visible prompted CoT (reasoning written before the final JSON); native thinking disabled.",
            f"Token budget {ABLATION_MAX_NEW_TOKENS} instead of 256 (room for the reasoning). The baseline is compared "
            "as it was run: its JSON-only answers are at most ~55 tokens, so the 256-token limit never affected it.",
            "Few-shot examples are described in words (no example images).",
            "Recognition is checked by hand (Richtig / Zu_allgemein in vergleich.csv) before reporting accuracy/F1.",
        ],
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "host": platform.node(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }


def run_config(trial, gen, cot: tuple[str, str], n_cases: int) -> dict:
    cot_used = None
    if trial.condition != "baseline":
        cot_used = cot[0] if trial.task in RECOGNITION_TASKS else cot[1]
    return {
        "model": MODEL_NAME,
        "model_path": gen.model_path,
        **gen.info,
        "experiment_version": EXPERIMENT_VERSION,
        "task": trial.task,
        "condition": trial.condition,
        "expected_cases": n_cases,
        "retrieval_used": trial.condition == "cot_rag",
        "cot_used": cot_used,
        "enable_thinking": ENABLE_THINKING,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "image_prompt_template": IMAGE_PROMPT_TEMPLATE,
        "text_prompt_template": TEXT_PROMPT_TEMPLATE,
        "retrieval_top_k": 3,
        "retrieval_method": "Frozen USDA candidates of the Qwen runs (same queries and FDC IDs), per-100 g values "
                            "read from data/fdc_index.csv (5431 entries).",
        "format_note": "JSON-only prompt and strict raw-output validation; no grammar-constrained decoding. Markdown "
                       "recovery reported separately, never counted as direct JSON.",
        "input_sha256": {p.name: sha256_file(p) for p in (COT_MD, CATEGORIES_JSON, FDC_INDEX_CSV, FROZEN_RETRIEVAL)},
        "limitations": LIMITATIONS,
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "host": platform.node(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }


def generate_ablation(gen, trial, case, categories, strategies, image,
                      retrieval: dict | None = None) -> tuple[list[dict], dict, list[dict]]:
    """One CoT-ablation answer. Multi-stage strategies (least-to-most) are one conversation: the answer of each
    stage is added as an assistant turn before the next user turn; only the last stage is parsed."""
    turns = build_ablation_turns(trial, case, categories, strategies, retrieval)
    messages, stages = [], []
    for i, text in enumerate(turns):
        messages.append(user_message(text, with_image=(i == 0 and trial.task != "text")))
        last = i == len(turns) - 1
        res = gen(messages, image, ABLATION_MAX_NEW_TOKENS if last else ABLATION_STAGE1_MAX_NEW_TOKENS)
        stages.append({"stage": i + 1, **res})
        if not last:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": res["raw_answer"]}]})
    return messages, stages[-1], stages


def run_trial(gen, trial, cases: list[dict], categories, cot, retrieval, out_root: Path, redo: bool,
              strategies: dict | None = None) -> None:
    from PIL import Image, ImageOps

    ablation = trial.condition in REASONING_CONDITIONS
    dest = out_root / trial.folder / trial.condition
    (dest / "antworten").mkdir(parents=True, exist_ok=True)
    save_json(dest / "_details" / "run_config.json",
              ablation_config(trial, gen, strategies, len(cases)) if ablation else run_config(trial, gen, cot, len(cases)))
    if trial.condition == "cot_rag" or trial.condition in RAG_COT_CONDITIONS:
        save_json(dest / "_details" / "retrieval.json", retrieval[trial.task])

    for n, case in enumerate(cases, 1):
        cid = case["case_id"]
        out_file = dest / "antworten" / f"{cid}.json"
        if out_file.exists() and not redo:
            print(f"[{n}/{len(cases)}] {cid}: exists, skipped", flush=True)
            continue
        image = None
        if "image" in case:
            with Image.open(HERE / case["image"]) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
        t0 = time.monotonic()
        stages = None
        if ablation:
            messages, res, stages = generate_ablation(gen, trial, case, categories, strategies, image,
                                                      retrieval.get(trial.task))
        else:
            messages = build_messages(trial, case, categories, cot, retrieval.get(trial.task))
            res = gen(messages, image)
        answer, status, valid = parse_answer(trial.task, trial.condition, res["raw_answer"])
        record = {
            "case_id": cid, "task": trial.task, "condition": trial.condition, "input": case,
            "messages": messages,
            "raw_answer": res["raw_answer"],
            "parsed_answer": answer,
            "json_status": status,
            "schema_valid": valid,
            "strict_format_valid": status in ("direct_json", "final_answer_json") and valid,
            "generated_tokens": res["generated_tokens"],
            "token_limit_reached": res["token_limit_reached"],
            "elapsed_seconds": round(time.monotonic() - t0, 3),
        }
        if stages is not None:
            record["cot_strategy"] = strategy_of(trial.condition)
            record["retrieval_used"] = trial.condition in RAG_COT_CONDITIONS
            record["total_generated_tokens"] = sum(st["generated_tokens"] for st in stages)
            if len(stages) > 1:   # raw answers of the earlier stages (the last one is raw_answer)
                record["stages"] = stages
        if trial.task == "closed":
            foods = answer["foods"] if valid else []
            record["unknown_categories"] = [x for x in foods if x not in categories] if valid else None
            record["duplicate_categories"] = len(foods) != len(set(foods)) if valid else None
            record["selection_valid"] = bool(valid and not record["unknown_categories"]
                                             and not record["duplicate_categories"])
        if not valid:
            # diagnostic only, not used for any metric (same rule as the Qwen runs: no answer repair)
            record["diagnostic_json_found_in_text"] = lenient_json(res["raw_answer"])
        save_json(out_file, record)
        print(f"[{n}/{len(cases)}] {cid} | {status} | valid={valid} | "
              f"{record.get('total_generated_tokens', res['generated_tokens'])} tok | "
              f"limit={res['token_limit_reached']} | {record['elapsed_seconds']:.1f}s\n{res['raw_answer']}",
              flush=True)


def parse_list(value: str, allowed: list[str], what: str, everything: list[str] | None = None) -> list[str]:
    value = value.replace("cot_ablation", ",".join(COT_CONDITIONS))
    items = (everything or allowed) if value == "all" else [v.strip().lower() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad:
        sys.exit(f"Unknown {what}: {bad}. Allowed: {allowed} or 'all'")
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL_PATH, help="local model folder or Hugging Face id")
    ap.add_argument("--tasks", default="all", help="all | comma list of " + ",".join(TASKS))
    ap.add_argument("--conditions", default=None,
                    help="all (= baseline, cot, cot_rag and the 4 CoT-ablation strategies; default without "
                         "--cot-strategy) | cot_ablation (= the 4 CoT strategies) | comma list of "
                         + ",".join(ALL_CONDITIONS))
    ap.add_argument("--cot-strategy", choices=COT_STRATEGIES, default=None,
                    help="run CoT + RAG with this CoT-ablation strategy (prompts in data/cot_strategies.md) -> "
                         "result folders cot_rag_<strategy> of the two nutrition tasks. Alone it runs only that; "
                         "combined with --conditions both are run.")
    ap.add_argument("--output-dir", default=str(RESULTS_DIR))
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases per trial (testing)")
    ap.add_argument("--redo", action="store_true", help="overwrite answers that already exist")
    ap.add_argument("--dry-run", action="store_true", help="fake model, no GPU needed")
    args = ap.parse_args()

    tasks = parse_list(args.tasks, TASKS, "tasks")
    default_all = [c for c in ALL_CONDITIONS if c not in RAG_COT_CONDITIONS]   # "all" as before
    conditions = (parse_list(args.conditions, ALL_CONDITIONS, "conditions", default_all)
                  if args.conditions or not args.cot_strategy else [])
    if args.cot_strategy:
        conditions.append(f"cot_rag_{args.cot_strategy}")
        print(f"CoT + RAG strategy: {args.cot_strategy} -> folders cot_rag_{args.cot_strategy}", flush=True)
    trials = [t for t in ALL_TRIALS if t.task in tasks and t.condition in conditions]
    if not trials:
        sys.exit("No trial matches these tasks/conditions (recognition has no cot_rag / --cot-strategy run).")

    cases = load_cases(IMAGE_DIR)
    categories = load_categories()
    cot = cot_parts()
    retrieval = load_retrieval()
    problems = check_protocol(cases, categories, cot, retrieval)
    if problems:
        sys.exit("Prompts differ from the teammate's frozen protocol:\n  " + "\n  ".join(problems[:10]))
    print("Protocol check OK: CoT / CoT+RAG prompts identical to the Qwen agreed CoT v1 run.", flush=True)
    strategies = load_cot_strategies()   # validates data/cot_strategies.md before the model is loaded

    out = Path(args.output_dir)
    if args.dry_run:
        out = HERE / "results" / "dry_run" / out.name
    gen = MockGenerator() if args.dry_run else GemmaGenerator(args.model)

    t_all = time.time()
    for trial in trials:
        selected = cases[trial.task][:args.limit] if args.limit else cases[trial.task]
        print(f"\n=== START {trial.path} ({len(selected)} cases) -> {out / trial.path}", flush=True)
        run_trial(gen, trial, selected, categories, cot, retrieval, out, args.redo, strategies)
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Results in {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
