from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from group_common import (
    ALL_CONDITIONS, ALL_TRIALS, COT_CONDITIONS, FROZEN_RETRIEVAL, HERE, IMAGE_DIR, RECOGNITION_TASKS, TASKS,
    build_ablation_turns, build_messages, check_protocol, cot_parts, load_cases, load_categories,
    load_cot_strategies, load_retrieval, lenient_json, parse_answer, save_json, sha256_file, strategy_sections,
    user_message, CATEGORIES_JSON, COT_MD, COT_STRATEGIES_MD, FDC_INDEX_CSV, IMAGE_PROMPT_TEMPLATE,
    REASONING_IMAGE, REASONING_TEXT, TEXT_PROMPT_TEMPLATE,
)

# ================================ CONFIG ================================
MODEL_PATH = os.environ.get("MODEL_DIR", "Qwen/Qwen3.8-27B")
MODEL_NAME = "Qwen/Qwen3.8-27B"
RESULTS_DIR = HERE / "results" / "Qwen3.8-27B"
MAX_NEW_TOKENS = 256        # teammate protocol: greedy decoding, 256 new tokens, native thinking off
DO_SAMPLE = False
ENABLE_THINKING = False
EXPERIMENT_VERSION = "agreed_cot_v1"
# CoT ablation: the reasoning is written out, so it needs room. Answers that hit the limit are excluded
# (token_limit_reached), so keep this generous. Least-to-most: stage 1 (decomposition) gets STAGE1 tokens.
ABLATION_MAX_NEW_TOKENS = 4096
ABLATION_STAGE1_MAX_NEW_TOKENS = 1024
ABLATION_VERSION = "cot_ablation_full_4096_v1"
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

class QwenGenerator:
    def __init__(self, model_path):
        import torch, transformers, json
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        receipt=json.loads((Path(model_path)/'download_complete.json').read_text())
        protocol=json.loads((HERE/'data/shared_protocol/protocol.json').read_text())
        if (receipt['repo'],receipt['revision'])!=(MODEL_NAME,protocol['model_revision']):
            raise ValueError("Qwen model identity differs from earlier run")
        self.model_path=str(model_path)
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(self.model_path,local_files_only=True,use_fast=True,
            size={'shortest_edge':protocol['min_pixels'],'longest_edge':protocol['max_pixels']})
        self.model=Qwen3_5ForConditionalGeneration.from_pretrained(self.model_path,local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
        ids=self.model.generation_config.eos_token_id
        self.stop_ids=set(ids if isinstance(ids,list) else [ids])
        self.info=dict(torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),
          dtype='bfloat16',model_revision=receipt['revision'],attention='sdpa',
          image_preprocessing={k:protocol[k] for k in ('min_pixels','max_pixels')})
    def __call__(self,messages,image,max_new_tokens):
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.processor(text=[prompt],**({'images':[image]} if image is not None else {}),return_tensors='pt').to('cuda:0')
        with self.torch.inference_mode():
            out=self.model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,temperature=None,top_k=None,top_p=None)
        ts=out[0,inputs['input_ids'].shape[1]:].tolist()
        done=bool(ts and ts[-1] in self.stop_ids)
        return dict(raw_answer=self.processor.decode(ts,skip_special_tokens=True).strip(),generated_tokens=len(ts)-int(done),
            token_limit_reached=not done and len(ts)>=max_new_tokens)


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
    return {
        "model": MODEL_NAME,
        "model_path": gen.model_path,
        **gen.info,
        "experiment_version": ABLATION_VERSION,
        "task": trial.task,
        "condition": trial.condition,
        "cot_strategy": trial.condition.removeprefix("cot_"),
        "expected_cases": n_cases,
        "retrieval_used": False,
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
        "input_sha256": {p.name: sha256_file(p) for p in (COT_STRATEGIES_MD, CATEGORIES_JSON)},
        "limitations": [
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


def generate_ablation(gen, trial, case, categories, strategies, image) -> tuple[list[dict], dict, list[dict]]:
    """One CoT-ablation answer. Multi-stage strategies (least-to-most) are one conversation: the answer of each
    stage is added as an assistant turn before the next user turn; only the last stage is parsed."""
    turns = build_ablation_turns(trial, case, categories, strategies)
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

    ablation = trial.condition in COT_CONDITIONS
    dest = out_root / trial.folder / trial.condition
    (dest / "antworten").mkdir(parents=True, exist_ok=True)
    save_json(dest / "_details" / "run_config.json",
              ablation_config(trial, gen, strategies, len(cases)) if ablation else run_config(trial, gen, cot, len(cases)))
    if trial.condition == "cot_rag":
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
            messages, res, stages = generate_ablation(gen, trial, case, categories, strategies, image)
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
            record["cot_strategy"] = trial.condition.removeprefix("cot_")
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


