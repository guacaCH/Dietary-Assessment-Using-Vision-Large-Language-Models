import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

project = Path.home() / "diabetes-food"
model_path = project / "models/Qwen3.8-27B"
image_dir = project / "data/Meal Images"

images = sorted(
    p for p in image_dir.iterdir()
    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
)
assert len(images) == 20, f"Erwartet: 20 Bilder. Gefunden: {len(images)}"
assert torch.cuda.is_available(), "Keine GPU verfügbar!"

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
job_id = os.environ.get("SLURM_JOB_ID", "manual")
run_dir = project / "results" / f"qwen38_closed_cot_minimal_{stamp}_{job_id}"
if os.environ.get("REPLAY_SMOKE") == "1":
    run_dir = run_dir.with_name(run_dir.name + "_smoke")
run_dir.mkdir(parents=True, exist_ok=False)

categories_path = project / "data/food_categories_v1.json"
categories = json.loads(categories_path.read_text(encoding="utf-8"))

assert isinstance(categories, list) and len(categories) == 34
assert all(isinstance(c, str) and c.strip() for c in categories)
assert len(categories) == len(set(categories)), "Doppelte Kategorien!"

prompt = (
    "Identify the food items visible in this image. "
    "Select only from the allowed food categories below. "
    "Use the category names exactly as written. "
    "Include each selected category only once. "
    "Return only a JSON object with this structure: "
    '{"foods": ["category name", "category name"]}. '
    "Do not include Markdown or explanations.\n\n"
    "Allowed food categories:\n"
    + json.dumps(categories, ensure_ascii=False, indent=2)
)

cot_instruction = 'Think step by step before producing your final answer.'
prompt = cot_instruction + "\n\n" + prompt

def save_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(content, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)

def parse_answer(raw):
    try:
        parsed = json.loads(raw)
        syntax = "direct_json"
    except json.JSONDecodeError:
        fenced = re.fullmatch(
            r"```(?:json)?\s*\n?(.*?)\n?```",
            raw.strip(),
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not fenced:
            return None, "invalid_json", False
        try:
            parsed = json.loads(fenced.group(1).strip())
            syntax = "json_after_removing_fence"
        except json.JSONDecodeError:
            return None, "invalid_json", False

    schema_ok = (
        isinstance(parsed, dict)
        and set(parsed) == {"foods"}
        and isinstance(parsed["foods"], list)
        and all(
            isinstance(food, str) and bool(food.strip())
            for food in parsed["foods"]
        )
    )
    return parsed, syntax, schema_ok

save_json(run_dir / "run_config.json", {
    "model": "Qwen/Qwen3.8-27B",
    "model_path": str(model_path),
    "task": "closed_set_recognition",
    "categories": categories,
    "categories_sha256": hashlib.sha256(
        categories_path.read_bytes()
    ).hexdigest(),
    "condition": "cot",
    "prompt_variant": "minimal_step_by_step_v1",
    "prompt": prompt,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "dtype": "bfloat16",
    "model_revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "enable_thinking": False,
    "protocol": "legacy_prompt_replay_v1",
    "note": "Greedy 256-token replay, not vendor-recommended sampling; model-native fast image preprocessing.",
    "attention": "sdpa",
    "use_fast": True,
    "min_pixels": 256 * 28 * 28,
    "max_pixels": 1280 * 28 * 28,
    "max_new_tokens": 256,
    "do_sample": False,
    "images": [p.name for p in images],
    "job_id": job_id,
    "timestamp_utc": stamp,
})

print("Ergebnisordner:", run_dir, flush=True)
print("Lade Modell einmal für alle 20 Bilder ...", flush=True)

model = Qwen3_5ForConditionalGeneration.from_pretrained(
    str(model_path),
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
    local_files_only=True,
)
model.eval()

processor = AutoProcessor.from_pretrained(
    str(model_path),
    use_fast=True,
    size={"shortest_edge": 256 * 28 * 28, "longest_edge": 1280 * 28 * 28},
    local_files_only=True,
)

for index, image_path in enumerate(images[:1] if os.environ.get("REPLAY_SMOKE") == "1" else images, start=1):
    meal_id = image_path.name.split("_", 1)[0].upper()
    print(f"\n[{index}/20] {image_path.name}", flush=True)

    with Image.open(image_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(
        text=[text], images=[image], return_tensors="pt"
    ).to("cuda:0")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )

    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(
        new_tokens, skip_special_tokens=True
    )[0].strip()
    parsed, syntax, schema_ok = parse_answer(raw)
    unknown_categories = (
        [food for food in parsed["foods"] if food not in categories]
        if schema_ok else None
    )
    duplicate_categories = (
        len(parsed["foods"]) != len(set(parsed["foods"]))
        if schema_ok else None
    )
    selection_valid = (
        schema_ok
        and not unknown_categories
        and not duplicate_categories
    )

    save_json(run_dir / f"{meal_id}.json", {
        "meal_id": meal_id,
        "image": image_path.name,
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "raw_answer": raw,
        "parsed_answer": parsed,
        "json_status": syntax,
        "schema_valid": schema_ok,
        "unknown_categories": unknown_categories,
        "duplicate_categories": duplicate_categories,
        "selection_valid": selection_valid,
        "strict_format_valid": syntax == "direct_json" and schema_ok,
        "generated_tokens": int(new_tokens.shape[1]),
        "token_limit_reached": int(new_tokens.shape[1]) >= 256,
    })

    print("Antwort:", raw, flush=True)
    print("Format:", syntax, "| Schema gültig:", schema_ok, flush=True)
    print("Kategorienauswahl gültig:", selection_valid, flush=True)
    print("Unbekannte Kategorien:", unknown_categories, flush=True)
    del inputs, output, new_tokens

print("\nFERTIG: Alle 20 Antworten gespeichert.", flush=True)
print("Ergebnisordner:", run_dir, flush=True)

if os.environ.get("REPLAY_SMOKE") == "1":
    records = [json.loads(p.read_text()) for p in run_dir.glob("MEAL*.json")]
    if len(records) != 1 or not records[0].get("schema_valid") or records[0].get("token_limit_reached"):
        raise RuntimeError("Smoke test failed: inspect raw output before full replay.")
    print("SMOKE TEST PASSED", flush=True)
