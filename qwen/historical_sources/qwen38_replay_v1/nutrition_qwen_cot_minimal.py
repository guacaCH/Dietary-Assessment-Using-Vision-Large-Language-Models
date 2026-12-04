import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

PROJECT = Path.home() / "diabetes-food"
MODEL = PROJECT / "models/Qwen3.8-27B"
INPUT_FILE = PROJECT / "data/nutrition_image_inputs_v1.json"

meals = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
assert len(meals) == 20
assert len({meal["meal_id"] for meal in meals}) == 20

for meal in meals:
    assert set(meal) == {"meal_id", "image", "foods"}
    assert (PROJECT / meal["image"]).is_file(), meal["image"]
    assert isinstance(meal["foods"], list) and meal["foods"]
    assert all(isinstance(food, str) and food.strip() for food in meal["foods"])

assert torch.cuda.is_available(), "Über einen GPU-Auftrag starten."

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
job_id = os.environ.get("SLURM_JOB_ID", "manual")
run_dir = PROJECT / "results" / f"qwen38_nutrition_cot_minimal_{stamp}_{job_id}"
if os.environ.get("REPLAY_SMOKE") == "1":
    run_dir = run_dir.with_name(run_dir.name + "_smoke")
run_dir.mkdir(parents=True, exist_ok=False)

PROMPT_TEMPLATE = (
    "Think step by step before producing your final answer.\n\n"
    "Estimate the total energy and macronutrient content of the entire "
    "meal shown in this image. "
    "The following food labels are correct; do not replace them: {foods}. "
    "Estimate the portion amounts from the image. "
    "Use USDA FoodData Central as the nutritional reference. "
    "Return a single point estimate for each total, not a range. "
    "Return only a JSON object with exactly these numeric fields: "
    "energy_kcal, carbohydrates_g, protein_g, fat_g. "
    "Use kilocalories for energy and grams for carbohydrates, protein and fat. "
    "Do not include units inside the values. "
    "Do not include Markdown, explanations or additional fields."
)

FIELDS = {"energy_kcal", "carbohydrates_g", "protein_g", "fat_g"}

def save_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)

def reject_nonfinite(value):
    raise ValueError(f"Ungültige JSON-Zahl: {value}")

def parse_answer(raw):
    try:
        parsed = json.loads(raw, parse_constant=reject_nonfinite)
        status = "direct_json"
    except ValueError:
        match = re.fullmatch(
            r"```(?:json)?\s*\n?(.*?)\n?```",
            raw.strip(),
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not match:
            return None, "invalid_json", False
        try:
            parsed = json.loads(
                match.group(1).strip(),
                parse_constant=reject_nonfinite,
            )
            status = "json_after_removing_fence"
        except ValueError:
            return None, "invalid_json", False

    valid = (
        isinstance(parsed, dict)
        and set(parsed) == FIELDS
        and all(
            type(value) in (int, float)
            and math.isfinite(value)
            and value >= 0
            for value in parsed.values()
        )
    )
    return (parsed if valid else None), status, valid

save_json(run_dir / "run_config.json", {
    "model": "Qwen/Qwen3.8-27B",
    "task": "image_nutrition_with_correct_labels",
    "condition": "cot",
    "prompt_variant": "minimal_step_by_step_v1",
    "prompt_template": PROMPT_TEMPLATE,
    "retrieval_used": False,
    "reference_weights_provided": False,
    "reference_nutrients_provided": False,
    "input_sha256": hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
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
    "job_id": job_id,
    "timestamp_utc": stamp,
})
save_json(run_dir / "inputs_used.json", meals)

print("Ergebnisordner:", run_dir, flush=True)
print("Lade Modell ...", flush=True)

model = Qwen3_5ForConditionalGeneration.from_pretrained(
    str(MODEL),
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
    local_files_only=True,
)
model.eval()

processor = AutoProcessor.from_pretrained(
    str(MODEL),
    use_fast=True,
    size={"shortest_edge": 256 * 28 * 28, "longest_edge": 1280 * 28 * 28},
    local_files_only=True,
)

for index, meal in enumerate(meals[:1] if os.environ.get("REPLAY_SMOKE") == "1" else meals, start=1):
    image_path = PROJECT / meal["image"]
    prompt = PROMPT_TEMPLATE.format(
        foods=json.dumps(meal["foods"], ensure_ascii=False)
    )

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

    print(f"\n[{index}/20] {meal['meal_id']}", flush=True)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )

    tokens = output[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(
        tokens, skip_special_tokens=True
    )[0].strip()

    parsed, status, valid = parse_answer(raw)

    save_json(run_dir / f"{meal['meal_id']}.json", {
        "meal_id": meal["meal_id"],
        "image": meal["image"],
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "provided_food_labels": meal["foods"],
        "prompt": prompt,
        "raw_answer": raw,
        "parsed_answer": parsed,
        "json_status": status,
        "schema_valid": valid,
        "strict_format_valid": status == "direct_json" and valid,
        "generated_tokens": int(tokens.shape[1]),
        "token_limit_reached": int(tokens.shape[1]) >= 256,
    })

    print("Antwort:", raw, flush=True)
    print("Format:", status, "| Schema gültig:", valid, flush=True)
    del inputs, output, tokens

print("\nFERTIG: Alle 20 Nährwertantworten gespeichert.", flush=True)
print("Ergebnisordner:", run_dir, flush=True)
if os.environ.get("REPLAY_SMOKE") == "1":
    records = [json.loads(p.read_text()) for p in run_dir.glob("MEAL*.json")]
    if len(records) != 1 or not records[0].get("schema_valid") or records[0].get("token_limit_reached"):
        raise RuntimeError("Smoke test failed: inspect raw output before full replay.")
    print("SMOKE TEST PASSED", flush=True)
