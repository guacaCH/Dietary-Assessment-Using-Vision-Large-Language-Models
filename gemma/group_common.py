"""
Shared definitions for the group protocol (run_group_experiments.py, evaluate_group_experiments.py,
compare_models.py).

Everything that decides what the model sees or how an answer is scored lives here, so that the Gemma runs use
exactly the same prompts, RAG contexts, parsing rules and reference values as the teammate's Qwen3.8-27B runs
("agreed CoT v1", see ../example_results):

    01_Recognition_Open    baseline, cot            20 images   Task 1a (open-ended recognition)
    02_Recognition_Closed  baseline, cot            20 images   Task 1b (closed set, 34 categories)
    03_Nutrition_Image     baseline, cot, cot_rag   20 images   Task 2  (energy + macros, correct labels given)
    04_Nutrition_Text      baseline, cot, cot_rag   50 questions        (energy + macros from the text)

Prompts are rebuilt from data/CoT.md, the templates below, data/closed_set_categories.json and, for RAG, the
frozen USDA candidate list (data/shared_protocol/retrieval.json) whose per-100 g values are read from
data/fdc_index.csv. check_protocol() verifies the result byte-for-byte against the teammate's frozen messages.

CoT ablation (supervisor's request): four further CoT strategies, each run on all four tasks, stored next to the
conditions above as cot_zero_shot, cot_few_shot, cot_structured, cot_least_to_most. Their prompts live in
data/cot_strategies.md (editable without touching the code). Unlike the "cot" condition (agreed CoT v1, JSON-only
output), these let the model write its reasoning first and end with "FINAL ANSWER: {json}".
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
IMAGE_DIR = HERE / "Meal Images"
GT_XLSX = DATA_DIR / "Images GT.xlsx"
QUESTIONS_XLSX = DATA_DIR / "Questions 50.xlsx"
FDC_INDEX_CSV = DATA_DIR / "fdc_index.csv"
FDC_SUBSET_CSV = DATA_DIR / "FDC_USDA_subset.csv"
CATEGORIES_JSON = DATA_DIR / "closed_set_categories.json"
COT_MD = DATA_DIR / "CoT.md"
COT_STRATEGIES_MD = DATA_DIR / "cot_strategies.md"
SHARED_DIR = DATA_DIR / "shared_protocol"
FROZEN_RETRIEVAL = SHARED_DIR / "retrieval.json"
FROZEN_MESSAGES = SHARED_DIR / "messages.json"
QWEN_OPEN_JUDGMENTS = SHARED_DIR / "open_set_judgments_qwen.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

FIELDS = ("energy_kcal", "carbohydrates_g", "protein_g", "fat_g")
UNITS = {"energy_kcal": "kcal", "carbohydrates_g": "g", "protein_g": "g", "fat_g": "g"}
GT_IMAGE_COLUMNS = {"energy_kcal": "Energy (kcal)", "carbohydrates_g": "Carbohydrates (g)",
                    "protein_g": "Protein (g)", "fat_g": "Fat (g)"}
GT_TEXT_COLUMNS = {"energy_kcal": "Energy (kcal)", "carbohydrates_g": "Carbs (g)",
                   "protein_g": "Protein (g)", "fat_g": "Fat (g)"}

# The 20 images: MEAL00-MEAL09 are plastic food replicas, MEAL10-MEAL19 real food (checked visually).
PLASTIC_MEALS = {f"MEAL{i:02d}" for i in range(10)}

# Documented error in "Images GT.xlsx" (the Calculations sheet uses 654 instead of 6.54 g carbohydrates / 100 g
# for the chicken curry), same correction as in the teammate's evaluation. The Excel file itself is not changed.
CORRECTIONS = [
    {"meal_id": "MEAL13", "food": "Chicken Curry", "fdc_id": 2706437, "field": "carbohydrates_g",
     "fdc_column": "Carbohydrate, by difference", "reason": "Calculations contains 654 instead of 6.54 g per 100 g."},
]


@dataclass(frozen=True)
class Trial:
    task: str        # open | closed | image | text
    condition: str   # baseline | cot | cot_rag
    folder: str

    @property
    def key(self) -> str:
        return f"{self.task}_{self.condition}"

    @property
    def path(self) -> str:
        return f"{self.folder}/{self.condition}"


TRIALS = [
    Trial("open", "baseline", "01_Recognition_Open"),
    Trial("open", "cot", "01_Recognition_Open"),
    Trial("closed", "baseline", "02_Recognition_Closed"),
    Trial("closed", "cot", "02_Recognition_Closed"),
    Trial("image", "baseline", "03_Nutrition_Image"),
    Trial("image", "cot", "03_Nutrition_Image"),
    Trial("image", "cot_rag", "03_Nutrition_Image"),
    Trial("text", "baseline", "04_Nutrition_Text"),
    Trial("text", "cot", "04_Nutrition_Text"),
    Trial("text", "cot_rag", "04_Nutrition_Text"),
]
TASKS = ["open", "closed", "image", "text"]
CONDITIONS = ["baseline", "cot", "cot_rag"]

# CoT ablation: one condition (= result folder) per strategy, for all four tasks. Order = order in the plots.
COT_STRATEGIES = ["zero_shot", "few_shot", "structured", "least_to_most"]
COT_CONDITIONS = [f"cot_{s}" for s in COT_STRATEGIES]
COT_LABELS = {"cot_zero_shot": "Zero-shot CoT", "cot_few_shot": "Few-shot CoT",
              "cot_structured": "Structured CoT", "cot_least_to_most": "Least-to-most"}
_FOLDERS = {"open": "01_Recognition_Open", "closed": "02_Recognition_Closed",
            "image": "03_Nutrition_Image", "text": "04_Nutrition_Text"}
ABLATION_TRIALS = [Trial(task, cond, _FOLDERS[task]) for task in TASKS for cond in COT_CONDITIONS]
RECOGNITION_TASKS = ("open", "closed")
NUTRITION_TASKS = ("image", "text")
# CoT + RAG with a chosen ablation strategy (run_group_experiments.py --cot-strategy <name>): the strategy's prompt
# from data/cot_strategies.md plus the same frozen USDA candidates as cot_rag. Own folder per strategy
# (cot_rag_few_shot, ...), so switching the strategy never overwrites another one; the agreed "cot_rag" (identical to
# the Qwen run) stays untouched. Nutrition tasks only.
RAG_COT_CONDITIONS = [f"cot_rag_{s}" for s in COT_STRATEGIES]
RAG_COT_LABELS = {f"cot_rag_{s}": COT_LABELS[f"cot_{s}"] + " + RAG" for s in COT_STRATEGIES}
RAG_COT_TRIALS = [Trial(task, cond, _FOLDERS[task]) for task in NUTRITION_TASKS for cond in RAG_COT_CONDITIONS]
# conditions whose answers are "reasoning, then FINAL ANSWER: {json}" (prompts from data/cot_strategies.md)
REASONING_CONDITIONS = COT_CONDITIONS + RAG_COT_CONDITIONS
ALL_TRIALS = TRIALS + ABLATION_TRIALS + RAG_COT_TRIALS
ALL_CONDITIONS = CONDITIONS + COT_CONDITIONS + RAG_COT_CONDITIONS


def strategy_of(condition: str) -> str:
    """cot_few_shot / cot_rag_few_shot -> few_shot"""
    return condition.removeprefix("cot_rag_") if condition in RAG_COT_CONDITIONS else condition.removeprefix("cot_")

# ------------------------------ Prompts (teammate's, verbatim) ------------------------------

OPEN_SET_PROMPT = (
    "Identify the food items visible in this image. Return only a JSON object with this structure: "
    "{\"foods\": [\"food name\", \"food name\"]}. Use English food names. Do not include Markdown or explanations."
)

CLOSED_SET_PROMPT_HEAD = (
    "Identify the food items visible in this image. Select only from the allowed food categories below. "
    "Use the category names exactly as written. Include each selected category only once. "
    "Return only a JSON object with this structure: {\"foods\": [\"category name\", \"category name\"]}. "
    "Do not include Markdown or explanations.\n\nAllowed food categories:\n"
)

_NUTRITION_TAIL = (
    "Use USDA FoodData Central as the nutritional reference. Return a single point estimate for each total, "
    "not a range. Return only a JSON object with exactly these numeric fields: energy_kcal, carbohydrates_g, "
    "protein_g, fat_g. Use kilocalories for energy and grams for carbohydrates, protein and fat. Do not include "
    "units inside the values. Do not include Markdown, explanations or additional fields."
)
IMAGE_PROMPT_TEMPLATE = (
    "Estimate the total energy and macronutrient content of the entire meal shown in this image. The following "
    "food labels are correct; do not replace them: {foods}. Estimate the portion amounts from the image. "
    + _NUTRITION_TAIL
)
TEXT_PROMPT_TEMPLATE = (
    "Estimate the total energy and macronutrient content of the entire meal described below. Use the foods and "
    "portion amounts explicitly stated in the description. " + _NUTRITION_TAIL + "\n\nMeal description:\n{question}"
)

# Image CoT + RAG keeps the stronger JSON instructions of the teammate's historical image-RAG run
# (documented cross-condition confound in their protocol; kept identical for comparability).
IMAGE_RAG_SYSTEM = (
    "You are a nutrition estimation assistant. Your entire response must be a single valid JSON object containing "
    "exactly four numeric fields: energy_kcal, carbohydrates_g, protein_g, fat_g. Do not output explanations, "
    "intermediate calculations, reasoning, headings, Markdown fences, or any text outside the JSON object."
)
IMAGE_RAG_FINAL = (
    "FINAL OUTPUT REQUIREMENT: Output only the four total nutrient estimates as one JSON object. Start your "
    "response with { and end it with }. Do not write out the step-by-step analysis or any calculations. All four "
    "values must be non-negative JSON numbers."
)


def cot_parts(path: Path = COT_MD) -> tuple[str, str]:
    """(recognition CoT, nutrition CoT) from CoT.md; headings removed, text otherwise verbatim."""
    text = path.read_text(encoding="utf-8")
    if text.count("# Recognition CoT") != 1 or text.count("# Nutrition CoT") != 1:
        raise ValueError("Expected exactly two named CoT sections in " + str(path))
    recognition, nutrition = text.split("# Recognition CoT", 1)[1].split("# Nutrition CoT")
    return recognition.strip(), nutrition.strip()


def load_categories() -> list[str]:
    return json.loads(CATEGORIES_JSON.read_text(encoding="utf-8"))["categories"]


def closed_set_prompt(categories: list[str]) -> str:
    return CLOSED_SET_PROMPT_HEAD + json.dumps(categories, indent=2, ensure_ascii=False)


def task_prompt(task: str, case: dict, categories: list[str]) -> str:
    if task == "open":
        return OPEN_SET_PROMPT
    if task == "closed":
        return closed_set_prompt(categories)
    if task == "image":
        # labels such as "Bread, pita, whole wheat" contain commas, so a JSON list keeps them unambiguous
        return IMAGE_PROMPT_TEMPLATE.replace("{foods}", json.dumps(case["foods"], ensure_ascii=False))
    return TEXT_PROMPT_TEMPLATE.replace("{question}", case["question"])


def rag_context(groups: list[dict], reasoning: bool = False) -> str:
    """USDA candidate block appended to the RAG prompts (teammate's format, values per 100 g).
    reasoning=True (cot_rag_<strategy>): without the closing "Return only the requested total-nutrition JSON."
    sentence, which would forbid the written-out reasoning; the output format then comes from cot_strategies.md."""
    lines = ["USDA FoodData Central reference candidates from the shared fdc_index.csv.",
             "All energy and macronutrient values below are PER 100 GRAMS, not per serving.",
             "Search results are candidates, not guaranteed exact food matches."]
    for group in groups:
        lines.append("\nSearch: " + group["query"])
        if not group["candidates"]:
            lines.append("No entry found in this limited subset.")
        for entry in group["candidates"]:
            v = entry["per_100g"]
            lines.append(f"FDC {entry['fdc_id']}: {entry['description']} | {v['energy_kcal']} kcal; "
                         f"carbohydrates {v['carbohydrates_g']} g; protein {v['protein_g']} g; fat {v['fat_g']} g")
    lines.append("\nUse suitable supplied entries for the nutrient calculations. "
                 "Do not treat a search candidate as proof of food identity. "
                 "Scale per-100-g values to the portion amounts and sum across the meal."
                 + ("" if reasoning else " Return only the requested total-nutrition JSON."))
    # two image labels have no exact USDA entry in the index; the generic alternative is disclosed to the model
    lines += [f"Reference limitation for {g['query']}: {g['fallback_note']}" for g in groups if g.get("fallback_note")]
    return "\n".join(lines)


def build_messages(trial: Trial, case: dict, categories: list[str], cot: tuple[str, str],
                   retrieval: dict | None = None) -> list[dict]:
    """Chat messages for one case. Images appear as {"type": "image"} placeholders (filled in by the generator)."""
    prompt = task_prompt(trial.task, case, categories)
    if trial.condition in ("cot", "cot_rag"):
        prompt = (cot[0] if trial.task in RECOGNITION_TASKS else cot[1]) + "\n\n" + prompt
    if trial.condition == "cot_rag":
        prompt += "\n\n" + rag_context(retrieval[case["case_id"]])
        if trial.task == "image":
            prompt += "\n\n" + IMAGE_RAG_FINAL
    content = ([{"type": "image"}] if trial.task != "text" else []) + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    if trial.condition == "cot_rag" and trial.task == "image":
        messages.insert(0, {"role": "system", "content": IMAGE_RAG_SYSTEM})
    return messages


# ----------------------------- CoT ablation (data/cot_strategies.md) ------------------------

# Task descriptions for the reasoning strategies: the agreed prompts above without the "return only JSON / no
# explanations" sentences (those would forbid the reasoning). The output format comes from cot_strategies.md.
REASONING_OPEN = "Identify the food items visible in this image. Use English food names."
REASONING_CLOSED_HEAD = (
    "Identify the food items visible in this image. Select only from the allowed food categories below. "
    "Use the category names exactly as written. Include each selected category only once.\n\n"
    "Allowed food categories:\n"
)
_REASONING_NUTRITION_TAIL = ("Use USDA FoodData Central as the nutritional reference. Return a single point "
                             "estimate for each total, not a range.")
REASONING_IMAGE = (
    "Estimate the total energy and macronutrient content of the entire meal shown in this image. The following "
    "food labels are correct; do not replace them: {foods}. Estimate the portion amounts from the image. "
    + _REASONING_NUTRITION_TAIL
)
REASONING_TEXT = (
    "Estimate the total energy and macronutrient content of the entire meal described below. Use the foods and "
    "portion amounts explicitly stated in the description. " + _REASONING_NUTRITION_TAIL
    + "\n\nMeal description:\n{question}"
)
_SECTION_FALLBACK = {"open": ("recognition_open", "recognition"), "closed": ("recognition_closed", "recognition"),
                     "image": ("nutrition_image", "nutrition"), "text": ("nutrition_text", "nutrition")}


def reasoning_task_prompt(task: str, case: dict, categories: list[str]) -> str:
    if task == "open":
        return REASONING_OPEN
    if task == "closed":
        return REASONING_CLOSED_HEAD + json.dumps(categories, indent=2, ensure_ascii=False)
    if task == "image":
        return REASONING_IMAGE.replace("{foods}", json.dumps(case["foods"], ensure_ascii=False))
    return REASONING_TEXT.replace("{question}", case["question"])


def load_cot_strategies(path: Path = COT_STRATEGIES_MD) -> dict:
    """{"answer_format": {"recognition": str, "nutrition": str},
        "strategies": {name: {section: [stage1, stage2, ...]}}} from data/cot_strategies.md."""
    text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
    out = {"answer_format": {}, "strategies": {}}
    block, section, stage = None, None, None
    buf: dict = {}
    for line in text.splitlines():
        h1 = re.match(r"^#\s+(.+?)\s*$", line)
        h2 = re.match(r"^##\s+(.+?)\s*$", line)
        if h1:
            title = h1[1].strip()
            if title.lower() == "answer_format":
                block = ("answer_format", None)
            elif m := re.fullmatch(r"strategy:\s*(\w+)", title, re.I):
                if m[1] not in COT_STRATEGIES:
                    raise ValueError(f"{path.name}: unknown strategy '{m[1]}' (allowed: {COT_STRATEGIES})")
                block = ("strategy", m[1])
            else:
                raise ValueError(f"{path.name}: unexpected heading '# {title}'")
            section = None
            continue
        if h2:
            if block is None:
                raise ValueError(f"{path.name}: '## {h2[1]}' before any '# ...' block")
            m = re.fullmatch(r"(\w+)(?:\s*/\s*stage\s*(\d+))?", h2[1].strip(), re.I)
            if not m:
                raise ValueError(f"{path.name}: cannot read heading '## {h2[1]}'")
            section, stage = m[1].lower(), int(m[2] or 1)
            buf.setdefault((block, section), {})[stage] = []
            continue
        if section is not None:
            buf[(block, section)][stage].append(line)
    for ((kind, name), section), stages in buf.items():
        if sorted(stages) != list(range(1, len(stages) + 1)):
            raise ValueError(f"{path.name}: stages of '{section}' must be numbered 1, 2, ... without gaps")
        texts = ["\n".join(stages[i]).strip() for i in sorted(stages)]
        if kind == "answer_format":
            out["answer_format"][section] = texts[0]
        else:
            out["strategies"].setdefault(name, {})[section] = texts
    for key in ("recognition", "nutrition"):
        if not out["answer_format"].get(key):
            raise ValueError(f"{path.name}: '# answer_format' needs a '## {key}' block")
        if "FINAL ANSWER:" not in out["answer_format"][key]:
            raise ValueError(f"{path.name}: the {key} answer format must contain the marker 'FINAL ANSWER:'")
    for name in COT_STRATEGIES:
        for task in TASKS:
            if not any(s in out["strategies"].get(name, {}) for s in _SECTION_FALLBACK[task]):
                raise ValueError(f"{path.name}: strategy '{name}' has no section for task '{task}' "
                                 f"(one of {_SECTION_FALLBACK[task]})")
    return out


def strategy_sections(strategies: dict, condition: str, task: str) -> list[str]:
    """Stage templates (with placeholders) of one strategy for one task."""
    secs = strategies["strategies"][strategy_of(condition)]
    return next(secs[s] for s in _SECTION_FALLBACK[task] if s in secs)


def build_ablation_turns(trial: Trial, case: dict, categories: list[str], strategies: dict,
                         retrieval: dict | None = None) -> list[str]:
    """User turns (one per stage) for a CoT-ablation or cot_rag_<strategy> condition. The image goes with turn 1
    (added by the runner). For cot_rag_<strategy> the USDA candidates (retrieval = {case_id: groups} of this task)
    are part of the task text, i.e. where {task} stands in the strategy's first stage."""
    stages = strategy_sections(strategies, trial.condition, trial.task)
    task_text = reasoning_task_prompt(trial.task, case, categories)
    if trial.condition in RAG_COT_CONDITIONS:
        task_text += "\n\n" + rag_context(retrieval[case["case_id"]], reasoning=True)
    fmt = strategies["answer_format"]["recognition" if trial.task in RECOGNITION_TASKS else "nutrition"]
    turns = []
    for i, template in enumerate(stages):
        text = template
        if i == 0 and "{task}" not in text:
            text = text + "\n\n{task}" if text else "{task}"
        if i == len(stages) - 1 and "{answer_format}" not in text:
            text += "\n\n{answer_format}"
        turns.append(text.replace("{task}", task_text).replace("{answer_format}", fmt).strip())
    return turns


def user_message(text: str, with_image: bool) -> dict:
    return {"role": "user", "content": ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": text}]}


# ------------------------------------ Inputs & ground truth ---------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def meal_id_from_name(name: str) -> str:
    m = re.match(r"(?i)meal\s*_?(\d+)", name.strip())
    return f"MEAL{int(m.group(1)):02d}" if m else name.strip().upper()


def list_images(image_dir: Path = IMAGE_DIR) -> dict[str, Path]:
    imgs = [p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    return {meal_id_from_name(p.name): p for p in sorted(imgs)}


def _sheet_rows(path: Path, sheet: str | None = None) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(rows)]
    out = [dict(zip(header, r)) for r in rows if r and any(v is not None for v in r)]
    wb.close()
    return out


def load_image_items() -> dict[str, list[dict]]:
    """Per meal, in sheet order: [{"food", "usda_entry", "fdc_id", "weight_g", energy_kcal, ...}] from Images GT."""
    gt: dict[str, list[dict]] = {}
    for r in _sheet_rows(GT_XLSX, "Ground truths"):
        if not r.get("Meal_ID"):
            continue
        item = {"food": str(r["Food"]).strip(),   # the sheet has trailing spaces ("Apple ", "Samosa ")
                "usda_entry": r["USDA Entry"], "fdc_id": r["FDC ID"], "weight_g": float(r["Weight (g)"])}
        item.update({k: float(r[col]) for k, col in GT_IMAGE_COLUMNS.items()})
        gt.setdefault(meal_id_from_name(str(r["Meal_ID"])), []).append(item)
    return gt


def image_references(items: dict[str, list[dict]] | None = None) -> tuple[dict[str, dict], dict]:
    """Per-meal totals after the documented corrections, plus a description of the correction applied."""
    items = items or load_image_items()
    with open(FDC_SUBSET_CSV, encoding="utf-8-sig", newline="") as f:
        fdc = {int(r["fdcid"]): r for r in csv.DictReader(f)}
    correction = None
    for c in CORRECTIONS:
        for it in items.get(c["meal_id"], []):
            if it["food"] == c["food"] and int(it["fdc_id"]) == c["fdc_id"]:
                per100 = float(fdc[c["fdc_id"]][c["fdc_column"]])
                new = it["weight_g"] * per100 / 100
                correction = {"case_id": c["meal_id"], "food": c["food"], "field": c["field"],
                              "original": it[c["field"]], "corrected": new, "source_fdc_id": c["fdc_id"],
                              "per_100g": per100, "reason": c["reason"], "original_excel_modified": False}
                it[c["field"]] = new
    totals = {m: {k: sum(it[k] for it in its) for k in FIELDS} for m, its in items.items()}
    return totals, correction


def load_questions() -> list[dict]:
    """[{"case_id": "Q001", "question": ..., "excel_row": 2, "reference": {energy_kcal: ...}}, ...]"""
    out = []
    for i, r in enumerate(_sheet_rows(QUESTIONS_XLSX)):
        if not r.get("Questions"):
            continue
        out.append({"case_id": f"Q{len(out) + 1:03d}", "question": str(r["Questions"]).strip(), "excel_row": i + 2,
                    "reference": {k: float(r[col]) for k, col in GT_TEXT_COLUMNS.items()}})
    return out


def load_cases(image_dir: Path = IMAGE_DIR) -> dict[str, list[dict]]:
    """Model inputs per task (no reference values; correct labels only for the image-nutrition task)."""
    items = load_image_items()
    images = list_images(image_dir)
    missing = sorted(set(items) - set(images))
    if missing:
        raise SystemExit(f"No image found in {image_dir} for {missing}")
    rec = []
    for meal in sorted(items):
        p = images[meal]
        rec.append({"case_id": meal, "image": f"{image_dir.name}/{p.name}", "image_sha256": sha256_file(p)})
    nutrition = [{**c, "foods": [it["food"] for it in items[c["case_id"]]]} for c in rec]
    text = [{k: q[k] for k in ("case_id", "question", "excel_row")} for q in load_questions()]
    return {"open": rec, "closed": [dict(c) for c in rec], "image": nutrition, "text": text}


def load_references() -> dict:
    """Everything the evaluation compares against (never shown to the model)."""
    items = load_image_items()
    image_totals, correction = image_references(items)
    return {"recognition": {m: [it["food"] for it in its] for m, its in items.items()},
            "image": image_totals, "image_correction": correction,
            "text": {q["case_id"]: q["reference"] for q in load_questions()}}


# ------------------------------------------ RAG ---------------------------------------------

def load_fdc_index() -> dict[int, dict]:
    with open(FDC_INDEX_CSV, encoding="utf-8", newline="") as f:
        return {int(r["fdc_id"]): r for r in csv.DictReader(f)}


def load_retrieval() -> dict[str, dict[str, list[dict]]]:
    """Frozen USDA candidates per case (same queries and FDC IDs as the Qwen runs); values from data/fdc_index.csv."""
    frozen = load_json(FROZEN_RETRIEVAL)
    fdc = load_fdc_index()
    out: dict[str, dict[str, list[dict]]] = {}
    for task, cases in frozen.items():
        for cid, groups in cases.items():
            new_groups = []
            for g in groups:
                cands = []
                for c in g["candidates"]:
                    row = fdc.get(int(c["fdc_id"]))
                    if row is None:
                        raise SystemExit(f"FDC {c['fdc_id']} ({cid}) is missing from {FDC_INDEX_CSV.name}")
                    cands.append({"fdc_id": int(c["fdc_id"]), "description": row["description"],
                                  "data_type": row["data_type"],
                                  "per_100g": {k: float(row[k]) for k in FIELDS}})
                new_groups.append({**{k: v for k, v in g.items() if k != "candidates"}, "candidates": cands})
            out.setdefault(task, {})[cid] = new_groups
    return out


def check_protocol(cases: dict[str, list[dict]], categories: list[str], cot: tuple[str, str],
                   retrieval: dict) -> list[str]:
    """Compare the rebuilt prompts with the teammate's frozen messages. Returns a list of problems (empty = OK)."""
    if not FROZEN_MESSAGES.is_file():
        return [f"{FROZEN_MESSAGES} not found, protocol not verified"]
    frozen = load_json(FROZEN_MESSAGES)
    problems = []
    for trial in TRIALS:
        if trial.key not in frozen:
            continue   # the frozen file has the CoT and CoT+RAG trials only
        for case in cases[trial.task]:
            ours = build_messages(trial, case, categories, cot, retrieval.get(trial.task))
            if ours != frozen[trial.key].get(case["case_id"]):
                problems.append(f"{trial.key}/{case['case_id']}: prompt differs from the frozen Qwen prompt")
    return problems


# ------------------------------------ Answer parsing ----------------------------------------

def _reject(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def parse_strict(raw: str):
    """Teammate's rule: the answer is a JSON object, optionally wrapped in exactly one ```json fence.
    Returns (object_or_None, json_status) with json_status in direct_json | json_after_removing_fence | invalid_json."""
    try:
        return json.loads(raw, parse_constant=_reject), "direct_json"
    except ValueError:
        m = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", raw.strip(), re.S | re.I)
        if not m:
            return None, "invalid_json"
        try:
            return json.loads(m[1].strip(), parse_constant=_reject), "json_after_removing_fence"
        except ValueError:
            return None, "invalid_json"


def recognition_valid(obj) -> bool:
    return (isinstance(obj, dict) and set(obj) == {"foods"} and isinstance(obj["foods"], list)
            and all(isinstance(x, str) and x.strip() for x in obj["foods"]))


def nutrition_valid(obj) -> bool:
    return (isinstance(obj, dict) and set(obj) == set(FIELDS) and all(
        type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in obj.values()))


def parse_for(task: str, raw: str):
    """(parsed_answer_or_None, json_status, schema_valid) exactly as in the teammate's runs."""
    obj, status = parse_strict(raw)
    valid = recognition_valid(obj) if task in RECOGNITION_TASKS else nutrition_valid(obj)
    return (obj if valid else None), status, valid


FINAL_MARKER = re.compile(r"FINAL\s+ANSWER\s*\**\s*:", re.I)


def first_json(text: str):
    """First JSON object in the text (or None)."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def parse_reasoned(task: str, raw: str):
    """CoT-ablation answers: reasoning, then "FINAL ANSWER: {json}". Returns (answer_or_None, json_status, valid):
        final_answer_json                  JSON right after the last FINAL ANSWER marker (counts as format-valid)
        final_answer_json_with_extra_text  JSON after the marker, but with Markdown/text around it
        last_json_without_marker           no usable marker; the last JSON object in the answer is used
        invalid_json                       no valid answer (excluded from the metrics, like before)"""
    ok = recognition_valid if task in RECOGNITION_TASKS else nutrition_valid
    marks = list(FINAL_MARKER.finditer(raw))
    if marks:
        tail = raw[marks[-1].end():].strip().strip("*").strip()
        obj, _ = parse_strict(tail)
        if ok(obj):
            return obj, "final_answer_json", True
        obj = first_json(tail)
        if ok(obj):
            return obj, "final_answer_json_with_extra_text", True
    obj = lenient_json(raw)
    if ok(obj):
        return obj, "last_json_without_marker", True
    return None, "invalid_json", False


def parse_answer(task: str, condition: str, raw: str):
    """Parser for any condition: strict JSON for the agreed protocol, FINAL ANSWER parsing for the ablation."""
    return parse_reasoned(task, raw) if condition in REASONING_CONDITIONS else parse_for(task, raw)


def lenient_json(raw: str):
    """Diagnostic only (never used for the metrics): last JSON object anywhere in the text, e.g. after reasoning."""
    dec = json.JSONDecoder()
    best = None
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, end = dec.raw_decode(raw, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (best is None or end >= best[0]):
            best = (end, obj)
    return best[1] if best else None


# ------------------------------------------ CSV ---------------------------------------------

def fmt_cell(v):
    """Teammate's CSV dialect: decimal comma, no scientific notation."""
    if type(v) is float:
        return format(v, ".8f").rstrip("0").rstrip(".").replace(".", ",")
    return "" if v is None else v


def write_csv(path: Path, rows: list[dict], header: list[str] | None = None) -> None:
    """';'-separated, UTF-8 with BOM (opens directly in Excel), like the teammate's vergleich.csv files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header or (list(rows[0]) if rows else [])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, delimiter=";")
        w.writeheader()
        w.writerows({k: fmt_cell(v) for k, v in r.items()} for r in rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def csv_float(v):
    if v is None or str(v).strip() == "":
        return None
    return float(str(v).replace(",", "."))
