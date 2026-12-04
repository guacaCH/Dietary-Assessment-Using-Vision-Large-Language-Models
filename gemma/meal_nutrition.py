#!/usr/bin/env python3
"""
Meal-image nutrition estimation with Gemma 4 31B (instruction-tuned) via Hugging Face transformers.

For every image in IMAGE_DIR the model identifies the foods and estimates the total energy (kcal)
and carbohydrates / protein / fat (g) of the meal. Results are written to a JSON file.

Two switches (edit CONFIG below, or override on the command line):
    PROMPTING_CONDITION : "Baseline" | "CoT" | "CoT + RAG" | "all"
    FOOD_SET_MODE       : "open-ended" | "closed-set"

Examples
    python meal_nutrition.py                                          # uses the CONFIG values
    python meal_nutrition.py --condition "CoT + RAG" --food-set closed-set
    python meal_nutrition.py --condition all --limit 2                # quick test on 2 images
    python meal_nutrition.py --condition all --dry-run                # test pipeline without a GPU/model

Outputs (in OUTPUT_DIR)
    results_<condition>_<foodset>.json   -> the clean results (one record per meal)
    details_<condition>_<foodset>.json   -> prompts, raw model answers, per-item breakdown,
                                            retrieved USDA entries, timings (for debugging/analysis)
"""
from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import random
import re
import sys
import time
from pathlib import Path

# ================================ CONFIG (edit me) ================================
# Use the instruction-tuned model ("-it"). Either a Hugging Face id or the local folder
# you downloaded it to, e.g. "/storage/workspaces/<research_group>/<you>/models/gemma-4-31B-it"
MODEL_PATH = "google/gemma-4-31B-it"

IMAGE_DIR = "./Meal Images"
OUTPUT_DIR = "./results"

PROMPTING_CONDITION = "Baseline"      # "Baseline" | "CoT" | "CoT + RAG" | "all"
FOOD_SET_MODE = "open-ended"          # "open-ended" | "closed-set"

# Closed-set food categories. Columns: Meal_ID;Food;USDA Entry;FDC ID  (; , or tab separated;
# only Meal_ID and Food are required)
CATEGORIES_CSV = "./food_categories.csv"
# "global"   -> the model picks from ALL categories that appear in the CSV (union over meals)
# "per_meal" -> the model only gets the categories listed for that meal (oracle food list)
CLOSED_SET_SCOPE = "global"
# Closed-set + "CoT + RAG" only: when the model picks a label that has an FDC ID in the CSV, put that exact
# USDA entry at the top of the retrieved list (lookup instead of search). Off by default because it feeds the
# label -> USDA mapping from your CSV to the model; switch on if that is part of your study design.
CLOSED_SET_USDA_LOOKUP = False

# RAG: compact USDA FoodData Central table built by build_fdc_index.py
FDC_INDEX = "./fdc_index.csv"
RAG_TOP_K = 5                          # USDA candidates shown to the model per identified food

# Generation
MAX_NEW_TOKENS = {"Baseline": 512, "CoT": 2048, "CoT + RAG": 2048, "RAG identify": 512}
DO_SAMPLE = False                      # False = greedy (reproducible). True = Gemma's recommended sampling
TEMPERATURE, TOP_P, TOP_K = 1.0, 0.95, 64
USE_NATIVE_THINKING = False            # also switch on Gemma 4's built-in thinking mode for CoT conditions
                                       # (if True, raise MAX_NEW_TOKENS for CoT, e.g. to 4096)
RECOMPUTE_TOTALS_FROM_ITEMS = False    # True -> totals = Python sum of the per-item values (fixes model arithmetic)
SEED = 42
RESUME = True                          # skip meals already present in the results file (useful after a crash)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# ==================================================================================

CONDITIONS = ["Baseline", "CoT", "CoT + RAG"]

# ---------------------------------- Prompts ---------------------------------------
# Edit freely. Keep the JSON key names unchanged (or adapt parse_estimates() accordingly).

SYSTEM_PROMPT = (
    "You are an expert dietitian and food-image analyst. You identify foods in meal photographs "
    "and estimate portion sizes, energy and macronutrient content as accurately as possible."
)

OPEN_ENDED_INSTRUCTION = (
    "Identify every distinct food item visible in the image. Use short, specific, common food names "
    "(e.g. 'scrambled egg', 'mashed potato with gravy')."
)

CLOSED_SET_INSTRUCTION = (
    "Identify the foods visible in the image. You MUST name every food with exactly one label from the "
    "list below, copied verbatim. Only use labels for foods that are actually visible.\n"
    "Allowed labels:"
)

SCHEMA_TOTALS = """{
  "identified_foods": ["<food 1>", "<food 2>"],
  "total_energy_kcal": <number>,
  "carbohydrates_g": <number>,
  "protein_g": <number>,
  "fat_g": <number>
}"""

SCHEMA_ITEMS = """{
  "items": [
    {"food": "<food 1>", "estimated_weight_g": <number>, "energy_kcal": <number>,
     "carbohydrates_g": <number>, "protein_g": <number>, "fat_g": <number>}
  ],
  "identified_foods": ["<food 1>", "<food 2>"],
  "total_energy_kcal": <number>,
  "carbohydrates_g": <number>,
  "protein_g": <number>,
  "fat_g": <number>
}"""

SCHEMA_ITEMS_RAG = """{
  "items": [
    {"food": "<food 1>", "usda_fdc_id": <number or null>, "estimated_weight_g": <number>,
     "energy_kcal": <number>, "carbohydrates_g": <number>, "protein_g": <number>, "fat_g": <number>}
  ],
  "identified_foods": ["<food 1>", "<food 2>"],
  "total_energy_kcal": <number>,
  "carbohydrates_g": <number>,
  "protein_g": <number>,
  "fat_g": <number>
}"""

SCHEMA_IDENTIFY = """{
  "foods": [
    {"name": "<food 1>", "usda_query": "<USDA-style description>"}
  ]
}"""

RETRY_PROMPT = (
    "Your answer could not be parsed. Reply with ONLY the final JSON object in the required format, "
    "with numbers (no units) as values."
)


def build_baseline_prompt(food_instr: str) -> str:
    return (
        f"{food_instr}\n\n"
        "Estimate the total energy (kcal) and the total carbohydrates, protein and fat (g) of the whole meal shown.\n"
        "Respond with ONLY a JSON object (no explanation, no markdown) in exactly this format:\n"
        f"{SCHEMA_TOTALS}"
    )


def build_cot_prompt(food_instr: str) -> str:
    return (
        f"{food_instr}\n\n"
        "Then estimate the total energy (kcal) and the total carbohydrates, protein and fat (g) of the whole meal.\n"
        "Think step by step and write out your reasoning before the final answer:\n"
        "Step 1 - Foods: list each food item you see.\n"
        "Step 2 - Portions: estimate the weight in grams of each item, using visual cues such as the plate, "
        "bowl, cutlery or hands as size references.\n"
        "Step 3 - Per-item nutrition: estimate energy (kcal), carbohydrates, protein and fat (g) for each item.\n"
        "Step 4 - Totals: add up the items. Check that energy is roughly 4*carbohydrates + 4*protein + 9*fat.\n\n"
        "After your reasoning, give the final answer as a JSON object inside a ```json code block, "
        "in exactly this format:\n"
        f"{SCHEMA_ITEMS}"
    )


def build_rag_identify_prompt(food_instr: str) -> str:
    return (
        f"{food_instr}\n\n"
        "For each food, also write a short search query that would match a USDA FoodData Central food "
        "description (e.g. 'Potatoes, mashed, home-prepared, whole milk added' or 'Egg, whole, cooked, scrambled').\n"
        "Respond with ONLY a JSON object (no explanation, no markdown) in exactly this format:\n"
        f"{SCHEMA_IDENTIFY}"
    )


def build_rag_final_prompt(food_instr: str, food_names: list[str], usda_context: str) -> str:
    foods_txt = ", ".join(food_names) if food_names else "(none identified)"
    return (
        f"{food_instr}\n\n"
        f"A first pass identified these foods in the image: {foods_txt}.\n\n"
        "Reference nutrient data retrieved from USDA FoodData Central (all values per 100 g):\n"
        f"{usda_context}\n\n"
        "Estimate the total energy (kcal) and the total carbohydrates, protein and fat (g) of the whole meal.\n"
        "Think step by step and write out your reasoning before the final answer:\n"
        "Step 1 - Foods: confirm the foods (correct the list if something is missing or wrong).\n"
        "Step 2 - Matching: for each food choose the best matching USDA entry above. If none fits, say so "
        "and use your own knowledge (usda_fdc_id = null).\n"
        "Step 3 - Portions: estimate the weight in grams of each item, using visual cues such as the plate, "
        "bowl, cutlery or hands as size references.\n"
        "Step 4 - Per-item nutrition: value = weight_g / 100 * value per 100 g.\n"
        "Step 5 - Totals: add up the items. Check that energy is roughly 4*carbohydrates + 4*protein + 9*fat.\n\n"
        "After your reasoning, give the final answer as a JSON object inside a ```json code block, "
        "in exactly this format:\n"
        f"{SCHEMA_ITEMS_RAG}"
    )


# --------------------------------- Helpers ----------------------------------------

def normalize_condition(c: str) -> list[str]:
    key = re.sub(r"[^a-z+]", "", c.lower())
    table = {"baseline": "Baseline", "cot": "CoT", "cot+rag": "CoT + RAG", "cotrag": "CoT + RAG", "rag": "CoT + RAG"}
    if key == "all":
        return list(CONDITIONS)
    if key not in table:
        sys.exit(f"Unknown prompting condition '{c}'. Use one of {CONDITIONS} or 'all'.")
    return [table[key]]


def normalize_food_set(m: str) -> str:
    key = re.sub(r"[^a-z]", "", m.lower())
    if key.startswith("open"):
        return "open-ended"
    if key.startswith("closed"):
        return "closed-set"
    sys.exit(f"Unknown food set mode '{m}'. Use 'open-ended' or 'closed-set'.")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_") or "x"   # "CoT + RAG" -> "CoT_RAG"


def normalize_meal_id(s: str) -> str:
    """'Meal00', 'meal_0', 'Meal 7.jpg' -> 'Meal00', 'Meal00', 'Meal07'. Anything else is kept as is."""
    s = s.strip()
    m = re.search(r"meal\s*[_\-]?\s*(\d+)", s, re.IGNORECASE)
    return f"Meal{int(m.group(1)):02d}" if m else s


def list_images(image_dir: str) -> list[Path]:
    d = Path(image_dir)
    if not d.is_dir():
        sys.exit(f"Image folder not found: {d.resolve()}")
    imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not imgs:
        sys.exit(f"No images ({', '.join(sorted(IMAGE_EXTENSIONS))}) found in {d.resolve()}")
    return imgs


def _find_col(header: list[str], *keys: str, exact: str | None = None):
    h = [re.sub(r"[^a-z]", "", c.lower()) for c in header]
    if exact and exact in h:
        return h.index(exact)
    for i, c in enumerate(h):
        if any(k in c for k in keys):
            return i
    return None


def load_categories(path: str) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """Reads the closed-set CSV, e.g.

        Meal_ID;Food;USDA Entry;FDC ID
        Meal00;Mashed Potato with gravy;Potato, mashed, from fresh, made with milk, with gravy;2709498

    The separator (; , or tab) is detected from the header line. Only Meal_ID and Food are required.
    Returns ({meal_id: [food labels]}, {food label (lower case): {"usda_entry": ..., "fdc_id": ...}}).
    """
    p = Path(path)
    if not p.is_file():
        sys.exit(f"Closed-set categories CSV not found: {p.resolve()}")
    text = p.read_text(encoding="utf-8-sig")
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        sys.exit(f"{p} is empty")
    delim = max([";", ",", "\t"], key=lines[0].count)  # ties: ; before , before tab
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)]

    header = rows[0]
    i_meal = _find_col(header, "meal")
    i_food = _find_col(header, "food", exact="food")
    if i_meal is not None and i_food is not None and i_meal != i_food:
        i_usda = _find_col(header, "usda", "entry", "description")
        i_fdc = _find_col(header, "fdc")
        rows = rows[1:]
    else:  # no header -> assume Meal_ID, Food, USDA Entry, FDC ID
        i_meal, i_food, i_usda, i_fdc = 0, 1, 2, 3

    by_meal: dict[str, list[str]] = {}
    label_info: dict[str, dict] = {}
    for r in rows:
        if len(r) <= max(i_meal, i_food) or not r[i_food]:
            continue
        mid, food = normalize_meal_id(r[i_meal]), r[i_food]
        if food not in by_meal.setdefault(mid, []):
            by_meal[mid].append(food)
        info = label_info.setdefault(food.lower(), {"usda_entry": None, "fdc_id": None})
        if i_usda is not None and i_usda < len(r) and r[i_usda]:
            info["usda_entry"] = r[i_usda]
        if i_fdc is not None and i_fdc < len(r):
            fdc = to_number(r[i_fdc])
            if fdc is not None:
                info["fdc_id"] = int(fdc)
    if not by_meal:
        sys.exit(f"No categories read from {p} (detected separator {delim!r})")
    n_labels = len(all_labels(by_meal))
    n_fdc = sum(1 for v in label_info.values() if v["fdc_id"])
    print(f"Categories: {sum(map(len, by_meal.values()))} rows, {len(by_meal)} meals, {n_labels} distinct foods, "
          f"{n_fdc} with an FDC ID (separator {delim!r})", flush=True)
    return by_meal, label_info


def all_labels(by_meal: dict[str, list[str]]) -> list[str]:
    seen: dict[str, str] = {}
    for foods in by_meal.values():
        for f in foods:
            seen.setdefault(f.lower(), f)
    return sorted(seen.values(), key=str.lower)


def labels_for_meal(meal_id: str, categories: dict[str, list[str]], scope: str) -> list[str]:
    if scope == "per_meal":
        if meal_id in categories:
            return categories[meal_id]
        print(f"  ! {meal_id} has no rows in the categories CSV -> using the global list", flush=True)
    return all_labels(categories)


def food_set_instruction(mode: str, labels: list[str] | None) -> str:
    if mode == "open-ended":
        return OPEN_ENDED_INSTRUCTION
    return CLOSED_SET_INSTRUCTION + "\n" + "\n".join(f"- {l}" for l in labels or [])


def snap_to_labels(foods: list[str], labels: list[str]) -> list[str]:
    """Closed-set: map the model's names onto the allowed labels (exact, case-insensitive, then fuzzy)."""
    lower = {l.lower(): l for l in labels}
    out = []
    for f in foods:
        hit = lower.get(f.strip().lower())
        if hit is None:
            close = difflib.get_close_matches(f.strip().lower(), list(lower), n=1, cutoff=0.6)
            hit = lower[close[0]] if close else f"{f} [not in list]"
        if hit not in out:
            out.append(hit)
    return out


# ------------------------------ Output parsing ------------------------------------

_SPECIAL_TOKENS = re.compile(r"<\|[^<>]*>|<[^<>]*\|>|<eos>|<bos>|<end_of_turn>|<start_of_turn>")


def strip_thinking(text: str) -> str:
    """Drop Gemma 4's thought channel (if any) and leftover special tokens, keep the final answer."""
    if "<channel|>" in text:
        text = text.split("<channel|>")[-1]
    return _SPECIAL_TOKENS.sub("", text).strip()


def extract_json(text: str):
    """Return the last JSON object in the text (prefers ```json blocks). None if nothing parses."""
    text = strip_thinking(text)
    text = re.sub(r",\s*([}\]])", r"\1", text)  # tolerate trailing commas
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    for chunk in list(reversed(blocks)) + [text]:
        obj = _last_json_object(chunk)
        if obj is not None:
            return obj
    return None


def _last_json_object(text: str):
    dec = json.JSONDecoder()
    best = None  # (end, -start, obj)
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            key = (end, -i)
            if best is None or key > best[0]:
                best = (key, obj)
    return best[1] if best else None


def to_number(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", v)
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group()) if m else None
    return None


def _pick(d: dict, *names):
    low = {k.lower(): v for k, v in d.items()}
    for n in names:
        if n in low:
            return low[n]
    return None


def parse_estimates(obj: dict | None, recompute: bool) -> dict:
    """Pull foods, totals and (optional) items out of the model's JSON, tolerating key variations."""
    out = {"foods": [], "energy": None, "carbs": None, "protein": None, "fat": None, "items": []}
    if not isinstance(obj, dict):
        return out
    items = obj.get("items") or []
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            out["items"].append({
                "food": str(_pick(it, "food", "name") or "").strip(),
                "usda_fdc_id": _pick(it, "usda_fdc_id", "fdc_id"),
                "estimated_weight_g": to_number(_pick(it, "estimated_weight_g", "weight_g", "grams")),
                "energy_kcal": to_number(_pick(it, "energy_kcal", "kcal", "calories")),
                "carbohydrates_g": to_number(_pick(it, "carbohydrates_g", "carbs_g", "carbohydrate_g")),
                "protein_g": to_number(_pick(it, "protein_g")),
                "fat_g": to_number(_pick(it, "fat_g", "total_fat_g")),
            })
    foods = _pick(obj, "identified_foods", "foods") or [i["food"] for i in out["items"]]
    out["foods"] = [str(f.get("name", f) if isinstance(f, dict) else f).strip() for f in foods if f]
    out["energy"] = to_number(_pick(obj, "total_energy_kcal", "energy_kcal", "total_kcal", "kcal", "calories"))
    out["carbs"] = to_number(_pick(obj, "carbohydrates_g", "total_carbohydrates_g", "carbs_g"))
    out["protein"] = to_number(_pick(obj, "protein_g", "total_protein_g"))
    out["fat"] = to_number(_pick(obj, "fat_g", "total_fat_g"))

    sums = {
        "energy": "energy_kcal", "carbs": "carbohydrates_g", "protein": "protein_g", "fat": "fat_g",
    }
    for k, item_key in sums.items():
        vals = [i[item_key] for i in out["items"] if i[item_key] is not None]
        if vals and (recompute or out[k] is None):
            out[k] = sum(vals)
    for k in sums:
        if out[k] is not None:
            out[k] = round(out[k], 1)
    return out


def make_record(meal_id, condition, food_set, est) -> dict:
    return {
        "MealID": meal_id,
        "PromptingCondition": condition,
        "FoodSetMode": food_set,
        "IdentifiedFoods": est["foods"],
        "Estimated": {
            "TotalEnergy_kcal": est["energy"],
            "Macronutrients_g": {
                "Carbohydrates": est["carbs"],
                "Protein": est["protein"],
                "Fat": est["fat"],
            },
        },
    }


# ------------------------------- RAG retriever ------------------------------------

class FDCRetriever:
    """Tiny lexical retriever over the USDA FDC descriptions (TF-IDF on words + character n-grams).

    Swap this class for an embedding-based retriever later if you like; only search() is used.
    """

    def __init__(self, index_csv: str):
        import pandas as pd
        from sklearn.feature_extraction.text import TfidfVectorizer

        p = Path(index_csv)
        if not p.is_file():
            sys.exit(f"USDA index not found: {p.resolve()}\n"
                     "Build it first:  python build_fdc_index.py <FDC .zip or unzipped folder> --check-csv food_categories.csv\n"
                     "(or test the other conditions without it: --condition Baseline / --condition CoT)")
        df = pd.read_csv(p).dropna(subset=["description"]).reset_index(drop=True)
        self.df = df
        texts = df["description"].str.lower().tolist()
        self.word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.Xw = self.word_vec.fit_transform(texts)
        self.Xc = self.char_vec.fit_transform(texts)
        print(f"Loaded USDA index with {len(df):,} foods from {p}", flush=True)

    def _scores(self, query: str):
        q = query.lower()
        sw = (self.Xw @ self.word_vec.transform([q]).T).toarray().ravel()
        sc = (self.Xc @ self.char_vec.transform([q]).T).toarray().ravel()
        return 0.5 * sw + 0.5 * sc

    def search(self, queries: list[str], k: int = 5) -> list[dict]:
        import numpy as np

        queries = [q for q in queries if q and q.strip()]
        if not queries:
            return []
        score = np.max(np.vstack([self._scores(q) for q in queries]), axis=0)
        idx = np.argsort(-score)[:k]
        return [self._row(int(i), round(float(score[i]), 3)) for i in idx]

    def get(self, fdc_id: int) -> dict | None:
        """Exact lookup by FDC ID (None if the ID is not in the index)."""
        hits = self.df.index[self.df["fdc_id"] == int(fdc_id)]
        return self._row(int(hits[0]), "lookup") if len(hits) else None

    def _row(self, i: int, score) -> dict:
        r = self.df.iloc[i]
        return {
            "fdc_id": int(r["fdc_id"]),
            "description": r["description"],
            "data_type": r.get("data_type", ""),
            "energy_kcal": _r(r.get("energy_kcal")),
            "carbohydrates_g": _r(r.get("carbohydrates_g")),
            "protein_g": _r(r.get("protein_g")),
            "fat_g": _r(r.get("fat_g")),
            "score": score,
        }


def _r(v):
    try:
        f = float(v)
        return None if f != f else round(f, 1)  # NaN -> None
    except (TypeError, ValueError):
        return None


def format_usda_context(retrieved: dict[str, list[dict]]) -> str:
    fmt = lambda v: "n/a" if v is None else f"{v:g}"
    lines = []
    for food, rows in retrieved.items():
        lines.append(f"Food: {food}")
        if not rows:
            lines.append("  (no match found)")
        for r in rows:
            lines.append(
                f"  [FDC {r['fdc_id']}] {r['description']} | per 100 g: {fmt(r['energy_kcal'])} kcal, "
                f"carbohydrates {fmt(r['carbohydrates_g'])} g, protein {fmt(r['protein_g'])} g, fat {fmt(r['fat_g'])} g"
            )
    return "\n".join(lines)


# -------------------------------- Model wrapper -----------------------------------

def _check_model_dir(d: Path) -> str | None:
    """Return a problem description if d is not a complete model folder, else None."""
    if not d.is_dir():
        return "folder does not exist"
    if not (d / "config.json").is_file():
        files = sorted(p.name for p in d.iterdir())[:10]
        return f"no config.json in it (contains: {files or 'nothing'})"
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        shards = set(json.loads(idx.read_text())["weight_map"].values())
        missing = sorted(s for s in shards if not (d / s).is_file())
        if missing:
            return f"incomplete download, missing weight files: {missing}"
    elif not list(d.glob("*.safetensors")):
        return "no .safetensors weight files in it"
    return None


def resolve_model_path(model: str) -> str:
    """Accept a local folder or a Hugging Face id; fall back to a copy in the Hugging Face cache."""
    import os

    p = Path(model).expanduser()
    looks_like_path = model.startswith(("/", ".", "~")) or p.exists()
    if looks_like_path:
        problem = _check_model_dir(p)
        if problem is None:
            return str(p)
        repo_id = "google/" + p.name   # e.g. gemma-4-31B-it
    else:
        repo_id, problem = model, None

    # look for a copy in the Hugging Face cache (downloads made without --local-dir end up there)
    caches = {Path(os.environ.get("HF_HUB_CACHE", "")),
              Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub",
              Path("~/.cache/huggingface/hub").expanduser()}
    for c in caches:
        snaps = sorted((c / f"models--{repo_id.replace('/', '--')}" / "snapshots").glob("*"))
        for s in reversed(snaps):
            if _check_model_dir(s) is None:
                if looks_like_path:
                    print(f"! {p}: {problem}\n  -> using the cached copy at {s}", flush=True)
                return str(s)

    if not looks_like_path:
        return model   # plain repo id, no local copy: let transformers download it (needs internet)
    sys.exit(
        f"Model not found at {p}: {problem}.\n"
        f"No complete copy of {repo_id} in the Hugging Face cache either.\n"
        "Find where you downloaded it:\n"
        "    ls ~/.cache/huggingface/hub\n"
        "    find ~ -maxdepth 6 -name config.json -path '*gemma-4*' 2>/dev/null\n"
        "then pass that folder:  sbatch --export=ALL,MODEL_DIR=/that/folder run_gemma.sbatch\n"
        f"or download it there (login node):  hf download {repo_id} --local-dir {p}"
    )


class GemmaGenerator:
    def __init__(self, model_path: str, do_sample: bool):
        model_path = resolve_model_path(model_path)
        import torch
        try:
            from transformers import AutoModelForMultimodalLM as AutoModelCls
        except ImportError:  # older transformers
            from transformers import AutoModelForImageTextToText as AutoModelCls
        from transformers import AutoProcessor

        self.torch = torch
        self.do_sample = do_sample
        print(f"Loading {model_path} ...", flush=True)
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelCls.from_pretrained(model_path, dtype="auto", device_map="auto")
        self.model.eval()
        print(f"Model loaded in {time.time() - t0:.0f}s on {self.model.device}", flush=True)

    def __call__(self, messages, max_new_tokens: int, thinking: bool = False) -> str:
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=thinking,
        ).to(self.model.device)
        n_in = inputs["input_ids"].shape[-1]
        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": self.do_sample}
        if self.do_sample:
            gen_kwargs.update(temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        return self.processor.decode(out[0][n_in:], skip_special_tokens=False)


class MockGenerator:
    """Fake model for --dry-run: lets you test paths, CSV parsing, RAG and JSON export without a GPU."""

    def __call__(self, messages, max_new_tokens: int, thinking: bool = False) -> str:
        prompt = messages[-1]["content"][-1]["text"]
        if "usda_query" in prompt:
            return json.dumps({"foods": [
                {"name": "Mashed Potato with gravy", "usda_query": "Potatoes, mashed, home-prepared"},
                {"name": "Pork Tenderloin", "usda_query": "Pork, fresh, loin, tenderloin, cooked, roasted"},
            ]})
        body = {
            "items": [
                {"food": "Mashed Potato with gravy", "usda_fdc_id": None, "estimated_weight_g": 200,
                 "energy_kcal": 230, "carbohydrates_g": 34, "protein_g": 4, "fat_g": 9},
                {"food": "Pork Tenderloin", "usda_fdc_id": None, "estimated_weight_g": 120,
                 "energy_kcal": 172, "carbohydrates_g": 0, "protein_g": 31, "fat_g": 4.3},
            ],
            "identified_foods": ["Mashed Potato with gravy", "Pork Tenderloin"],
            "total_energy_kcal": 402, "carbohydrates_g": 34, "protein_g": 35, "fat_g": 13.3,
        }
        if "step by step" in prompt.lower():
            return "<|channel>thought\n<channel|>Step 1 - Foods: ...\nStep 4 - Totals: ...\n```json\n" + json.dumps(body, indent=2) + "\n```"
        body.pop("items")
        return json.dumps(body)


# --------------------------------- Pipeline ---------------------------------------

def ask(gen, image, prompt: str, max_new_tokens: int, thinking: bool, log: dict, step: str):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        # Gemma 4 works best with the image BEFORE the text
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]},
    ]
    t0 = time.time()
    raw = gen(messages, max_new_tokens, thinking)
    entry = {"step": step, "prompt": prompt, "response": raw}
    parsed = extract_json(raw)
    if parsed is None:  # one repair attempt: ask for the JSON only
        messages += [
            {"role": "assistant", "content": [{"type": "text", "text": strip_thinking(raw)[-6000:]}]},
            {"role": "user", "content": [{"type": "text", "text": RETRY_PROMPT}]},
        ]
        raw2 = gen(messages, 768, False)
        entry["retry_response"] = raw2
        parsed = extract_json(raw2)
    entry["parsed_json"] = parsed
    entry["seconds"] = round(time.time() - t0, 1)
    log["calls"].append(entry)
    return parsed


def run_meal(gen, image_path: Path, meal_id: str, condition: str, food_set: str,
             labels: list[str] | None, retriever: FDCRetriever | None, args,
             label_info: dict | None = None) -> tuple[dict, dict]:
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    food_instr = food_set_instruction(food_set, labels)
    log = {"MealID": meal_id, "image": str(image_path), "PromptingCondition": condition,
           "FoodSetMode": food_set, "calls": []}
    thinking = args.native_thinking and condition != "Baseline"

    if condition == "Baseline":
        parsed = ask(gen, image, build_baseline_prompt(food_instr), MAX_NEW_TOKENS["Baseline"], False, log, "baseline")
    elif condition == "CoT":
        parsed = ask(gen, image, build_cot_prompt(food_instr), MAX_NEW_TOKENS["CoT"], thinking, log, "cot")
    else:  # CoT + RAG: 1) identify foods  2) retrieve USDA entries  3) CoT estimation with the retrieved data
        ident = ask(gen, image, build_rag_identify_prompt(food_instr), MAX_NEW_TOKENS["RAG identify"], False, log, "rag_identify")
        foods = []
        for f in (ident or {}).get("foods", []) or []:
            if isinstance(f, dict) and f.get("name"):
                foods.append((str(f["name"]).strip(), str(f.get("usda_query", "")).strip()))
            elif isinstance(f, str):
                foods.append((f.strip(), ""))
        retrieved = {name: retriever.search([name, q], k=args.top_k) for name, q in foods}
        if food_set == "closed-set" and labels and CLOSED_SET_USDA_LOOKUP and label_info:
            for name in retrieved:
                label = snap_to_labels([name], labels)[0]
                fdc = (label_info.get(label.lower()) or {}).get("fdc_id")
                row = retriever.get(fdc) if fdc else None
                if row:
                    rest = [r for r in retrieved[name] if r["fdc_id"] != row["fdc_id"]]
                    retrieved[name] = [row] + rest[: args.top_k - 1]
        log["retrieved_usda"] = retrieved
        context = format_usda_context(retrieved) if retrieved else "(no foods identified - use your own knowledge)"
        prompt = build_rag_final_prompt(food_instr, [n for n, _ in foods], context)
        parsed = ask(gen, image, prompt, MAX_NEW_TOKENS["CoT + RAG"], thinking, log, "rag_estimate")

    est = parse_estimates(parsed, RECOMPUTE_TOTALS_FROM_ITEMS)
    if food_set == "closed-set" and labels:
        log["foods_as_named_by_model"] = est["foods"]
        est["foods"] = snap_to_labels(est["foods"], labels)
    log["items"] = est["items"]
    log["parse_ok"] = parsed is not None and est["energy"] is not None
    return make_record(meal_id, condition, food_set, est), log


def load_json_list(path: Path) -> list:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []
    return []


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def parse_args():
    ap = argparse.ArgumentParser(description="Estimate foods, energy and macronutrients from meal images with Gemma 4.")
    ap.add_argument("--condition", default=PROMPTING_CONDITION, help='"Baseline", "CoT", "CoT + RAG" or "all"')
    ap.add_argument("--food-set", default=FOOD_SET_MODE, help='"open-ended" or "closed-set"')
    ap.add_argument("--closed-set-scope", default=CLOSED_SET_SCOPE, choices=["global", "per_meal"])
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--image-dir", default=IMAGE_DIR)
    ap.add_argument("--categories-csv", default=CATEGORIES_CSV)
    ap.add_argument("--fdc-index", default=FDC_INDEX)
    ap.add_argument("--top-k", type=int, default=RAG_TOP_K)
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--limit", type=int, default=None, help="only process the first N images")
    ap.add_argument("--native-thinking", action="store_true", default=USE_NATIVE_THINKING)
    ap.add_argument("--sample", action="store_true", default=DO_SAMPLE, help="use sampling instead of greedy decoding")
    ap.add_argument("--no-resume", action="store_true", help="re-run meals that are already in the results file")
    ap.add_argument("--dry-run", action="store_true", help="use a fake model (no GPU needed) to test the pipeline")
    ap.add_argument("--check-model", action="store_true", help="only check that --model points to a complete model, then exit")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.check_model:
        print(f"OK, model folder: {resolve_model_path(args.model)}")
        return
    conditions = normalize_condition(args.condition)
    food_set = normalize_food_set(args.food_set)
    random.seed(SEED)

    images = list_images(args.image_dir)[: args.limit]
    categories, label_info = load_categories(args.categories_csv) if food_set == "closed-set" else ({}, {})
    retriever = FDCRetriever(args.fdc_index) if "CoT + RAG" in conditions else None
    if retriever is not None and label_info:
        ids = {v["fdc_id"] for v in label_info.values() if v["fdc_id"]}
        missing = sorted(i for i in ids if retriever.get(i) is None)
        print(f"USDA index covers {len(ids) - len(missing)}/{len(ids)} FDC IDs from the categories CSV"
              + (f" (missing e.g. {missing[:5]})" if missing else ""), flush=True)

    if args.dry_run:
        gen = MockGenerator()
    else:
        import torch
        torch.manual_seed(SEED)
        gen = GemmaGenerator(args.model, args.sample)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(images)} images | conditions: {conditions} | food set: {food_set}", flush=True)

    combined = []
    for condition in conditions:
        tag = f"{slug(condition)}_{slug(food_set)}"
        res_path, det_path = out_dir / f"results_{tag}.json", out_dir / f"details_{tag}.json"
        resume = RESUME and not args.no_resume
        results = load_json_list(res_path) if resume else []
        details = load_json_list(det_path) if resume else []
        done = {r.get("MealID") for r in results}

        for n, img in enumerate(images, 1):
            meal_id = normalize_meal_id(img.stem)
            if meal_id in done:
                print(f"[{condition}] {n}/{len(images)} {meal_id}: already done, skipping", flush=True)
                continue
            labels = labels_for_meal(meal_id, categories, args.closed_set_scope) if food_set == "closed-set" else None
            t0 = time.time()
            try:
                record, log = run_meal(gen, img, meal_id, condition, food_set, labels, retriever, args, label_info)
            except Exception as e:  # keep going; the failed meal is recorded with nulls
                print(f"  ! error on {meal_id}: {e!r}", flush=True)
                record = make_record(meal_id, condition, food_set,
                                     {"foods": [], "energy": None, "carbs": None, "protein": None, "fat": None})
                log = {"MealID": meal_id, "PromptingCondition": condition, "error": repr(e)}
            results.append(record)
            details.append(log)
            save_json(res_path, results)
            save_json(det_path, details)
            e = record["Estimated"]
            print(f"[{condition}] {n}/{len(images)} {meal_id}: {e['TotalEnergy_kcal']} kcal | "
                  f"C {e['Macronutrients_g']['Carbohydrates']} P {e['Macronutrients_g']['Protein']} "
                  f"F {e['Macronutrients_g']['Fat']} | {record['IdentifiedFoods']} ({time.time() - t0:.0f}s)", flush=True)

        print(f"Saved {res_path}", flush=True)
        combined.extend(results)

    if len(conditions) > 1:
        all_path = out_dir / f"results_all_{slug(food_set)}.json"
        save_json(all_path, combined)
        print(f"Saved {all_path}", flush=True)


if __name__ == "__main__":
    main()
