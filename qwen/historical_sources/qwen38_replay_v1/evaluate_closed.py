import sys
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT = Path.home() / "diabetes-food"
RUN = Path(sys.argv[1]).resolve()
OUTPUT = RUN / "evaluation_exact_v1"

reference_path = PROJECT / "data/Images GT.xlsx"
config_path = RUN / "run_config.json"
config = json.loads(config_path.read_text(encoding="utf-8"))

assert config["task"] == "closed_set_recognition"
categories = config["categories"]
allowed = set(categories)
assert len(categories) == len(allowed), "Doppelte Kategorien!"

gt = pd.read_excel(reference_path, sheet_name="Ground truths")
assert gt[["Meal_ID", "Food"]].notna().all().all()

gt["Meal_ID"] = gt["Meal_ID"].str.strip().str.upper()
gt["Food"] = gt["Food"].str.strip()

assert set(gt["Food"]) <= allowed, "Referenzkategorie fehlt in der Liste."

expected_ids = set(gt["Meal_ID"])
files = sorted(RUN.glob("MEAL*.json"))
records = {}
source_hashes = {}

for path in files:
    record = json.loads(path.read_text(encoding="utf-8"))
    meal_id = record["meal_id"].strip().upper()

    assert meal_id not in records, f"Doppelte Antwort: {meal_id}"
    assert path.stem == meal_id, f"Dateiname passt nicht: {path.name}"

    records[meal_id] = record
    source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

assert set(records) == expected_ids, "Antworten und Referenzen passen nicht zusammen."

rows = []

for meal_id, group in gt.groupby("Meal_ID", sort=True):
    expected_list = group["Food"].tolist()
    assert len(expected_list) == len(set(expected_list)), (
        f"{meal_id}: Doppelte Referenzkategorie – bitte prüfen."
    )

    record = records[meal_id]
    parsed = record.get("parsed_answer")

    # Bei unlesbaren Antworten abbrechen statt sie stillschweigend auszulassen.
    assert record.get("schema_valid") is True, (
        f"{meal_id}: Antwortschema ungültig."
    )
    assert isinstance(parsed, dict) and set(parsed) == {"foods"}
    predictions = parsed["foods"]
    assert isinstance(predictions, list)
    assert all(isinstance(p, str) for p in predictions)
    assert record.get("token_limit_reached") is False, (
        f"{meal_id}: Antwort möglicherweise abgeschnitten."
    )

    expected = Counter(expected_list)
    predicted = Counter(predictions)

    # Exakter Vergleich; die Reihenfolge spielt keine Rolle.
    correct = list((expected & predicted).elements())
    missing = list((expected - predicted).elements())
    wrong = list((predicted - expected).elements())

    unknown = [p for p in predictions if p not in allowed]
    duplicates = [p for p, count in predicted.items() if count > 1]

    tp = len(correct)
    fp = len(wrong)
    fn = len(missing)

    rows.append({
        "Meal_ID": meal_id,
        "Bilddatei": record["image"],
        "Referenz": " | ".join(expected_list),
        "Vorhersage": " | ".join(predictions),
        "Richtig": " | ".join(correct),
        "Fehlend": " | ".join(missing),
        "Falsch_vorhergesagt": " | ".join(wrong),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Vollstaendig_richtig": fp == 0 and fn == 0,
        "Kategorienauswahl_gueltig": not unknown and not duplicates,
        "Unbekannte_Kategorien": " | ".join(unknown),
        "Doppelte_Kategorien": " | ".join(duplicates),
        "Direkt_formatkonform": bool(record["strict_format_valid"]),
        "JSON_Status": record["json_status"],
        "Originalantwort": record["raw_answer"],
    })

table = pd.DataFrame(rows)

tp = int(table["TP"].sum())
fp = int(table["FP"].sum())
fn = int(table["FN"].sum())

precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

summary = {
    "model": config["model"],
    "task": "closed_set_recognition",
    "condition": config["condition"],
    "evaluation": "Exact category matching v1",
    "rules": [
        "Kategorienamen muessen exakt mit der Referenz uebereinstimmen.",
        "Die Reihenfolge der Lebensmittel wird ignoriert.",
        "Keine Synonymkorrekturen oder manuellen Umbenennungen.",
        "Doppelte und unbekannte Vorhersagen werden nicht entfernt.",
        "Zusaetzliche Nennungen zaehlen als False Positives.",
    ],
    "images": len(table),
    "reference_items": tp + fn,
    "predicted_items": tp + fp,
    "true_positives": tp,
    "false_positives": fp,
    "false_negatives": fn,
    "micro_precision": precision,
    "micro_recall": recall,
    "micro_f1": f1,
    "fully_correct_meals": int(table["Vollstaendig_richtig"].sum()),
    "fully_correct_meals_fraction": float(
        table["Vollstaendig_richtig"].mean()
    ),
    "valid_category_selections": int(
        table["Kategorienauswahl_gueltig"].sum()
    ),
    "direct_format_valid": int(table["Direkt_formatkonform"].sum()),
    "json_status_counts": table["JSON_Status"].value_counts().to_dict(),
    "categories": categories,
    "reference_sha256": hashlib.sha256(
        reference_path.read_bytes()
    ).hexdigest(),
    "run_config_sha256": hashlib.sha256(
        config_path.read_bytes()
    ).hexdigest(),
    "prediction_sha256": source_hashes,
}

OUTPUT.mkdir(exist_ok=True)

table.to_csv(
    OUTPUT / "vergleich_closed.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)

(OUTPUT / "kennzahlen_closed.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("Ausgewertete Bilder:", len(table))
print("Referenzlebensmittel:", tp + fn)
print("Vorhergesagte Lebensmittel:", tp + fp)
print("Richtig:", tp)
print("Falsch vorhergesagt:", fp)
print("Fehlend/nicht richtig erkannt:", fn)
print(f"Precision: {precision:.1%}")
print(f"Recall: {recall:.1%}")
print(f"F1: {f1:.1%}")
print(
    "Vollständig richtige Mahlzeiten:",
    f"{summary['fully_correct_meals']}/{len(table)}",
)
print("Gespeichert:", OUTPUT)