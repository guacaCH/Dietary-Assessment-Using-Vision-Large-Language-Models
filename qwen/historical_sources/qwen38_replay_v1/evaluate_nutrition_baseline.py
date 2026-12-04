import sys
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

project = Path.home() / "diabetes-food"
run = Path(sys.argv[1]).resolve()
reference_file = project / "data/Images GT.xlsx"
usda_file = project / "data/FDC_USDA_subset.csv"
output = run / "evaluation_nutrition_v1"

nutrients = {
    "energy_kcal": ("Energy (kcal)", "kcal"),
    "carbohydrates_g": ("Carbohydrates (g)", "g"),
    "protein_g": ("Protein (g)", "g"),
    "fat_g": ("Fat (g)", "g"),
}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Referenzen einlesen und prüfen
reference = pd.read_excel(reference_file, sheet_name="Ground truths")
reference["Meal_ID"] = reference["Meal_ID"].astype(str).str.strip().str.upper()
reference["Food"] = reference["Food"].astype(str).str.strip()

for column in ["Weight (g)", "FDC ID"] + [
    value[0] for value in nutrients.values()
]:
    reference[column] = pd.to_numeric(reference[column], errors="raise")
    if not reference[column].map(
        lambda value: math.isfinite(value) and value >= 0
    ).all():
        raise ValueError(f"Ungültige Referenzwerte in: {column}")

# Dokumentierte Korrektur anhand des mitgelieferten USDA-Eintrags
usda = pd.read_csv(usda_file, sep=None, engine="python")
fdc_ids = pd.to_numeric(usda["fdcid"], errors="coerce")
source = usda.loc[fdc_ids.eq(2706437)]

if len(source) != 1:
    raise ValueError("USDA-Eintrag 2706437 fehlt oder ist mehrfach vorhanden.")

carbs_per_100g = float(source.iloc[0]["Carbohydrate, by difference"])
if not math.isclose(carbs_per_100g, 6.54):
    raise ValueError("USDA-Wert hat sich geändert. Bitte erneut prüfen.")

mask = (
    reference["Meal_ID"].eq("MEAL13")
    & reference["Food"].eq("Chicken Curry")
    & reference["FDC ID"].eq(2706437)
)
if mask.sum() != 1:
    raise ValueError("Chicken-Curry-Referenz für MEAL13 nicht eindeutig.")

index = reference.index[mask][0]
original = float(reference.at[index, "Carbohydrates (g)"])
weight = float(reference.at[index, "Weight (g)"])
corrected = weight * carbs_per_100g / 100

reference.at[index, "Carbohydrates (g)"] = corrected

correction = {
    "meal_id": "MEAL13",
    "food": "Chicken Curry",
    "fdc_id": 2706437,
    "field": "Carbohydrates (g)",
    "original_portion_value": original,
    "corrected_portion_value": corrected,
    "weight_g": weight,
    "source_carbohydrates_per_100g": carbs_per_100g,
    "source": usda_file.name,
    "reason": "Calculations contains 654 instead of 6.54 g per 100 g.",
    "original_excel_modified": False,
}

# Lebensmittelwerte je Mahlzeit zusammenzählen
columns = [value[0] for value in nutrients.values()]
totals = reference.groupby("Meal_ID")[columns].sum()

expected = {f"MEAL{i:02d}" for i in range(20)}
if set(totals.index) != expected:
    raise ValueError("Referenz enthält nicht genau MEAL00 bis MEAL19.")

files = sorted(run.glob("MEAL*.json"))
if len(files) != 20:
    raise ValueError(f"Erwartet: 20 Ergebnisdateien. Gefunden: {len(files)}")

rows = []
seen = set()
strict_count = 0

for path in files:
    result = json.loads(path.read_text(encoding="utf-8"))
    meal = str(result["meal_id"]).strip().upper()

    if meal not in expected or meal in seen:
        raise ValueError(f"Unbekannte oder doppelte Meal-ID: {meal}")
    seen.add(meal)

    answer = result.get("parsed_answer")
    if not result.get("schema_valid") or not isinstance(answer, dict):
        raise ValueError(f"{meal}: Antwort nicht schema-gültig.")
    if result.get("token_limit_reached"):
        raise ValueError(f"{meal}: Tokenlimit erreicht. Antwort prüfen.")
    if set(answer) != set(nutrients):
        raise ValueError(f"{meal}: Unerwartete Nährwertfelder.")

    strict_count += bool(result.get("strict_format_valid", False))

    for key, (column, unit) in nutrients.items():
        prediction = answer[key]
        if (
            type(prediction) not in (int, float)
            or not math.isfinite(prediction)
            or prediction < 0
        ):
            raise ValueError(f"{meal}: Ungültiger Wert für {key}")

        target = float(totals.at[meal, column])
        signed_error = prediction - target
        absolute_error = abs(signed_error)

        rows.append({
            "Meal_ID": meal,
            "Nutrient": key,
            "Unit": unit,
            "Reference": target,
            "Prediction": prediction,
            "Signed_error": signed_error,
            "Absolute_error": absolute_error,
            "Absolute_percentage_error": (
                100 * absolute_error / target if target != 0 else None
            ),
            "MAPE_eligible": target != 0,
            "Reference_corrected": (
                meal == "MEAL13" and key == "carbohydrates_g"
            ),
        })

if seen != expected:
    raise ValueError("Es fehlen Mahlzeiten.")

comparison = pd.DataFrame(rows)
metrics = {}

for key, (_, unit) in nutrients.items():
    subset = comparison.loc[comparison["Nutrient"].eq(key)]
    eligible = subset.loc[subset["MAPE_eligible"]]

    metrics[key] = {
        "unit": unit,
        "n_mae": len(subset),
        "mae": float(subset["Absolute_error"].mean()),
        "n_mape": len(eligible),
        "mape_percent": (
            float(eligible["Absolute_percentage_error"].mean())
            if len(eligible) else None
        ),
        "mape_excluded_zero_reference": subset.loc[
            ~subset["MAPE_eligible"], "Meal_ID"
        ].tolist(),
    }

summary = {
    "run": run.name,
    "evaluated_meals": len(seen),
    "strict_json_answers": strict_count,
    "usable_answers": len(seen),
    "reference_policy": "Supplied reference with documented MEAL13 correction.",
    "mape_policy": "Zero-reference cases excluded from MAPE, retained in MAE.",
    "correction": correction,
    "metrics": metrics,
    "input_sha256": {
        reference_file.name: sha256(reference_file),
        usda_file.name: sha256(usda_file),
        **{path.name: sha256(path) for path in files},
    },
    "evaluation_script_sha256": sha256(Path(__file__)),
}

# Erst speichern, wenn sämtliche Prüfungen erfolgreich waren
output.mkdir(parents=True, exist_ok=True)
comparison.to_csv(
    output / "comparison_nutrition.csv",
    index=False,
    sep=";",
    decimal=",",
    encoding="utf-8-sig",
)
totals.to_csv(
    output / "reference_totals_corrected.csv",
    sep=";",
    decimal=",",
    encoding="utf-8-sig",
)
(output / "metrics_nutrition.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
    encoding="utf-8",
)

print(f"Ausgewertete Mahlzeiten: {len(seen)}")
print(f"MEAL13 Curry: {original:.4f} -> {corrected:.4f} g Kohlenhydrate")
print("Original-Excel unverändert.")
print(f"Direkt formatkonforme Antworten: {strict_count}/20")
print()

for key, values in metrics.items():
    mape = values["mape_percent"]
    mape_text = f"{mape:.2f} %" if mape is not None else "nicht berechenbar"
    print(
        f"{key}: MAE = {values['mae']:.2f} {values['unit']} "
        f"| MAPE = {mape_text} "
        f"| n = {values['n_mae']}/{values['n_mape']}"
    )

print(f"\nGespeichert: {output}")
