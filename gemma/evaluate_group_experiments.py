#!/usr/bin/env python3
"""
Score the Gemma answers in the teammate's format (../example_results). No GPU needed: run it on the login node
or locally after copying results/ back.

    03_Nutrition_Image/*, 04_Nutrition_Text/*  -> vergleich.csv, kennzahlen.json (MAE, MAPE, mean signed error),
                                                  _details/error_analysis.json
    01_Recognition_Open/*, 02_Recognition_Closed/*  -> vergleich.csv in the teammate's open-set format, pre-filled
        with suggestions (open: Qwen judgments / same name; closed: exact category match). Check Richtig / Zu_allgemein per meal by hand (counts of reference items), remove
        "[ungeprueft]" from Bewertungsnotizen, save, and re-run: kennzahlen.json is recomputed from your values and
        your edits are kept. See BEWERTUNG_LESEN.txt in the folder.

    python evaluate_group_experiments.py                                   # results/Gemma-4-31B-it
    python evaluate_group_experiments.py --results results/dry_run/Gemma-4-31B-it
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path

from group_common import (
    ALL_CONDITIONS, ALL_TRIALS, COT_CONDITIONS, FIELDS, HERE, QWEN_OPEN_JUDGMENTS, UNITS, GT_XLSX, QUESTIONS_XLSX, load_categories,
    load_json, load_references, parse_answer, save_json, sha256_file, sha256_text, write_csv,
)

MODEL_COLUMN = "Gemma_Lebensmittel"   # teammate: Qwen_Lebensmittel



def _rel(path: Path) -> str:
    """Path relative to this folder (no user name / home directory in the written files)."""
    try:
        return str(path.resolve().relative_to(HERE))
    except ValueError:
        return path.name

def mean(values):
    return sum(values) / len(values) if values else None


def load_answers(dest: Path, trial) -> dict[str, tuple[Path, dict]]:
    out = {}
    for p in sorted((dest / "antworten").glob("*.json")):
        rec = load_json(p)
        if rec["case_id"] != p.stem or rec["task"] != trial.task or rec["condition"] != trial.condition:
            raise ValueError(f"Answer identity mismatch: {p}")
        answer, status, valid = parse_answer(trial.task, trial.condition, rec["raw_answer"])
        if (answer, status, valid) != (rec["parsed_answer"], rec["json_status"], rec["schema_valid"]):
            raise ValueError(f"Saved parser result inconsistent: {p}")
        out[p.stem] = (p, rec)
    return out


def write_quelle(dest: Path, status: str) -> None:
    cfg_file = dest / "_details" / "run_config.json"
    cfg = load_json(cfg_file) if cfg_file.is_file() else {}
    stand = (f"{'CoT + RAG' if cfg.get('retrieval_used') else 'CoT-Ablation'} ({cfg.get('experiment_version')}), "
             f"Strategie {cfg.get('cot_strategy')}, Prompts aus data/cot_strategies.md" if cfg.get("cot_strategy") else
             f"Gemeinsam abgestimmter CoT ({cfg.get('experiment_version', '?')}), gleiche Prompts wie Qwen")
    (dest / "QUELLE.txt").write_text(
        f"Job: {cfg.get('job_id', '?')}\n"
        f"Modell: {cfg.get('model', '?')}\n"
        f"Stand: {stand}\n"
        f"Bewertung: {status}\n"
        f"Quelle: {_rel(dest)}\n", encoding="utf-8")


# ------------------------------------ Nutrition ------------------------------------------

def evaluate_nutrition(dest: Path, trial, refs: dict) -> dict:
    references = refs[trial.task]
    answers = load_answers(dest, trial)
    unexpected = set(answers) - set(references)
    if unexpected:
        raise ValueError(f"Unexpected answer IDs in {dest}: {sorted(unexpected)}")
    rows, excluded, hashes = [], [], {}
    errors = {k: [] for k in FIELDS}
    apes = {k: [] for k in FIELDS}
    signed = {k: [] for k in FIELDS}
    zeros = {k: [] for k in FIELDS}
    valid_count = strict_count = 0
    for cid, target in references.items():
        path, rec = answers.get(cid, (None, None))
        valid, reason, answer = False, "missing_answer", None
        if rec:
            hashes[path.name] = sha256_file(path)
            answer = rec["parsed_answer"]
            valid = rec["schema_valid"] and not rec["token_limit_reached"]
            reason = "" if valid else ("token_limit_reached" if rec["token_limit_reached"] else "invalid_schema_or_json")
            strict_count += bool(rec["strict_format_valid"])
        row = {"ID": cid, "Auswertbar": valid, "Problem": reason,
               "Direkt_JSON": rec["strict_format_valid"] if rec else False,
               "Originalantwort": rec["raw_answer"] if rec else ""}
        if valid:
            valid_count += 1
        else:
            excluded.append({"id": cid, "reason": reason})
        for key in FIELDS:
            ref = target[key]
            pred = answer[key] if valid else None
            err = pred - ref if valid else None
            absolute = abs(err) if valid else None
            ape = 100 * absolute / ref if valid and ref != 0 else None
            row.update({key + "_Referenz": ref, key + "_Schaetzung": pred, key + "_Fehler_mit_Vorzeichen": err,
                        key + "_Absoluter_Fehler": absolute, key + "_Prozentfehler": ape})
            if valid:
                errors[key].append(absolute)
                signed[key].append(err)
                if ref != 0:
                    apes[key].append(ape)
                else:
                    zeros[key].append(cid)
        rows.append(row)

    expected = len(references)
    metrics = {key: {"unit": UNITS[key], "mae": mean(errors[key]), "mape_percent": mean(apes[key]),
                     "mean_signed_error": mean(signed[key]), "n_mae": len(errors[key]), "n_mape": len(apes[key]),
                     "zero_reference_ids_excluded_from_mape": zeros[key]} for key in FIELDS}
    summary = {
        "model": (load_json(dest / "_details" / "run_config.json").get("model")
                  if (dest / "_details" / "run_config.json").is_file() else None),
        "task": trial.task, "condition": trial.condition, "expected_cases": expected,
        "saved_answers": len(answers), "valid_cases": valid_count, "complete": valid_count == expected,
        "strict_json_answers": strict_count, "format_requirement_met": strict_count == expected,
        "coverage": valid_count / expected, "excluded_cases": excluded, "metrics": metrics,
        "reference_policy": "Supplied references, with documented MEAL13 correction for images. Text references unchanged.",
        "zero_policy": "Zero references excluded only from MAPE, included in MAE.",
        "metric_policy": "Invalid/truncated/missing answers excluded explicitly. If any are excluded, metrics are "
                         "partial and not a full-set comparison.",
        "prediction_sha256": hashes,
        "reference_sha256": sha256_file(GT_XLSX if trial.task == "image" else QUESTIONS_XLSX),
    }
    if trial.task == "image":
        summary["correction"] = refs["image_correction"]
    write_csv(dest / "vergleich.csv", rows)
    save_json(dest / "kennzahlen.json", summary)
    ok_rows = [r for r in rows if r["Auswertbar"]]
    save_json(dest / "_details" / "error_analysis.json", {
        "positive_signed_error_means": "overestimation",
        "largest_absolute_errors": {key: [
            {"id": r["ID"], "reference": r[key + "_Referenz"], "prediction": r[key + "_Schaetzung"],
             "absolute_error": r[key + "_Absoluter_Fehler"]}
            for r in sorted(ok_rows, key=lambda r: r[key + "_Absoluter_Fehler"], reverse=True)[:5]] for key in FIELDS}})
    write_quelle(dest, "Automatisch ausgewertet")
    return summary


# ------------------------------------ Recognition ----------------------------------------

def exact_recognition(dest: Path, trial, refs: dict, categories: list[str]) -> tuple[dict, list[dict], dict]:
    """Exact-label scoring (teammate's rules). Invalid/missing/truncated answers count as empty predictions."""
    answers = load_answers(dest, trial)
    rows, preds = [], {}
    tp = fp = fn = exact = valid_count = strict_count = 0
    excluded, hashes = [], {}
    for cid, truth in refs["recognition"].items():
        path, rec = answers.get(cid, (None, None))
        status, valid, pred = "missing", False, []
        if rec:
            hashes[cid] = sha256_file(path)
            status = rec["json_status"]
            valid = rec["schema_valid"] and not rec["token_limit_reached"]
            strict_count += status == "direct_json" and valid
            if valid:
                pred = [x.strip() for x in rec["parsed_answer"]["foods"]]
        selection_valid = valid and (trial.task == "open" or (all(x in categories for x in pred)
                                                               and len(pred) == len(set(pred))))
        valid_count += selection_valid
        if not selection_valid:
            excluded.append(cid)
        preds[cid] = pred if selection_valid else []
        actual, reference = Counter(preds[cid]), Counter(truth)
        hits = sum((actual & reference).values())
        false, miss = sum(actual.values()) - hits, sum(reference.values()) - hits
        tp, fp, fn = tp + hits, fp + false, fn + miss
        complete = selection_valid and actual == reference
        exact += complete
        rows.append({"Meal_ID": cid, "Referenz_Lebensmittel": " | ".join(truth), MODEL_COLUMN: " | ".join(pred),
                     "Auswertbar": selection_valid, "JSON_Status": status,
                     "Direkt_JSON": status == "direct_json" and valid, "Exakte_TP": hits, "Exakte_FP": false,
                     "Exakte_FN": miss, "Exakt_vollstaendig": complete,
                     "Originalantwort": rec["raw_answer"] if rec else ""})
    n = len(refs["recognition"])
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    summary = {
        "task": trial.task, "condition": trial.condition, "expected_cases": n, "valid_cases": valid_count,
        "strict_json_answers": strict_count, "complete": valid_count == n, "excluded_or_invalid_ids": excluded,
        "reference_foods": sum(map(len, refs["recognition"].values())),
        "exact_label_metrics": {"true_positive": tp, "false_positive": fp, "false_negative": fn, "precision": p,
                                "recall": r, "f1": f1, "fully_correct_meals": exact, "meal_accuracy": exact / n},
        # flat keys as in the teammate's baseline kennzahlen.json
        "micro_precision": p, "micro_recall": r, "micro_f1": f1,
        "fully_correct_meals": exact, "fully_correct_meals_fraction": exact / n,
        "invalid_policy": "Missing, truncated or invalid selections are counted as empty predictions (all "
                          "reference items missed). Format and selection coverage reported separately.",
        "prediction_sha256": hashes,
    }
    return summary, rows, preds


def _norm(s: str) -> str:
    s = re.sub(r"\(.*?\)", " ", s.lower()).replace("doughnut", "donut")
    words = [re.sub(r"(es|s)$", "", w) if len(w) > 3 else w for w in re.findall(r"[a-z]+", s)]
    return " ".join(words)


def qwen_suggestions() -> dict[tuple[str, str], dict]:
    """(meal, normalised prediction) -> the teammate's human judgment of the same prediction for the same meal."""
    if not QWEN_OPEN_JUDGMENTS.is_file():
        return {}
    out = {}
    for j in load_json(QWEN_OPEN_JUDGMENTS)["judgments"]:
        out.setdefault((j["meal_id"], _norm(j["prediction"])), j)
    return out


OPEN_HEADER = ["Meal_ID", "Referenz_Lebensmittel", MODEL_COLUMN, "Anzahl_Referenz", "Anzahl_Vorhersagen", "Richtig",
               "Zu_allgemein", "Falsch_oder_nicht_erkannt", "TP", "FP", "FN", "Vollstaendig_richtig",
               "Direkt_formatkonform", "JSON_Status", "Bewertungsnotizen", "Originalantwort"]
UNCHECKED = "[ungeprueft]"   # removed by the reviewer once a meal has been checked


def suggest_meal(cid: str, truth: list[str], pred: list[str], suggestions: dict) -> tuple[int, int, str]:
    """Pre-filled counts per reference (Richtig, Zu_allgemein) and a note listing every prediction's suggestion."""
    correct, general, notes = set(), set(), []
    for food in pred:
        s = suggestions.get((cid, _norm(food)))
        same = [t for t in truth if _norm(t) == _norm(food)]
        if s and s["reference"] in truth and s["verdict"] in ("richtig", "zu allgemein"):
            ref, verdict, src = s["reference"], s["verdict"], f"wie {s['source'].split(' (')[0]}"
        elif s:
            ref, verdict, src = None, "falsch", f"wie {s['source'].split(' (')[0]}"
        elif same:
            ref, verdict, src = same[0], "richtig", "gleicher Name"
        else:
            notes.append(f"{food} = ?")
            continue
        if verdict == "richtig" and ref not in correct:
            correct.add(ref)
        elif verdict == "zu allgemein" and ref not in correct:
            general.add(ref)
        elif verdict == "richtig":
            verdict = "Duplikat"
        notes.append(f"{food} = {ref} ({verdict}, {src})" if ref else f"{food} = falsch ({src})")
    general -= correct
    return len(correct), len(general), f"{UNCHECKED} " + "; ".join(notes)


def suggest_closed(cid: str, truth: list[str], pred: list[str], valid_selection: bool) -> tuple[int, int, str]:
    """Closed set: exact category matches are 'richtig'; a chosen category whose words are a strict subset of a
    missed reference (e.g. 'Mashed Potato' for 'Mashed Potato with gravy') is suggested as 'zu allgemein'."""
    if not valid_selection:
        return 0, 0, f"{UNCHECKED} ungueltige Auswahl (unbekannte/doppelte Kategorie oder kein JSON) - zaehlt als leer"
    left = list(truth)
    exact = []
    for food in pred:
        hit = food in left
        if hit:
            left.remove(food)
        exact.append(hit)
    notes, general = [], 0
    for food, hit in zip(pred, exact):
        if hit:
            notes.append(f"{food} (richtig, exakt)")
            continue
        words = set(_norm(food).split())
        broader = [t for t in left if words and words < set(_norm(t).split())]
        if broader:
            left.remove(broader[0])
            general += 1
            notes.append(f"{food} = {broader[0]} (zu allgemein)")
        else:
            notes.append(f"{food} (falsch)")
    correct = sum(exact)
    return correct, general, f"{UNCHECKED} " + "; ".join(notes)


def read_review(path: Path) -> dict[str, dict]:
    """vergleich.csv as edited by hand (Excel may save it as UTF-8, cp1252, ';' or ',')."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    delim = ";" if text.splitlines()[0].count(";") >= text.splitlines()[0].count(",") else ","
    rows = list(csv.DictReader(io.StringIO(text), delimiter=delim))
    if not rows or "Richtig" not in rows[0] or "Zu_allgemein" not in rows[0]:
        return {}   # older / exact-only file: start a fresh review
    return {r["Meal_ID"].strip(): r for r in rows if r.get("Meal_ID")}


def _count(row: dict, col: str, cid: str) -> int:
    v = str(row.get(col, "")).strip().replace(",", ".")
    try:
        n = float(v) if v else 0.0
    except ValueError:
        raise SystemExit(f"vergleich.csv {cid}: '{col}' must be a number, got '{v}'")
    if n < 0 or n != int(n):
        raise SystemExit(f"vergleich.csv {cid}: '{col}' must be a whole number >= 0, got '{v}'")
    return int(n)


def reviewed_elsewhere(dest: Path, trial) -> dict[tuple[str, str], tuple[int, int, str]]:
    """Already checked judgments of the SAME task in the other condition folders: (meal, prediction) ->
    (Richtig, Zu_allgemein, condition). An identical prediction for the same image gets the same verdict, so the
    CoT-ablation folders only need checking where the model answered differently."""
    out = {}
    for other in sorted(dest.parent.iterdir()):
        f = other / "vergleich.csv"
        if other == dest or not f.is_file():
            continue
        for cid, row in read_review(f).items():
            note = row.get("Bewertungsnotizen", "").strip()
            pred = row.get(MODEL_COLUMN, "").strip()
            if pred and not note.startswith(UNCHECKED):
                out.setdefault((cid, pred), (_count(row, "Richtig", cid), _count(row, "Zu_allgemein", cid),
                                             other.name))
    return out


def evaluate_recognition(dest: Path, trial, refs: dict, categories: list[str]) -> tuple[dict, bool]:
    """Open and closed set: vergleich.csv in the teammate's open-set format (01_Recognition_Open/baseline).
    Richtig / Zu_allgemein are counts of reference items and are the values to check by hand; everything else is
    derived from them. On a re-run the manual values are kept (unless the model answer of that meal changed) and
    kennzahlen.json is recomputed. The automatic exact-match scoring is kept under _details/."""
    exact_summary, exact_rows, preds = exact_recognition(dest, trial, refs, categories)
    if trial.task == "open":
        exact_summary.update({
            "semantic_evaluation_status": "diagnostic_only",
            "interpretation": "DIAGNOSTIC ONLY: exact strings undercount valid synonyms. Do not compare with the "
                              "manually scored open-set F1.",
        })
        pre = dest / "_details" / "vor_semantischer_auswertung"
    else:
        exact_summary.update({"evaluation": "Exact category matching v1", "categories": categories,
                              "interpretation": "Exact allowed-category matching; full 20-meal denominator."})
        pre = dest / "_details" / "evaluation_exact_v1"
    write_csv(pre / "vergleich.csv", exact_rows)
    save_json(pre / "kennzahlen.json", exact_summary)

    path = dest / "vergleich.csv"
    review = read_review(path) if path.is_file() else {}
    answers = load_answers(dest, trial)
    suggestions = qwen_suggestions()
    elsewhere = reviewed_elsewhere(dest, trial) if trial.condition in COT_CONDITIONS else {}
    rows, tot, full_ids, unchecked, status_counts, reset = [], Counter(), [], [], Counter(), []
    mismatches = []   # manual Richtig + Zu_allgemein + Falsch_oder_nicht_erkannt that do not add up
    for cid, truth in refs["recognition"].items():
        rec = answers.get(cid, (None, None))[1]
        pred = preds[cid]
        n_ref, n_pred = len(truth), len(pred)
        old = review.get(cid)
        if old is not None and old.get(MODEL_COLUMN, "").strip() == " | ".join(pred):
            correct, general = _count(old, "Richtig", cid), _count(old, "Zu_allgemein", cid)
            note = old.get("Bewertungsnotizen", "").strip()
            # Falsch_oder_nicht_erkannt is also edited by hand: it must agree with the other two columns.
            # (Left empty, it is simply recomputed.)
            if str(old.get("Falsch_oder_nicht_erkannt", "")).strip():
                wrong = _count(old, "Falsch_oder_nicht_erkannt", cid)
                if correct + general + wrong != n_ref:
                    mismatches.append(f"{cid}: Richtig {correct} + Zu_allgemein {general} + "
                                      f"Falsch_oder_nicht_erkannt {wrong} = {correct + general + wrong}, "
                                      f"but Anzahl_Referenz = {n_ref}")
        else:
            if old is not None:
                reset.append(cid)
            same = elsewhere.get((cid, " | ".join(pred)))
            if trial.condition in COT_CONDITIONS and not pred:
                correct, general = 0, 0
                note = "keine gueltige Antwort / leere Auswahl - zaehlt als leer (automatisch, nichts zu pruefen)"
            elif same:
                correct, general = same[0], same[1]
                note = f"uebernommen aus {same[2]} (identische Vorhersage, dort manuell geprueft)"
            elif trial.task == "open":
                correct, general, note = suggest_meal(cid, truth, pred, suggestions)
            else:
                correct, general, note = suggest_closed(cid, truth, pred, cid not in exact_summary["excluded_or_invalid_ids"])
        if correct > min(n_ref, n_pred) or correct + general > n_ref:
            raise SystemExit(f"vergleich.csv {cid}: Richtig={correct}, Zu_allgemein={general} is impossible with "
                             f"{n_ref} reference items and {n_pred} predictions (Richtig + Zu_allgemein <= "
                             f"Anzahl_Referenz, Richtig <= Anzahl_Vorhersagen)")
        tp, fp, fn = correct, n_pred - correct, n_ref - correct
        full = fp == 0 and fn == 0
        if full:
            full_ids.append(cid)
        if note.startswith(UNCHECKED):
            unchecked.append(cid)
        direct = bool(rec and rec["strict_format_valid"])
        status_counts[rec["json_status"] if rec else "missing"] += 1
        tot.update(ref=n_ref, pred=n_pred, tp=tp, fp=fp, fn=fn, general=general, wrong=n_ref - correct - general,
                   direct=int(direct))
        rows.append({"Meal_ID": cid, "Referenz_Lebensmittel": " | ".join(truth), MODEL_COLUMN: " | ".join(pred),
                     "Anzahl_Referenz": n_ref, "Anzahl_Vorhersagen": n_pred, "Richtig": correct,
                     "Zu_allgemein": general, "Falsch_oder_nicht_erkannt": n_ref - correct - general,
                     "TP": tp, "FP": fp, "FN": fn, "Vollstaendig_richtig": full, "Direkt_formatkonform": direct,
                     "JSON_Status": rec["json_status"] if rec else "missing", "Bewertungsnotizen": note,
                     "Originalantwort": rec["raw_answer"] if rec else ""})
    if mismatches:
        raise SystemExit(f"\n{path}\nRichtig + Zu_allgemein + Falsch_oder_nicht_erkannt must equal Anzahl_Referenz "
                         f"(nothing was written for this folder):\n  " + "\n  ".join(mismatches)
                         + "\nFix these rows (or empty Falsch_oder_nicht_erkannt to let it be recomputed) and re-run.")
    write_csv(path, rows, OPEN_HEADER)

    tp, fp, fn = tot["tp"], tot["fp"], tot["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    n = len(rows)
    cfg_file = dest / "_details" / "run_config.json"
    reviewed = not unchecked
    summary = {
        "model": load_json(cfg_file).get("model") if cfg_file.is_file() else None,
        "condition": trial.condition,
        "task": "open_set_recognition" if trial.task == "open" else "closed_set_recognition",
        "policy": ("Kategorieebene v1, gleiche Regeln wie Qwen-Auswertung (manuelle Pruefung in vergleich.csv)"
                   if trial.task == "open" else "Exakter Kategorienabgleich als Vorschlag, manuell geprueft in "
                   "vergleich.csv; ungueltige Auswahl zaehlt als leere Vorhersage"),
        "exact_label_metrics": exact_summary["exact_label_metrics"],
        "status": "Auswertung durchgefuehrt (alle Mahlzeiten geprueft)" if reviewed else
                  f"VORLAEUFIG: {len(unchecked)} Mahlzeiten noch nicht geprueft ({UNCHECKED} in Bewertungsnotizen)",
        "semantic_evaluation_status": "completed" if reviewed else "pending_human_review",
        "unchecked_meal_ids": unchecked,
        "images": n,
        "reference_items": tot["ref"],
        "predicted_items": tot["pred"],
        "correct": tp,
        "too_general": tot["general"],
        "wrong_or_missing": tot["wrong"],
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "micro_precision": p,
        "micro_recall": r,
        "micro_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "fully_correct_meals": len(full_ids),
        "fully_correct_meal_ids": full_ids,
        "fully_correct_meals_fraction": len(full_ids) / n if n else 0.0,
        "direct_format_valid": tot["direct"],
        "json_status_counts": dict(status_counts),
        "valid_cases": exact_summary["valid_cases"],
        "expected_cases": exact_summary["expected_cases"],
        "complete": exact_summary["complete"],
        "reference_source": GT_XLSX.name,
        "reference_labels_sha256": sha256_text(json.dumps(refs["recognition"], ensure_ascii=False)),
        "review_sha256": sha256_file(path),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "prediction_sha256": exact_summary["prediction_sha256"],
    }
    save_json(dest / "kennzahlen.json", summary)
    write_quelle(dest, "Semantisch ausgewertet (vergleich.csv manuell geprueft)" if reviewed else
                 "Vorlaeufig: Vorschlaege in vergleich.csv noch manuell pruefen")
    (dest / "BEWERTUNG_LESEN.txt").write_text(
        ("Open-set: vergleich.csv manuell pruefen (gleiche Regeln wie bei Qwen, Kategorieebene).\n" if trial.task == "open"
         else "Closed-set: vergleich.csv manuell pruefen. Vorschlag = exakter Kategorienabgleich; eine Kategorie, die "
              "nur eine allgemeinere Version der Referenz ist (z.B. 'Mashed Potato' statt 'Mashed Potato with gravy'), "
              "ist als zu allgemein vorgeschlagen.\n") +
        "Pro Mahlzeit diese drei Spalten anpassen, gezaehlt pro REFERENZ-Lebensmittel:\n"
        "  Richtig                   = Anzahl Referenzen, die korrekt erkannt wurden (jede Referenz hoechstens einmal)\n"
        "  Zu_allgemein              = Anzahl Referenzen, die nur zu allgemein erkannt wurden (z.B. 'meat', 'cheese')\n"
        "  Falsch_oder_nicht_erkannt = Anzahl Referenzen, die falsch oder gar nicht erkannt wurden\n"
        "  Richtig + Zu_allgemein + Falsch_oder_nicht_erkannt muss Anzahl_Referenz ergeben (sonst Fehlermeldung;\n"
        "  Falsch_oder_nicht_erkannt leer lassen = wird automatisch berechnet).\n"
        "TP, FP, FN und Vollstaendig_richtig (und kennzahlen.json) werden beim naechsten Lauf neu berechnet:\n"
        "  TP = Richtig; FP = Anzahl_Vorhersagen - Richtig; FN = Anzahl_Referenz - Richtig.\n"
        "  Nur die Erkennung neu auswerten: python evaluate_group_experiments.py --tasks recognition\n"
        "Bewertungsnotizen enthaelt die Vorschlaege. Nach dem Pruefen "
        f"einer Mahlzeit '{UNCHECKED}' am Anfang loeschen (Notiz darf bleiben oder angepasst werden).\n"
        "Solange noch eine Mahlzeit ungeprueft ist, gilt kennzahlen.json als vorlaeufig.\n"
        "Datei als CSV (Semikolon) speichern, dann: python evaluate_group_experiments.py\n", encoding="utf-8")
    if reset:
        print(f"  ! {trial.path}: model answer changed for {reset}; their manual values were replaced by suggestions")
    return summary, reviewed


# --------------------------------------- Main --------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE / "results" / "Gemma-4-31B-it"),
                    help="folder that contains 01_Recognition_Open ... 04_Nutrition_Text")
    ap.add_argument("--tasks", default="all",
                    help="all | recognition (= open,closed) | nutrition (= image,text) | comma list of open,closed,"
                         "image,text. E.g. after editing vergleich.csv: --tasks recognition")
    ap.add_argument("--conditions", default="all",
                    help="all | comma list of condition folders, e.g. cot_few_shot,cot_rag_few_shot")
    args = ap.parse_args()
    root = Path(args.results)
    tasks = {"all": "open,closed,image,text", "recognition": "open,closed", "nutrition": "image,text"}.get(
        args.tasks, args.tasks)
    tasks = {t.strip() for t in tasks.split(",") if t.strip()}
    conditions = None if args.conditions == "all" else {c.strip() for c in args.conditions.split(",") if c.strip()}
    if tasks - {"open", "closed", "image", "text"}:
        raise SystemExit(f"Unknown --tasks {sorted(tasks - {'open', 'closed', 'image', 'text'})}")
    if conditions and conditions - set(ALL_CONDITIONS):
        raise SystemExit(f"Unknown --conditions {sorted(conditions - set(ALL_CONDITIONS))}. Allowed: {ALL_CONDITIONS}")
    partial = args.tasks != "all" or conditions is not None
    refs = load_references()
    categories = load_categories()
    status, found = [], False

    for trial in ALL_TRIALS:
        if trial.task not in tasks or (conditions and trial.condition not in conditions):
            continue
        dest = root / trial.folder / trial.condition
        if not any((dest / "antworten").glob("*.json")):
            continue
        found = True
        if trial.task in ("image", "text"):
            s = evaluate_nutrition(dest, trial, refs)
            parts = "  ".join(f"{k}: MAE={m['mae']:.1f} MAPE={m['mape_percent']:.1f}%"
                              for k, m in s["metrics"].items() if m["mae"] is not None)
            print(f"{trial.path}: {s['valid_cases']}/{s['expected_cases']} auswertbar, "
                  f"{s['strict_json_answers']} direkt JSON  {parts}")
        else:
            s, reviewed = evaluate_recognition(dest, trial, refs, categories)
            if reviewed:
                print(f"{trial.path}: F1={s['micro_f1']:.3f} (vergleich.csv geprueft)")
            else:
                print(f"{trial.path}: VORLAEUFIG F1={s['micro_f1']:.3f} - {len(s['unchecked_meal_ids'])} Mahlzeiten "
                      f"in vergleich.csv noch ungeprueft (siehe BEWERTUNG_LESEN.txt)")
            s = {**s, "semantic_review_done": reviewed}
        status.append({k: v for k, v in s.items() if k not in ("prediction_sha256", "categories", "rows")})

    if not found:
        print(f"No answers found under {root.resolve()}")
        return
    if partial:   # 00_status.json summarises ALL trials, so it is only rewritten by a full run
        print("Only part of the trials evaluated (--tasks / --conditions): 00_status.json left unchanged.")
        return
    save_json(root / "00_status.json", {
        "all_cases_valid": all(s.get("complete") for s in status),
        "all_raw_answers_strict_json": all(s.get("strict_json_answers") == s.get("expected_cases") for s in status),
        "open_semantic_review": "completed" if all(s.get("semantic_review_done", True) for s in status)
                                else "pending_human_review",
        "trials": status,
    })


if __name__ == "__main__":
    main()
