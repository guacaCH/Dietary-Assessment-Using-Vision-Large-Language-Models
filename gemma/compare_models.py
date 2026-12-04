#!/usr/bin/env python3
"""
Compare the models and prompting conditions (baseline / CoT / CoT+RAG) and show how reliable the numbers are.
Runs locally (CPU, a few seconds). Reads the answer files (antworten/*.json) of every result folder that has the
teammate's layout, recomputes all metrics with the same rules, and writes figures + tables to comparison/.

    python compare_models.py                       # Qwen3.8-27B (../qwen/results/final) + Gemma (results/Gemma-4-31B-it)
    python compare_models.py --model Qwen3.8-27B=../qwen/results/final --model Gemma-4-31B-it=results/Gemma-4-31B-it
    python compare_models.py --out comparison_dry --model Gemma-dry=results/dry_run/Gemma-4-31B-it

Figures (PNG)
    fig01_radar_delta_*      Coburn et al. 2025, Fig. 6/7/11 style: change of MAE (solid) and MAPE (dashed)
                             relative to the baseline prompt, one spoke per task x nutrient; inside the 0 ring = better
    fig02_delta_table        Coburn et al. 2025, Table II style: baseline errors and the change per scheme
    fig03_mae_ci / fig04_mape_ci   MAE / MAPE with 95 % bootstrap confidence intervals
    fig05_recognition        precision / recall / F1 / fully-correct meals with 95 % bootstrap CIs
    fig06_scatter_*          estimate vs reference with identity line, +-20 % band, Lin's CCC
    fig07_bland_altman_*     bias and 95 % limits of agreement (energy, carbohydrates)
    fig08_error_boxplot_{image,text}   absolute error per case, all meals / questions, every model x condition
    fig09_per_case_heatmap   absolute percentage error (energy) per meal / question
    fig10_dataset_overview   Coburn Fig. 2 style: distribution of the reference values
    fig11_format             strict-JSON rate and usable answers per trial
    fig12_estimate_vs_ground_truth   mean estimate per trial next to the mean ground truth, 95 % bootstrap CIs
    fig13_image_vs_text      absolute % error, images vs. questions, per model x condition
Basic comparison (comparison/basic/): basic01_image_baseline_vs_cot – boxplots of the image error, Baseline vs. CoT.
Tables: comparison/tables/*.csv (ground_truth.csv = reference foods and nutrient values per meal / question) and
comparison/summary.md (incl. ground truth vs. mean estimates and paired Wilcoxon tests with Holm correction).
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from group_common import (
    FIELDS, HERE, TRIALS, load_categories, load_json, load_references, read_csv,
)

DEFAULT_MODELS = {
    # Repository layout: ../qwen/results/final (baseline + the four CoT strategies; no agreed-CoT-v1 "cot"/"cot_rag").
    # The committed comparison/ figures were made with Qwen's earlier agreed-CoT-v1 results (pass them with --model).
    "Qwen3.8-27B": HERE.parent / "qwen" / "results" / "final",
    "Gemma-4-31B-it": HERE / "results" / "Gemma-4-31B-it",
}
COND_LABEL = {"baseline": "Baseline", "cot": "CoT", "cot_rag": "CoT + RAG"}
TASK_LABEL = {"image": "Image", "text": "Text", "open": "Open set", "closed": "Closed set"}
NUT_LABEL = {"energy_kcal": "Energy (kcal)", "carbohydrates_g": "Carbs (g)", "protein_g": "Protein (g)",
             "fat_g": "Fat (g)"}
NUT_SHORT = {"energy_kcal": "Energy", "carbohydrates_g": "Carbs", "protein_g": "Protein", "fat_g": "Fat"}

# Validated categorical palette (first three slots pass CVD checks for all pairs); colour = prompting condition.
COND_COLOR = {"baseline": "#2a78d6", "cot": "#eb6834", "cot_rag": "#1baf7a"}
# Basic plots only: colour = model, hatch = condition (Baseline solid, CoT striped).
MODEL_COLOR = ["#2a78d6", "#eb6834", "#1baf7a"]
COND_HATCH = {"baseline": "", "cot": "///", "cot_rag": "..."}
MODEL_MARKER = ["o", "s", "D", "^"]
MODEL_HATCH = ["", "///", "...", "xx"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
GOOD_BG, BAD_BG, BEST_BG = "#d9f0e3", "#f8dcdc", "#d6e6fa"

B = 5000            # bootstrap resamples
SEED = 42
TOLERANCE = 0.20    # +-20 % counts as "within tolerance" (a common acceptance band for energy estimates)


# ======================================= Loading ==========================================

def answer_records(dest: Path) -> dict[str, dict]:
    out = {}
    for p in sorted((dest / "antworten").glob("*.json")):
        rec = load_json(p)
        out[rec.get("case_id") or rec.get("meal_id") or p.stem] = rec
    return out


def nutrition_frame(models: dict[str, Path], refs: dict, trials=TRIALS) -> pd.DataFrame:
    """One row per model x trial x case x nutrient (all cases, invalid ones with valid=False)."""
    rows = []
    for model, root in models.items():
        for t in trials:
            if t.task not in ("image", "text"):
                continue
            dest = root / t.folder / t.condition
            recs = answer_records(dest)
            if not recs:
                continue
            for cid, ref in refs[t.task].items():
                rec = recs.get(cid)
                ans = rec.get("parsed_answer") if rec else None
                valid = bool(rec and rec.get("schema_valid") and not rec.get("token_limit_reached")
                             and isinstance(ans, dict) and all(isinstance(ans.get(k), (int, float)) for k in FIELDS))
                for k in FIELDS:
                    pred = float(ans[k]) if valid else np.nan
                    rows.append({"model": model, "task": t.task, "condition": t.condition, "case": cid,
                                 "nutrient": k, "reference": ref[k], "prediction": pred, "valid": valid,
                                 "strict_json": bool(rec and rec.get("strict_format_valid")),
                                 "answered": rec is not None})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["error"] = df["prediction"] - df["reference"]
    df["abs_error"] = df["error"].abs()
    df["ape"] = np.where(df["reference"] != 0, 100 * df["abs_error"] / df["reference"].abs(), np.nan)
    return df


def recognition_frame(models: dict[str, Path], refs: dict, categories: list[str],
                      trials=TRIALS) -> tuple[pd.DataFrame, dict]:
    """Per-meal TP/FP/FN from the reviewed vergleich.csv (TP/FP/FN columns); a review that is not finished yet is
    flagged as "unreviewed". Without such a file (older exports) the exact category match is recomputed."""
    rows, kinds = [], {}
    for model, root in models.items():
        for t in trials:
            if t.task not in ("open", "closed"):
                continue
            dest = root / t.folder / t.condition
            recs = answer_records(dest)
            if not recs:
                continue
            per_meal = None
            kind = "exact"
            if (dest / "vergleich.csv").is_file():
                v = read_csv(dest / "vergleich.csv")
                if v and "TP" in v[0]:
                    per_meal = {r["Meal_ID"]: (int(r["TP"]), int(r["FP"]), int(r["FN"])) for r in v}
                    k = load_json(dest / "kennzahlen.json") if (dest / "kennzahlen.json").is_file() else {}
                    # vergleich.csv with manual review columns: pre-filled suggestions until every meal is checked
                    kind = "unreviewed" if k.get("semantic_evaluation_status") == "pending_human_review" else "semantic"
            kinds[(model, t.task, t.condition)] = kind
            for cid, truth in refs["recognition"].items():
                rec = recs.get(cid)
                strict = bool(rec and rec.get("strict_format_valid"))
                if per_meal is not None:
                    tp, fp, fn = per_meal[cid]
                else:
                    ans = rec.get("parsed_answer") if rec else None
                    ok = bool(rec and rec.get("schema_valid") and not rec.get("token_limit_reached"))
                    pred = [x.strip() for x in ans["foods"]] if ok else []
                    if t.task == "closed" and (any(x not in categories for x in pred) or len(pred) != len(set(pred))):
                        pred = []
                    a, r = Counter(pred), Counter(truth)
                    tp = sum((a & r).values())
                    fp, fn = sum(a.values()) - tp, sum(r.values()) - tp
                rows.append({"model": model, "task": t.task, "condition": t.condition, "case": cid,
                             "reference_foods": " | ".join(truth), "tp": tp, "fp": fp, "fn": fn,
                             "full": fp == 0 and fn == 0, "strict_json": strict})
    return pd.DataFrame(rows), kinds


def ground_truth_frame(refs: dict) -> pd.DataFrame:
    """One row per meal / question: reference foods (images only) and reference nutrient totals."""
    rows = []
    for task in ("image", "text"):
        for cid, ref in refs[task].items():
            row = {"task": task, "case": cid,
                   "reference_foods": " | ".join(refs["recognition"].get(cid, [])) if task == "image" else ""}
            rows.append({**row, **{k: ref[k] for k in FIELDS}})
    return pd.DataFrame(rows)


# ===================================== Statistics =========================================

def bootstrap_ci(values: np.ndarray, stat=np.mean, b: int = B, seed: int = SEED):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(b, len(values)))
    boots = stat(values[idx], axis=1)
    return (float(stat(values)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def prf_from(tp, fp, fn):
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


def recognition_bootstrap(g: pd.DataFrame, b: int = B, seed: int = SEED) -> dict:
    """Micro P/R/F1 and fully-correct-meal rate with meal-level bootstrap CIs."""
    tp, fp, fn, full = (g[c].to_numpy(float) for c in ("tp", "fp", "fn", "full"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(b, len(g)))
    p, r, f = prf_from(tp.sum(), fp.sum(), fn.sum())
    bp, br, bf = prf_from(tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1))
    bm = full[idx].mean(1)
    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))  # noqa: E731
    return {"precision": float(p), "precision_ci": ci(bp), "recall": float(r), "recall_ci": ci(br),
            "f1": float(f), "f1_ci": ci(bf), "meal_accuracy": float(full.mean()), "meal_accuracy_ci": ci(bm),
            "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()), "n_meals": len(g)}


def lins_ccc(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return np.nan
    sxy = np.mean((x - x.mean()) * (y - y.mean()))
    return float(2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    m, adj, running = len(pvalues), [np.nan] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        if np.isnan(pvalues[i]):
            continue
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def nutrition_metrics(nut: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, task, cond, k), g in nut.groupby(["model", "task", "condition", "nutrient"], sort=False):
        v = g[g["valid"]]
        mae, mae_lo, mae_hi = bootstrap_ci(v["abs_error"].to_numpy())
        mape, mape_lo, mape_hi = bootstrap_ci(v["ape"].to_numpy())
        bias = v["error"].mean()
        sd = v["error"].std(ddof=1) if len(v) > 1 else np.nan
        rows.append({
            "model": model, "task": task, "condition": cond, "nutrient": k, "n_cases": len(g), "n_valid": len(v),
            "strict_json": int(g["strict_json"].sum()),
            "mean_reference": g["reference"].mean(), "mean_prediction": v["prediction"].mean(),
            "MAE": mae, "MAE_ci_low": mae_lo, "MAE_ci_high": mae_hi,
            "MAPE": mape, "MAPE_ci_low": mape_lo, "MAPE_ci_high": mape_hi,
            "median_APE": float(np.nanmedian(v["ape"])) if len(v) else np.nan,
            "mean_signed_error": bias, "LoA_low": bias - 1.96 * sd, "LoA_high": bias + 1.96 * sd,
            "pearson_r": float(np.corrcoef(v["reference"], v["prediction"])[0, 1]) if len(v) > 2 else np.nan,
            "lins_ccc": lins_ccc(v["reference"], v["prediction"]),
            "within_20pct": float((v["ape"] <= 100 * TOLERANCE).mean()) if len(v) else np.nan,
        })
    return pd.DataFrame(rows)


def paired_tests(nut: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Wilcoxon signed-rank on per-case absolute errors (cases valid in both arms), Holm-corrected per
    (task, nutrient) family. Positive median_diff = the second arm has the larger error."""
    from scipy.stats import wilcoxon

    pairs = []
    for m in models:
        pairs += [((m, "baseline"), (m, "cot")), ((m, "cot"), (m, "cot_rag")), ((m, "baseline"), (m, "cot_rag"))]
    for i, a in enumerate(models):
        for bm in models[i + 1:]:
            pairs += [((a, c), (bm, c)) for c in ("baseline", "cot", "cot_rag")]
    rows = []
    for task in ("image", "text"):
        for k in FIELDS:
            fam = []
            sub = nut[(nut["task"] == task) & (nut["nutrient"] == k)]
            for (ma, ca), (mb, cb) in pairs:
                a = sub[(sub["model"] == ma) & (sub["condition"] == ca)].set_index("case")
                b = sub[(sub["model"] == mb) & (sub["condition"] == cb)].set_index("case")
                if a.empty or b.empty:
                    continue
                both = a.index[a["valid"] & b.reindex(a.index)["valid"].fillna(False).astype(bool)]
                d = b.loc[both, "abs_error"] - a.loc[both, "abs_error"]
                p = np.nan
                if len(d) >= 5 and np.any(d != 0):
                    p = float(wilcoxon(a.loc[both, "abs_error"], b.loc[both, "abs_error"]).pvalue)
                fam.append({"task": task, "nutrient": k, "arm_a": f"{ma} {COND_LABEL[ca]}",
                            "arm_b": f"{mb} {COND_LABEL[cb]}", "n_paired": len(d),
                            "MAE_a": a.loc[both, "abs_error"].mean(), "MAE_b": b.loc[both, "abs_error"].mean(),
                            "median_diff_b_minus_a": float(d.median()) if len(d) else np.nan, "p_wilcoxon": p})
            for r, padj in zip(fam, holm([r["p_wilcoxon"] for r in fam])):
                r["p_holm"] = padj
                r["significant_0.05"] = bool(padj < 0.05) if not np.isnan(padj) else False
            rows += fam
    return pd.DataFrame(rows)


def recognition_tests(rec: pd.DataFrame, b: int = B) -> pd.DataFrame:
    """Paired bootstrap of the F1 difference (resampling meals) for every pair of arms within a task."""
    rows = []
    for task, g in rec.groupby("task", sort=False):
        arms = list(g.groupby(["model", "condition"], sort=False).groups)
        for i, a in enumerate(arms):
            for bb in arms[i + 1:]:
                ga = g[(g["model"] == a[0]) & (g["condition"] == a[1])].set_index("case").sort_index()
                gb = g[(g["model"] == bb[0]) & (g["condition"] == bb[1])].set_index("case").sort_index()
                rng = np.random.default_rng(SEED)
                idx = rng.integers(0, len(ga), size=(b, len(ga)))
                fa = prf_from(*(ga[c].to_numpy(float)[idx].sum(1) for c in ("tp", "fp", "fn")))[2]
                fb = prf_from(*(gb[c].to_numpy(float)[idx].sum(1) for c in ("tp", "fp", "fn")))[2]
                f_a = prf_from(*(ga[c].sum() for c in ("tp", "fp", "fn")))[2]
                f_b = prf_from(*(gb[c].sum() for c in ("tp", "fp", "fn")))[2]
                diff = fb - fa
                rows.append({"task": task, "arm_a": f"{a[0]} {COND_LABEL[a[1]]}", "arm_b": f"{bb[0]} {COND_LABEL[bb[1]]}",
                             "F1_a": float(f_a), "F1_b": float(f_b), "F1_diff_b_minus_a": float(f_b - f_a),
                             "ci_low": float(np.percentile(diff, 2.5)), "ci_high": float(np.percentile(diff, 97.5)),
                             "ci_excludes_0": bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0)})
    return pd.DataFrame(rows)


# ======================================= Figures ==========================================

def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2,
    })
    return plt


def save_table(df: pd.DataFrame, path: Path):
    """Same CSV dialect as vergleich.csv (';', decimal comma, UTF-8 with BOM), so Excel with a comma-decimal locale
    opens it directly instead of reading the decimal point as a thousands separator."""
    df.to_csv(path, index=False, sep=";", decimal=",", encoding="utf-8-sig")


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_radar(plt, met: pd.DataFrame, models: list[str], out: Path):
    """Coburn Fig. 6/7/11: radius = 100 * error(scheme) / error(baseline); the circle at 100 is the baseline."""
    spokes = [(t, k) for t in ("image", "text") for k in FIELDS]
    labels = [f"{TASK_LABEL[t]}\n{NUT_SHORT[k]}" for t, k in spokes]
    ang = np.linspace(0, 2 * np.pi, len(spokes), endpoint=False)
    groups = [(m, [m]) for m in models] + ([("All models (mean)", models)] if len(models) > 1 else [])
    fig, axes = plt.subplots(1, len(groups), subplot_kw={"projection": "polar"}, figsize=(5.4 * len(groups), 5.2))
    fig.subplots_adjust(wspace=0.55)
    axes = np.atleast_1d(axes)
    rmax = 100
    for ax, (title, ms) in zip(axes, groups):
        for cond in ("cot", "cot_rag"):
            for metric, ls in (("MAE", "-"), ("MAPE", "--")):
                vals = []
                for t, k in spokes:
                    rel = []
                    for m in ms:
                        sel = met[(met.model == m) & (met.task == t) & (met.nutrient == k)].set_index("condition")
                        if cond in sel.index and "baseline" in sel.index and sel.loc["baseline", metric] > 0:
                            rel.append(100 * sel.loc[cond, metric] / sel.loc["baseline", metric])
                    vals.append(np.mean(rel) if rel else np.nan)
                v = np.array(vals)
                if np.all(np.isnan(v)):
                    continue
                rmax = max(rmax, np.nanmax(v))
                vv, aa = np.append(v, v[0]), np.append(ang, ang[0])
                ax.plot(aa, vv, ls=ls, color=COND_COLOR[cond], lw=1.8 if ls == "-" else 1.4)
                if metric == "MAE":
                    ax.fill(aa, np.nan_to_num(vv, nan=100), color=COND_COLOR[cond], alpha=0.10)
        ax.plot(np.linspace(0, 2 * np.pi, 200), [100] * 200, color=INK2, lw=1.2)
        ax.set_xticks(ang, labels, fontsize=7.5, color=INK2)
        ax.set_title(f"{title} – error vs. baseline (%)", pad=18)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(360 / len(spokes) / 2)
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes:
        ax.set_ylim(0, math.ceil(rmax / 25) * 25)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COND_COLOR[c], lw=2, label=COND_LABEL[c]) for c in ("cot", "cot_rag")]
    handles += [Line2D([], [], color=INK2, lw=1.5, ls="-", label="MAE"),
                Line2D([], [], color=INK2, lw=1.5, ls="--", label="MAPE"),
                Line2D([], [], color=INK2, lw=1.2, label="Baseline = 100")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Change in nutrient-estimation error relative to the baseline prompt (inside the ring = better)",
                 y=1.03, fontsize=10, color=INK)
    save(fig, out, "fig01_radar_delta")


def delta_table(met: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        for cond in ("baseline", "cot", "cot_rag"):
            row = {"Model": m, "Scheme": COND_LABEL[cond]}
            for t in ("image", "text"):
                for k in FIELDS:
                    sel = met[(met.model == m) & (met.task == t) & (met.nutrient == k)].set_index("condition")
                    for metric in ("MAE", "MAPE"):
                        col = f"{TASK_LABEL[t]} {NUT_SHORT[k]} {metric}"
                        if cond not in sel.index:
                            row[col] = np.nan
                        elif cond == "baseline":
                            row[col] = sel.loc[cond, metric]
                        else:
                            row[col] = sel.loc[cond, metric] - sel.loc["baseline", metric]
            if len(row) > 2 and not all(np.isnan(v) for k, v in row.items() if k not in ("Model", "Scheme")):
                rows.append(row)
    return pd.DataFrame(rows)


def fig_delta_table(plt, tab: pd.DataFrame, out: Path):
    """Coburn Table II: baseline values; for CoT / CoT+RAG the change (down arrow = lower error)."""
    if tab.empty:
        return
    cols = [c for c in tab.columns if c not in ("Model", "Scheme")]
    for task in ("Image", "Text"):
        tc = [c for c in cols if c.startswith(task)]
        if tab[tc].isna().all().all():
            continue
        base = tab[tab.Scheme == "Baseline"]
        best = {c: base[c].min() for c in tc}
        cell_text, colours = [], []
        for _, r in tab.iterrows():
            texts, cs = [r.Model, r.Scheme], ["none", "none"]
            for c in tc:
                v = r[c]
                if np.isnan(v):
                    texts.append("–")
                    cs.append("none")
                elif r.Scheme == "Baseline":
                    texts.append(f"{v:.1f}")
                    cs.append(BEST_BG if np.isclose(v, best[c]) else "none")
                elif abs(v) < 0.05:
                    texts.append("±0.0")
                    cs.append("none")
                else:
                    texts.append(("↓" if v < 0 else "↑") + f"{abs(v):.1f}")
                    cs.append(GOOD_BG if v < 0 else BAD_BG)
            cell_text.append(texts)
            colours.append(cs)
        header = ["Model", "Scheme"] + [
            f"{c.split()[1]}\n{c.split()[2]}" + (" (%)" if c.endswith("MAPE") else (" (kcal)" if "Energy" in c else " (g)"))
            for c in tc]
        fig, ax = plt.subplots(figsize=(1.0 * len(header) + 1.5, 0.42 * (len(cell_text) + 2)))
        ax.axis("off")
        n_data = len(header) - 2
        widths = [0.17, 0.1] + [0.73 / n_data] * n_data
        table = ax.table(cellText=cell_text, colLabels=header, cellColours=colours, colWidths=widths,
                         loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.5)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor(GRID)
            if i == 0:
                cell.set_text_props(color=INK, weight="bold")
                cell.set_height(cell.get_height() * 1.6)
        ax.set_title(f"{task} nutrition: baseline error and change per prompting scheme "
                     "(↓ = lower error, green; ↑ = higher, red; blue = best baseline)", fontsize=9, color=INK)
        save(fig, out, f"fig02_delta_table_{task.lower()}")


def grouped_bars(ax, met, models, task, k, metric):
    conds = [c for c in ("baseline", "cot", "cot_rag") if c in set(met[met.task == task].condition)]
    w = 0.8 / max(len(conds), 1)
    for j, cond in enumerate(conds):
        for i, m in enumerate(models):
            sel = met[(met.model == m) & (met.task == task) & (met.condition == cond) & (met.nutrient == k)]
            if sel.empty:
                continue
            s = sel.iloc[0]
            x = i + (j - (len(conds) - 1) / 2) * w
            ax.bar(x, s[metric], w * 0.92, color=COND_COLOR[cond], hatch=MODEL_HATCH[i % 4], edgecolor=SURFACE,
                   linewidth=0.5, label=COND_LABEL[cond] if i == 0 else None)
            ax.errorbar(x, s[metric], yerr=[[s[metric] - s[f"{metric}_ci_low"]], [s[f"{metric}_ci_high"] - s[metric]]],
                        color=INK, lw=1, capsize=2.5)
    ax.set_xticks(range(len(models)), [m.replace("-", "-\n", 1) for m in models], fontsize=7.5)


def fig_error_bars(plt, met: pd.DataFrame, models: list[str], out: Path, metric: str):
    tasks = [t for t in ("image", "text") if t in set(met.task)]
    fig, axes = plt.subplots(len(tasks), 4, figsize=(13, 3.2 * len(tasks)), squeeze=False)
    for r, task in enumerate(tasks):
        for c, k in enumerate(FIELDS):
            ax = axes[r, c]
            grouped_bars(ax, met, models, task, k, metric)
            unit = "%" if metric == "MAPE" else ("kcal" if k == "energy_kcal" else "g")
            ax.set_title(f"{TASK_LABEL[task]} – {NUT_SHORT[k]}")
            ax.set_ylabel(f"{metric} ({unit})")
            ax.grid(axis="x", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{metric} with 95 % bootstrap confidence intervals ({B} resamples of meals/questions)",
                 y=1.06, color=INK)
    fig.tight_layout()
    save(fig, out, "fig03_mae_ci" if metric == "MAE" else "fig04_mape_ci")


def fig_recognition(plt, recm: pd.DataFrame, models: list[str], kinds: dict, out: Path):
    if recm.empty:
        return
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), squeeze=False)
    for r, task in enumerate(("open", "closed")):
        for c, (metric, title) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1 (micro)"),
                                             ("meal_accuracy", "Fully correct meals"))):
            ax = axes[r, c]
            for j, cond in enumerate(("baseline", "cot")):
                for i, m in enumerate(models):
                    sel = recm[(recm.model == m) & (recm.task == task) & (recm.condition == cond)]
                    if sel.empty:
                        continue
                    s = sel.iloc[0]
                    x = i + (j - 0.5) * 0.38
                    ax.bar(x, 100 * s[metric], 0.35, color=COND_COLOR[cond], hatch=MODEL_HATCH[i % 4],
                           edgecolor=SURFACE, linewidth=0.5, label=COND_LABEL[cond] if i == 0 else None)
                    lo, hi = s[f"{metric}_ci"]
                    ax.errorbar(x, 100 * s[metric], yerr=[[100 * (s[metric] - lo)], [100 * (hi - s[metric])]],
                                color=INK, lw=1, capsize=2.5)
                    if kinds.get((m, task, cond)) == "unreviewed" or (kinds.get((m, task, cond)) == "exact"
                                                                         and task == "open"):
                        ax.annotate("not\nreviewed", (x, 100 * s[metric]), ha="center", va="bottom", fontsize=6,
                                    color=INK2, xytext=(0, 8), textcoords="offset points")
            ax.set_ylim(0, 105)
            ax.set_xticks(range(len(models)), [m.replace("-", "-\n", 1) for m in models], fontsize=7.5)
            ax.set_title(f"{TASK_LABEL[task]} – {title}")
            ax.set_ylabel("%")
            ax.grid(axis="x", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Food recognition with 95 % bootstrap CIs (meals resampled), from the manually checked "
                 "vergleich.csv (closed set: exact category match where no review exists)", y=1.07, color=INK)
    fig.tight_layout()
    save(fig, out, "fig05_recognition")


def arms(nut: pd.DataFrame, models: list[str], task: str):
    return [(m, c) for m in models for c in ("baseline", "cot", "cot_rag")
            if not nut[(nut.model == m) & (nut.task == task) & (nut.condition == c)].empty]


def fig_scatter(plt, nut: pd.DataFrame, met: pd.DataFrame, models: list[str], out: Path, task: str):
    a = arms(nut, models, task)
    if not a:
        return
    fig, axes = plt.subplots(len(FIELDS), len(a), figsize=(2.6 * len(a), 2.6 * len(FIELDS)), squeeze=False)
    for c, (m, cond) in enumerate(a):
        for r, k in enumerate(FIELDS):
            ax = axes[r, c]
            g = nut[(nut.model == m) & (nut.task == task) & (nut.condition == cond) & (nut.nutrient == k) & nut.valid]
            lim = max(nut[(nut.task == task) & (nut.nutrient == k)][["reference", "prediction"]].max()) * 1.05
            xs = np.linspace(0, lim, 50)
            ax.fill_between(xs, xs * (1 - TOLERANCE), xs * (1 + TOLERANCE), color=GRID, alpha=0.6, lw=0)
            ax.plot(xs, xs, color=INK2, lw=1)
            ax.scatter(g.reference, g.prediction, s=22, color=COND_COLOR[cond], marker=MODEL_MARKER[models.index(m) % 4],
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
            s = met[(met.model == m) & (met.task == task) & (met.condition == cond) & (met.nutrient == k)].iloc[0]
            ax.text(0.04, 0.96, f"CCC {s.lins_ccc:.2f}\n±20 %: {100 * s.within_20pct:.0f} %", transform=ax.transAxes,
                    va="top", fontsize=7, color=INK)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            if r == 0:
                ax.set_title(f"{m}\n{COND_LABEL[cond]}", fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"Estimated {NUT_LABEL[k]}")
            if r == len(FIELDS) - 1:
                ax.set_xlabel("Reference")
    fig.suptitle(f"{TASK_LABEL[task]} task: estimate vs. reference (line = perfect, band = ±20 %, "
                 "CCC = Lin's concordance)", y=1.0, color=INK)
    fig.tight_layout()
    save(fig, out, f"fig06_scatter_{task}")


def fig_bland_altman(plt, nut: pd.DataFrame, models: list[str], out: Path, task: str):
    a = arms(nut, models, task)
    if not a:
        return
    keys = ("energy_kcal", "carbohydrates_g")
    fig, axes = plt.subplots(len(keys), len(a), figsize=(2.7 * len(a), 2.6 * len(keys)), squeeze=False)
    for r, k in enumerate(keys):
        sub = nut[(nut.task == task) & (nut.nutrient == k) & nut.valid]
        ylim = np.nanmax(np.abs(sub.error)) * 1.1 if len(sub) else 1
        for c, (m, cond) in enumerate(a):
            ax = axes[r, c]
            g = sub[(sub.model == m) & (sub.condition == cond)]
            mean_ = (g.reference + g.prediction) / 2
            bias, sd = g.error.mean(), g.error.std(ddof=1)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.axhline(bias, color=COND_COLOR[cond], lw=1.5)
            for lim in (bias - 1.96 * sd, bias + 1.96 * sd):
                ax.axhline(lim, color=COND_COLOR[cond], lw=1, ls="--")
            ax.scatter(mean_, g.error, s=20, color=COND_COLOR[cond], marker=MODEL_MARKER[models.index(m) % 4],
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
            ax.text(0.03, 0.97, f"bias {bias:+.0f}\nLoA {bias - 1.96 * sd:+.0f} … {bias + 1.96 * sd:+.0f}",
                    transform=ax.transAxes, va="top", fontsize=7, color=INK)
            ax.set_ylim(-ylim, ylim)
            if r == 0:
                ax.set_title(f"{m}\n{COND_LABEL[cond]}", fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"Estimate − reference\n{NUT_LABEL[k]}")
            if r == len(keys) - 1:
                ax.set_xlabel("Mean of estimate and reference")
    fig.suptitle(f"{TASK_LABEL[task]} task: Bland–Altman agreement (solid = mean bias, dashed = 95 % limits of "
                 "agreement)", color=INK)
    fig.tight_layout()
    save(fig, out, f"fig07_bland_altman_{task}")


def short_model(m: str) -> str:
    """Name + version without size / suffix: "Gemma-4-31B-it" -> "Gemma 4", "Qwen3.8-27B" -> "Qwen3.8"."""
    parts = m.split("-")
    size = next((i for i, p in enumerate(parts) if p[:-1].isdigit() and p.endswith("B")), len(parts))
    return " ".join(parts[:size]) or m


def arm_label(m: str, cond: str) -> str:
    return f"{short_model(m)}\n{COND_LABEL[cond]}"


def draw_box(ax, values, x, cond, model_idx, width=0.6, filled=True, fliers=True, by_model=False):
    """One box: colour = condition, hatch = model (by_model: colour = model, hatch = condition),
    diamond = mean (MAE / MAPE), dots = outliers."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return None
    colour = MODEL_COLOR[model_idx % len(MODEL_COLOR)] if by_model else COND_COLOR[cond]
    hatch = COND_HATCH[cond] if by_model else MODEL_HATCH[model_idx % 4]
    return ax.boxplot(values, positions=[x], widths=width, patch_artist=True, showfliers=fliers, showmeans=True,
                      boxprops={"facecolor": colour if filled else SURFACE, "edgecolor": SURFACE if filled else colour,
                                "linewidth": 1.2, "hatch": hatch},
                      medianprops={"color": INK, "linewidth": 1.4},
                      whiskerprops={"color": INK2}, capprops={"color": INK2},
                      meanprops={"marker": "D", "markerfacecolor": SURFACE, "markeredgecolor": INK, "markersize": 4},
                      flierprops={"marker": "o", "markersize": 3, "markerfacecolor": INK2, "markeredgecolor": "none",
                                  "alpha": 0.6})


def fig_error_boxplot(plt, nut: pd.DataFrame, models: list[str], out: Path, task: str,
                      conds=("baseline", "cot", "cot_rag"), name: str | None = None, by_model: bool = False):
    """Absolute error per meal / question (all cases pooled, invalid answers left out), one box per model x condition.
    by_model: colour = model, stripes = condition (used for the basic plots)."""
    a = [(m, c) for m, c in arms(nut, models, task) if c in conds]
    if not a:
        return
    n_cases = nut[nut.task == task].case.nunique()
    fig, axes = plt.subplots(1, len(FIELDS), figsize=(max(11, 0.75 * len(a) * len(FIELDS)), 3.8), squeeze=False)
    for ax, k in zip(axes[0], FIELDS):
        sub = nut[(nut.task == task) & (nut.nutrient == k) & nut.valid]
        for x, (m, cond) in enumerate(a):
            draw_box(ax, sub[(sub.model == m) & (sub.condition == cond)].abs_error, x, cond, models.index(m),
                     by_model=by_model)
        ax.set_xticks(range(len(a)), [arm_label(m, c) for m, c in a], fontsize=7)
        ax.set_title(NUT_LABEL[k])
        ax.set_ylabel("Absolute error (kcal)" if k == "energy_kcal" else "Absolute error (g)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
    what = f"all {n_cases} meals" if task == "image" else f"all {n_cases} questions"
    fig.suptitle(f"{TASK_LABEL[task]} task – absolute error per case, {what} "
                 "(box = IQR, line = median, ◇ = mean = MAE, dots = outliers)", color=INK, y=1.0 if by_model else None)
    if by_model:
        from matplotlib.patches import Patch
        handles = [Patch(facecolor=MODEL_COLOR[models.index(m) % len(MODEL_COLOR)], label=short_model(m))
                   for m in dict.fromkeys(m for m, _ in a)]
        handles += [Patch(facecolor=INK2, edgecolor=SURFACE, hatch=COND_HATCH[c], label=COND_LABEL[c])
                    for c in dict.fromkeys(c for _, c in a)]
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.95))
        fig.tight_layout(rect=(0, 0, 1, 0.9))
    else:
        fig.tight_layout()
    save(fig, out, name or f"fig08_error_boxplot_{task}")


def fig_image_vs_text(plt, nut: pd.DataFrame, models: list[str], out: Path):
    """Absolute % error (comparable across the two datasets) for images vs. questions, per model x condition."""
    a = [x for x in arms(nut, models, "image") if x in arms(nut, models, "text")]
    if not a:
        return
    n = {t: nut[nut.task == t].case.nunique() for t in ("image", "text")}
    fig, axes = plt.subplots(len(FIELDS), 1, figsize=(max(8, 1.3 * len(a)), 2.4 * len(FIELDS)), squeeze=False,
                             sharex=True)
    for ax, k in zip(axes[:, 0], FIELDS):
        top = 0
        for i, (m, cond) in enumerate(a):
            for j, task in enumerate(("image", "text")):
                g = nut[(nut.model == m) & (nut.condition == cond) & (nut.task == task) & (nut.nutrient == k) & nut.valid]
                bp = draw_box(ax, g.ape, i + (j - 0.5) * 0.36, cond, models.index(m), width=0.3,
                              filled=task == "image", fliers=False)
                if bp:
                    top = max(top, max(w.get_ydata().max() for w in bp["whiskers"]), g.ape.mean())
        ax.set_ylim(0, top * 1.08)
        ax.set_ylabel(f"{NUT_SHORT[k]}\nabs. % error")
        ax.grid(axis="x", visible=False)
    axes[-1, 0].set_xticks(range(len(a)), [arm_label(m, c) for m, c in a], fontsize=7.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=INK2, edgecolor=INK2, label=f"Images (n = {n['image']}, filled)"),
                        Patch(facecolor=SURFACE, edgecolor=INK2, label=f"Questions (n = {n['text']}, outline)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Images vs. questions – absolute % error per case (◇ = mean = MAPE; outliers not drawn)",
                 y=1.05, color=INK)
    fig.tight_layout()
    save(fig, out, "fig13_image_vs_text")


def fig_heatmap(plt, nut: pd.DataFrame, models: list[str], out: Path):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])
    tasks = [t for t in ("image", "text") if arms(nut, models, t)]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.5 * len(tasks), 9), squeeze=False,
                             gridspec_kw={"width_ratios": [1] * len(tasks), "wspace": 0.45})
    for ax, task in zip(axes[0], tasks):
        a = arms(nut, models, task)
        sub = nut[(nut.task == task) & (nut.nutrient == "energy_kcal")]
        cases = sorted(sub.case.unique())
        mat = np.full((len(cases), len(a)), np.nan)
        for j, (m, c) in enumerate(a):
            g = sub[(sub.model == m) & (sub.condition == c)].set_index("case")
            mat[:, j] = [g.ape.get(cid, np.nan) for cid in cases]
        im = ax.imshow(np.minimum(mat, 100), aspect="auto", cmap=cmap, vmin=0, vmax=100)
        ax.set_xticks(range(len(a)), [f"{m.split('-')[0]}\n{COND_LABEL[c]}" for m, c in a], fontsize=7)
        gt = sub.groupby("case")["reference"].first()
        ax.set_yticks(range(len(cases)), [f"{cid} ({gt[cid]:.0f} kcal)" for cid in cases],
                      fontsize=6 if len(cases) > 25 else 7)
        ax.grid(False)
        for i in range(len(cases)):
            for j in range(len(a)):
                if np.isnan(mat[i, j]):
                    ax.text(j, i, "×", ha="center", va="center", fontsize=7, color=INK2)
        ax.set_title(f"{TASK_LABEL[task]}: energy absolute % error per case\n(ground truth in brackets)")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, label="Absolute % error (capped at 100 %; × = invalid answer)")
    save(fig, out, "fig09_per_case_heatmap")


def fig_dataset(plt, refs: dict, out: Path):
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.2), squeeze=False)
    for r, task in enumerate(("image", "text")):
        for c, k in enumerate(FIELDS):
            ax = axes[r, c]
            vals = [v[k] for v in refs[task].values()]
            ax.hist(vals, bins=12, color=COND_COLOR["baseline"], edgecolor=SURFACE, linewidth=1)
            ax.axvline(np.median(vals), color=INK, lw=1, ls="--")
            ax.set_title(f"{TASK_LABEL[task]} (n={len(vals)}) – {NUT_LABEL[k]}", fontsize=9)
            ax.set_ylabel("Count" if c == 0 else "")
            ax.grid(axis="x", visible=False)
    fig.suptitle("Reference values of the two datasets (dashed = median)", color=INK)
    fig.tight_layout()
    save(fig, out, "fig10_dataset_overview")


def fig_vs_ground_truth(plt, nut: pd.DataFrame, models: list[str], out: Path):
    """Mean estimate per model x condition next to the mean ground truth (all cases), 95 % bootstrap CIs."""
    tasks = [t for t in ("image", "text") if arms(nut, models, t)]
    if not tasks:
        return
    fig, axes = plt.subplots(len(tasks), 4, figsize=(13, 3.9 * len(tasks)), squeeze=False)
    for r, task in enumerate(tasks):
        a = arms(nut, models, task)
        for c, k in enumerate(FIELDS):
            ax = axes[r, c]
            sub = nut[(nut.task == task) & (nut.nutrient == k)]
            gt = sub.groupby("case")["reference"].first().to_numpy()
            bars = [("Ground truth", INK2, "", bootstrap_ci(gt))]
            bars += [(f"{m} {COND_LABEL[cond]}", COND_COLOR[cond], MODEL_HATCH[models.index(m) % 4],
                      bootstrap_ci(sub[(sub.model == m) & (sub.condition == cond) & sub.valid].prediction.to_numpy()))
                     for m, cond in a]
            for x, (_, colour, hatch, (mean, lo, hi)) in enumerate(bars):
                ax.bar(x, mean, 0.8, color=colour, hatch=hatch, edgecolor=SURFACE, linewidth=0.5)
                ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], color=INK, lw=1, capsize=2.5)
            ax.axhline(bars[0][3][0], color=INK2, lw=1, ls="--")
            ax.set_xticks(range(len(bars)), ["Ground truth"] + [f"{m.split('-')[0]} {COND_LABEL[cd]}" for m, cd in a],
                          fontsize=7, rotation=40, ha="right", rotation_mode="anchor")
            ax.set_title(f"{TASK_LABEL[task]} – {NUT_SHORT[k]}")
            ax.set_ylabel(f"Mean {NUT_LABEL[k]}")
            ax.grid(axis="x", visible=False)
    fig.suptitle("Mean estimate vs. mean ground truth (dashed line) with 95 % bootstrap CIs; estimates over valid "
                 "answers, ground truth over all cases", color=INK)
    fig.tight_layout()
    save(fig, out, "fig12_estimate_vs_ground_truth")


def fig_format(plt, nut: pd.DataFrame, rec: pd.DataFrame, models: list[str], out: Path):
    rows = []
    for (m, t, c), g in nut[nut.nutrient == "energy_kcal"].groupby(["model", "task", "condition"], sort=False):
        rows.append((m, t, c, g.strict_json.mean(), g.valid.mean()))
    for (m, t, c), g in rec.groupby(["model", "task", "condition"], sort=False):
        rows.append((m, t, c, g.strict_json.mean(), np.nan))
    if not rows:
        return
    df = pd.DataFrame(rows, columns=["model", "task", "condition", "strict", "usable"])
    trials = [(t.task, t.condition) for t in TRIALS]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        for x, (t, c) in enumerate(trials):
            s = df[(df.model == m) & (df.task == t) & (df.condition == c)]
            if s.empty:
                continue
            xx = x + (i - (len(models) - 1) / 2) * w
            ax.bar(xx, 100 * s.strict.iloc[0], w * 0.9, color=COND_COLOR[c], hatch=MODEL_HATCH[i % 4],
                   edgecolor=SURFACE, linewidth=0.5)
            if not np.isnan(s.usable.iloc[0]):
                ax.plot(xx, 100 * s.usable.iloc[0], marker="_", ms=14, color=INK, mew=2)
    ax.set_xticks(range(len(trials)), [f"{TASK_LABEL[t]}\n{COND_LABEL[c]}" for t, c in trials], fontsize=7.5)
    ax.set_ylabel("% of answers")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor=INK2, hatch=MODEL_HATCH[i % 4], edgecolor=SURFACE, label=m) for i, m in enumerate(models)]
    handles.append(Line2D([], [], marker="_", ls="", ms=14, mew=2, color=INK, label="usable for metrics (nutrition)"))
    ax.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.2))
    ax.set_title("Bars: answers that are a bare JSON object (no Markdown fence); colour = condition", pad=28)
    save(fig, out, "fig11_format")


# ======================================= Report ===========================================

def md_table(df: pd.DataFrame, floatfmt: str = ".1f") -> str:
    if df.empty:
        return "_no data_\n"
    cols = list(df.columns)
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, floatfmt) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                         else ("–" if isinstance(v, float) and np.isnan(v) else str(v)))
        out += "| " + " | ".join(cells) + " |\n"
    return out


def write_summary(out: Path, met, recm, tests, rtests, kinds, models, missing, gt):
    lines = ["# Model comparison – food recognition and nutrient estimation\n",
             f"Models: {', '.join(models)}. Metrics recomputed from the raw answer files with the shared rules "
             "(strict JSON parsing; invalid / truncated answers excluded from MAE/MAPE and counted as empty "
             "predictions for recognition; MEAL13 carbohydrate correction).\n"]
    if missing:
        lines.append("**Not available yet:** " + "; ".join(missing) + "\n")
    pend = [f"{m} {TASK_LABEL[t]} {COND_LABEL[c]}" for (m, t, c), k in kinds.items() if k == "unreviewed" or (t == "open" and k == "exact")]
    if pend:
        lines.append("**Recognition review not finished (vergleich.csv still has unchecked suggestions):** "
                     + ", ".join(pend) + "\n")
    lines.append("\n## Ground truth\n")
    lines.append("Reference values the estimates are compared against (full list per meal / question: "
                 "`tables/ground_truth.csv`).\n")
    gsum = pd.DataFrame([{"task": TASK_LABEL[t], "n": len(x),
                          **{f"{NUT_LABEL[k]} mean [min, max]": f"{x[k].mean():.1f} [{x[k].min():.1f}, {x[k].max():.1f}]"
                             for k in FIELDS}} for t, x in gt.groupby("task", sort=False)])
    lines.append(md_table(gsum))
    img = gt[gt.task == "image"][["case", "reference_foods", *FIELDS]].rename(
        columns={"case": "meal", "reference_foods": "foods", **NUT_LABEL})
    img["foods"] = img["foods"].str.replace(" | ", "; ", regex=False)   # "|" would split the Markdown cell
    lines.append("\nImage task, per meal:\n")
    lines.append(md_table(img))
    lines.append("\n## Recognition (95 % bootstrap CI)\n")
    if not recm.empty:
        r = recm.copy()
        r["F1 [95% CI]"] = [f"{100 * f:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" for f, (lo, hi) in zip(r.f1, r.f1_ci)]
        r["Fully correct meals"] = [f"{100 * a:.0f} % [{100 * lo:.0f}, {100 * hi:.0f}]"
                                    for a, (lo, hi) in zip(r.meal_accuracy, r.meal_accuracy_ci)]
        r["P / R"] = [f"{100 * p:.1f} / {100 * q:.1f}" for p, q in zip(r.precision, r.recall)]
        r["condition"] = r.condition.map(COND_LABEL)
        r["task"] = r.task.map(TASK_LABEL)
        lines.append(md_table(r[["model", "task", "condition", "P / R", "F1 [95% CI]", "Fully correct meals",
                                 "tp", "fp", "fn"]]))
    lines.append("\n## Nutrient estimation (95 % bootstrap CI)\n")
    if not met.empty:
        m = met.copy()
        m["MAE [95% CI]"] = [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(m.MAE, m.MAE_ci_low, m.MAE_ci_high)]
        m["MAPE % [95% CI]"] = [f"{a:.1f} [{lo:.1f}, {hi:.1f}]" for a, lo, hi in zip(m.MAPE, m.MAPE_ci_low, m.MAPE_ci_high)]
        m["mean est. / GT"] = [f"{p:.1f} / {r:.1f}" for p, r in zip(m.mean_prediction, m.mean_reference)]
        m["bias"] = m.mean_signed_error
        m["±20 %"] = [f"{100 * v:.0f} %" for v in m.within_20pct]
        m["valid"] = [f"{a}/{b}" for a, b in zip(m.n_valid, m.n_cases)]
        m["condition"] = m.condition.map(COND_LABEL)
        m["nutrient"] = m.nutrient.map(NUT_LABEL)
        for task in ("image", "text"):
            lines.append(f"\n### {TASK_LABEL[task]} task\n")
            lines.append(md_table(m[m.task == task][["model", "condition", "nutrient", "valid", "mean est. / GT",
                                                     "MAE [95% CI]",
                                                     "MAPE % [95% CI]", "bias", "lins_ccc", "±20 %"]], ".2f"))
    lines.append("\n## Paired tests\n")
    lines.append("Wilcoxon signed-rank on per-case absolute errors (only cases valid in both arms), Holm-corrected "
                 "within each task × nutrient. With 20 images the power is low: a non-significant difference is "
                 "**not** evidence that two configurations are equal.\n")
    if not tests.empty:
        t = tests[tests.nutrient.isin(["energy_kcal", "carbohydrates_g"])].copy()
        t["nutrient"] = t.nutrient.map(NUT_SHORT)
        t["task"] = t.task.map(TASK_LABEL)
        lines.append(md_table(t[["task", "nutrient", "arm_a", "arm_b", "n_paired", "MAE_a", "MAE_b", "p_wilcoxon",
                                 "p_holm", "significant_0.05"]], ".3g"))
    if not rtests.empty:
        lines.append("\nRecognition: paired bootstrap of the F1 difference (meals resampled).\n")
        rt = rtests.copy()
        rt["task"] = rt.task.map(TASK_LABEL)
        lines.append(md_table(rt, ".3f"))
    lines.append("\n## How reliable are these numbers?\n"
                 "* **Sample size.** 20 images and 50 questions: the 95 % CIs are wide (see fig03–fig05). Differences "
                 "whose CIs overlap strongly should be reported as trends, not findings.\n"
                 "* **Determinism.** Greedy decoding: re-running gives the same answers, so run-to-run variance is 0; "
                 "the uncertainty comes from the small, specific set of meals.\n"
                 "* **Agreement.** Bland–Altman bias / limits of agreement (fig07) and Lin's CCC (fig06) show whether a "
                 "low MAE hides systematic over- or underestimation.\n"
                 "* **MAPE** is unstable for small references (e.g. fat in fruit meals) – compare medians and MAE too.\n"
                 "* **Open-set recognition** depends on the human review; Qwen and Gemma must be judged with the same "
                 "rules (Richtig / Zu_allgemein in vergleich.csv).\n"
                 "* **Text task with RAG** uses the same USDA table as the reference values, so it measures lookup + "
                 "arithmetic more than nutrition knowledge.\n")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ======================================== Main ============================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=None, metavar="NAME=PATH",
                    help="result folder with 01_Recognition_Open ... 04_Nutrition_Text (repeatable)")
    ap.add_argument("--out", default=str(HERE / "comparison"))
    ap.add_argument("--basic-out", default=None, help="folder for the basic plots (default: <out>/basic)")
    args = ap.parse_args()

    candidates = dict(DEFAULT_MODELS) if not args.model else {
        a.split("=", 1)[0]: Path(a.split("=", 1)[1]) for a in args.model}
    models, missing = {}, []
    for name, path in candidates.items():
        if any(path.glob("0*/*/antworten/*.json")):
            models[name] = path
        else:
            missing.append(f"{name} (no answers in {path})")
    if not models:
        raise SystemExit("No results found: " + "; ".join(missing))
    names = list(models)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    refs = load_references()
    nut = nutrition_frame(models, refs)
    rec, kinds = recognition_frame(models, refs, load_categories())
    gt = ground_truth_frame(refs)
    met = nutrition_metrics(nut) if not nut.empty else pd.DataFrame()
    recm = pd.DataFrame([{"model": m, "task": t, "condition": c, **recognition_bootstrap(g)}
                         for (m, t, c), g in rec.groupby(["model", "task", "condition"], sort=False)]) \
        if not rec.empty else pd.DataFrame()
    tests = paired_tests(nut, names) if not nut.empty else pd.DataFrame()
    rtests = recognition_tests(rec) if not rec.empty else pd.DataFrame()

    save_table(gt, out / "tables" / "ground_truth.csv")
    save_table(nut, out / "tables" / "nutrition_per_case.csv")
    save_table(rec, out / "tables" / "recognition_per_meal.csv")
    save_table(met, out / "tables" / "nutrition_metrics.csv")
    save_table(recm, out / "tables" / "recognition_metrics.csv")
    save_table(tests, out / "tables" / "paired_tests_nutrition.csv")
    save_table(rtests, out / "tables" / "paired_tests_recognition.csv")
    tab = delta_table(met, names) if not met.empty else pd.DataFrame()
    save_table(tab, out / "tables" / "delta_table.csv")

    plt = setup_mpl()
    fig_dir = out / "figures"
    if not met.empty:
        fig_radar(plt, met, names, fig_dir)
        fig_delta_table(plt, tab, fig_dir)
        fig_error_bars(plt, met, names, fig_dir, "MAE")
        fig_error_bars(plt, met, names, fig_dir, "MAPE")
        for task in ("image", "text"):
            fig_scatter(plt, nut, met, names, fig_dir, task)
            fig_bland_altman(plt, nut, names, fig_dir, task)
        for task in ("image", "text"):
            fig_error_boxplot(plt, nut, names, fig_dir, task)
        fig_image_vs_text(plt, nut, names, fig_dir)
        fig_heatmap(plt, nut, names, fig_dir)
        fig_vs_ground_truth(plt, nut, names, fig_dir)
    fig_recognition(plt, recm, names, kinds, fig_dir)
    fig_dataset(plt, refs, fig_dir)
    fig_format(plt, nut, rec, names, fig_dir)
    write_summary(out, met, recm, tests, rtests, kinds, names, missing, gt)
    basic = Path(args.basic_out) if args.basic_out else out / "basic"
    basic.mkdir(parents=True, exist_ok=True)
    if not nut.empty:
        fig_error_boxplot(plt, nut, names, basic, "image", conds=("baseline", "cot"),
                          name="basic01_image_baseline_vs_cot", by_model=True)
    print(f"Models: {names}" + (f" | missing: {missing}" if missing else ""))
    print(f"Figures and tables written to {out.resolve()} (basic plots: {basic.resolve()})")


if __name__ == "__main__":
    main()
