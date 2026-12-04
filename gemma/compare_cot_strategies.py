#!/usr/bin/env python3
"""
CoT ablation: compare the four CoT strategies (zero-shot, few-shot, structured, least-to-most; prompts in
data/cot_strategies.md) with the baseline prompt, per sub-task, to pick the strategy that goes into the CoT + RAG
stage. The earlier "cot" condition (agreed CoT v1, JSON-only output) is not part of this comparison.
Runs locally (CPU, a few seconds) on the answer files; metrics follow the same rules as evaluate_group_experiments.py
(invalid / truncated answers excluded from the nutrition errors, counted as empty predictions for recognition).

    python compare_cot_strategies.py                                  # Gemma (results/Gemma-4-31B-it)
    python compare_cot_strategies.py --model Gemma-4-31B-it=results/Gemma-4-31B-it --model Qwen3.8-27B=../qwen/results/final

Output: comparison/cot_ablation/<model>/
    fig_cot01_boxplot_nutrition_{image,text}   absolute error per case x 4 nutrients
    fig_cot02_change_vs_baseline_{image,text}  paired change of the MAE vs. the baseline in %, 95 % bootstrap CI;
                                               filled dot = Wilcoxon p < 0.05 after Holm correction (decision plot)
    fig_cot03_recognition_{open,closed}        micro F1 with 95 % bootstrap CIs
    tables/*.csv, summary.md      all metrics, paired tests, output reliability (valid answers, tokens, time) and
                                  the strategy ranking per sub-task
Recognition F1 uses the manually reviewed vergleich.csv (Richtig / Zu_allgemein); while a review is pending, the
figure and summary say "provisional".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_models import (
    B, GRID, INK, INK2, NUT_LABEL, NUT_SHORT, SEED, SURFACE, answer_records, holm, md_table,
    nutrition_frame, nutrition_metrics, prf_from, recognition_bootstrap, recognition_frame, save, save_table,
    setup_mpl,
)
from group_common import (
    ALL_TRIALS, COT_CONDITIONS, COT_LABELS, FIELDS, HERE, load_categories, load_references,
)

ARMS = ["baseline", *COT_CONDITIONS]
ARM_LABEL = {"baseline": "Baseline", **COT_LABELS}
ARM_FLAT = {a: l.replace("\n", " ") for a, l in ARM_LABEL.items()}
# Baseline = neutral reference; strategies = reference palette slots 1-4 in fixed order (validated as adjacent
# pairs).
ARM_COLOR = {"baseline": "#7a7974", "cot_zero_shot": "#2a78d6", "cot_few_shot": "#eb6834",
             "cot_structured": "#1baf7a", "cot_least_to_most": "#eda100"}
TASK_TITLE = {"image": "Image nutrition (correct labels given, 20 meals)",
              "text": "Text nutrition (50 questions)", "open": "Open-set recognition (20 images)",
              "closed": "Closed-set recognition (20 images, 34 categories)"}
TRIALS = [t for t in ALL_TRIALS if t.condition in ARMS]


# ===================================== Data ===============================================

def output_frame(root: Path) -> pd.DataFrame:
    """Per answer: validity, format, tokens (all stages), time - the cost / reliability side of the decision."""
    rows = []
    for t in TRIALS:
        for cid, r in answer_records(root / t.folder / t.condition).items():
            rows.append({"task": t.task, "condition": t.condition, "case": cid,
                         "valid": bool(r.get("schema_valid")) and not r.get("token_limit_reached"),
                         "strict_format": bool(r.get("strict_format_valid")),
                         "token_limit": bool(r.get("token_limit_reached")),
                         "json_status": r.get("json_status"),
                         "tokens": r.get("total_generated_tokens", r.get("generated_tokens")),
                         "seconds": r.get("elapsed_seconds")})
    return pd.DataFrame(rows)


def paired_change(nut: pd.DataFrame, b: int = B) -> pd.DataFrame:
    """Per task x nutrient x arm: MAE change vs. baseline in % on the cases valid in both arms, with a paired
    bootstrap CI (resampling cases) and a Wilcoxon signed-rank test, Holm-corrected within task x nutrient."""
    from scipy.stats import wilcoxon

    rows = []
    for (task, k), sub in nut.groupby(["task", "nutrient"], sort=False):
        base = sub[sub.condition == "baseline"].set_index("case")
        if base.empty:
            continue
        fam = []
        for arm in ARMS[1:]:
            a = sub[sub.condition == arm].set_index("case")
            if a.empty:
                continue
            both = base.index[base["valid"] & a.reindex(base.index)["valid"].fillna(False).astype(bool)]
            x, y = base.loc[both, "abs_error"].to_numpy(), a.loc[both, "abs_error"].to_numpy()
            row = {"task": task, "nutrient": k, "arm": arm, "n_paired": len(both),
                   "MAE_baseline": x.mean() if len(x) else np.nan, "MAE_arm": y.mean() if len(y) else np.nan}
            if len(both) and x.mean() > 0:
                idx = np.random.default_rng(SEED).integers(0, len(x), size=(b, len(x)))
                boots = 100 * (y[idx].mean(1) / np.maximum(x[idx].mean(1), 1e-12) - 1)
                row.update(change_pct=100 * (y.mean() / x.mean() - 1), ci_low=float(np.percentile(boots, 2.5)),
                           ci_high=float(np.percentile(boots, 97.5)))
            p = np.nan
            if len(both) >= 5 and np.any(x != y):
                p = float(wilcoxon(x, y).pvalue)
            row["p_wilcoxon"] = p
            fam.append(row)
        for r, padj in zip(fam, holm([r["p_wilcoxon"] for r in fam])):
            r["p_holm"] = padj
            r["significant_0.05"] = bool(padj < 0.05) if not np.isnan(padj) else False
        rows += fam
    return pd.DataFrame(rows)


def recognition_vs_baseline(rec: pd.DataFrame, b: int = B) -> pd.DataFrame:
    """Paired bootstrap (resampling meals) of the F1 difference arm - baseline."""
    rows = []
    for task, g in rec.groupby("task", sort=False):
        base = g[g.condition == "baseline"].set_index("case").sort_index()
        if base.empty:
            continue
        idx = np.random.default_rng(SEED).integers(0, len(base), size=(b, len(base)))
        f_base = prf_from(*(base[c].to_numpy(float)[idx].sum(1) for c in ("tp", "fp", "fn")))[2]
        for arm in ARMS[1:]:
            a = g[g.condition == arm].set_index("case").sort_index()
            if a.empty:
                continue
            f_arm = prf_from(*(a[c].to_numpy(float)[idx].sum(1) for c in ("tp", "fp", "fn")))[2]
            diff = f_arm - f_base
            d = float(prf_from(*(a[c].sum() for c in ("tp", "fp", "fn")))[2]
                      - prf_from(*(base[c].sum() for c in ("tp", "fp", "fn")))[2])
            lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
            rows.append({"task": task, "arm": arm, "F1_diff_vs_baseline": d, "ci_low": lo, "ci_high": hi,
                         "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# ===================================== Figures ============================================

def legend_handles(arms):
    from matplotlib.patches import Patch
    return [Patch(facecolor=ARM_COLOR[a], edgecolor=SURFACE, label=ARM_FLAT[a]) for a in arms]


def fig_boxplot(plt, nut: pd.DataFrame, task: str, out: Path, model: str):
    """One figure per nutrition sub-task: 1 x 4 nutrients."""
    nut = nut[nut.task == task]
    if nut.empty:
        return
    arms = [a for a in ARMS if (nut.condition == a).any()]
    fig, axes = plt.subplots(1, len(FIELDS), figsize=(13, 4.3))
    for ax, k in zip(axes, FIELDS):
        sub = nut[(nut.nutrient == k) & nut.valid]
        for x, arm in enumerate(arms):
            v = sub[sub.condition == arm].abs_error.dropna().to_numpy()
            if not len(v):
                continue
            ax.boxplot(v, positions=[x], widths=0.62, patch_artist=True, showmeans=True,
                       boxprops={"facecolor": ARM_COLOR[arm], "edgecolor": SURFACE, "linewidth": 1.2},
                       medianprops={"color": INK, "linewidth": 1.4}, whiskerprops={"color": INK2},
                       capprops={"color": INK2},
                       meanprops={"marker": "D", "markerfacecolor": SURFACE, "markeredgecolor": INK,
                                  "markersize": 4},
                       flierprops={"marker": "o", "markersize": 3, "markerfacecolor": INK2,
                                   "markeredgecolor": "none", "alpha": 0.6})
        ax.set_xticks(range(len(arms)), [""] * len(arms))
        ax.grid(axis="x", visible=False)
        ax.set_ylim(bottom=0)
        ax.set_title(NUT_LABEL[k])
        if k == FIELDS[0]:
            ax.set_ylabel("Absolute error per case (kcal)")
        elif k == FIELDS[1]:
            ax.set_ylabel("Absolute error per case (g)")
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.legend(handles=legend_handles(arms), loc="lower center", ncol=len(arms), bbox_to_anchor=(0.5, 0.825))
    fig.suptitle(f"{model}: {TASK_TITLE[task]} – absolute error per {'meal' if task == 'image' else 'question'}\n"
                 "CoT strategies vs. baseline (box = IQR, line = median, ◇ = mean = MAE)", color=INK, y=0.99)
    save(fig, out, f"fig_cot01_boxplot_nutrition_{task}")


def fig_change(plt, chg: pd.DataFrame, task: str, out: Path, model: str):
    """One figure per nutrition sub-task: forest plot of the paired MAE change vs. the baseline."""
    if chg.empty or "change_pct" not in chg:
        return
    chg = chg[chg.task == task]
    arms = [a for a in ARMS[1:] if (chg.arm == a).any()]
    if not arms:
        return
    n_rows = len(FIELDS) * (len(arms) + 1)
    height = 0.26 * n_rows + 2.4
    head = 1 - 1.3 / height                 # fixed ~1.3 in header for title + legend, whatever the row count
    fig, ax = plt.subplots(figsize=(7.2, height))
    ticks, labels = [], []
    for gi, k in enumerate(FIELDS):
        top = gi * (len(arms) + 1)
        ticks.append(top + (len(arms) - 1) / 2)
        labels.append(NUT_SHORT[k])
        if gi:
            ax.axhline(top - 1, color=GRID, linewidth=0.8)
        for j, arm in enumerate(arms):
            r = chg[(chg.nutrient == k) & (chg.arm == arm)]
            if r.empty or np.isnan(r.change_pct.iloc[0]):
                continue
            r = r.iloc[0]
            y = top + j
            ax.plot([r.ci_low, r.ci_high], [y, y], color=ARM_COLOR[arm], linewidth=2, solid_capstyle="round")
            ax.plot(r.change_pct, y, "o", markersize=8, color=ARM_COLOR[arm],
                    markerfacecolor=ARM_COLOR[arm] if r["significant_0.05"] else SURFACE,
                    markeredgewidth=2, zorder=3)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(n_rows - 1, -1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in MAE vs. baseline (%)  ← better | worse →")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=ARM_COLOR[a], marker="o", markersize=8, linewidth=2, label=ARM_FLAT[a])
               for a in arms]
    handles += [Line2D([], [], color=INK2, marker="o", markersize=8, linestyle="none", label="p < 0.05 (Holm)"),
                Line2D([], [], color=INK2, marker="o", markersize=8, markerfacecolor=SURFACE, markeredgewidth=2,
                       linestyle="none", label="not significant")]
    fig.tight_layout(rect=(0, 0, 1, head))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, head + 0.005), fontsize=8)
    fig.suptitle(f"{model}: {TASK_TITLE[task]}\nMAE relative to the baseline, paired per case (95 % bootstrap CI)",
                 color=INK, y=0.99)
    save(fig, out, f"fig_cot02_change_vs_baseline_{task}")


def fig_recognition(plt, recm: pd.DataFrame, kinds: dict, task: str, out: Path, model: str):
    """One figure per recognition sub-task: micro F1 per arm with 95 % bootstrap CI."""
    if recm.empty:
        return
    recm = recm[recm.task == task]
    arms = [a for a in ARMS if (recm.condition == a).any()]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pending = False
    base = recm[recm.condition == "baseline"]
    if not base.empty:
        ax.axhline(base.f1.iloc[0], color=ARM_COLOR["baseline"], linewidth=1, linestyle="--")
    for x, arm in enumerate(arms):
        r = recm[recm.condition == arm].iloc[0]
        lo, hi = r.f1_ci
        ax.plot([x, x], [lo, hi], color=ARM_COLOR[arm], linewidth=2, solid_capstyle="round")
        ax.plot(x, r.f1, "o", markersize=9, color=ARM_COLOR[arm],
                markerfacecolor=ARM_COLOR[arm], markeredgewidth=2, zorder=3)
        ax.annotate(f"{r.f1:.2f}", (x, hi), textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=8, color=INK2)
        if kinds.get((model, task, arm)) == "unreviewed":
            pending = True
            ax.annotate("not reviewed", (x, lo), textcoords="offset points", xytext=(0, -12), ha="center",
                        fontsize=7, color=INK2)
    ax.set_xticks(range(len(arms)), [ARM_LABEL[a] for a in arms], fontsize=7.5)
    ax.set_xlim(-0.6, len(arms) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Micro F1 (95 % bootstrap CI)")
    fig.suptitle(f"{model}: {TASK_TITLE[task]}\nmicro F1 per CoT strategy (dashed = baseline)"
                 + (" – PROVISIONAL, review pending" if pending else ""), color=INK)
    fig.tight_layout()
    save(fig, out, f"fig_cot03_recognition_{task}")


# ===================================== Summary ============================================

def ci_str(v, lo, hi, fmt=".1f"):
    return f"{v:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]" if not np.isnan(v) else "–"


def write_summary(out, model, met, chg, recm, rdiff, outp, kinds):
    L = [f"# CoT ablation – {model}", "",
         "Arms: **Baseline** (agreed prompt, JSON only) and the four strategies of `data/cot_strategies.md`, "
         "which write their reasoning before `FINAL ANSWER: {json}` (token budget per run_config.json: Gemma 2048, Qwen 4096 new tokens): "
         + ", ".join(f"**{COT_LABELS[c]}**" for c in COT_CONDITIONS) + ".",
         "", "Nutrition = images with the correct labels given (20) and text questions (50); recognition = 20 images. "
         "With n = 20 most CIs are wide: treat a ranking without a significant difference as a tendency.", ""]
    picks = []

    # Recognition
    if not recm.empty:
        L += ["## Recognition (micro F1, 95 % bootstrap CI)", ""]
        rows = []
        for task in ("open", "closed"):
            g = recm[recm.task == task]
            if g.empty:
                continue
            for _, r in g.iterrows():
                d = rdiff[(rdiff.task == task) & (rdiff.arm == r.condition)] if not rdiff.empty else pd.DataFrame()
                rows.append({"task": task, "arm": ARM_FLAT[r.condition], "F1 [CI]": ci_str(r.f1, *r.f1_ci, ".3f"),
                             "precision": f"{r.precision:.3f}", "recall": f"{r.recall:.3f}",
                             "fully correct meals": f"{int(round(r.meal_accuracy * r.n_meals))}/{r.n_meals}",
                             "ΔF1 vs baseline [CI]": ci_str(d.F1_diff_vs_baseline.iloc[0], d.ci_low.iloc[0],
                                                             d.ci_high.iloc[0], "+.3f") if len(d) else "",
                             "review": kinds.get((model, task, r.condition), "")})
            strat = g[g.condition.isin(COT_CONDITIONS)].sort_values(["f1", "meal_accuracy"], ascending=False)
            if len(strat):
                best = strat.iloc[0]
                d = rdiff[(rdiff.task == task) & (rdiff.arm == best.condition)]
                sig = bool(len(d) and d.ci_excludes_0.iloc[0])
                provisional = any(kinds.get((model, task, c)) == "unreviewed" for c in g.condition)
                picks.append(f"- **{'Open' if task == 'open' else 'Closed'}-set recognition:** {COT_LABELS[best.condition]}"
                             f" (F1 {best.f1:.3f}; {'CI of the difference to the baseline excludes 0' if sig else 'not significantly different from the baseline'})"
                             + (" – PROVISIONAL, recognition review pending" if provisional else ""))
        L += [md_table(pd.DataFrame(rows)), ""]

    # Nutrition
    if not met.empty:
        L += ["## Nutrition: MAE / MAPE per arm", ""]
        for task in ("image", "text"):
            g = met[met.task == task]
            if g.empty:
                continue
            rows = []
            for arm in ARMS:
                a = g[g.condition == arm]
                if a.empty:
                    continue
                row = {"arm": ARM_FLAT[arm], "valid": f"{a.n_valid.iloc[0]}/{a.n_cases.iloc[0]}"}
                for _, r in a.iterrows():
                    row[f"{NUT_SHORT[r.nutrient]} MAE"] = f"{r.MAE:.1f}"
                    row[f"{NUT_SHORT[r.nutrient]} MAPE %"] = f"{r.MAPE:.1f}"
                c = chg[(chg.task == task) & (chg.arm == arm)] if arm != "baseline" else pd.DataFrame()
                row["mean MAE change vs baseline"] = f"{c.change_pct.mean():+.1f} %" if len(c) else ""
                rows.append(row)
            L += [f"### {TASK_TITLE[task]}", "", md_table(pd.DataFrame(rows)), ""]
            c = chg[(chg.task == task) & chg.arm.isin(COT_CONDITIONS)]
            if len(c):
                rank = c.groupby("arm").change_pct.mean().sort_values()
                best = rank.index[0]
                sig = c[(c.arm == best) & c["significant_0.05"]]
                picks.append(f"- **{'Image' if task == 'image' else 'Text'} nutrition:** {COT_LABELS[best]} "
                             f"(mean MAE change {rank.iloc[0]:+.1f} % over the 4 nutrients; significant for "
                             f"{', '.join(NUT_SHORT[k] for k in sig.nutrient) or 'no nutrient'})"
                             + (" – note: no strategy beats the baseline on average" if rank.iloc[0] > 0 else ""))
        c = chg[chg.arm.isin(COT_CONDITIONS)]
        if len(c):
            rank = c.groupby("arm").change_pct.mean().sort_values()
            picks.append(f"- **Nutrition overall (image + text, the input to the CoT + RAG stage):** "
                         f"{COT_LABELS[rank.index[0]]} (mean MAE change {rank.iloc[0]:+.1f} % over 8 task x nutrient "
                         "cells). Ranking: " + " < ".join(f"{COT_LABELS[a]} ({v:+.1f} %)" for a, v in rank.items()))

        L += ["## Paired change of the MAE vs. baseline", "",
              "Cases valid in both arms; CI = paired bootstrap over cases; p = Wilcoxon signed-rank on the absolute "
              "errors, Holm-corrected within task x nutrient.", ""]
        t = chg.copy()
        t["arm"] = t.arm.map(ARM_FLAT)
        t["nutrient"] = t.nutrient.map(NUT_SHORT)
        L += [md_table(t[["task", "nutrient", "arm", "n_paired", "MAE_baseline", "MAE_arm", "change_pct", "ci_low",
                          "ci_high", "p_wilcoxon", "p_holm", "significant_0.05"]]), ""]

    # Output reliability / cost
    if not outp.empty:
        g = outp.groupby(["task", "condition"], sort=False)
        rel = g.agg(answers=("case", "size"), valid=("valid", "sum"), strict_format=("strict_format", "sum"),
                    token_limit=("token_limit", "sum"), median_tokens=("tokens", "median"),
                    mean_seconds=("seconds", "mean")).reset_index()
        rel["condition"] = rel.condition.map(ARM_FLAT)
        L += ["## Output reliability and cost", "",
              "valid = usable answer (schema valid, not truncated); strict_format = clean JSON (baseline) or clean "
              "JSON right after `FINAL ANSWER:` (strategies); tokens = all stages (least-to-most: 2 turns).", "",
              md_table(rel, ".0f"), ""]

    L[6:6] = ["## Best strategy per sub-task", "", *(picks or ["- (no CoT-ablation results yet)"]), ""]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ======================================= Main =============================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=None, metavar="NAME=PATH",
                    help="result folder with 01_Recognition_Open ... 04_Nutrition_Text (repeatable)")
    ap.add_argument("--out", default=str(HERE / "comparison" / "cot_ablation"))
    args = ap.parse_args()
    models = ({"Gemma-4-31B-it": HERE / "results" / "Gemma-4-31B-it"} if not args.model else
              {a.split("=", 1)[0]: Path(a.split("=", 1)[1]) for a in args.model})
    refs, categories = load_references(), load_categories()
    plt = setup_mpl()
    done = 0
    for model, root in models.items():
        if not any(any(root.glob(f"0*/{c}/antworten/*.json")) for c in COT_CONDITIONS):
            print(f"{model}: no CoT-ablation answers in {root} – skipped")
            continue
        out = Path(args.out) / model
        (out / "tables").mkdir(parents=True, exist_ok=True)
        nut = nutrition_frame({model: root}, refs, TRIALS)
        rec, kinds = recognition_frame({model: root}, refs, categories, TRIALS)
        met = nutrition_metrics(nut) if not nut.empty else pd.DataFrame()
        recm = pd.DataFrame([{"model": model, "task": t, "condition": c, **recognition_bootstrap(g)}
                             for (t, c), g in rec.groupby(["task", "condition"], sort=False)]) if not rec.empty \
            else pd.DataFrame()
        chg = paired_change(nut) if not nut.empty else pd.DataFrame()
        rdiff = recognition_vs_baseline(rec) if not rec.empty else pd.DataFrame()
        outp = output_frame(root)
        for name, df in (("nutrition_per_case", nut), ("nutrition_metrics", met), ("recognition_per_meal", rec),
                         ("recognition_metrics", recm), ("change_vs_baseline", chg),
                         ("recognition_vs_baseline", rdiff), ("output_reliability_per_answer", outp)):
            save_table(df, out / "tables" / f"{name}.csv")
        for old in out.glob("fig_cot0*.png"):      # figures are rewritten per sub-task, drop stale PNGs
            old.unlink()
        if not nut.empty:
            for task in ("image", "text"):
                fig_boxplot(plt, nut, task, out, model)
                fig_change(plt, chg, task, out, model)
        for task in ("open", "closed"):
            fig_recognition(plt, recm, kinds, task, out, model)
        write_summary(out, model, met, chg, recm, rdiff, outp, kinds)
        print(f"{model}: figures, tables and summary.md written to {out.resolve()}")
        done += 1
    if not done:
        raise SystemExit("No CoT-ablation results found. Run run_cot_ablation.sbatch first.")


if __name__ == "__main__":
    main()
