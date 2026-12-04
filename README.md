# Food (Visual) Question Answering – Qwen vs. Gemma (DDDM group project)


We evaluate two pretrained vision-language models, **Qwen3.8-27B** and **Gemma 4 31B-it**, on food recognition and
nutrient estimation. There is **no training or fine-tuning**: "model development" is a prompting study (baseline vs.
four chain-of-thought strategies vs. CoT + retrieval of USDA FoodData Central entries).

| Task | Input | Cases |
|---|---|---:|
| `01_Recognition_Open` | meal image, open-ended food recognition | 20 |
| `02_Recognition_Closed` | meal image, choose from 34 categories | 20 |
| `03_Nutrition_Image` | meal image + correct food labels → energy, carbs, protein, fat | 20 |
| `04_Nutrition_Text` | text question with quantities → energy, carbs, protein, fat | 50 |

Both models write their results in the same folder layout (`<task>/<condition>/antworten/*.json`, `vergleich.csv`,
`kennzahlen.json`, `_details/run_config.json`), so they can be compared directly.

## Repository structure

| Folder | Content | Instructions |
|---|---|---|
| [`qwen/`](qwen/) | Qwen3.8-27B: code, frozen inputs, final results, summary, provenance | [`qwen/README.md`](qwen/README.md) |
| [`gemma/`](gemma/) | Gemma 4 31B-it: code, results, CoT ablation, Qwen vs. Gemma comparison | [`gemma/README.md`](gemma/README.md) |

Each folder is self-contained (own data copy, environment and SLURM scripts). All commands are run from inside the
respective folder.

## Reproducing the results

The detailed instructions are in each folder's README. Where to find each step:

| Step | Qwen (`qwen/`) | Gemma (`gemma/`) |
|---|---|---|
| Reproduce the submitted metrics / tables from the saved answers (CPU only, no model needed) | [README §1](qwen/README.md#1-reproduce-the-submitted-numerical-analysis-no-gpu): `scripts/verify_release.py`, `scripts/summarize_final.py` | [README "Quick start"](gemma/README.md#quick-start-this-repository): `evaluate_group_experiments.py`, `compare_cot_strategies.py`, `compare_models.py` |
| Data and preprocessing (ground truth, MEAL13 correction, USDA index, prompts, frozen RAG contexts) | [`data/README.md`](qwen/data/README.md), [docs/METHODOLOGY.md](qwen/docs/METHODOLOGY.md), `protocol/trials.json` | `build_fdc_index.py`, `group_common.py`, `data/` (see README "What is where") |
| Environment and model download | [README §2–3](qwen/README.md#2-install-the-inference-environment): `requirements.txt`, `scripts/download_model.py` | [README "Run on UBELIX"](gemma/README.md#run-on-ubelix): `setup_env.sh` |
| Inference (GPU, UBELIX) | [README §4](qwen/README.md#4-validate-and-run-inference): `scripts/reproduce.py`, `slurm/run.sbatch` | README "Run on UBELIX", "CoT ablation", "CoT + RAG with the chosen strategy": `run_group_experiments.py`, `run_group.sbatch`, `run_cot_ablation.sbatch`, `run_cot_rag.sbatch` |
| Evaluation (MAE / MAPE, recognition F1 with manual review) | [README §5](qwen/README.md#5-evaluate-a-new-run), [docs/EVALUATION.md](qwen/docs/EVALUATION.md) | [README "After the run"](gemma/README.md#after-the-run-locally-is-fine): `evaluate_group_experiments.py` |
| Analysis and figures | `scripts/plot_summary.py`, `analysis/final_summary/` | `compare_cot_strategies.py` → `comparison/cot_ablation/`, `compare_models.py` → `comparison/` |

Re-running inference is not needed to reproduce the reported numbers: all raw model answers are included.
Inference was run on the UBELIX cluster (University of Bern) on one NVIDIA H100 per job; the exact software
versions and model revisions are recorded in each folder (`qwen/provenance/`, `gemma/results/*/*/_details/run_config.json`).

## Data

The ground-truth workbooks (`Images GT.xlsx`, `Questions 50.xlsx`), the 34 closed-set categories and the USDA
FoodData Central index are included in `qwen/data/` and `gemma/data/`. The **20 original meal images are not
included**; obtain them from the course material and copy them unchanged (original file names) into
`qwen/data/Meal_Images/` and `gemma/Meal Images/` before running inference. They are not needed to reproduce the
metrics from the saved answers.

## Comparability between the two models

Both models use the same prompts, ground truth, closed-set categories, frozen USDA candidates and greedy decoding.
Known differences (image preprocessing, token budgets of the CoT strategies, which CoT + RAG strategies were run) are
listed in [`qwen/README.md`](qwen/README.md#rag-ground-truth-and-limitations) and in the "Quick start" and "Known
protocol differences" sections of [`gemma/README.md`](gemma/README.md).
