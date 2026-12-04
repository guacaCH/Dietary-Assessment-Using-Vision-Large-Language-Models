# Gemma 4 31B – food recognition and nutrient estimation (DDDM group project)

Runs **Gemma 4 31B-it** with *exactly* the same protocol as the teammate's **Qwen3.8-27B** runs
("agreed CoT v1": same prompts, CoT text, frozen USDA RAG contexts, greedy decoding,
256 new tokens, no native thinking, strict JSON parsing) and writes the results in the **same folder layout and
file format**, so both models can be compared directly. The Qwen code and results are in [`../qwen`](../qwen/README.md).

## Quick start (this repository)

All commands below are run from this `gemma/` folder.

**Submitted results** (no need to re-run anything):
- `results/Gemma-4-31B-it/` – raw answers, `vergleich.csv` (manually reviewed for recognition), `kennzahlen.json`
  and `_details/run_config.json` for every task × condition.
- `comparison/cot_ablation/Gemma-4-31B-it/` – CoT-strategy ablation (`summary.md`, `decision.md`, figures, tables).
- `comparison/` – Qwen vs. Gemma figures/tables for baseline / CoT / CoT + RAG (agreed CoT v1).
- `results/*.json` (top level) – outputs of the older standalone pipeline (`meal_nutrition.py`, see appendix);
  not used for the group comparison.

**Reproduce the metrics, tables and figures from the submitted answers (CPU only, a few minutes):**
```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy matplotlib openpyxl scikit-learn
python evaluate_group_experiments.py        # MAE / MAPE / F1 -> kennzahlen.json, vergleich.csv (keeps the manual review)
python compare_cot_strategies.py            # CoT ablation -> comparison/cot_ablation/Gemma-4-31B-it/
python compare_models.py --out comparison_rerun   # Qwen vs. Gemma -> comparison_rerun/ (Qwen read from ../qwen/results/final)
```
Note: `../qwen/results/final` contains Qwen's baseline and the four CoT strategies (+ RAG), but not Qwen's earlier
agreed-CoT-v1 `cot` / `cot_rag` runs. The committed `comparison/` figures were generated with those earlier Qwen
results, so a re-run of `compare_models.py` reproduces the Gemma side and the Qwen baseline only. To compare the CoT
ablation of both models: `python compare_cot_strategies.py --model Gemma-4-31B-it=results/Gemma-4-31B-it --model
Qwen3.8-27B=../qwen/results/final`.

**Inputs:** `data/` holds the supplied ground truth (`Images GT.xlsx`, `Questions 50.xlsx`), the 34 closed-set
categories, the USDA index (`data/fdc_index.csv`), the prompts (`data/CoT.md`, `data/cot_strategies.md`) and Qwen's
frozen protocol (`data/shared_protocol/`). The 20 original meal images are **not** in Git (same as `../qwen`); copy
them unchanged (original file names) into `Meal Images/` before running inference.

**Recorded environment of the submitted runs** (from `_details/run_config.json`): UBELIX, 1 × NVIDIA H100 NVL,
Python 3.11 (conda env `gemma4`, see `setup_env.sh`), torch 2.14.1+cu130, transformers 5.22.1 (baseline / cot /
cot_rag, job 20788056) and 5.22.2 (CoT ablation jobs 21527077–21527080, CoT + RAG few-shot job 22470585), bf16, SDPA,
greedy decoding, model `google/gemma-4-31B-it` at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`
(`setup_env.sh` downloads exactly this revision). Greedy decoding does not guarantee bit-identical outputs on other
software / hardware.

**Differences to the Qwen ablation** (see `../qwen/README.md`): Gemma's four CoT strategies used up to 2048 new
tokens (Qwen: 4096), and Gemma's CoT + RAG stage was run with the selected strategy only (`cot_rag_few_shot`), plus
the agreed `cot_rag`; Qwen ran CoT + RAG for all four strategies.

| Folder (in `results/Gemma-4-31B-it/`) | Conditions | Cases | Task |
|---|---|---|---|
| `01_Recognition_Open` | baseline, cot | 20 images | 1a open-ended recognition |
| `02_Recognition_Closed` | baseline, cot | 20 images | 1b closed set (34 categories, `data/closed_set_categories.json`) |
| `03_Nutrition_Image` | baseline, cot, cot_rag | 20 images | 2 energy + macros, correct labels given |
| `04_Nutrition_Text` | baseline, cot, cot_rag | 50 questions | energy + macros from the free-text questions |

Plus the **CoT ablation** (see [below](#cot-ablation-4-cot-strategies)): `cot_zero_shot`, `cot_few_shot`,
`cot_structured`, `cot_least_to_most` in each of the four folders.

Each trial folder: `antworten/<ID>.json` (raw answer, parsed JSON, prompt messages, validation), `vergleich.csv`,
`kennzahlen.json`, `QUELLE.txt`, `_details/run_config.json` (+ `retrieval.json`, `error_analysis.json`).

## What is where
| File | Purpose |
|---|---|
| `data/cot_strategies.md` | **editable prompts of the 4 CoT-ablation strategies** + final-answer format |
| `run_cot_ablation.sbatch` | SLURM job for the CoT ablation only (run + evaluation + ablation plots) |
| `run_cot_rag.sbatch` | SLURM job for CoT + RAG with one chosen strategy (`COT_STRATEGY=few_shot`, …) → `cot_rag_<strategy>` |
| `compare_cot_strategies.py` | CoT-ablation plots, tables and strategy ranking → `comparison/cot_ablation/<model>/` |
| `group_common.py` | prompts (built from `data/CoT.md` and `data/cot_strategies.md`), ground truth (`data/Images GT.xlsx`, `data/Questions 50.xlsx`, MEAL13 carb correction), RAG context, JSON parsing |
| `run_group_experiments.py` | GPU run of all 10 trials (290 answers) – model loaded once, resumable |
| `evaluate_group_experiments.py` | MAE / MAPE / signed error, open- and closed-set `vergleich.csv` to check by hand → teammate's `kennzahlen.json` / `vergleich.csv` |
| `compare_models.py` | Qwen vs Gemma figures (Coburn et al. 2025 style) + reliability statistics → `comparison/` |
| `run_group.sbatch` | SLURM job for UBELIX (run + evaluation) |
| `data/shared_protocol/` | teammate's frozen RAG candidates (`retrieval.json`) and frozen messages (used to verify our prompts byte-for-byte), Qwen open-set judgments (only as review suggestions) |

**RAG** uses `data/fdc_index.csv` (5431 USDA FNDDS entries, identical file to the teammate's): the same USDA
candidates per food / question as for Qwen (top 3), with all per-100 g values read from that CSV.
Before every run, `run_group_experiments.py` rebuilds all prompts and checks that the CoT and CoT+RAG prompts are
identical to the teammate's frozen ones; it stops if anything differs.

## Run on UBELIX
Copy the whole `gemma` folder to UBELIX (incl. `Meal Images/` with the 20 images, and `data/`), then on the login node:
```bash
MODEL_DIR=/path/with/space/gemma-4-31B-it bash setup_env.sh      # once: conda env + model download (~62 GB)
module load Anaconda3; eval "$(conda shell.bash hook)"; conda activate gemma4
python run_group_experiments.py --dry-run --limit 2               # 10 s check without GPU -> results/dry_run/
mkdir -p logs
sbatch --export=ALL,MODEL_DIR=/path/with/space/gemma-4-31B-it run_group.sbatch
squeue --me
tail -f logs/gemma4-group_<jobid>.out
```
Only a part: `sbatch --export=ALL,TASKS=image,text,CONDITIONS=cot_rag run_group.sbatch`. A job that crashed or
timed out can be resubmitted; existing answers are skipped (`--redo` overwrites).

## After the run (locally is fine)
1. Copy `results/Gemma-4-31B-it` back into this folder.
2. `python evaluate_group_experiments.py` (already run by the job; re-run after step 3).
3. **Recognition review** (Tasks 1a and 1b): open `vergleich.csv` in
   `results/Gemma-4-31B-it/01_Recognition_Open/{baseline,cot}/` and `02_Recognition_Closed/{baseline,cot}/`
   (same columns as the teammate's `01_Recognition_Open/baseline/vergleich.csv`). Per meal check the three counts,
   counted per **reference** item: `Richtig` (correctly recognised), `Zu_allgemein` (only recognised too
   generally, e.g. "meat", "cheese", or "Mashed Potato" for "Mashed Potato with gravy") and
   `Falsch_oder_nicht_erkannt` (wrong or missed). The three must add up to `Anzahl_Referenz`; otherwise the
   evaluation stops and lists the rows to fix (an empty `Falsch_oder_nicht_erkannt` is recomputed instead).
   Pre-filled suggestions: open set from the teammate's Qwen judgments where Gemma gave the same answer, and from
   identical names; closed set from the exact category match. `Bewertungsnotizen` explains each suggestion.
   After checking a meal, delete `[ungeprueft]` at the start of its note. Save as CSV (semicolon) and re-run
   `python evaluate_group_experiments.py --tasks recognition` (only the recognition folders; `--conditions
   baseline,cot_few_shot` narrows it further): TP/FP/FN, `Vollstaendig_richtig` and `kennzahlen.json` are
   recomputed from your values, and your edits are kept. Then re-run step 4 / `compare_cot_strategies.py` so the
   figures pick up the new numbers. The `.xlsx` copies are never read or updated. `kennzahlen.json` stays marked as provisional (`unchecked_meal_ids`) while any meal is unchecked; the
   automatic exact-match scoring stays available under `_details/`. Details: `BEWERTUNG_LESEN.txt` in each folder.
4. `python compare_models.py` → `comparison/figures/*.png`, `comparison/tables/*.csv`, `comparison/summary.md`.

### Figures (`compare_models.py`)
* `fig01_radar_delta` – Coburn et al. Fig. 6/7/11 style radar: MAE (solid) / MAPE (dashed) of CoT and CoT+RAG
  relative to the baseline prompt, per task × nutrient; inside the ring = better.
* `fig02_delta_table_{image,text}` – Coburn Table II style: baseline errors, ↓/↑ change per scheme (green/red).
* `fig03_mae_ci`, `fig04_mape_ci`, `fig05_recognition` – metrics with **95 % bootstrap confidence intervals**.
* `fig06_scatter_*` (Lin's CCC, ±20 % band), `fig07_bland_altman_*` (bias, limits of agreement).
* `fig08_error_boxplot_{image,text}` – boxplots of the absolute error per case (all 20 meals / all 50 questions, no
  plastic/real split) for every model × condition; ◇ = mean = MAE.
* `fig09_per_case_heatmap`, `fig10_dataset_overview`, `fig11_format` (JSON compliance).
* `fig12_estimate_vs_ground_truth` – mean estimate per model × condition next to the mean ground truth (95 % CIs);
  `fig09` labels each case with its ground-truth energy. `tables/ground_truth.csv` lists the reference foods and
  nutrient values per meal / question; `summary.md` has a ground-truth section and a "mean est. / GT" column.
* `fig13_image_vs_text` – absolute % error of images (filled) vs. questions (outline) per model × condition.
* `comparison/basic/basic01_image_baseline_vs_cot` – simple boxplots of the image error, Baseline vs. CoT,
  Qwen vs. Gemma (`--basic-out` changes the folder).
* `summary.md`: all metrics with CIs, paired Wilcoxon tests (Holm-corrected) and paired-bootstrap F1 differences,
  plus notes on how reliable the comparison is (n = 20 images / 50 questions).

### Known protocol differences between the models (documented in `run_config.json`)
* Image preprocessing: each model's own processor (Qwen used min/max pixels 200704/1003520).
* Qwen baselines (image + recognition) come from the earlier job 19704328; their prompts are identical to ours.
* Image CoT+RAG has stronger JSON instructions (system prompt) than image baseline/CoT – inherited from the
  teammate's protocol, kept for comparability.

---

# CoT ablation (4 CoT strategies)

Following the supervisor's feedback, CoT is treated as an ablation: four CoT prompting strategies are compared with
the baseline, separately for each sub-task (open-set recognition, closed-set recognition, image nutrition with the
correct labels given, text nutrition). The best strategy then goes into the CoT + RAG stage (not part of this step).

| Condition (folder) | Strategy | Reference | What the prompt does |
|---|---|---|---|
| `cot_zero_shot` | Zero-shot CoT | Kojima et al. 2022 | task + "Let's think step by step." – no steps given |
| `cot_few_shot` | Few-shot CoT | Wei et al. 2022 | 2 worked examples (input → reasoning → answer) before the task |
| `cot_structured` | Structured / task-specific CoT | Khlaisamniang et al. 2025; Bhatambarekar & Sarkar 2026 | explicit food-analysis steps: identify → portion → per-100 g USDA values → compute → sanity checks (same steps as `data/CoT.md`) |
| `cot_least_to_most` | Least-to-most | Zhou et al. 2022 | 2 turns: (1) decompose into simpler subquestions, (2) solve them in order, reusing earlier answers |

The existing `cot` condition (agreed CoT v1) stays as it is but is not part of the ablation comparison.
**Important difference:** in `cot` the prompt also demands "only JSON, no explanations" with a 256-token limit, so
Gemma never writes the steps out (its answers are ~50 tokens of JSON). The four ablation strategies instead let the
model **write its reasoning first** and end with a line `FINAL ANSWER: {json}` (up to 2048 new tokens), which is
what CoT prompting means in the cited papers. Baseline and `cot_rag` are not re-run.

### Editing the prompts
All strategy texts are in [`data/cot_strategies.md`](data/cot_strategies.md) – edit it, no code change needed. The
header of the file explains the format: one `# strategy: <name>` block per strategy, one `## <section>` per sub-task
(`recognition_open`, `recognition_closed`, `nutrition_image`, `nutrition_text`; `recognition` / `nutrition` work as
fallbacks), `## <section> / stage N` for multi-turn strategies, and the placeholders `{task}` (task text with labels /
question / allowed categories) and `{answer_format}` (the `# answer_format` block, which must keep the
`FINAL ANSWER:` marker). The file is validated before the model is loaded, and its SHA-256 is stored in each
`_details/run_config.json`. After editing, delete the affected `cot_<strategy>` folders (or use `--redo`), since
existing answers are skipped.

Design choices (documented in `run_config.json`): few-shot examples are described in words (no example photos;
none of the example foods is a test meal, nutrient values from `data/fdc_index.csv`); the closed-set few-shot
examples use their own small category lists, so they don't hint at the real categories; least-to-most is the
zero-shot variant (no decomposition exemplars), so its effect is not mixed with the effect of examples.

### Parsing
`group_common.parse_reasoned`: the JSON after the **last** `FINAL ANSWER:` is the answer (`json_status =
final_answer_json`, counts as format-valid; `final_answer_json_with_extra_text` if Markdown is around it). Without a
usable marker the last JSON object of the answer is used (`last_json_without_marker`, not format-valid but still
scored). Truncated (2048-token limit) or unparseable answers are excluded as before. Least-to-most records keep both
turns in `stages`.

### Run on UBELIX (only the CoT strategies)
```bash
python run_group_experiments.py --dry-run --limit 2 --conditions cot_ablation   # 10 s check without GPU
mkdir -p logs
sbatch --export=ALL,MODEL_DIR=/path/with/space/gemma-4-31B-it run_cot_ablation.sbatch
```
4 × 110 answers with written-out reasoning take several hours (time limit 16 h; ~18 tokens/s on an H100). One job per
strategy also works (shorter, can run in parallel):
```bash
for s in zero_shot few_shot structured least_to_most; do
  sbatch --time=06:00:00 --export=ALL,MODEL_DIR=/path/with/space/gemma-4-31B-it,CONDITIONS=cot_$s run_cot_ablation.sbatch
done
```
`ABLATION_MAX_NEW_TOKENS` (default 2048) can be passed the same way via `--export`.

### After the run
1. Copy `results/Gemma-4-31B-it` back and run `python evaluate_group_experiments.py`.
2. Review recognition in `01_Recognition_Open/cot_*/vergleich.csv` and `02_Recognition_Closed/cot_*/vergleich.csv`
   (same procedure as above). Meals where a strategy gave **exactly the same prediction** as an already reviewed
   condition of the same task get that verdict automatically (note "uebernommen aus …"), and empty / invalid
   answers are scored as empty automatically – only the remaining `[ungeprueft]` meals need checking.
3. `python compare_cot_strategies.py` → `comparison/cot_ablation/Gemma-4-31B-it/`
   (`--model NAME=PATH` repeatable, e.g. `--model Qwen3.8-27B=../qwen/results/final` for the teammate's Qwen results):
   One figure per sub-task (PNG):
   * `fig_cot01_boxplot_nutrition_image` / `_text` – boxplots of the absolute error per meal / question × 4
     nutrients, for Baseline and the 4 strategies (◇ = mean = MAE).
   * `fig_cot02_change_vs_baseline_image` / `_text` – **decision plot**: change of the MAE vs. the baseline in %,
     paired per case, 95 % bootstrap CI; filled dot = Wilcoxon signed-rank p < 0.05 (Holm-corrected per task ×
     nutrient).
   * `fig_cot03_recognition_open` / `_closed` – micro F1 with 95 % bootstrap CIs (marked "not reviewed" while a
     review is pending).
   * `summary.md` – **best strategy per sub-task** (recognition: highest F1; nutrition: lowest mean MAE change over
     the 4 nutrients; plus the overall nutrition pick for the CoT + RAG stage), all metrics, paired tests, and output
     reliability / cost (valid answers, format, token-limit hits, median tokens, seconds per answer).
     `tables/*.csv` hold the same numbers.

`compare_models.py` (Qwen vs. Gemma, figures 1–13) is unchanged and still only uses baseline / cot / cot_rag.

## CoT + RAG with the chosen strategy (`--cot-strategy`)
The strategy picked in the ablation goes into the CoT + RAG stage. Choose it with one parameter:
`zero_shot`, `few_shot`, `structured` or `least_to_most`. The prompt is that strategy's prompt from
`data/cot_strategies.md`, with the same frozen USDA candidates as `cot_rag` added to the task text (without the
"Return only the requested total-nutrition JSON." sentence, so the model can write its reasoning before
`FINAL ANSWER:`). Only the two nutrition tasks. Each strategy gets its own folder,
`03_Nutrition_Image/cot_rag_<strategy>` and `04_Nutrition_Text/cot_rag_<strategy>`, so switching strategy never
overwrites earlier results; the agreed `cot_rag` (identical to Qwen) is not touched.
```bash
python run_group_experiments.py --dry-run --limit 2 --cot-strategy few_shot     # local check, no GPU
sbatch --export=ALL,MODEL_DIR=/path/with/space/gemma-4-31B-it,COT_STRATEGY=few_shot,LIMIT=2 run_cot_rag.sbatch  # test run
sbatch --export=ALL,MODEL_DIR=/path/with/space/gemma-4-31B-it,COT_STRATEGY=few_shot run_cot_rag.sbatch          # full run
sbatch --export=ALL,MODEL_DIR=/path/with/space/gemma-4-31B-it,COT_STRATEGY=structured run_cot_rag.sbatch        # other strategy
```
The job evaluates its folders at the end (`evaluate_group_experiments.py --tasks nutrition --conditions
cot_rag_<strategy>`). After a `LIMIT=2` test, the full run simply adds the missing cases (existing answers are
skipped); use `REDO=1` if you changed `data/cot_strategies.md` in between. For the effect of RAG, compare
`cot_rag_<strategy>` with `cot_<strategy>` (same prompt without USDA entries). The comparison figures
(`compare_models.py`, `compare_cot_strategies.py`) do not plot the `cot_rag_<strategy>` folders yet; their numbers are
in each folder's `kennzahlen.json` / `vergleich.csv`.

---

# Appendix: standalone pipeline (`meal_nutrition.py`, older, not used for the group comparison)

## Important: the VS Code terminal is the login node
Installing, downloading and editing are fine there. **Running the model is not** – it must go through
SLURM (`sbatch` or `srun`) to land on a GPU node.

## 1. Environment + model (once)
```bash
MODEL_DIR=/path/with/space/gemma-4-31B-it bash setup_env.sh
```
Use the **instruction-tuned** model `google/gemma-4-31B-it` (not the base `gemma-4-31B`, which does not follow
instructions or return JSON reliably). The weights are ~62 GB in bf16, so put them in your workspace rather than
`$HOME` (check with `quota`). If you already downloaded it, just point `MODEL_DIR` to that folder.

## 2. Quick test without a GPU
```bash
module load Anaconda3; eval "$(conda shell.bash hook)"; conda activate gemma4
python meal_nutrition.py --condition all --dry-run --limit 2
```
Uses a fake model, so it checks paths, the CSV, the retriever and the JSON export in seconds.

## 3. USDA retriever for CoT + RAG (once)
Your reference entries ("Potato, mashed, from fresh, made with milk, with gravy", FDC IDs 27xxxxx) look like
**FNDDS 2021-2023**, so use that release. Download "FNDDS 2021-2023 (CSV)" from
https://fdc.nal.usda.gov/download-datasets, put the `.zip` next to the scripts (no need to unzip), then:
```bash
python build_fdc_index.py FoodData_Central_survey_food_csv_*.zip --check-csv food_categories.csv
python build_fdc_index.py fndds.zip sr_legacy.zip --check-csv food_categories.csv   # several sources at once
```
This writes `fdc_index.csv` (description + kcal/carbs/protein/fat per 100 g) and reports how many FDC IDs from your
categories CSV are covered. At run time the model first names the foods, a TF-IDF search returns the top-5 USDA
matches per food, and only those rows go into the second prompt.

## Categories CSV (closed-set)
```
Meal_ID;Food;USDA Entry;FDC ID
Meal00;Mashed Potato with gravy;Potato, mashed, from fresh, made with milk, with gravy;2709498
```
`;`, `,` or tab separated. The model only ever sees the `Food` column as labels. `USDA Entry`/`FDC ID` are optional;
they are used only if you set `CLOSED_SET_USDA_LOOKUP = True` (closed-set + CoT + RAG: the label's exact USDA entry is
put first in the retrieved list instead of relying on the search alone).

## 4. Run on a GPU
```bash
mkdir -p logs
sbatch run_gemma.sbatch                                                    # all 3 conditions, open-ended
sbatch --export=ALL,CONDITION="CoT + RAG",FOOD_SET=closed-set run_gemma.sbatch
squeue --me                                                                # watch the queue
tail -f logs/gemma4-meals_<jobid>.out                                      # follow progress
```
Interactive debugging (20 min debug QoS):
```bash
srun --account=gratis --partition=gpu --qos=job_debug --gres=gpu:h100:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=90G --time=00:20:00 --pty bash
```

## Switches (top of `meal_nutrition.py`, or command line)
| Setting | Values | CLI |
|---|---|---|
| `PROMPTING_CONDITION` | `Baseline`, `CoT`, `CoT + RAG`, `all` | `--condition` |
| `FOOD_SET_MODE` | `open-ended`, `closed-set` | `--food-set` |
| `CLOSED_SET_SCOPE` | `global` (all labels in the CSV) / `per_meal` (only that meal's labels) | `--closed-set-scope` |
| `DO_SAMPLE` | greedy (default, reproducible) / Gemma's recommended sampling | `--sample` |
| `USE_NATIVE_THINKING` | also turn on Gemma 4's built-in thinking for CoT conditions | `--native-thinking` |

Prompts are plain functions (`build_baseline_prompt`, `build_cot_prompt`, `build_rag_*`) – edit them directly.

## Output
`results/results_<condition>_<foodset>.json` (plus `results_all_<foodset>.json` when running `all`):
```json
{
  "MealID": "Meal00",
  "PromptingCondition": "CoT + RAG",
  "FoodSetMode": "open-ended",
  "IdentifiedFoods": ["Mashed Potato with gravy", "Pork Tenderloin"],
  "Estimated": {
    "TotalEnergy_kcal": 402.0,
    "Macronutrients_g": {"Carbohydrates": 34.0, "Protein": 35.0, "Fat": 13.3}
  }
}
```
`results/details_<condition>_<foodset>.json` keeps the prompts, raw answers (incl. reasoning), per-item portions,
the retrieved USDA rows and timings. Results are saved after every meal; a re-run skips finished meals
(`--no-resume` to redo them).
