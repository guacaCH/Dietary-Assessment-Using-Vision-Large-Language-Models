# Food (Visual) Question Answering — Qwen experiments

This is the **Qwen contribution** to the University of Bern Diabetes Management group project. It can be placed under `qwen/` in the shared GitHub repository. Gemma code, the joint report and presentation are maintained by the team separately.

We evaluate a pretrained vision-language model without training or fine-tuning. The tasks are food recognition from 20 meal images (open-ended and closed-set), nutrient estimation from those images **with correct food labels provided**, and nutrient estimation from 50 text questions with stated quantities.

## Final experimental scope

| Task directory | Baseline | CoT strategies | CoT + RAG strategies | Cases per condition |
|---|---:|---:|---:|---:|
| `01_Recognition_Open` | 1 | 4 | 0 | 20 |
| `02_Recognition_Closed` | 1 | 4 | 0 | 20 |
| `03_Nutrition_Image` | 1 | 4 | 4 | 20 |
| `04_Nutrition_Text` | 1 | 4 | 4 | 50 |

**28 conditions, 830 saved final-response records.** A saved response is not necessarily valid. Coverage and exclusions must accompany every error metric.

The four strategies are `cot_zero_shot`, `cot_few_shot`, `cot_structured`, and `cot_least_to_most`. RAG variants append `_rag`. Older JSON-only `cot` experiments and the 2048-token ablation are not included in `results/final/`. Historical source code is retained separately for provenance, not as evidence of additional final conditions.

## Repository structure

- `results/final/`: final results in the agreed task/condition structure, with `antworten/`, `vergleich.csv`, `kennzahlen.json`, and `_details/`.
- `analysis/final_summary/`: independently recalculated summary from the submitted comparison tables.
- `scripts/`: portable reproduction, evaluation, summary and verification entry points.
- `protocol/trials.json`: frozen, inference-only user turns for all 830 cases, including exact RAG context and ordered multi-stage prompts. No previous model assistant outputs are included.
- `protocol/model_identity.json`: recorded model repository and pinned revision.
- `data/`: supplied tables, label vocabulary, prompt documents and reference sources. Original images are supplied separately.
- `historical_sources/`: original production scripts and preparation/evaluation code. Some retain original personal paths and old comments. Use `scripts/` for the portable workflow.
- `provenance/`: input archive hashes, historical environment snapshots, current environment snapshot and the release file manifest.
- `docs/`: methodology, evaluation rules, handover and validation notes.
- `slurm/run.sbatch`: portable UBELIX job entry point.

## 1. Reproduce the submitted numerical analysis (no GPU)

From this directory, with Python 3.11:

```bash
python scripts/verify_release.py
python scripts/summarize_final.py --output analysis/recomputed
```

These commands use the standard library. The second command writes a **new** directory and does not change any reviewed CSV. It produces `summary.csv`, `summary.json`, and `consistency_warnings.json`.

Open-set scores use the final user-supplied human counts in `vergleich.csv`. Closed-set scores use the exact-category comparison in `_details/evaluation_exact_v1/` (or the original baseline exact comparison). This avoids treating legacy `[ungeprueft]` flags as evidence of human review. See [evaluation policy](docs/EVALUATION.md).

## 2. Install the inference environment

Linux, Python 3.11.3, CUDA-capable PyTorch. Production runs used an NVIDIA H100 NVL (about 94 GiB reported GPU memory), BF16 and SDPA. UBELIX jobs requested one H100 and 80 GiB host RAM.

```bash
# UBELIX only; omit on a workstation with Python 3.11 already installed
module load Python/3.11.3-GCCcore-12.3.0
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

Full environment snapshots are in `provenance/`. `environment_current/` describes the later metadata collection, not automatically every historical run. `cot_4096_environment.txt` and the RAG job environment snapshot are the recorded production environments. Model metadata's `transformers_version` is not the installed runtime version.

## 3. Obtain the inputs and model

Place the 20 original meal images in `data/Meal_Images/`, preserving filenames and bytes. See [data instructions](data/README.md). Frozen inputs record image SHA-256 hashes; altered or missing images stop inference.

```bash
python scripts/download_model.py
```

The recorded repository is `Qwen/Qwen3.8-27B`, revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. The supplied model configuration declares `Qwen3_5ForConditionalGeneration` / `qwen3_5`. Repository identity and architecture class are recorded separately. The download command uses the recorded ID and revision, not a moving `main` branch. If that snapshot is inaccessible, do not silently substitute a newer model; obtain the exact recorded snapshot from the project owner. The handover checks local metadata and does not independently certify availability of that remote revision.

Weights are not part of Git. Existing UBELIX weights can be used with `--model-dir "$HOME/diabetes-food/models/Qwen3.8-27B"`.

## 4. Validate and run inference

Validate all frozen inputs and image hashes without loading the model:

```bash
python scripts/reproduce.py --suite all --output runs/input_check --dry-run
```

On an allocated GPU, run each suite into a separate **new** output directory:

```bash
python scripts/reproduce.py --suite baseline --output runs/baseline
python scripts/reproduce.py --suite cot --output runs/cot
python scripts/reproduce.py --suite rag --output runs/rag
```

Optional `--task open`, `closed`, `image`, or `text` selects one task. `--image-dir` and `--model-dir` accept absolute paths. The portable runner refuses an existing output directory, so it cannot overwrite submitted reviews. It currently does not resume partial jobs; original RAG production code includes its historical resume logic. Submit separate suites to keep jobs within available wall-time.

On UBELIX, from this directory:

```bash
mkdir -p logs
sbatch slurm/run.sbatch cot
# Later / separately, subject to account limits:
sbatch slurm/run.sbatch rag
```

Job log paths are relative to the submission directory. The batch script creates `runs/<suite>_<job_id>/`. Configure the account/QoS/resources for your account if needed. There is no need to run inference to reproduce the submitted summary tables.

### Protocol preserved by the portable runner

- Exact saved user messages, food labels, category order, text quantities and USDA context.
- Greedy decoding, BF16, SDPA, `enable_thinking=False`.
- Baseline: 256 output tokens. Four CoT variants and their RAG counterparts: 4096 final-stage tokens.
- Least-to-most: 1024 tokens for the first stage. This stage is generated afresh and passed as Qwen's own assistant turn; previous Qwen or Gemma assistant answers are never replayed as input.
- Native fast image preprocessing, minimum 200704 and maximum 1003520 pixels.
- Original parsers are imported unchanged from the archived production modules. RAG and non-RAG parsing implementations are separately retained, including their historical fallback differences.

The portable wrapper was added for repository delivery and **did not produce the historical results**. Original executed programs and run configurations are retained. CPU checks passed; the new wrapper has not been rerun on an H100 during packaging. Greedy decoding does not guarantee bit-identical outputs across software/hardware changes. The wrapper records EOS-aware truncation for all conditions; old baseline logs used a simpler token-count flag. Historical records remain unchanged.

## 5. Evaluate a new run

```bash
python scripts/evaluate_new.py --run runs/cot --output analysis/cot_new
```

This computes nutrition errors and exact closed-set scores. Open-set creates a CSV requiring human semantic judgments. Do not present those new open-set outputs as final F1 scores until they have been reviewed. Final submitted human decisions apply to the historical answers, not automatically to newly generated different answers.

For plots from the submitted summaries:

```bash
python -m pip install matplotlib
python scripts/plot_summary.py --output analysis/figures
```

## RAG, ground truth and limitations

The final RAG ablation uses **frozen USDA candidate contexts**, supplied in the prompt. It does not browse USDA during inference. Original name-search preparation code and the supplied index are retained. Reusing the frozen context isolates prompt strategy changes from retrieval changes. See [methodology](docs/METHODOLOGY.md).

Image nutrition receives correct food labels but no reference portion weights or nutrient totals. Text nutrition uses quantities already in the questions. Evaluation targets are separate. The MEAL13 Chicken Curry carbohydrate typo is corrected during reference calculation (654 → 6.54 g/100 g); the supplied Excel workbook is not edited.

The sample is small (20 images, 50 questions), and invalid/truncated outputs reduce metric coverage. Model-specific image processing differs from Gemma. The final open-set human judgments are preserved as supplied; no new semantic judgments were made during repository assembly. Model-selection claims based on this same small dataset are exploratory.

## Integration and attribution

Read [handover checklist](docs/HANDOVER.md). Do not publish supplied course materials, food images or third-party code under a new blanket license without checking their permissions. Keep the shared repository private with grader access until distribution terms are confirmed. No license has been invented for third-party components. Preserve original model and USDA attribution in the joint report.
