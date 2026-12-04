#!/bin/bash
#SBATCH --job-name=gemma4-cot-rag
#SBATCH --account=gratis                # free tier; with a project: --account=paygo + --wckey=<PROJECT>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1               # H100 96 GB fits Gemma 4 31B in bf16 (alternatives: gpu:h200:1, gpu:a100:1)
#SBATCH --nodes=1                       # UBELIX requires --nodes whenever --mem is set
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G                       # max 90G per H100/H200 GPU on UBELIX
#SBATCH --time=06:00:00                 # 70 cases (20 images + 50 questions) with written-out reasoning
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# CoT + RAG with ONE CoT strategy of your choice (prompts in data/cot_strategies.md + the frozen USDA candidates),
# on the two nutrition tasks. Results: results/Gemma-4-31B-it/0{3,4}_*/cot_rag_<strategy>/ - one folder per
# strategy, so running another strategy later does not overwrite this one. The agreed cot_rag is not touched.
# Submit from this folder (the one containing "Meal Images"):
#     mkdir -p logs
#     sbatch --export=ALL,MODEL_DIR=/path/to/gemma-4-31B-it,COT_STRATEGY=few_shot run_cot_rag.sbatch
# Switch strategy: COT_STRATEGY=zero_shot | few_shot | structured | least_to_most
# Quick test run first (2 cases per task): add LIMIT=2 to --export (then delete those folders or use REDO=1 later).
# A crashed / timed-out job can simply be resubmitted: finished answers are skipped.

MODEL_DIR="${MODEL_DIR:-$HOME/models/gemma-4-31B-it}"   # edit: where you downloaded the model
COT_STRATEGY="${COT_STRATEGY:-few_shot}"                # zero_shot | few_shot | structured | least_to_most
TASKS="${TASKS:-image,text}"                            # image,text | image | text
LIMIT="${LIMIT:-}"                                      # empty = all cases; e.g. 2 for a test run
REDO="${REDO:-}"                                        # 1 = overwrite existing answers
export ABLATION_MAX_NEW_TOKENS="${ABLATION_MAX_NEW_TOKENS:-2048}"

module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate gemma4

export HF_HUB_OFFLINE=1                 # use the local copy, don't contact the Hub
export TOKENIZERS_PARALLELISM=false

cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname) | strategy=$COT_STRATEGY | tasks=$TASKS | limit=${LIMIT:-all} | max_new_tokens=$ABLATION_MAX_NEW_TOKENS"
nvidia-smi

EXTRA=()
[ -n "$LIMIT" ] && EXTRA+=(--limit "$LIMIT")
[ -n "$REDO" ] && EXTRA+=(--redo)

python run_group_experiments.py \
  --model "$MODEL_DIR" \
  --tasks "$TASKS" \
  --cot-strategy "$COT_STRATEGY" \
  "${EXTRA[@]}" || exit 1

python evaluate_group_experiments.py --tasks nutrition --conditions "cot_rag_$COT_STRATEGY"
