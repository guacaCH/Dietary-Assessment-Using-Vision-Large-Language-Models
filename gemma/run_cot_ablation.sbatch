#!/bin/bash
#SBATCH --job-name=gemma4-cot-ablation
#SBATCH --account=gratis                # free tier; with a project: --account=paygo + --wckey=<PROJECT>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1               # H100 96 GB fits Gemma 4 31B in bf16 (alternatives: gpu:h200:1, gpu:a100:1)
#SBATCH --nodes=1                       # UBELIX requires --nodes whenever --mem is set
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G                       # max 90G per H100/H200 GPU on UBELIX
#SBATCH --time=16:00:00                 # 4 strategies x 110 cases with written-out reasoning (~18 tok/s)
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# CoT ablation: zero-shot, few-shot, structured and least-to-most CoT (prompts in data/cot_strategies.md) on all
# four tasks (open / closed recognition, image / text nutrition). Baseline, cot (v1) and cot_rag are NOT re-run.
# Submit from this folder (the one containing "Meal Images"):
#     mkdir -p logs
#     sbatch --export=ALL,MODEL_DIR=/path/to/gemma-4-31B-it run_cot_ablation.sbatch
# One job per strategy (shorter jobs, run in parallel if the queue allows):
#     for s in zero_shot few_shot structured least_to_most; do
#         sbatch --time=06:00:00 --export=ALL,MODEL_DIR=/path/to/gemma-4-31B-it,CONDITIONS=cot_$s run_cot_ablation.sbatch
#     done
# A crashed / timed-out job can simply be resubmitted: finished answers are skipped.

MODEL_DIR="${MODEL_DIR:-$HOME/models/gemma-4-31B-it}"   # edit: where you downloaded the model
TASKS="${TASKS:-all}"                                   # all | open,closed,image,text
CONDITIONS="${CONDITIONS:-cot_ablation}"                # cot_ablation | cot_zero_shot,cot_few_shot,...
export ABLATION_MAX_NEW_TOKENS="${ABLATION_MAX_NEW_TOKENS:-2048}"

module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate gemma4

export HF_HUB_OFFLINE=1                 # use the local copy, don't contact the Hub
export TOKENIZERS_PARALLELISM=false

cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname) | tasks=$TASKS | conditions=$CONDITIONS | max_new_tokens=$ABLATION_MAX_NEW_TOKENS"
nvidia-smi

python run_group_experiments.py \
  --model "$MODEL_DIR" \
  --tasks "$TASKS" \
  --conditions "$CONDITIONS" || exit 1

python evaluate_group_experiments.py
python compare_cot_strategies.py || echo "compare_cot_strategies.py failed (run it locally after the review)"
