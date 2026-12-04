#!/bin/bash
#SBATCH --job-name=gemma4-group
#SBATCH --account=gratis                # free tier; with a project: --account=paygo + --wckey=<PROJECT>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1               # H100 96 GB fits Gemma 4 31B in bf16 (alternatives: gpu:h200:1, gpu:a100:1)
#SBATCH --nodes=1                       # UBELIX requires --nodes whenever --mem is set
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G                       # max 90G per H100/H200 GPU on UBELIX
#SBATCH --time=04:00:00                 # 10 trials / 290 answers x <=256 tokens, plus ~5-10 min model loading
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Tasks 1a, 1b, 2 and the 50 text questions with baseline / CoT / CoT+RAG, using exactly the teammate's
# (Qwen3.8-27B, agreed CoT v1) prompts, RAG contexts and settings. Afterwards the evaluation runs (CPU only).
# Submit from this folder (the one containing "Meal Images"):
#     mkdir -p logs
#     sbatch run_group.sbatch
#     sbatch --export=ALL,MODEL_DIR=/path/to/gemma-4-31B-it run_group.sbatch
#     sbatch --export=ALL,TASKS=image,text,CONDITIONS=cot_rag run_group.sbatch      # only a part
# A crashed / timed-out job can simply be resubmitted: finished answers are skipped.

MODEL_DIR="${MODEL_DIR:-$HOME/models/gemma-4-31B-it}"   # edit: where you downloaded the model
TASKS="${TASKS:-all}"                   # all | open,closed,image,text
CONDITIONS="${CONDITIONS:-all}"         # all | baseline,cot,cot_rag

module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate gemma4

export HF_HUB_OFFLINE=1                 # use the local copy, don't contact the Hub
export TOKENIZERS_PARALLELISM=false

cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname) | tasks=$TASKS | conditions=$CONDITIONS"
nvidia-smi

python run_group_experiments.py \
  --model "$MODEL_DIR" \
  --tasks "$TASKS" \
  --conditions "$CONDITIONS" || exit 1

python evaluate_group_experiments.py
