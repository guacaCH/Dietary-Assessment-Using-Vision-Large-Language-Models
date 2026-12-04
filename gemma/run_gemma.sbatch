#!/bin/bash
#SBATCH --job-name=gemma4-meals
#SBATCH --account=gratis                # free tier; with a project: --account=paygo + --wckey=<PROJECT>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1               # H100 96 GB fits the 31B model in bf16. Alternatives: gpu:h200:1, gpu:a100:1 (80 GB, tight)
#SBATCH --nodes=1                       # UBELIX requires --nodes whenever --mem is set
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G                       # max 90G per H100/H200 GPU on UBELIX
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit from the project folder (the one containing "Meal Images"):
#     mkdir -p logs
#     sbatch run_gemma.sbatch                                         # all 3 conditions, open-ended
#     sbatch --export=ALL,CONDITION="CoT + RAG",FOOD_SET=closed-set run_gemma.sbatch

CONDITION="${CONDITION:-all}"           # Baseline | CoT | CoT + RAG | all
FOOD_SET="${FOOD_SET:-open-ended}"      # open-ended | closed-set
MODEL_DIR="${MODEL_DIR:-$HOME/models/gemma-4-31B-it}"   # edit: where you downloaded the model

module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate gemma4

export HF_HUB_OFFLINE=1                 # use the local copy, don't contact the Hub
export TOKENIZERS_PARALLELISM=false

cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname) | condition=$CONDITION | food set=$FOOD_SET"
nvidia-smi

python meal_nutrition.py \
  --model "$MODEL_DIR" \
  --condition "$CONDITION" \
  --food-set "$FOOD_SET"
