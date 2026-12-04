#!/bin/bash -l
#SBATCH --job-name=qwen-reproduce
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/qwen-reproduce-%j.out
#SBATCH --error=logs/qwen-reproduce-%j.err
set -eu
module load Python/3.11.3-GCCcore-12.3.0
set -o pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Qwen repository root}"
suite="${1:?Usage: sbatch slurm/run.sbatch baseline|cot|rag}"
case "$suite" in baseline|cot|rag) ;; *) echo 'Invalid suite'; exit 2;; esac
source "${QWEN_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -u scripts/reproduce.py --suite "$suite" --output "runs/${suite}_${SLURM_JOB_ID}" \
  --model-dir "${QWEN_MODEL_DIR:-$PWD/models/Qwen3.8-27B}" \
  --image-dir "${QWEN_IMAGE_DIR:-$PWD/data/Meal_Images}"
python scripts/evaluate_new.py --run "runs/${suite}_${SLURM_JOB_ID}" --output "analysis/${suite}_${SLURM_JOB_ID}"
