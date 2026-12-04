#!/bin/bash -l
#SBATCH --job-name=qwen38-rag-usda-names
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/storage/homefs/<user>/diabetes-food/logs/qwen38-rag-usda-names-%j.out
#SBATCH --error=/storage/homefs/<user>/diabetes-food/logs/qwen38-rag-usda-names-%j.err
set -euo pipefail
module load Python/3.11.3-GCCcore-12.3.0
cd "$HOME/diabetes-food"
source .venv-qwen38/bin/activate
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
: "${SUITE_ROOT:?Submit through submit.py}"
python -m pip freeze > "$SUITE_ROOT/_details/environment.lock.txt"
echo "ERGEBNISORDNER: $SUITE_ROOT"
nvidia-smi
status=0
if ! python -u "$SUITE_ROOT/_details/code/run_suite.py" --root "$SUITE_ROOT"; then
    status=1
    echo 'Inference error: evaluating saved answers and explicitly reporting missing cases.'
fi
if ! python -u "$SUITE_ROOT/_details/code/evaluate.py" --root "$SUITE_ROOT"; then
    status=1
fi
echo "ERGEBNISORDNER: $SUITE_ROOT"
exit "$status"
