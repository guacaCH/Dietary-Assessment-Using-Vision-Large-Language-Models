#!/bin/bash -l
#SBATCH --job-name=qwen38-six
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/homefs/<user>/diabetes-food/logs/qwen38-six-%j.out
#SBATCH --error=/storage/homefs/<user>/diabetes-food/logs/qwen38-six-%j.err
set -euo pipefail
module load Python/3.11.3-GCCcore-12.3.0
cd "$HOME/diabetes-food"
source .venv-qwen38/bin/activate
trap 'python -u qwen38_replay_v1/organize_results.py' EXIT
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
test -f models/Qwen3.8-27B/download_complete.json
nvidia-smi
python -m pip freeze > "results/qwen38_environment_${SLURM_JOB_ID}.txt"
echo 'START: compatibility tests (one image per task)'
REPLAY_SMOKE=1 python -u qwen38_replay_v1/recognize_qwen.py
REPLAY_SMOKE=1 python -u qwen38_replay_v1/recognize_qwen_closed.py
REPLAY_SMOKE=1 python -u qwen38_replay_v1/nutrition_qwen_baseline.py
failures=0
for program in recognize_qwen.py recognize_qwen_closed.py recognize_qwen_open_cot.py recognize_qwen_closed_cot.py nutrition_qwen_baseline.py nutrition_qwen_cot_minimal.py; do
    echo "START: $program"
    if python -u "qwen38_replay_v1/$program"; then
        echo "DONE: $program"
    else
        echo "FAILED: $program - partial results retained"
        failures=$((failures + 1))
    fi
done
if ! python -u qwen38_replay_v1/summarize.py; then
    failures=$((failures + 1))
fi
if [ "$failures" -ne 0 ]; then
    echo "FINISHED WITH $failures ERRORS: inspect logs"
    exit 1
fi
echo 'ALL SIX RUNS COMPLETED; open-set semantic scoring remains manual.'
