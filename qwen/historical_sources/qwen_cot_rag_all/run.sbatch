#!/bin/bash -l
#SBATCH --job-name=qwen-rag4
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/homefs/<user>/diabetes-food/logs/qwen-rag4-%j.out
#SBATCH --error=/storage/homefs/<user>/diabetes-food/logs/qwen-rag4-%j.err
set -eu
module load Python/3.11.3-GCCcore-12.3.0
set -o pipefail
cd "$HOME/diabetes-food"
source .venv-qwen38/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
: "${SUITE_ROOT:?Use start.sh}"
code="$SUITE_ROOT/_details/package"
exec 9>"$SUITE_ROOT/_details/run.lock"
flock -n 9 || { echo 'Already being processed'; exit 1; }
echo "ERGEBNISORDNER: $SUITE_ROOT"
python -m pip freeze > "$SUITE_ROOT/_details/environment-$SLURM_JOB_ID.txt"
nvidia-smi > "$SUITE_ROOT/_details/gpu-$SLURM_JOB_ID.txt"
status=0
python -u "$code/run.py" "$SUITE_ROOT" || status=$?
python -u "$code/evaluate.py" "$SUITE_ROOT" || exit 1
if [ "$status" -ne 0 ]; then
 echo "Incomplete inference. Saved answers preserved. Resume through start.sh with this result directory."
 exit "$status"
fi
tar -C "$(dirname "$SUITE_ROOT")" -czf "$SUITE_ROOT.tar.gz.part" "$(basename "$SUITE_ROOT")"
mv "$SUITE_ROOT.tar.gz.part" "$SUITE_ROOT.tar.gz"
echo "DOWNLOAD: $SUITE_ROOT.tar.gz"
