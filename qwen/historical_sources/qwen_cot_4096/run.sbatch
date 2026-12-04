#!/bin/bash -l
#SBATCH --job-name=qwen-4096
#SBATCH --partition=gpu
#SBATCH --account=gratis
#SBATCH --qos=job_gratis
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/homefs/<user>/diabetes-food/logs/qwen-4096-%j.out
#SBATCH --error=/storage/homefs/<user>/diabetes-food/logs/qwen-4096-%j.err
set -eu
module load Python/3.11.3-GCCcore-12.3.0
cd "$HOME/diabetes-food"
source .venv-qwen38/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
root="$PWD/results/Qwen3.8-27B/CoT_4096_${QWEN4096_RESUME:-$SLURM_JOB_ID}"
pkg="$PWD/qwen_cot_4096"
if [[ -z "${QWEN4096_RESUME:-}" ]]; then
    mkdir "$root"
    mkdir "$root/_details"
    touch "$root/_details/4096-run"
else
    test -f "$root/_details/4096-run"
    test ! -f "$root.tar.gz"
fi
exec 9>"$root/_details/run.lock"
flock -n 9 || { echo "Another job is writing this run"; exit 1; }

echo "ERGEBNISORDNER: $root"
cp "$pkg/"*.py "$pkg/"*.sbatch "$pkg/"*.md "$pkg/expected.json" "$root/_details/"
cp -r "$pkg/data" "$root/_details/"
python -m pip freeze > "$root/_details/environment.txt"
python -u "$pkg/job.py" run "$root"
python "$pkg/evaluate_group_experiments.py" --results "$root"
python -m zipfile -e "$pkg/historical.zip" "$root"
tar -C "$(dirname "$root")" -czf "$root.tar.gz.part" "$(basename "$root")"
mv "$root.tar.gz.part" "$root.tar.gz"
echo "DOWNLOAD: $root.tar.gz"
