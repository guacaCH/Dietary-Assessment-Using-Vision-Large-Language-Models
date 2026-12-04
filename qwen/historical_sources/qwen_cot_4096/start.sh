#!/bin/bash -l
set -eu
cd "$HOME/diabetes-food"
module load Python/3.11.3-GCCcore-12.3.0
set -o pipefail
pkg="$PWD/qwen_cot_4096"
py="$PWD/.venv-qwen38/bin/python"
test -d "$PWD/data/Meal Images"
test -r "$PWD/models/Qwen3.8-27B/download_complete.json"
mkdir -p logs
if [[ ! -e "$pkg/Meal Images" ]]; then ln -s "$PWD/data/Meal Images" "$pkg/Meal Images"; fi
"$py" "$pkg/job.py" check
"$py" -c 'from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor; import torch, openpyxl, PIL'
if [[ $# -gt 1 || ( $# -eq 1 && ! $1 =~ ^[0-9]+$ ) ]]; then echo 'Optional argument: first 4096 job ID'; exit 2; fi
if [[ $# -eq 1 ]]; then
    test -f "$PWD/results/Qwen3.8-27B/CoT_4096_$1/_details/4096-run"
    export QWEN4096_RESUME="$1"
else
    unset QWEN4096_RESUME
fi
sbatch "$pkg/run.sbatch"
