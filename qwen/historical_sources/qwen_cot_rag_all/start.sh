#!/bin/bash -l
set -eu
cd "$HOME/diabetes-food"
module load Python/3.11.3-GCCcore-12.3.0
set -o pipefail
py="$PWD/.venv-qwen38/bin/python"
"$py" -c 'import torch; from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration; from PIL import Image'
"$py" qwen_cot_rag_all/submit.py "$@"
