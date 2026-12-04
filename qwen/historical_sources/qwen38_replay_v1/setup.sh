#!/bin/bash
set -euo pipefail
cd "$HOME/diabetes-food"
if [ ! -d .venv-qwen38 ]; then
    python -m venv .venv-qwen38
fi
PYTHON="$HOME/diabetes-food/.venv-qwen38/bin/python"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
"$PYTHON" -m pip install --upgrade 'transformers==5.20.2' accelerate huggingface_hub pillow pandas openpyxl
"$PYTHON" -m pip check
"$PYTHON" -c 'import torch, transformers; from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor; print("Torch:",torch.__version__,"Transformers:",transformers.__version__)'
"$PYTHON" -m pip freeze > qwen38_replay_v1/environment.lock.txt
"$PYTHON" qwen38_replay_v1/download_model.py
