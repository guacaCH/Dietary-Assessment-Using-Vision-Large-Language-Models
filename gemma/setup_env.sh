#!/bin/bash
# One-time setup on UBELIX (run on the login node, e.g. in the VS Code terminal):
#     bash setup_env.sh
# Creates a conda env "gemma4" with PyTorch + transformers and downloads Gemma 4 31B-it.
set -e

# ---- edit: where the ~62 GB of model weights should live (NOT your home dir; use your workspace) ----
MODEL_DIR="${MODEL_DIR:-$HOME/models/gemma-4-31B-it}"
# Model revision used for all submitted results (recorded in results/*/*/_details/run_config.json)
MODEL_REVISION="${MODEL_REVISION:-842da3794eaa0b77d5f08bae87a17459d91ff475}"

module load Anaconda3
eval "$(conda shell.bash hook)"          # UBELIX docs: do not run "conda init"

if ! conda env list | grep -q "^gemma4 "; then
  conda create -y -n gemma4 python=3.11
fi
conda activate gemma4

pip install --upgrade pip
pip install torch torchvision                      # bundles its own CUDA runtime
pip install -U transformers accelerate huggingface_hub pillow pandas scikit-learn numpy openpyxl scipy matplotlib

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| transformers", transformers.__version__)
EOF

# ---- download the instruction-tuned model (skip if you already have it) ----
if [ ! -f "$MODEL_DIR/config.json" ]; then
  mkdir -p "$MODEL_DIR"
  hf download google/gemma-4-31B-it --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR"
fi
echo "Model in: $MODEL_DIR  -> pass it as MODEL_DIR to sbatch, e.g.:"
echo "    sbatch --export=ALL,MODEL_DIR=$MODEL_DIR run_cot_ablation.sbatch"
echo "This script ran in its own shell. Before using python in YOUR terminal, activate the env there:"
echo "    module load Anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate gemma4"
