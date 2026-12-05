#!/usr/bin/env bash
# One-time environment setup on a Linux machine with NVIDIA GPUs (called by run_all.sh; can also be run alone).
# Creates the conda env "gcids" (or .venv when conda is absent), installs PyTorch (CUDA 12.8 wheels, driver >= 570)
# and the requirements. Override the wheel index with TORCH_INDEX=https://download.pytorch.org/whl/cu126 for older drivers.
set -eo pipefail
cd "$(dirname "$0")/.."
ENV=gcids
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if ! conda env list | grep -q "^$ENV "; then conda create -y -n $ENV python=3.11; fi
  conda activate $ENV
else
  [ -d .venv ] || python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python -m pip install -U pip
python -m pip install torch --index-url "$TORCH_INDEX"
grep -v "^torch" requirements.txt > .req_notorch.txt
python -m pip install -r .req_notorch.txt ctgan==0.13.0 pytest tabulate pyarrow kaggle
python - <<'E'
import torch, ctgan, lightgbm
print("torch", torch.__version__, "cuda", torch.version.cuda, "GPUs", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("ctgan", ctgan.__version__, "lightgbm", lightgbm.__version__)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to PyTorch: check the driver (nvidia-smi) or set TORCH_INDEX to a matching wheel")
E
echo "environment ready ($ENV)"
