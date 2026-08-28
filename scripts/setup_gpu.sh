#!/usr/bin/env bash
# One-shot setup on a fresh Linux CUDA box (A100 or T4).
#
# Gemma 3 is a gated repo, so you need `huggingface-cli login` with a token that
# has accepted the licence, or the very first download fails after you have
# already paid for the instance.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Most rented-GPU images (RunPod PyTorch, Lambda Stack) ship a torch already
# matched to their CUDA driver. Reinstalling it is slow and is a good way to end
# up with a torch that cannot see the GPU. So: reuse the system torch if it
# works, and only install one if there is none.
if python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "using the image's existing torch (it can see the GPU)"
  uv venv --python "$(command -v python3)" --system-site-packages .venv
  source .venv/bin/activate
else
  echo "no working CUDA torch found; installing one"
  uv venv --python 3.11 .venv
  source .venv/bin/activate
  uv pip install torch --index-url https://download.pytorch.org/whl/cu124
fi

uv pip install -e ".[gpu,umap,dev]"

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0),
          round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
try:
    import vllm; print("vllm", vllm.__version__)
except Exception as e:
    print("vllm MISSING:", e)
PY

echo
df -h / | tail -1 | awk '{print "disk free on /: " $4 " (need ~20GB: 13 checkpoints at ~0.55GB, plus caches)"}'

echo
echo "Now: huggingface-cli login"
echo "     Logging in is NOT enough for Gemma 3 - the account must also have"
echo "     clicked Acknowledge license at huggingface.co/google/gemma-3-270m"
echo "Then: collapsar check --config configs/base.yaml"
