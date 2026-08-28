#!/usr/bin/env bash
# Validate a freshly rented GPU box before committing the day to it.
#
# Every check here is one that fails LOUDLY on the meter if you skip it: a driver
# that torch cannot see, a vLLM too old for Gemma 3, a gated download that was
# never authorised, a container disk that will fill at generation eight.
#
# Stage 1 is free and takes about a minute. Stage 2 costs a few minutes of GPU
# time and answers the only question that decides the shape of the day: how long
# does one real generation take.
#
#   ./scripts/validate_pod.sh          # stage 1 only
#   ./scripts/validate_pod.sh --time   # stage 1 + the timing probe
set -uo pipefail
cd "$(dirname "$0")/.."

PASS=0
FAIL=0
WARN=0
ok()   { printf '  \033[32mPASS\033[0m  %s\n' "$1"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; FAIL=$((FAIL+1)); }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$1"; WARN=$((WARN+1)); }
head_() { printf '\n\033[1m%s\033[0m\n' "$1"; }

[[ -d .venv ]] && source .venv/bin/activate 2>/dev/null
PY=$(command -v python3 || command -v python)

head_ "1. The card"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/  /'
  ok "nvidia-smi responds"
else
  bad "nvidia-smi not found - this box has no usable GPU driver"
fi

head_ "2. torch"
TORCH_REPORT=$($PY - <<'TORCHPY' 2>&1
try:
    import torch
except Exception as e:
    print(f"FAIL|torch will not import: {e}")
    raise SystemExit
print(f"INFO|torch {torch.__version__}, built for CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    print("FAIL|torch cannot see a GPU (driver / torch-CUDA mismatch)")
else:
    prop = torch.cuda.get_device_properties(0)
    print(f"PASS|{prop.name}, {prop.total_memory/1e9:.1f} GB, capability {prop.major}.{prop.minor}")
    if prop.total_memory / 1e9 < 15:
        print("WARN|under 15GB; training needs ~6GB but vLLM wants headroom for KV cache")
    if torch.cuda.is_bf16_supported():
        print("PASS|bfloat16 supported (matches the config train.dtype)")
    else:
        print("WARN|no bfloat16; set train.dtype=float16 and expect loss-scaling pain")
TORCHPY
)
while IFS='|' read -r tag msg; do
  case "$tag" in
    PASS) ok "$msg" ;;
    FAIL) bad "$msg" ;;
    WARN) warn "$msg" ;;
    INFO) echo "  $msg" ;;
    *)    [[ -n "$tag" ]] && echo "  $tag" ;;
  esac
done <<< "$TORCH_REPORT"

head_ "3. vLLM (the fast sampler; the fallback is ~10x slower and will not fit the day)"
if $PY -c "import vllm" 2>/dev/null; then
  V=$($PY -c "import vllm; print(vllm.__version__)")
  ok "vllm $V imports"
  if $PY -c "
from vllm.model_executor.models.registry import ModelRegistry as R
names = set(R.get_supported_archs())
import sys
sys.exit(0 if 'Gemma3ForCausalLM' in names or 'Gemma3ForConditionalGeneration' in names else 1)
" 2>/dev/null; then
    ok "vllm knows the Gemma 3 architecture"
  else
    bad "vllm $V does not list a Gemma 3 architecture - upgrade vllm"
  fi
else
  bad "vllm not importable - run: uv pip install -e '.[gpu]'"
fi

head_ "4. HuggingFace access to the gated Gemma repo"
$PY - <<'HFPY' 2>&1 | sed 's/^/  /'
try:
    from huggingface_hub import whoami
    print(f"logged in as {whoami().get('name')}")
except Exception as e:
    print(f"NOT logged in ({type(e).__name__}) - run: huggingface-cli login")
HFPY
if $PY -c "
from transformers import AutoConfig
AutoConfig.from_pretrained('google/gemma-3-270m')
" 2>/dev/null; then
  ok "google/gemma-3-270m is downloadable (licence accepted on this account)"
else
  bad "cannot read google/gemma-3-270m - accept the licence at huggingface.co/google/gemma-3-270m"
fi

head_ "5. Disk"
AVAIL=$(df -Pk . | tail -1 | awk '{print int($4/1048576)}')
echo "  ${AVAIL}GB free here"
if   [[ "$AVAIL" -ge 40 ]]; then ok "enough for 13 checkpoints (~7GB), caches and samples"
elif [[ "$AVAIL" -ge 20 ]]; then warn "tight; delete intermediate checkpoints as you go (see docs/RUNBOOK.md)"
else bad "not enough - the run will die partway through"; fi

head_ "6. The scaffold itself"
if $PY -m pytest -q >/dev/null 2>&1; then ok "test suite passes"; else bad "test suite fails - run: pytest -q"; fi
if collapsar check --config configs/base.yaml >/dev/null 2>&1; then
  ok "collapsar check clean (corpus slices disjoint, no tail truncation)"
else
  warn "collapsar check not clean yet - normal before 'collapsar prepare'; run it to see why"
fi

head_ "Summary"
printf '  %d passed, %d warnings, %d failures\n' "$PASS" "$WARN" "$FAIL"
if [[ "$FAIL" -gt 0 ]]; then
  echo "  Fix the failures before starting the run."
  exit 1
fi

if [[ "${1:-}" != "--time" ]]; then
  echo
  echo "  Stage 1 clean. Now run with --time to measure one real generation,"
  echo "  which tells you whether 6 generations x 2 arms fits in the day."
  exit 0
fi

head_ "7. Timing probe (real Gemma 3, real budgets, one round)"
echo "  Building the corpus and generation-0 model. This is real work, not a throwaway."
time collapsar prepare --config configs/base.yaml
echo
echo "  Timing one replace generation at the configured step count..."
time collapsar run --config configs/base.yaml --set name=_probe arm=replace generations=1
echo
echo "  Read the seconds fields above. Budget check:"
echo "    12 generations x (train + sample + metrics) must fit inside about 6 hours."
echo "    If one generation exceeds ~30 min, cut to 4 generations per arm now,"
echo "    or lower sample.n_samples. Four of both beats six of one."
echo
echo "  Delete the probe when you have the number:  rm -rf runs/_probe"
