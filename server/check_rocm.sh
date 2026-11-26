#!/usr/bin/env bash
# Read-only ROCm / hardware verification for the Recall embedding server.
# Prints a diagnosis and exits nonzero when basic GPU prerequisites are absent.
set -uo pipefail

fail=0
section() { printf '\n== %s ==\n' "$1"; }

section "kernel"
uname -a || fail=1

section "os"
cat /etc/os-release 2>/dev/null || fail=1

section "gpu devices"
if command -v lspci >/dev/null 2>&1; then
  lspci -nn | grep -Ei 'VGA|Display' || echo "no VGA/Display device found"
else
  echo "lspci not available"
fi

section "rocminfo"
if command -v rocminfo >/dev/null 2>&1; then
  rocminfo 2>&1 | grep -E 'Marketing Name|gfx|Runtime Version' | head -30
else
  echo "rocminfo missing (ROCm not installed?)"; fail=1
fi

section "amd-smi"
if command -v amd-smi >/dev/null 2>&1; then
  amd-smi list 2>&1 | head -20
  amd-smi version 2>&1 | tail -3
else
  echo "amd-smi missing"
fi

section "device nodes"
ls -l /dev/kfd /dev/dri 2>&1 || { echo "missing /dev/kfd or /dev/dri"; fail=1; }
id -nG | tr ' ' '\n' | grep -E '^(video|render)$' >/dev/null 2>&1 \
  && echo "user is in video/render group" \
  || echo "warning: user is not in the video/render group"

section "hip runtime"
if command -v hipcc >/dev/null 2>&1; then
  hipcc --version 2>&1 | tail -3
  cat /opt/rocm/.info/version 2>/dev/null || true
else
  echo "hipcc missing"
fi

section "vllm"
if command -v vllm >/dev/null 2>&1; then
  vllm --version 2>&1 || true
  python3 - <<'PY' 2>&1 || true
try:
    import vllm, torch
    print(f"vllm {vllm.__version__}")
    print(f"torch {torch.__version__} hip={torch.version.hip}")
    print(f"device_count={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))
except Exception as exc:  # noqa: BLE001
    print(f"vllm/torch check failed: {exc}")
PY
else
  echo "vllm not installed: GPU inference cannot be verified here"
fi

section "gfx architecture summary"
rocm_agent="$(rocminfo 2>/dev/null | grep -m1 'gfx' | sed 's/^[[:space:]]*//' || true)"
echo "${rocm_agent:-unknown}"

echo
if [[ "$fail" -ne 0 ]]; then
  echo "RESULT: FAIL — ROCm device prerequisites are not satisfied."
else
  echo "RESULT: PASS — ROCm device prerequisites detected."
  echo "NOTE: this does not prove that vLLM supports this GFX architecture or that"
  echo "      the model fits in VRAM. Run server/smoke_test.py after launching."
fi
exit "$fail"
