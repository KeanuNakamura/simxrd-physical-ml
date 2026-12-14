#!/usr/bin/env bash
# Create a native Python environment (no Docker, no root) and install the package.
#
#   bash scripts/setup_env.sh                 # auto: CUDA torch on Linux hosts with nvidia-smi, else PyPI default
#   bash scripts/setup_env.sh --cpu           # CPU-only torch (CI, laptops)
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 bash scripts/setup_env.sh   # explicit wheel index
#   VENV=/scratch/$USER/simxrd-venv bash scripts/setup_env.sh
#
# DGX Spark (aarch64, GB10, CUDA 13 driver): the default index below is PyTorch's CUDA 13.0 wheel index, which
# publishes linux_aarch64 wheels. This was NOT verified on DGX hardware from the development environment;
# run `python scripts/doctor.py --require-cuda --gpu-smoke` afterwards and see docs/DGX_SETUP.md for fallbacks.
# Nothing here touches drivers, system packages, services or other users' processes.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv}"
PYTHON="${PYTHON:-python3}"
MODE="auto"
EXTRAS="${EXTRAS:-dev,sim}"
for a in "$@"; do
  case "$a" in
    --cpu) MODE="cpu" ;;
    --cuda) MODE="cuda" ;;
    --no-sim) EXTRAS="dev" ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown argument $a" >&2; exit 2 ;;
  esac
done

"$PYTHON" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python >= 3.10 required, found {sys.version.split()[0]} (set PYTHON=python3.12)")
EOF

if [[ "$MODE" == "auto" ]]; then
  if [[ "$(uname -s)" == "Linux" ]] && command -v nvidia-smi >/dev/null 2>&1; then MODE="cuda"; else MODE="default"; fi
fi

if command -v uv >/dev/null 2>&1; then
  echo ">> creating venv with uv at $VENV"
  uv venv --python "$PYTHON" "$VENV"
  PIP=(uv pip install --python "$VENV/bin/python")
else
  echo ">> creating venv with $PYTHON -m venv at $VENV"
  "$PYTHON" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip wheel
  PIP=("$VENV/bin/python" -m pip install)
fi

case "$MODE" in
  cuda)
    IDX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
    echo ">> installing CUDA torch from $IDX ($(uname -m))"
    "${PIP[@]}" --index-url "$IDX" torch
    ;;
  cpu)
    IDX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
    echo ">> installing CPU torch from $IDX"
    "${PIP[@]}" --index-url "$IDX" torch
    ;;
  default)
    echo ">> installing torch from the default index"
    "${PIP[@]}" torch
    ;;
esac

echo ">> installing simxrd-ml[$EXTRAS] (editable)"
"${PIP[@]}" -e "$ROOT[$EXTRAS]"

echo ">> environment check"
"$VENV/bin/python" "$ROOT/scripts/doctor.py" || true
cat <<EOF

Next steps:
  source $VENV/bin/activate
  python scripts/fetch_pretrained.py              # pinned upstream source + mpfull_aug_bispec (~1.3 GB archive)
  python scripts/doctor.py --require-cuda --gpu-smoke   # on GPU hosts
EOF
