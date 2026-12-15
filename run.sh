#!/usr/bin/env bash
# Quick launcher for Aero3R (wraps `python main.py`).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON=${PYTHON_BIN:-python}
MODEL=${MODEL:-vggt_omega}
NUM_GPUS=${NUM_GPUS:-1}

usage() {
  cat <<'EOF'
Usage:
  bash run.sh <images_dir> <geotags.csv> <output_dir> [extra main.py args...]
  bash run.sh --scene <benchmark_scene> [extra main.py args...]

Examples:
  bash run.sh /path/to/images /path/to/geotags.csv results/my_scene
  DATA_ROOT=/path/to/data bash run.sh --scene usegeo1 --eval
  CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 MODEL=vggt bash run.sh --scene lfls --eval
EOF
}

if [[ $# -eq 0 || ${1:-} == -h || ${1:-} == --help ]]; then
  usage
  exit 0
fi

if [[ "$1" == --scene ]]; then
  [[ $# -ge 2 ]] || { usage >&2; exit 2; }
  shift
  SCENE="$1"
  shift
  exec "$PYTHON" "$PROJECT_ROOT/main.py" --scene "$SCENE" --model "$MODEL" --num_gpus "$NUM_GPUS" "$@"
fi

[[ $# -ge 3 ]] || { usage >&2; exit 2; }
IMAGES="$1"
GEOTAGS="$2"
OUTPUT_DIR="$3"
shift 3
exec "$PYTHON" "$PROJECT_ROOT/main.py" \
  --images "$IMAGES" \
  --geotags "$GEOTAGS" \
  --output_dir "$OUTPUT_DIR" \
  --model "$MODEL" \
  --num_gpus "$NUM_GPUS" \
  "$@"
