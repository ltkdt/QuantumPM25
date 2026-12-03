#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$script_dir/run_sweep.py" \
  --data "$script_dir/../combined_data.csv" \
  --out "$script_dir/../results_5seed" \
  --seeds 0 1 2 3 4 \
  --layers 1 2 3 4 5 6 7 8 9 10 \
  --epochs 400 --bootstrap 2000 --resume "$@"
