#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: bash scripts/eval.sh {CUB|AWA2|SUN} CHECKPOINT [main.py options]"
    exit 0
fi
if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/eval.sh {CUB|AWA2|SUN} CHECKPOINT [main.py options]" >&2
    exit 2
fi

dataset="$1"
checkpoint="$2"
shift 2
if [[ ! -f "$checkpoint" ]]; then
    echo "Checkpoint not found: $checkpoint" >&2
    exit 2
fi
checkpoint="$(cd -- "$(dirname -- "$checkpoint")" && pwd)/$(basename -- "$checkpoint")"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/train.sh" "$dataset" --exp_name CSCM-eval "$@" --resume "$checkpoint"
