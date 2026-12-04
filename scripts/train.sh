#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || "${1:-}" == "--help" ]]; then
    echo "Usage: bash scripts/train.sh {CUB|AWA2|SUN} [main.py options]"
    exit "$(( $# == 0 ))"
fi

dataset="$1"
shift
case "$dataset" in
    CUB) attribute_dim=312 ;;
    AWA2) attribute_dim=85 ;;
    SUN) attribute_dim=102 ;;
    *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
options=(
    --dataset "$dataset"
    --attribute_dim "$attribute_dim"
    --manual_seed 0
    --sim_score attn_rollout
)
exec "${PYTHON:-python}" main.py "${options[@]}" "$@"
