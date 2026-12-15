#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
demo="${1:-outputs/demo}"
if [[ -e "$demo" ]]; then
    echo "Choose a new output directory: $demo" >&2
    exit 2
fi
mkdir -p "$demo"
python -m cotcompress random --input examples/toy.jsonl --output "$demo/random.jsonl" \
  --granularity step --random-seed 42 --prune-ratios 0.1,0.3,0.5
python -m cotcompress rewrite --input examples/toy.jsonl --script short --dry-run > "$demo/short.txt"
