#!/bin/bash
# Problem 2: generate all fakes (easy -> hard -> held-out). Resumable; stops at the first failure.
set -e
cd "$(dirname "$0")/.."
for k in easy hard heldout; do
  python -I -u scripts/p2_20_generate.py --kind $k > logs/p2_20_$k.log 2>&1
done
echo "ALL DONE"
