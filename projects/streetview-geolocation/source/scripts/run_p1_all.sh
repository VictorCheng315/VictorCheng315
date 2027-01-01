#!/bin/bash
# Problem 1 full pipeline, in order. Each step logs to logs/. Stops at the first failure.
set -e
cd "$(dirname "$0")/.."
python -I -u scripts/p1_10_extract_features.py          > logs/p1_10_extract.log 2>&1
python -I -u scripts/p1_20_frozen_models.py             > logs/p1_20_frozen.log 2>&1
python -I -u scripts/p1_20_frozen_models.py --split split_random > logs/p1_20_frozen_random.log 2>&1
python -I -u scripts/p1_30_finetune.py --model resnet50 > logs/p1_30_resnet50.log 2>&1
python -I -u scripts/p1_30_finetune.py --model clip_b16 > logs/p1_30_clip_b16.log 2>&1
echo "ALL DONE"
