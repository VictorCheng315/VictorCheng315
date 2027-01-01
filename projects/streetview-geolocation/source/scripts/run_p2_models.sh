#!/bin/bash
# Problem 2: features -> frozen detectors -> ResNet-50 fine-tune -> country of fakes. Stops at the first failure.
set -e
cd "$(dirname "$0")/.."
python -I -u scripts/p2_40_features.py        > logs/p2_40_features.log 2>&1
python -I -u scripts/p2_50_detectors.py       > logs/p2_50_detectors.log 2>&1
python -I -u scripts/p2_60_resnet.py          > logs/p2_60_resnet.log 2>&1
python -I -u scripts/p2_70_country_of_fakes.py > logs/p2_70_country.log 2>&1
echo "ALL DONE"
