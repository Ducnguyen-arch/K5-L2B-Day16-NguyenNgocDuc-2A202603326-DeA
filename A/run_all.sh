#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 src/step1_prepare.py
python3 src/step2_infer.py
python3 src/step3_tune_dev.py
python3 src/step4_select.py
python3 src/step5_verify.py
