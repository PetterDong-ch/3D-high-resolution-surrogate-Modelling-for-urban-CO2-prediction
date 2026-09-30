#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYLIBS_ROOT="${PYLIBS_ROOT:-}"
export PYTHONPATH="${ROOT}/src${PYLIBS_ROOT:+:${PYLIBS_ROOT}}"
export TWOSTAGE_V12_DATA_ROOT="${TWOSTAGE_V12_DATA_ROOT:-${ROOT}/external_data}"
export CAMDEN_JOBS_ROOT="${CAMDEN_JOBS_ROOT:-${TWOSTAGE_V12_DATA_ROOT}/camden/JOBS}"

mkdir -p logs
"${PYTHON_BIN}" scripts/train_stage1_fno.py \
  --config configs/stage1_v12_fullprev_global_hybrid_delta_camden.yaml \
  --cache-root "${CACHE_ROOT:-${ROOT}/generated/stage1_cache}" \
  --out-dir "${OUT_DIR:-${ROOT}/generated/stage1_run}" \
  --epochs 120 --batch-size 1 --lr 0.0001 --weight-decay 0.0001 \
  --train-samples-per-epoch 512 --limit-val-samples 256 \
  --log-every 50 --num-workers "${NUM_WORKERS:-2}" --seed 42 \
  2>&1 | tee logs/train_stage1_v12_fullprev_global.log
