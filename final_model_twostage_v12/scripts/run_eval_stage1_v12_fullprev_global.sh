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
"${PYTHON_BIN}" scripts/evaluate_stage1_outputs.py \
  --cache-root "${CACHE_ROOT:-${ROOT}/generated/stage1_cache}" \
  --checkpoint "${STAGE1_CHECKPOINT:-${CHECKPOINT:-${ROOT}/generated/stage1_run/best_model.pt}}" \
  --out-dir "${OUT_DIR:-${ROOT}/generated/stage1_evaluation}" \
  --split dev --batch-size 1 --num-workers "${NUM_WORKERS:-0}" \
  --visual-samples "${VISUAL_SAMPLES:-16}" --z-index 7 \
  2>&1 | tee logs/eval_stage1_v12_fullprev_global_best.log
