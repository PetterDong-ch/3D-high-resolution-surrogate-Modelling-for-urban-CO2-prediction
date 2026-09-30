#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYLIBS_ROOT="${PYLIBS_ROOT:-}"
export PYTHONPATH="${ROOT}/src${PYLIBS_ROOT:+:${PYLIBS_ROOT}}"
export TWOSTAGE_V12_DATA_ROOT="${TWOSTAGE_V12_DATA_ROOT:-${ROOT}/external_data}"
export CAMDEN_JOBS_ROOT="${CAMDEN_JOBS_ROOT:-${TWOSTAGE_V12_DATA_ROOT}/camden/JOBS}"

bash scripts/run_train_stage1_v12_fullprev_global.sh
