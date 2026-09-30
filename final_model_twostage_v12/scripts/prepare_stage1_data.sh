#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYLIBS_ROOT="${PYLIBS_ROOT:-}"
export PYTHONPATH="${ROOT}/src${PYLIBS_ROOT:+:${PYLIBS_ROOT}}"
export TWOSTAGE_V12_DATA_ROOT="${TWOSTAGE_V12_DATA_ROOT:-${ROOT}/external_data}"
export CAMDEN_JOBS_ROOT="${CAMDEN_JOBS_ROOT:-${TWOSTAGE_V12_DATA_ROOT}/camden/JOBS}"

"${PYTHON_BIN}" scripts/build_stage1_manifest.py \
  --config configs/stage1_manifest_camden.yaml \
  --out-dir generated/stage1_manifest

bash scripts/run_build_stage1_cache_v12_fullprev_global.sh
