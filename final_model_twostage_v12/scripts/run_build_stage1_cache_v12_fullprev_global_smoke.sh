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
cache_args=(
  scripts/build_stage1_cache.py
  --config configs/stage1_v12_fullprev_global_hybrid_delta_camden.yaml
  --manifest "${STAGE1_MANIFEST:-${ROOT}/generated/stage1_manifest/stage1_manifest.json}"
  --out-root "${CACHE_ROOT:-${ROOT}/generated/stage1_cache_smoke}"
  --splits train val dev
  --train-samples 8 --val-samples 4 --dev-samples 4
  --selection first --seed 42
  --shard-size 2 --dtype float16
  --target-mode delta --use-previous-fields --previous-global-met-context
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  cache_args+=(--overwrite)
fi
"${PYTHON_BIN}" "${cache_args[@]}" 2>&1 | tee logs/build_stage1_cache_v12_fullprev_global_smoke.log
