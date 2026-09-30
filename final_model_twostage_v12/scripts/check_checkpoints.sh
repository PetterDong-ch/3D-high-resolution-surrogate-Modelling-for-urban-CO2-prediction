#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYLIBS_ROOT="${PYLIBS_ROOT:-}"
export PYTHONPATH="${ROOT}/src${PYLIBS_ROOT:+:${PYLIBS_ROOT}}"
export TWOSTAGE_V12_DATA_ROOT="${TWOSTAGE_V12_DATA_ROOT:-${ROOT}/external_data}"
export CAMDEN_JOBS_ROOT="${CAMDEN_JOBS_ROOT:-${TWOSTAGE_V12_DATA_ROOT}/camden/JOBS}"

export STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-${ROOT}/generated/stage1_run/best_model.pt}"
export STAGE2_CHECKPOINT="${STAGE2_CHECKPOINT:-${ROOT}/generated/stage2_run/best_model.pt}"
"${PYTHON_BIN}" - <<'CHECK'
import os
from pathlib import Path
import torch

from twostage_v12.model import build_final_model, count_trainable_parameters
from twostage_v12.stage1_inference import load_stage1_checkpoint

stage1_path = Path(os.environ["STAGE1_CHECKPOINT"])
if not stage1_path.is_file():
    raise SystemExit("Set STAGE1_CHECKPOINT to the trained V12 Stage 1 checkpoint.")
stage1, _, _ = load_stage1_checkpoint(stage1_path, torch.device("cpu"))
print(f"V12 Stage1 loaded: {sum(p.numel() for p in stage1.parameters()):,} parameters")
stage2_path = Path(os.environ["STAGE2_CHECKPOINT"])
if not stage2_path.is_file():
    raise SystemExit("Set STAGE2_CHECKPOINT to the trained V12 Stage 2 checkpoint.")
checkpoint = torch.load(stage2_path, map_location="cpu", weights_only=False)
stage2 = build_final_model()
stage2.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
print(f"Stage2 loaded: {count_trainable_parameters(stage2):,} trainable parameters")
CHECK
