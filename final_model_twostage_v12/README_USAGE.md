# Developer and Reproduction Usage

This package accompanies the thesis. Training and evaluation were completed
on the author's external machine. `README.md` describes the model and the
reported results; the following commands document the reproduction workflow:

```bash
bash scripts/prepare_stage1_data.sh
bash scripts/reproduce_stage1_training.sh
bash scripts/reproduce_stage1_evaluation.sh
bash scripts/prepare_stage2_data.sh
bash scripts/reproduce_stage2_training.sh
bash scripts/reproduce_report_evaluation.sh
```

Each shell entry point accepts `PYTHON_BIN`. Data overrides include
`TWOSTAGE_V12_DATA_ROOT`, `CAMDEN_JOBS_ROOT`, `CAMDEN_TOPOGRAPHY_PATH` and
`V40_COORDINATE_SIDECAR_ROOT`. Stage 1 wrappers accept `CACHE_ROOT`, `OUT_DIR`
and `STAGE1_CHECKPOINT` where applicable. Outputs default to `generated/`;
new logs default to `logs/`.

The reported two-stage CO2 results are R = 0.9640, R² = 0.9291,
MAE = 1.7516 ppm and RMSE = 3.1315 ppm.
