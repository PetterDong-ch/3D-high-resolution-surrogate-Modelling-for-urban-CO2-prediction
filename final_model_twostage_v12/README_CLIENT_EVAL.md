# Evaluation Reference

The completed two-stage experiment reported the following CO2 results:

| Prediction configuration | R | R² | MAE (ppm) | RMSE (ppm) |
|---|---:|---:|---:|---:|
| Two-stage-resolved CO₂ | 0.9640 | 0.9291 | 1.7516 | 3.1315 |

These author-provided results are stored in `artifacts/eval_metrics.json`
and `artifacts/eval_metrics.csv`. Stage 1 development metrics are stored in
`artifacts/stage1_eval_metrics.json`.

For readers using the trained V12 checkpoints and corresponding data, the
evaluation entry points are:

```bash
STAGE1_CHECKPOINT=/path/to/v12/stage1/best_model.pt \
  bash scripts/reproduce_stage1_evaluation.sh

CHECKPOINT=/path/to/v12/stage2/best_model.pt \
  bash scripts/reproduce_report_evaluation.sh
```

Stage 1 outputs go to `generated/stage1_evaluation/`; Stage 2 outputs go to
`generated/report_evaluation/`.
