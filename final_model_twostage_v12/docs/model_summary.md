# Model Summary

V12 replaces the earlier direct meteorology model with
`HybridGlobalLocalUNetFNOStage1`. Its local U-Net receives eight geometry
channels plus previous u/v/w/theta-prime. Its global FNO receives ten static
context channels plus four previous full-domain meteorological fields.

The model predicts normalized one-step deltas. After denormalization, previous
fields are added back; current theta reference is added to reconstructed
theta-prime. The shared adapter in `src/twostage_v12/stage1_inference.py`
performs this reconstruction for both Stage 2 local cache generation and
full-domain context generation. It rejects incompatible Stage 1 checkpoints.

Training uses the V12 loss: uv 1.0, w 0.9, theta-prime 0.2, gradient 0.08,
low-frequency 0.12, detail 0.12, w-detail 0.05, detail-gradient 0.08 and
detail-correlation 0.03. Full settings are in the V12 YAML configuration.

Stage 2 retains the contextual event-texture 3D U-Net and one-step CO2 delta
target. Its 18 local inputs and 9 global context inputs are listed in
`configs/twostage_v12_config.json`. Stage 2 uses V40 initialization and the
reconstructed V12 meteorological fields.
Pressure remains a zero placeholder because Stage 1 does not predict it.

Training and evaluation were completed on the author's external machine.
The reported Two-stage-resolved CO2 results are R = 0.9640, R² = 0.9291,
MAE = 1.7516 ppm and RMSE = 3.1315 ppm. They are recorded in
`artifacts/eval_metrics.json`; historical V6 results are archived separately.
