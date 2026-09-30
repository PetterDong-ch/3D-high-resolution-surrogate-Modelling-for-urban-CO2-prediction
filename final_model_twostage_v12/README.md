# Two-Stage Camden Surrogate V12

This directory contains the V12 two-stage Camden CO2 surrogate accompanying
the thesis, using the original final-package directory structure. Model
training and evaluation were completed on the author's external machine.
Stage 1 predicts meteorological changes from current forcing, geometry,
previous local fields and previous full-domain context. Stage 2 consumes the
reconstructed absolute meteorology to predict CO2.

## Package Contents

| Item | Status |
|---|---|
| V12 model, loss, cache, training and evaluation source | Included |
| Stage 2 CO2 source and V12 inference adapters | Included |
| Model training and evaluation | Completed on the author's external machine |
| Reported CO2 metrics | `artifacts/eval_metrics.json` and `artifacts/eval_metrics.csv` |
| Stage 1 metrics and original logs | `artifacts/` |
| Dependency files | `requirements-lock.txt` and `environment.yml` |
| V12 weights | Not bundled in this source snapshot |
| Raw PALM simulations and generated caches | External |
| Historical V6 outputs and weights | `artifacts/legacy_v6/` and `checkpoints/legacy_v6/` |

The V40 checkpoint in `checkpoints/v40_initialization.pt` is the Stage 2
initialization. Historical V6 files remain separately archived for provenance.

## Reported CO2 Results

The author supplied the following results from the completed two-stage run:

| Prediction configuration | R | R² | MAE (ppm) | RMSE (ppm) |
|---|---:|---:|---:|---:|
| Two-stage-resolved CO₂ | 0.9640 | 0.9291 | 1.7516 | 3.1315 |

## Data Access

For authorised academic access to the Camden PALM simulations, contact
**Linfeng Li**, `l.li20@imperial.ac.uk`. Access remains subject to the data
owner's approval. Arrange the files as:

```text
external_data/
  camden/JOBS/
    cam07_175vm_topo_surf_N02.000.nc
    z##_camden2019##/
      INPUT/
      OUTPUT/
  v40_coordinate_sidecar/          needed only for the Stage 2 workflow
    metadata_manifest.json
```

See `docs/data_paths.md` for environment overrides and generated outputs.

## Environment

```bash
cd final_model_twostage_v12
conda env create -f environment.yml
conda activate final-model-twostage-v12
python scripts/verify_package.py
```

Alternatively install `requirements-lock.txt` into a Python 3.12 environment.
The original package dependency pins are retained; the OneDrive V12 export
provides no independent environment record. See `docs/environment_provenance.md`.
Use `git lfs install` and `git lfs pull` to obtain the V40 initialization and
historical weights if required.

## Model and Target

Stage 1 is `HybridGlobalLocalUNetFNOStage1`: a global FNO branch, local 3D
U-Net branch and gated detail heads. The configuration is frozen in
`configs/stage1_v12_fullprev_global_hybrid_delta_camden.yaml`.

| Input | Channels |
|---|---:|
| Local geometry and previous u/v/w/theta-prime | 12 |
| Global static context and previous full-domain u/v/w/theta-prime | 14 |
| Surface descriptors | 8 |
| Forcing profiles | 6 |
| Time descriptors | 4 |

The local grid is `16 x 256 x 256`; global context is `16 x 80 x 80`.
The global FNO uses width 24, three blocks and modes `(6, 12, 12)`.
The local U-Net uses 12 base channels. For `q = u, v, w, theta_prime`:

```text
delta_q = q(t) - q(t-1)
pred_q(t) = q(t-1) + pred_delta_q
theta(t) = theta_reference(t) + pred_theta_prime(t)
```

Previous full-domain meteorology is read at low resolution during cache
construction. Time index zero is skipped because it has no previous field.
Stage 2 receives absolute `u, v, theta, w`, with pressure still represented by
a zero placeholder. Its existing 18 local and 9 global CO2 input channels
remain unchanged. See `docs/model_summary.md`.

## Reference Reproduction Commands

The following commands document the workflow for readers who wish to reproduce
the experiment. The results above come from the completed external run.

### 1. Arrange external data

```bash
python scripts/verify_package.py
python scripts/verify_package.py --data-root external_data
```

The verifier checks the bundled reference files and optional external-data paths.

### 2. Build the V12 cache

```bash
bash scripts/prepare_stage1_data.sh
```

This creates the manifest and V12 train/val/dev caches with 5120/1120/1120
samples, using `selection=first`.

Set `OVERWRITE=1` only when intentionally rebuilding an existing cache.
The original V6 cache is incompatible with V12.

### 3. Train and evaluate Stage 1

```bash
bash scripts/reproduce_stage1_training.sh
bash scripts/reproduce_stage1_evaluation.sh
```

Training uses at most 120 epochs, batch size 1, learning rate `1e-4`, 512
sampled training examples per epoch and 256 validation examples. Evaluation
uses all 1120 development samples. The supplied run stopped after 35 epochs.
`STAGE1_CHECKPOINT=/path/to/best_model.pt` selects supplied V12 weights instead
of `generated/stage1_run/best_model.pt`.

### 4. Stage 2 CO2 workflow

```bash
python scripts/verify_package.py --data-root external_data --stage2 --check-initialization
bash scripts/prepare_stage2_data.sh
bash scripts/reproduce_stage2_training.sh
bash scripts/reproduce_report_evaluation.sh
```

The Stage 2 workflow uses V12 Stage 1 predictions, the V40 coordinate sidecar
and the contextual CO2 model. Its completed-run results are recorded in
`artifacts/eval_metrics.json`.

## Stage 1 Reference Results

The following Stage 1 development metrics are transcribed from the supplied
V12 evaluation log (1120 samples), not recomputed during packaging:

| Variable | R | MAE | RMSE |
|---|---:|---:|---:|
| u | 0.9290 | 0.8059 | 1.0926 |
| v | 0.9321 | 0.7723 | 1.0289 |
| w | 0.2084 | 0.2527 | 0.3989 |
| theta-prime | 0.9564 | 0.1818 | 0.2348 |
| theta | 0.9981 | 0.2014 | 0.2563 |

Velocity errors are in m/s; temperature errors are in K. Full direct and delta
metrics are in `artifacts/stage1_eval_metrics.json`. Original logs retain their
historical server paths.

## Code Structure

See `docs/code_structure.md` for the model, data pipeline and script layout.
