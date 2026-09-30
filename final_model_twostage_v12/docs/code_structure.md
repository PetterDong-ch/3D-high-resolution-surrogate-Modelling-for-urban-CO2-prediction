# Code Structure

## Stage 1

- `src/two_stage_surrogate/models/stage1_fno.py`: canonical V12 hybrid
  global/local U-Net/FNO model and inherited model variants.
- `src/two_stage_surrogate/training/stage1_losses.py`: V12 loss components.
- `src/two_stage_surrogate/data/`: time alignment, patching, manifest,
  strided global reads and normalization-aware cache loading.
- `src/twostage_v12/stage1_fno.py`: public exports of the canonical models.
- `src/twostage_v12/stage1_inference.py`: V12 checkpoint validation,
  previous/current sample reading and absolute-field reconstruction.
- `scripts/build_stage1_cache.py`, `train_stage1_fno.py` and
  `evaluate_stage1_outputs.py`: V12 preprocessing, training and evaluation.

## Stage 2

- `src/twostage_v12/unet_blocks.py` and `stage2_model.py`: retained CO2 model.
- `src/twostage_v12/model.py`: model construction and public exports.
- `src/twostage_v12/stage2_constants.py`, `stage2_utils.py`,
  `stage2_readers.py`, `stage2_datasets.py` and `stage2_cache.py`: channels,
  sidecars and normalized data loading.
- `scripts/build_stage2_cache_from_stage1.py` and
  `build_full_domain_stage1_context_sidecar.py`: use the shared V12 adapter
  for local and tiled full-domain predictions.
- `runtime/`: retained V40 training dependencies.

## Release Metadata

- `configs/stage1_v12_fullprev_global_hybrid_delta_camden.yaml`: V12 settings.
- `configs/twostage_v12_config.json`: both stages and current result status.
- `reproducibility_manifest.json`: reference hashes and reported Stage 1/CO2 metrics.
- `scripts/verify_package.py`: source/reference and optional data verification.
- `artifacts/`: original V12 Stage 1 logs and metrics, plus author-reported
  CO2 results in `eval_metrics.json` and `eval_metrics.csv`.
- `artifacts/legacy_v6/` and `checkpoints/legacy_v6/`: historical provenance.
