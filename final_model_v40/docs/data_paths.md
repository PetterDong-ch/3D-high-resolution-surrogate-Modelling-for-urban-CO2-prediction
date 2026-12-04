# Camden inputs

## Released checkpoint evaluation

Set `CAMDEN_JOBS_ROOT` to the Camden PALM jobs directory. The evaluator uses the topography file `cam07_175vm_topo_surf_N02.000.nc` in that directory. Set `TOPOGRAPHY_PATH` if the file is elsewhere. Set `CONTEXT_NORMALIZATION_ROOT` and `PREV_CO2_NORMALIZATION_ROOT` to the directories containing the original context and previous-CO₂ normalisation files for the checkpoint. Each directory must contain its own `normalization.json`.

## Chronological training inputs

`CAMDEN_DATA_ROOT` points to the prepared dataset. Its `stage2_manifest.json` identifies the patches and their splits. The corresponding arrays are under `v40/patch_cache`, `v40/metadata`, `v40/context_sidecar`, `v40/prev_sidecar` and `v40/texture_sidecar`. The training launcher reads those directories together.

The PALM grid spacing is 10 m. The original model configuration uses 5 m for the horizontal finite-difference features. The checkpoint evaluation preserves that setting.
