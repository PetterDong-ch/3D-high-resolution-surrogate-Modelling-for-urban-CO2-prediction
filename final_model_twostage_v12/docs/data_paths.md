# Meteorological and coupled model inputs

`CAMDEN_JOBS_ROOT` selects the Camden PALM jobs directory. Supply the nested-domain topography through `CAMDEN_TOPOGRAPHY_PATH`. The [Surrogate I configuration](../configs/stage1_v12_fullprev_global_hybrid_delta_camden.yaml) describes the reference meteorological workflow. [Surrogate I evaluation](../scripts/reproduce_stage1_evaluation.sh) uses its cache and a checkpoint supplied via `STAGE1_CHECKPOINT`.

For the [coupled Camden evaluation](../scripts/evaluate_twostage_v12_stage2.sh), set `CAMDEN_DATA_ROOT` to the prepared Camden dataset and `CHECKPOINT` to the coupled CO₂ weights. The launcher reads the local cache, previous CO₂ and wider-domain context from `v17/stage2_cache`, `v17/prev_co2_sidecar` and `v17/context_sidecar`. It evaluates validation patches by default. Set `SPLIT=test` for the fixed test patches. To use another cache with its corresponding normalisation, supply `CACHE_ROOT`, `PREV_SIDECAR_ROOT` and `GLOBAL_SIDECAR_ROOT`.

[Richmond inputs and evaluation](../../richmond/README.md)
