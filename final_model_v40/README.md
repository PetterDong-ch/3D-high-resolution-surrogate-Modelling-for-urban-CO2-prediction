# Surrogate II · Urban CO₂ transport

Surrogate II predicts the change in the 3D CO₂ field over the next half hour. Its local U-Net uses emissions, background CO₂, meteorology and the preceding concentration field. The wider-domain branch supplies spatial context (§2.2).

[Paper results](../RESULTS.md) · [Input files](docs/data_paths.md)

## Camden evaluation

From this directory, install the environment and verify the released weights.

```bash
conda env create -f environment.yml
conda activate final-model-v40
python scripts/verify_package.py
```

With the PALM jobs, topography and the normalisation files for the released checkpoint in place, run the Table 3 evaluation.

```bash
bash scripts/reproduce_camden_report_evaluation.sh
```

The evaluator reads the recorded Camden test locations and target times from [the reference run](artifacts/metrics.json). In the separate 15 m comparison (Table S1), only footprints containing valid atmospheric cells at that height contribute.

## Training on the chronological Camden split

Set `CAMDEN_DATA_ROOT` to the prepared Camden dataset described in §3.3. Verify the manifest before starting a training run from this directory.

```bash
python scripts/verify_package.py --data-root "$CAMDEN_DATA_ROOT"
bash scripts/train_camden.sh
```

This trains Surrogate II from a fresh initialisation. The released weights predate preparation of the chronological split. Their training pool includes target times in the evening test window. The original training configuration and run log are retained in [configs](configs/v40_final_config_hpc_provenance.json) and [artifacts](artifacts/train_v40_keep_prev_monitor.log).
