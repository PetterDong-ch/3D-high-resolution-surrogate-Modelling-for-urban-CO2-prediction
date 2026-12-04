# Surrogate I and coupled CO₂ prediction

Surrogate I combines a local U-Net with a wider-domain Fourier neural operator. It takes urban geometry, surface descriptors, large-scale forcing, time and the previous meteorological state as inputs. Its reconstructed wind components and potential temperature drive Surrogate II in the coupled framework (§§2.1–2.3).

[Paper results](../RESULTS.md) · [Input files](docs/data_paths.md)

## Camden

Run these commands from this directory.

```bash
conda env create -f environment.yml
conda activate final-model-twostage-v12
python scripts/verify_package.py
```

To evaluate Surrogate I against PALM (Table S2), supply the Camden meteorological cache and a trained Surrogate I checkpoint, then run `bash scripts/reproduce_stage1_evaluation.sh`. The [coupled evaluation launcher](scripts/evaluate_twostage_v12_stage2.sh) uses a trained coupled CO₂ checkpoint and the corresponding transport cache.

For a new coupled CO₂ training run on the chronological Camden dataset, set `CAMDEN_DATA_ROOT` and run `bash scripts/train_twostage_v12_stage2.sh`. To initialise from a prior transport run, set `INIT_CHECKPOINT` explicitly. The bundled `checkpoints/v40_initialization.pt` was the transport initialisation for the original coupled run. Trained Surrogate I, coupled Camden and fine-tuned Richmond weights are external inputs.
