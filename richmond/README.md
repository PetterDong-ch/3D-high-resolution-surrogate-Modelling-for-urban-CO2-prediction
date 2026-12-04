# Camden-to-Richmond transfer

The PALM-driven evaluation uses the Richmond reference meteorology. The coupled evaluation in Table S3 uses reconstructed local and wider-domain meteorology from the frozen Camden Surrogate I. Both configurations in Table S3 use the same fine-tuned CO₂ checkpoint.

Run the command below in the Surrogate II environment. Supply the Richmond PALM jobs, topography, normalisation directories and trained checkpoint. The [matched footprints](matched_cases.json) are shared by both configurations.

```bash
python richmond/evaluate_transfer.py \
  --jobs-root "$RICHMOND_JOBS_ROOT" --topography "$RICHMOND_TOPOGRAPHY" \
  --context-normalization-root "$RICHMOND_CONTEXT_ROOT" \
  --previous-normalization-root "$RICHMOND_PREV_CO2_ROOT" \
  --transfer fine-tuned --checkpoint "$RICHMOND_CO2_CHECKPOINT"
```

For the coupled row, append `--airflow-checkpoint "$CAMDEN_AIRFLOW_CHECKPOINT"`. In the coupled run, the surface pavement channel is held at its Camden training mean and the pressure input is zero. The fine-tuned run uses its archived January calendar encoding. For PALM-driven zero-shot inference, use `--transfer zero-shot` and the released Camden CO₂ checkpoint. The zero-shot run uses the simulation month.
