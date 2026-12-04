# From Meteorological Forcing to Urban CO₂: Multiscale Deep Learning Surrogates for Building-Resolved 3D Flow and Transport

[Results from the paper and supplementary material](RESULTS.md)

| Model | Implementation | Paper |
| --- | --- | --- |
| Surrogate I | [Local 3D U-Net and wider-domain Fourier neural operator](final_model_twostage_v12/README.md) for urban wind and potential temperature | §2.1 |
| Surrogate II | [3D CO₂ transport surrogate](final_model_v40/README.md) using local and wider-domain inputs | §2.2 |
| Coupled framework | [Meteorological input adapter](final_model_twostage_v12/src/twostage_v12/stage1_inference.py) connecting the reconstructed wind and temperature fields to Surrogate II | §2.3 |

Camden is the training domain. The Richmond transfer experiment uses PALM meteorology in §4.5. The comparison with meteorology predicted by the Camden Surrogate I appears in supplementary Table S3. [Richmond evaluation](richmond/README.md)

## Getting started

```bash
git lfs install
git clone https://github.com/PetterDong-ch/3D-high-resolution-surrogate-Modelling-for-urban-CO2-prediction.git
cd 3D-high-resolution-surrogate-Modelling-for-urban-CO2-prediction
git lfs pull
```

The model pages list the checkpoints and inputs needed for each workflow. The local-only ablation (Table 4) and the single-stage ERA5 baseline (Table S1) are reported in the results tables. Their trained weights are external. The PALM fields used in the study are available on request from Linfeng Li (l.li20@imperial.ac.uk).
