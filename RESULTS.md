# Results

## Main text

### Table 3. Camden CO₂ prediction

| Method | Pearson R | MAE (ppm) | RMSE (ppm) | MSE skill |
| --- | ---: | ---: | ---: | ---: |
| Zero change persistence | 0.944 | 3.629 | 5.954 | — |
| Surrogate II | 0.971 | 2.465 | 4.294 | 0.480 |

### Table 4. Wider-domain context in Surrogate II

| Configuration | Height (m) | Pearson R | MAE (ppm) | RMSE (ppm) |
| --- | ---: | ---: | ---: | ---: |
| Wider-domain context-local | 5 | 0.9468 | 3.6191 | 5.2815 |
| Local only | 5 | 0.8934 | 4.9155 | 7.4286 |
| Wider-domain context-local | 45 | 0.9485 | 3.2125 | 4.7404 |
| Local only | 45 | 0.9046 | 4.1544 | 6.4003 |
| Wider-domain context-local | 75 | 0.9224 | 3.2550 | 4.7762 |
| Local only | 75 | 0.8681 | 4.0654 | 6.1868 |

### Table 5. Richmond transfer in February, July and October 2019

| Grouping variable | Range | Zero-shot MAE (ppm) | Zero-shot RMSE (ppm) | Zero-shot R | Fine-tuned MAE (ppm) | Fine-tuned RMSE (ppm) | Fine-tuned R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wind speed at 95 m (m s⁻¹) | ≤ 3.90 | 4.265 | 5.241 | 0.782 | 3.072 | 4.097 | 0.826 |
| Wind speed at 95 m (m s⁻¹) | > 3.90 | 1.218 | 1.650 | 0.815 | 1.163 | 1.386 | 0.951 |
| CO₂ emission flux (g m⁻² h⁻¹) | ≤ 1.014 | 3.341 | 4.143 | 0.798 | 2.197 | 3.169 | 0.820 |
| CO₂ emission flux (g m⁻² h⁻¹) | > 1.014 | 4.055 | 4.999 | 0.781 | 3.151 | 3.985 | 0.866 |
| Vegetated land cover (%) | ≤ 50.52 | 3.386 | 4.281 | 0.722 | 2.871 | 3.840 | 0.779 |
| Vegetated land cover (%) | > 50.52 | 4.277 | 5.148 | 0.880 | 2.589 | 3.371 | 0.941 |
| Building cover (%) | ≤ 14.85 | 4.277 | 5.148 | 0.880 | 2.589 | 3.371 | 0.941 |
| Building cover (%) | > 14.85 | 3.386 | 4.281 | 0.722 | 2.871 | 3.840 | 0.779 |
| Mean building height (m) | ≤ 8.87 | 4.124 | 5.139 | 0.867 | 2.414 | 3.505 | 0.906 |
| Mean building height (m) | > 8.87 | 3.496 | 4.287 | 0.731 | 2.996 | 3.745 | 0.804 |

### Table 6. Camden full-domain inference on an NVIDIA RTX A2000

| Configuration | Runtime (s) | Additional cost (s) |
| --- | ---: | ---: |
| Reference flow | 3.25 | — |
| Fully coupled | 4.48 | 1.23 |

## Supplementary material

### Table S1. Single-stage and coupled CO₂ predictions at 15 m in Camden

| Model configuration | Pearson R | MAE (ppm) | RMSE (ppm) |
| --- | ---: | ---: | ---: |
| Single-stage 3D U-Net | 0.7343 | 13.2482 | 15.0508 |
| Coupled two-stage framework | 0.9160 | 5.5088 | 7.2719 |

### Table S2. Surrogate I meteorology in Camden

| Predicted variable | Pearson R | MAE | RMSE |
| --- | ---: | ---: | ---: |
| u (m/s) | 0.9290 | 0.8059 | 1.0926 |
| v (m/s) | 0.9321 | 0.7723 | 1.0289 |
| w (m/s) | 0.2084 | 0.2527 | 0.3989 |
| θ (K) | 0.9981 | 0.2014 | 0.2563 |

### Table S3. Fine-tuned CO₂ predictions in Richmond

| Model configuration | Pearson R | MAE (ppm) | RMSE (ppm) |
| --- | ---: | ---: | ---: |
| PALM-driven, fine-tuned | 0.8214 | 2.3806 | 2.9515 |
| Coupled, fine-tuned | 0.7511 | 2.3735 | 3.0440 |
