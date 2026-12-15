# Freight Rate Prediction Challenge

End-to-end machine learning pipeline for predicting freight `posted_rate` across historical (`Jan–Oct 2025`) and future (`Nov–Dec 2025`) loads.

## Key Data Findings & Quality Remedies

1. **Strict Temporal Split & Distribution Shift**: `data/train_test.csv` spans `2025-01-01` to `2025-10-31` (`48,000` loads, `64` cities), whereas `data/validation.csv` spans `2025-11-01` to `2025-12-31` (`12,000` loads, `72` cities).
2. **`quote_signal` Regime Breakdown (Leakage Trap)**:
   - Months `1, 2, 3, 6, 9`: `quote_signal` closely tracks true `posted_rate / distance` (`r = +0.45 to +0.48` overall, `r = +0.993` on inliers).
   - Months `4, 5, 7, 10`: `quote_signal` is inverted (`r = -0.43 to -0.47` vs. RPM).
   - Month `8` and **all of `validation.csv` (Months `11`–`12`)**: `quote_signal` collapses to uncorrelated noise (`mean ≈ 2.05`, `std ≈ 0.22`, `r ≈ 0.00` vs. distance, weight, equipment, and `market_index`). Including it degrades Month 8 temporal RMSE from `$45.79` to `$135.31`. Excluded from features.
3. **8 Unseen Cities in Validation**: `1,447` validation loads (`12.1%`) involve cities absent from `train_test.csv` (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`). The pipeline uses continuous spatial geometry (`pickup/delivery lat/lon`, midpoint, deltas, Haversine distance, circuity, bearing, US-center distances) rather than memorized city IDs.
4. **Negative & Missing Weights**: `292` training rows and `145` validation rows have sign-flipped negative weights (`-47,500` to `-5,000` lb); fixed via `abs(weight)` plus `weight_was_negative`. Missing weights (`300` train, `165` val) are imputed with the training median plus `weight_missing`.
5. **Missing `market_index`**: `374` training rows and `249` validation rows lack `market_index`; imputed cleanly via same-day peer median (`>= 2` peers) or training day-of-week/median fallbacks without validation leakage.
6. **Outlier Investigation (`677` Excluded Training Rows)**: `677` training rows (`1.41%`) contain corrupted `posted_rate / distance` spikes (`337` low `<= 1.253`, `340` high `>= 4.058`), separated by wide empty gaps from genuine loads (`[1.576, 3.572]` $/mi). Even an oracle predictor on clean months incurs `$584.45` all-row RMSE (`$70.04` all-row MAE) from this target noise. Filtering `rpm ∈ [1.3, 3.7]` during training cuts Fold 4 inlier RMSE from `$107.49` (All-Row L2) to `$49.10` (and improves all-row MAE from `$121.97` to `$90.17`).

## Modeling & Validation Strategy

- **Validation Design**:
  - **4-Fold Expanding Temporal CV**: `Jan–Feb → Mar–Apr`, `Jan–Apr → May–Jun`, `Jan–Jun → Jul–Aug`, and held-out `Jan–Aug → Sep–Oct`.
  - **Temporal Tuning & OOF Ensemble Optimization (Folds 1–3 Only)**: Ridge `alpha = 25.0`, LightGBM/XGBoost/CatBoost params, and simplex ensemble weights (`LGB = 0.1773`, `XGB = 0.3737`, `CAT = 0.4490`) were optimized strictly on Folds 1–3 before evaluating on held-out Fold 4 (`Sep–Oct`).
  - **4-Fold Unseen-City `GroupKFold`**: 4 disjoint 8-city holdout groups evaluated on `Sep–Oct` loads touching unseen cities (`ReferenceStats` fit strictly on training rows).
- **Model Architecture (`HybridFreightRateModel`)**:
  1. Stage 1 standardized `Ridge` backbone on `log(posted_rate / distance)` fits multiplicative base economics, quarter-end surges, and linear annual drift (`t_year`) for smooth extrapolation into Nov–Dec 2025.
  2. Stage 2 GBDT ensemble (LightGBM + XGBoost + CatBoost) models non-linear spatial, route, weight, and calendar residuals without monotonic `t_year`.

### Experimental Results

| Model | 4-Fold Inlier RMSE ($) | 4-Fold Inlier MAE ($) | 4-Fold Inlier R² | Fold 4 Inlier RMSE ($) | 4-Fold All-Row RMSE ($) | 4-Fold All-Row MAE ($) |
|---|---:|---:|---:|---:|---:|---:|
| Ridge Backbone | 71.44 | 49.65 | 0.99727 | 68.36 | 603.03 | 100.70 |
| Hybrid LightGBM | 53.86 | 37.26 | 0.99843 | 49.25 | 600.92 | 88.45 |
| Hybrid XGBoost | 53.64 | 37.14 | 0.99844 | 49.16 | 600.92 | 88.34 |
| Hybrid CatBoost | 53.68 | 37.21 | 0.99844 | 49.23 | 600.96 | 88.42 |
| **OOF-Weighted Ensemble** | **53.44** | **37.01** | **0.99845** | **48.99** | **600.91** | **88.21** |

- **Comparison vs. Original 3-Fold Baseline (May–Jun, Jul–Aug, Sep–Oct)**: Original Ensemble `INL RMSE = $52.89, MAE = $36.90` → Improved OOF-Weighted Ensemble **`INL RMSE = $52.71, MAE = $36.80`** (`R² = 0.99849`).
- **4-Fold Unseen-City `GroupKFold`**: Seen cities `RMSE = $48.66` (`MAE = $33.71`) vs. Unseen cities `RMSE = $53.89` (`MAE = $37.09`, `R² = 0.99843`, `MAPE = 1.57%`).

## Limitations

- All-row RMSE remains `~$601–$630` across all models because `~1.41%` of loads contain unexplainable multi-fold synthetic target corruption (`0.18x–0.39x` and `2.35x–5.10x`).
- Residual macro-drift over a 2-month out-of-time horizon leaves modest fold-level bias (`-$31.56` in Jul–Aug, `+$14.30` in Sep–Oct).
- `data/december_chart_inputs.csv` omits `market_index`; final December chart inference uses observed unlabeled daily medians from `data/validation.csv` (with a training-only DOW fallback available).

## Setup, Tests & Run Instructions

```bash
python -m pip install -r requirements.txt
python -m pytest -v
python -m src.evaluate
python -m src.train_predict
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.generate_report
```
