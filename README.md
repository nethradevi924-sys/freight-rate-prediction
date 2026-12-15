# Freight Rate Prediction Challenge

End-to-end machine learning pipeline for predicting freight `posted_rate` across historical (`Jan–Oct 2025`) and future (`Nov–Dec 2025`) loads.

## Key Data Findings & Quality Remedies

1. **Strict Temporal Split & Distribution Shift**: `data/train_test.csv` spans `2025-01-01` to `2025-10-31` (`48,000` loads, `64` cities), whereas `data/validation.csv` spans `2025-11-01` to `2025-12-31` (`12,000` loads, `72` cities).
2. **`quote_signal` Regime Breakdown (Leakage Trap)**:
   - Months `1, 2, 3, 6, 9`: `quote_signal` closely tracks true `posted_rate / distance` (`r = +0.45 to +0.48` overall, `r = +0.993` on inliers).
   - Months `4, 5, 7, 10`: `quote_signal` is inverted (`r = -0.43 to -0.47` vs. RPM).
   - Month `8` and **all of `validation.csv` (Months `11`–`12`)**: `quote_signal` collapses to uncorrelated noise (`mean ≈ 2.05`, `std ≈ 0.22`, `r ≈ 0.00` vs. distance, weight, equipment, and `market_index`). Including it causes severe out-of-time degradation (`RMSE = $147.21` vs. `$46.12` on Month 8). Therefore, `quote_signal` is excluded.
3. **8 Unseen Cities in Validation**: `1,447` validation loads (`12.1%`) involve cities absent from `train_test.csv` (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`). The model relies on continuous spatial coordinates (`pickup_lat/lon`, `delivery_lat/lon`, midpoint, directional deltas, Haversine distance, circuity) rather than memorized city IDs.
4. **Negative & Missing Weights**: `292` training rows and `145` validation rows have sign-flipped negative weights (`-47,500` to `-5,000`). Taking `abs(weight)` restores valid `[5,000, 47,500]` lb values; missing weights (`300` train, `165` val) are imputed with the training median plus a missing indicator.
5. **Missing `market_index`**: `374` training rows and `249` validation rows have missing `market_index`. Since within-day `market_index` variation is small (`std ≈ 0.025`), missing values are imputed using the same-day median `market_index`.
6. **Target Corruption Outliers**: `677` training rows (`1.41%`) contain extreme `posted_rate / distance` spikes (`< 1.3` or `> 3.7`, spanning `0.33` to `14.13` $/mi). Filtering these during training prevents L2 tree splits from distorting normal load predictions.

## Modeling & Validation Strategy

- **Validation Design**: 3-fold expanding-window temporal CV (`Jan–Apr -> May–Jun`, `Jan–Jun -> Jul–Aug`, `Jan–Aug -> Sep–Oct`) plus an 8-city unseen-city stress test and a `quote_signal` ablation.
- **Model Architecture (`HybridFreightRateModel`)**:
  1. **Target Formulation**: Predict `log(posted_rate / distance)` and reconstruct `predicted_rate = exp(pred) * distance`, capturing multiplicative equipment, market, and regional scaling.
  2. **Parametric Ridge Backbone**: Fits `log_dist`, `inv_dist`, `weight_10k`, `log_mi`, equipment indicators, mid-coordinates, quarter-end surge terms (`qend_ramp`, `qend_exp`, `sin_q1`, `cos_q1`), and linear annual drift (`t_year`), allowing clean extrapolation into Nov–Dec 2025.
  3. **GBDT Residual Ensemble**: LightGBM (`0.4`), XGBoost (`0.3`), and CatBoost (`0.3`) fit non-linear residuals without monotonic `t_year` so trees never freeze at the Oct 31 boundary.

### Validation Summary (3-Fold Temporal CV, Inliers)

| Model | Inlier RMSE ($) | Inlier MAE ($) | Inlier R² | Inlier MAPE |
|---|---:|---:|---:|---:|
| Ridge Backbone | 72.15 | 50.40 | 0.99723 | 2.19% |
| Hybrid LightGBM | 53.28 | 37.12 | 0.99846 | 1.57% |
| Hybrid XGBoost | 52.99 | 36.99 | 0.99848 | 1.57% |
| Hybrid CatBoost | 53.24 | 37.19 | 0.99846 | 1.57% |
| **Hybrid Ensemble** | **52.89** | **36.90** | **0.99848** | **1.56%** |

- **Unseen-City Stress Test (8 held-out cities)**: Seen cities `RMSE = $48.66` (`MAE = $33.78`), Unseen cities `RMSE = $55.11` (`MAE = $37.83`).

## Project Structure

```text
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
├── src/
│   ├── features.py          # Data cleaning, reference lookups, feature engineering
│   ├── model.py             # HybridFreightRateModel (Ridge + LGB/XGB/CAT ensemble)
│   ├── evaluate.py          # Expanding temporal CV, unseen-city test, ablation & plots
│   ├── train_predict.py     # Final training, validation & December predictions
│   └── generate_report.py   # Builds PDF and DOCX report in report/
├── artifacts/               # Saved evaluation metrics & diagnostic charts
├── report/                  # Generated PDF and DOCX reports
├── scorer_results/          # candidate_december.png produced by score.py
├── score.py                 # Official Spotter validation & charting script
├── validation_predictions.csv
├── requirements.txt
└── README.md
```

## Setup & Run Instructions

```bash
python -m pip install -r requirements.txt
python -m src.evaluate
python -m src.train_predict
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.generate_report
```
