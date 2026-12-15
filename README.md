# Freight Rate Prediction Challenge

End-to-end machine learning pipeline for predicting freight `posted_rate` across historical (`Jan–Oct 2025`, `48,000` loads) and out-of-time future (`Nov–Dec 2025`, `12,000` loads) shipments.

## Key Data Findings & Leakage Controls

1. **Strict Temporal Split & Inference-Time Field Rules**:
   - `data/train_test.csv` spans `2025-01-01` to `2025-10-31` (`48,000` loads, `56` unique cities across pickup ∪ delivery).
   - `data/validation.csv` spans `2025-11-01` to `2025-12-31` (`12,000` unlabeled loads, adding `8` unseen cities = `1,447` loads / `12.1%`; `64` unique cities total across train + val).
   - **Zero-Leakage Policy**: All `ReferenceStats` (weight median, day-of-week `market_index` medians, equipment mode, city coordinates centroid) are fit **strictly inside each training fold** (`src/features.py`). `validation.csv` contains zero targets and legitimately supplies unlabeled load attributes including observed daily `market_index`.
2. **`quote_signal` Regime Collapse (Excluded Completely)**:
   - Tracks RPM in months `1, 2, 3, 6, 9` (`r = +0.993` on inliers), inverts in months `4, 5, 7, 10` (`r ≈ -0.46`), and collapses to uncorrelated noise in Month `8` and all of Nov–Dec `validation.csv` (`r ≈ 0.00`). Including it degrades Month 8 temporal RMSE from `$45.79` to `$135.31`.
3. **Outlier Investigation (`677` Excluded Training Rows — `1.41%`)**:
   - `rpm = posted_rate / distance` splits cleanly into `47,323` genuine inliers (`[1.576, 3.572]` $/mi) and `677` corrupted target spikes (`337` low `<= 1.253`, `340` high `>= 4.058` $/mi) with an empty gap around `[1.3, 3.7]`.
   - In clean months (`1,2,3,6,9`), every inlier matches uncorrupted `quote_signal` within `0.0911` $/mi while every excluded row diverges by `>= 0.9904` $/mi. Excluded spikes are spread across all equipment types (`Dry Van: 368`, `Reefer: 182`, `Flatbed: 127`) and share normal distances/weights (`median 874.4` vs `954.1` mi; `30,967` vs `31,508` lb).
   - **Chronological Threshold Stability**: Outlier share stays nearly constant across Folds 1–4 (`1.49%, 1.44%, 1.39%, 1.39%`). Even a clean-month oracle (`quote_signal × distance`, inlier RMSE `$29.65`) incurs `$584.45` all-row RMSE (`$70.04` MAE), proving why inlier and all-row metrics must be reported side by side.
4. **Defensive Preprocessing Safeguards**:
   - Sign-flipped negative weights (`292` train, `145` val) corrected via `abs(weight)` + `weight_was_negative`; missing weights (`300` train, `165` val) imputed via training median + `weight_missing`.
   - Missing `market_index` (`374` train, `249` val) imputed via same-day peer median (`>= 2` same-day peers) or training DOW fallback.
   - Explicit guards reject `inf`/`-inf` and non-positive/missing `distance`, impute missing/unknown equipment to training mode with flags, and fall back to training coordinate centroids (`coords_missing = 1`) when city coordinates are absent.

## Validation Strategy & Hybrid Architecture

- **Strict Separation of Development vs. Final Holdout**:
  - **Development & Model Selection (Folds 1–3)**: `Jan–Feb → Mar–Apr`, `Jan–Apr → May–Jun`, `Jan–Jun → Jul–Aug`. Used exclusively for Ridge `alpha` / GBDT tuning and out-of-fold simplex ensemble weight optimization.
  - **Untouched Final Holdout (Fold 4)**: `Jan–Aug → Sep–Oct` (`9,379` inliers / `9,510` all rows), never touched during hyperparameter tuning or weight selection.
- **Hybrid Model (`HybridFreightRateModel`)**:
  1. **Stage 1 Standardized `Ridge` (`alpha = 25.0`)** on `log(posted_rate / distance)` models global economic scaling, quarter-end surges, and linear temporal drift (`t_year`) for smooth extrapolation into Nov–Dec.
  2. **Stage 2 GBDTs (LightGBM + XGBoost + CatBoost)** fit non-linear spatial geometry, weight, equipment, and calendar residuals without `t_year`, blended via Folds 1–3 OOF simplex weights (`LGB = 0.2597, XGB = 0.2487, CAT = 0.4915`).

## Experimental Results

### 1. Development CV (Folds 1–3) vs. Untouched Final Holdout (Fold 4)

| Model | Dev F1–3 Inlier RMSE | Dev F1–3 Inlier MAE | Holdout F4 Inlier RMSE | Holdout F4 Inlier MAE | Holdout F4 Inlier R² | Holdout F4 All RMSE | Holdout F4 All MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1: Ridge Backbone | $72.47 | $50.36 | $68.36 | $47.52 | 0.99753 | $631.86 | $103.45 |
| Hybrid LightGBM (Tuned) | $55.39 | $38.30 | $49.25 | $34.12 | 0.99872 | $629.53 | $90.23 |
| Hybrid XGBoost (Tuned) | $55.21 | $38.21 | $49.14 | $34.06 | 0.99872 | $629.70 | $90.18 |
| Hybrid CatBoost (Tuned) | $55.16 | $38.24 | $49.23 | $34.11 | 0.99872 | $629.86 | $90.25 |
| Fixed 40/30/30 Ensemble | $54.99 | $38.05 | $48.97 | $33.95 | 0.99873 | $629.66 | $90.07 |
| **OOF-Optimized Ensemble** | **$54.95** | **$38.04** | **$48.97** | **$33.94** | **0.99873** | **$629.72** | **$90.07** |

- **Matching 3-Fold Baseline Comparison (Folds 2–4)**: Initial un-tuned 40/30/30 baseline `INL RMSE = $52.89, MAE = $36.90` → Improved OOF Ensemble **`$52.71 / $36.80`** (`R² = 0.99849`), Fixed 40/30/30 **`$52.69 / $36.78`** (`R² = 0.99850`).
- **Causal Route History Ablation (Rejected)**: Adding strictly causal (`date < t`) route rate residuals & shipment counts degraded Dev F1–3 Inlier RMSE (`$54.95 → $55.07`) and Holdout Fold 4 RMSE (`$48.97 → $49.08`) due to route sparsity (`11.96` rows/route), so it was excluded.
- **Split-Conformal 90% Prediction Intervals**: Halfwidth `±3.29%` (`0.03287`), achieving `93.03%` Holdout Fold 4 inlier coverage (`91.62%` all-row coverage; mean width `$154.21`).

### 2. Outlier Handling Comparison (4-Fold Chronological Hybrid Pipeline)

| Strategy | Dev F1–3 Inlier RMSE | Dev F1–3 All RMSE | Holdout F4 Inlier RMSE | Holdout F4 Inlier MAE | Holdout F4 All RMSE | Holdout F4 All MAE |
|---|---:|---:|---:|---:|---:|---:|
| All Rows — L2 Loss | $241.31 | $660.45 | $101.75 | $63.41 | $633.32 | $118.85 |
| All Rows — Huber Loss | $234.06 | $658.36 | $87.20 | $55.61 | $631.44 | $111.22 |
| All Rows — Winsorized `[1.3, 3.7]` | $135.57 | $611.96 | $62.70 | $42.21 | $629.84 | $98.12 |
| All Rows — L1 (Median) Loss | $196.14 | $650.80 | $47.92 | $33.19 | $629.28 | $89.33 |
| **Inlier-Filtered `[1.3, 3.7]` + L2 (Selected)** | **$55.20** | **$591.34** | **$49.18** | **$34.10** | **$629.53** | **$90.21** |

### 3. Unseen-City Spatial Generalization (4-Fold `GroupKFold`, 64-City Union)

Cities are sampled from `pickup ∪ delivery` (`64` unique cities; `8` unseen cities per fold, removing every touching route from training):

| Experiment | Inlier RMSE ($) | Inlier MAE ($) | Inlier R² | Inlier MAPE |
|---|---:|---:|---:|---:|
| Seen Cities Baseline | $48.62 | $33.68 | 0.99873 | 1.43% |
| Exp A: Unseen Cities (Known Geo Coord Reference) | $53.87 | $37.07 | 0.99843 | 1.57% |
| Exp B1: Unseen Cities (Per-Load Coords Only, No Lookup) | $53.87 | $37.07 | 0.99843 | 1.57% |
| Exp B2: Unseen Cities (Centroid Fallback, Missing Coords) | $71.08 | $52.00 | 0.99721 | 2.36% |

### 4. Residual Breakdown & December 2025 Sensitivity

- **Holdout Fold 4 Slices**: Distance (`0–400 mi` RMSE `$12.92` vs `2200+ mi` `$87.48`, MAPE `1.39–1.48%`); Equipment (`Dry Van` `$45.45`, `Reefer` `$51.69`, `Flatbed` `$55.08`); Month (`2025-09` RMSE `$44.63` / bias `+$3.48` vs `2025-10` `$52.83` / bias `+$24.78`); Pickup Region (`Midwest $37.73`, `South $42.73`, `Northeast $52.14`, `West $67.32`).
- **December `market_index` Comparison**: `data/december_chart_inputs.csv` omits `market_index`. Using unlabeled daily medians observed in December `data/validation.csv` (`mean MI = 0.935`) yields mean predicted rate **`$851.70`** (`$831.34–$878.71`), vs. **`$864.10`** (`$846.14–$889.12`) under strictly training-only DOW fallback (`mean MI = 1.039`; mean daily diff `$12.40`).

## Limitations

- All-row RMSE remains `~$630` on Fold 4 because `~1.41%` of loads contain corrupted targets far outside physical market bounds.
- A linear Stage 1 annual trend introduces modest macro-drift bias over multi-month horizons (`+$3.48` in Sep, `+$24.78` in Oct; `+$14.32` Fold 4 overall), bounded empirically via 90% conformal intervals (`±3.29%`).

## Setup, Tests & Run Instructions

```bash
python -m pip install -r requirements.txt
python -m pytest -v
python -m src.evaluate
python -m src.train_predict
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.generate_report
```
