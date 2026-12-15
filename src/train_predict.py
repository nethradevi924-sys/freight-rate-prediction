from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import (
    build_feature_matrix,
    clean_loads,
    filter_training_inliers,
    fit_reference_stats,
)
from src.model import HybridFreightRateModel


def main() -> None:
    train_raw = pd.read_csv("data/train_test.csv")
    val_raw = pd.read_csv("data/validation.csv")
    template = pd.read_csv("data/validation_predictions_template.csv")
    dec_raw = pd.read_csv("data/december_chart_inputs.csv")

    train_clean = clean_loads(train_raw)
    val_clean = clean_loads(val_raw)
    dec_clean = clean_loads(dec_raw)

    train_inl = filter_training_inliers(train_clean)
    stats = fit_reference_stats(train_inl, extra_coord_df=val_clean)

    X_train = build_feature_matrix(train_inl, stats)
    X_val = build_feature_matrix(val_clean, stats)
    X_dec = build_feature_matrix(dec_clean, stats)

    print(
        f"Training final HybridFreightRateModel on {len(train_inl):,} clean inliers "
        f"(filtered {len(train_clean) - len(train_inl):,} target outliers)...",
        flush=True,
    )
    model = HybridFreightRateModel().fit(X_train, train_inl["rpm"].to_numpy())

    val_preds = np.round(model.predict(X_val), 2)
    val_pred_map = dict(zip(val_raw["load_id"].astype(str), val_preds))

    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(val_pred_map)
    if out_val["predicted_rate"].isna().any():
        raise ValueError("Missing predicted_rate values when aligning to template load_id.")
    out_val.to_csv("validation_predictions.csv", index=False)

    dec_preds = np.round(model.predict(X_dec), 2)
    out_dec = dec_raw.copy()
    out_dec["predicted_rate"] = dec_preds
    out_dec.to_csv("data/december_chart_inputs.csv", index=False)

    summary = {
        "n_train_total": int(len(train_raw)),
        "n_train_inliers": int(len(train_inl)),
        "n_val_predictions": int(len(out_val)),
        "val_pred_min": float(out_val["predicted_rate"].min()),
        "val_pred_median": float(out_val["predicted_rate"].median()),
        "val_pred_mean": float(out_val["predicted_rate"].mean()),
        "val_pred_max": float(out_val["predicted_rate"].max()),
        "dec_pred_min": float(out_dec["predicted_rate"].min()),
        "dec_pred_median": float(out_dec["predicted_rate"].median()),
        "dec_pred_mean": float(out_dec["predicted_rate"].mean()),
        "dec_pred_max": float(out_dec["predicted_rate"].max()),
    }
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    with open("artifacts/prediction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved validation_predictions.csv and updated data/december_chart_inputs.csv", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
