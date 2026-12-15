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
from src.model import (
    DEFAULT_CAT_PARAMS,
    DEFAULT_LGB_PARAMS,
    DEFAULT_XGB_PARAMS,
    HybridFreightRateModel,
)


def _load_tuned_config(metrics_path: Path) -> dict:
    if metrics_path.is_file():
        with open(metrics_path, encoding="utf-8") as f:
            data = json.load(f)
        tuning = data.get("hyperparameter_tuning", {})
        w_dict = data.get("temporal_cv", {}).get("oof_optimized_weights", {})
        weights = (
            float(w_dict.get("lgb", 0.4)),
            float(w_dict.get("xgb", 0.3)),
            float(w_dict.get("cat", 0.3)),
        )
        return {
            "ridge_alpha": float(tuning.get("best_ridge_alpha", 25.0)),
            "lgb_params": tuning.get("best_lgb_params", DEFAULT_LGB_PARAMS),
            "xgb_params": tuning.get("best_xgb_params", DEFAULT_XGB_PARAMS),
            "cat_params": tuning.get("best_cat_params", DEFAULT_CAT_PARAMS),
            "weights": weights,
        }
    return {
        "ridge_alpha": 25.0,
        "lgb_params": DEFAULT_LGB_PARAMS,
        "xgb_params": DEFAULT_XGB_PARAMS,
        "cat_params": DEFAULT_CAT_PARAMS,
        "weights": (0.4, 0.3, 0.3),
    }


def _verify_outputs(
    out_val: pd.DataFrame, template: pd.DataFrame, out_dec: pd.DataFrame
) -> None:
    if list(out_val.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("validation_predictions.csv columns must be load_id,predicted_rate")
    if len(out_val) != len(template) or len(out_val) != 12_000:
        raise ValueError(f"Expected 12,000 validation rows, got {len(out_val)}")
    if not (out_val["load_id"].astype(str) == template["load_id"].astype(str)).all():
        raise ValueError("validation_predictions.csv load_id ordering does not match template.")
    if out_val["predicted_rate"].isna().any() or not np.isfinite(out_val["predicted_rate"]).all():
        raise ValueError("validation_predictions.csv contains NaN or infinite predictions.")
    if (out_val["predicted_rate"] <= 0).any():
        raise ValueError("validation_predictions.csv contains non-positive predictions.")
    if len(out_dec) != 31 or out_dec["predicted_rate"].isna().any() or (out_dec["predicted_rate"] <= 0).any():
        raise ValueError("december_chart_inputs.csv predictions failed validation checks.")


def main() -> None:
    train_raw = pd.read_csv("data/train_test.csv")
    val_raw = pd.read_csv("data/validation.csv")
    template = pd.read_csv("data/validation_predictions_template.csv")
    dec_raw = pd.read_csv("data/december_chart_inputs.csv")

    train_clean = clean_loads(train_raw)
    val_clean = clean_loads(val_raw)
    dec_clean = clean_loads(dec_raw)

    # Fit ReferenceStats strictly on training inliers (zero validation coupling)
    train_inl = filter_training_inliers(train_clean)
    stats = fit_reference_stats(train_inl)

    # For December fixed-lane inputs (which omit market_index), extract observed
    # daily feature-only medians from validation.csv (no targets exist in validation.csv).
    dec_daily_mi = (
        val_clean.groupby(val_clean["date_dt"].dt.strftime("%Y-%m-%d"))["market_index_clean"]
        .median()
        .dropna()
        .to_dict()
    )

    X_train = build_feature_matrix(train_inl, stats)
    X_val = build_feature_matrix(val_clean, stats)
    X_dec = build_feature_matrix(
        dec_clean, stats, daily_market_index_override=dec_daily_mi
    )
    X_dec_train_only_mi = build_feature_matrix(dec_clean, stats)

    cfg = _load_tuned_config(Path("artifacts/evaluation_metrics.json"))
    print(
        f"Training final HybridFreightRateModel on {len(train_inl):,} clean inliers "
        f"(filtered {len(train_clean) - len(train_inl):,} target outliers) with weights={tuple(round(w, 4) for w in cfg['weights'])}...",
        flush=True,
    )
    model = HybridFreightRateModel(**cfg).fit(X_train, train_inl["rpm"].to_numpy())
    model.save(Path("artifacts/hybrid_model.joblib"))

    val_preds = np.round(model.predict(X_val), 2)
    val_pred_map = dict(zip(val_raw["load_id"].astype(str), val_preds))

    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(val_pred_map)

    dec_preds = np.round(model.predict(X_dec), 2)
    dec_preds_dow_only = np.round(model.predict(X_dec_train_only_mi), 2)
    out_dec = dec_raw.copy()
    out_dec["predicted_rate"] = dec_preds

    _verify_outputs(out_val, template, out_dec)

    out_val.to_csv("validation_predictions.csv", index=False)
    out_dec.to_csv("data/december_chart_inputs.csv", index=False)

    summary = {
        "n_train_total": int(len(train_raw)),
        "n_train_inliers": int(len(train_inl)),
        "n_val_predictions": int(len(out_val)),
        "weights": {
            "lgb": float(cfg["weights"][0]),
            "xgb": float(cfg["weights"][1]),
            "cat": float(cfg["weights"][2]),
        },
        "ridge_alpha": float(cfg["ridge_alpha"]),
        "val_pred_min": float(out_val["predicted_rate"].min()),
        "val_pred_median": float(out_val["predicted_rate"].median()),
        "val_pred_mean": float(out_val["predicted_rate"].mean()),
        "val_pred_max": float(out_val["predicted_rate"].max()),
        "dec_pred_min": float(out_dec["predicted_rate"].min()),
        "dec_pred_median": float(out_dec["predicted_rate"].median()),
        "dec_pred_mean": float(out_dec["predicted_rate"].mean()),
        "dec_pred_max": float(out_dec["predicted_rate"].max()),
        "dec_train_only_dow_mi_mean": float(np.mean(dec_preds_dow_only)),
    }
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    with open("artifacts/prediction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved validation_predictions.csv, data/december_chart_inputs.csv, and artifacts/hybrid_model.joblib", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
