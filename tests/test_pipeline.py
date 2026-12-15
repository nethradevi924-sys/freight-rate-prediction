from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    BACKBONE_COLS,
    build_feature_matrix,
    clean_loads,
    filter_training_inliers,
    fit_reference_stats,
)
from src.model import HybridFreightRateModel, optimize_simplex_weights


def _sample_df(n: int = 12, include_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    equip = ["Dry Van", "Flatbed", "Reefer"] * (n // 3)
    df = pd.DataFrame(
        {
            "load_id": [f"TE-{i:06d}" for i in range(1, n + 1)],
            "pickup": ["Lexington", "Dallas", "Atlanta"] * (n // 3),
            "delivery": ["Fort Wayne", "Nashville", "Tampa"] * (n // 3),
            "pickup_lat": [36.99, 31.83, 34.85] * (n // 3),
            "pickup_lon": [-85.00, -94.38, -86.29] * (n // 3),
            "delivery_lat": [41.32, 35.29, 28.00] * (n // 3),
            "delivery_lon": [-85.36, -88.09, -82.45] * (n // 3),
            "distance": rng.uniform(250.0, 1200.0, size=n),
            "equipment": equip,
            "weight": rng.uniform(18000.0, 42000.0, size=n),
            "date": ["2025-05-01"] * (n // 2) + ["2025-06-28"] * (n - n // 2),
            "market_index": rng.uniform(0.9, 1.3, size=n),
            "quote_signal": rng.uniform(1.8, 2.5, size=n),
        }
    )
    if include_target:
        df["posted_rate"] = df["distance"] * rng.uniform(1.9, 2.4, size=n)
    return df


def test_clean_loads_missing_and_negative_values() -> None:
    df = _sample_df(12)
    df.loc[0, "weight"] = -32000.0
    df.loc[1, "weight"] = np.nan
    df.loc[2, "market_index"] = np.nan
    df.loc[3, "equipment"] = np.nan

    cleaned = clean_loads(df)
    assert cleaned.loc[0, "abs_weight"] == 32000.0
    assert cleaned.loc[0, "weight_was_negative"] == 1.0
    assert cleaned.loc[1, "weight_missing"] == 1.0
    assert cleaned.loc[2, "market_index_missing"] == 1.0
    assert cleaned.loc[3, "equipment_missing"] == 1.0
    assert pd.notna(cleaned.loc[2, "market_index_clean"])

    stats = fit_reference_stats(cleaned)
    X = build_feature_matrix(cleaned, stats)
    assert np.isfinite(X.to_numpy(dtype=float)).all()


def test_invalid_distances_and_unknown_equipment() -> None:
    df = _sample_df(6)
    for bad_val in (0.0, -50.0, np.nan, np.inf):
        bad_dist = df.copy()
        bad_dist.loc[0, "distance"] = bad_val
        with pytest.raises(ValueError, match="distance"):
            clean_loads(bad_dist)

    bad_equip = df.copy()
    bad_equip.loc[0, "equipment"] = "Tanker"
    with pytest.raises(ValueError, match="Unsupported equipment"):
        clean_loads(bad_equip)

    # Explicit fallback option maps unknown equipment to training mode safely
    cleaned_fb = clean_loads(bad_equip, allow_unknown_equipment=True)
    assert cleaned_fb.loc[0, "equipment_unknown"] == 1.0
    stats = fit_reference_stats(clean_loads(df))
    X_fb = build_feature_matrix(cleaned_fb, stats)
    assert np.isfinite(X_fb.to_numpy(dtype=float)).all()


def test_infinite_feature_inputs_rejected() -> None:
    df = _sample_df(6)
    for col in ("weight", "market_index", "pickup_lat", "delivery_lon"):
        bad = df.copy()
        bad.loc[0, col] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            clean_loads(bad)


def test_missing_and_unknown_city_coordinates_fallback() -> None:
    train = clean_loads(_sample_df(12))
    stats = fit_reference_stats(train)

    test_row = pd.DataFrame(
        {
            "pickup": ["UnknownCityA"],
            "delivery": ["Lexington"],
            "pickup_lat": [np.nan],
            "pickup_lon": [np.nan],
            "delivery_lat": [np.nan],
            "delivery_lon": [np.nan],
            "distance": [400.0],
            "equipment": ["Dry Van"],
            "weight": [30000.0],
            "date": ["2025-11-15"],
            "market_index": [0.95],
        }
    )
    X = build_feature_matrix(clean_loads(test_row), stats)
    assert X["coords_missing"].iloc[0] == 1.0
    assert np.isclose(X["pickup_lat"].iloc[0], stats.center_lat)
    assert np.isclose(X["pickup_lon"].iloc[0], stats.center_lon)
    assert np.isclose(X["delivery_lat"].iloc[0], stats.city_coords["Lexington"][0])
    assert np.isfinite(X.to_numpy(dtype=float)).all()


def test_single_row_inference_uses_training_reference_without_leakage() -> None:
    train = clean_loads(_sample_df(18))
    stats = fit_reference_stats(train)

    single = _sample_df(3, include_target=False).iloc[[0]].copy()
    single["market_index"] = np.nan
    single["weight"] = np.nan
    single_clean = clean_loads(single)

    assert pd.isna(single_clean["market_index_clean"].iloc[0])
    X_single = build_feature_matrix(single_clean, stats)
    assert not X_single.isna().any().any()
    assert np.isclose(X_single["abs_weight"].iloc[0], stats.weight_median)
    assert "quote_signal" not in X_single.columns


def test_year_boundary_trend_and_simplified_december_enrichment() -> None:
    train = clean_loads(_sample_df(18))
    stats = fit_reference_stats(train)

    dec_like = pd.DataFrame(
        {
            "pickup": ["Lexington", "Lexington"],
            "delivery": ["Fort Wayne", "Fort Wayne"],
            "distance": [360.0, 360.0],
            "equipment": ["Dry Van", "Dry Van"],
            "weight": [32000.0, 32000.0],
            "date": ["2025-12-31", "2026-01-01"],
        }
    )
    X = build_feature_matrix(
        clean_loads(dec_like),
        stats,
        daily_market_index_override={"2025-12-31": 0.95, "2026-01-01": 0.96},
    )
    assert np.isfinite(X.to_numpy(dtype=float)).all()
    assert X["t_year"].iloc[1] > X["t_year"].iloc[0]
    assert np.isclose(X["market_index"].iloc[0], 0.95)
    assert all(col in X.columns for col in BACKBONE_COLS)


def test_filter_training_inliers_excludes_extreme_spikes() -> None:
    df = _sample_df(12)
    df.loc[0, "posted_rate"] = df.loc[0, "distance"] * 0.4
    df.loc[1, "posted_rate"] = df.loc[1, "distance"] * 9.5
    cleaned = clean_loads(df)
    inliers = filter_training_inliers(cleaned)
    assert len(inliers) == 10
    assert (inliers["rpm"] >= 1.3).all() and (inliers["rpm"] <= 3.7).all()


def test_hybrid_model_reproducibility_serialization_shap_and_weights(tmp_path: Path) -> None:
    df = clean_loads(_sample_df(60))
    stats = fit_reference_stats(df)
    X = build_feature_matrix(df, stats)

    m1 = HybridFreightRateModel(
        lgb_params={"n_estimators": 20},
        xgb_params={"n_estimators": 20},
        cat_params={"iterations": 20},
        random_state=42,
    ).fit(X, df["rpm"].to_numpy())

    m2 = HybridFreightRateModel(
        lgb_params={"n_estimators": 20},
        xgb_params={"n_estimators": 20},
        cat_params={"iterations": 20},
        random_state=42,
    ).fit(X, df["rpm"].to_numpy())

    preds1 = m1.predict_components(X)
    preds2 = m2.predict_components(X)
    assert np.allclose(preds1["ensemble"], preds2["ensemble"])
    assert set(preds1) == {"ridge", "lgb", "xgb", "cat", "ensemble"}
    for arr in preds1.values():
        assert np.isfinite(arr).all() and (arr > 0).all()

    shap_df = m1.compute_tree_shap(X.iloc[:10])
    assert shap_df.shape == (10, len(m1.gbdt_cols_))
    assert np.isfinite(shap_df.to_numpy()).all()

    model_path = tmp_path / "model.joblib"
    m1.save(model_path)
    loaded = HybridFreightRateModel.load(model_path)
    assert np.allclose(loaded.predict(X.iloc[:5]), preds1["ensemble"][:5])

    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    p1 = y_true + np.array([1.0, -1.0, 1.0, -1.0])
    p2 = y_true + np.array([15.0, 15.0, -15.0, -15.0])
    p3 = y_true + np.array([20.0, -20.0, 20.0, -20.0])
    w = optimize_simplex_weights([p1, p2, p3], y_true)
    assert np.isclose(sum(w), 1.0)
    assert w[0] > 0.8


def test_prediction_csv_formatting_and_validation_id_alignment() -> None:
    pred_path = Path("validation_predictions.csv")
    tpl_path = Path("data/validation_predictions_template.csv")
    dec_path = Path("data/december_chart_inputs.csv")
    if not (pred_path.exists() and tpl_path.exists() and dec_path.exists()):
        pytest.skip("Submission files not generated yet.")

    preds = pd.read_csv(pred_path)
    tpl = pd.read_csv(tpl_path)
    assert list(preds.columns) == ["load_id", "predicted_rate"]
    assert len(preds) == 12_000
    assert (preds["load_id"].astype(str) == tpl["load_id"].astype(str)).all()
    assert not preds["load_id"].duplicated().any()
    assert preds["predicted_rate"].notna().all()
    assert np.isfinite(preds["predicted_rate"]).all()
    assert (preds["predicted_rate"] > 0).all()

    dec = pd.read_csv(dec_path)
    assert list(dec.columns) == [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]
    assert len(dec) == 31
    assert dec["predicted_rate"].notna().all() and (dec["predicted_rate"] > 0).all()
