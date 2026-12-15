from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from src.features import (
    BACKBONE_COLS,
    build_feature_matrix,
    clean_loads,
    filter_training_inliers,
    fit_reference_stats,
)
from src.model import HybridFreightRateModel, optimize_simplex_weights


TEMPORAL_FOLDS = [
    (lambda dt: dt.dt.month <= 2, lambda dt: dt.dt.month.isin([3, 4]), "Fold 1 (Jan-Feb -> Mar-Apr)"),
    (lambda dt: dt.dt.month <= 4, lambda dt: dt.dt.month.isin([5, 6]), "Fold 2 (Jan-Apr -> May-Jun)"),
    (lambda dt: dt.dt.month <= 6, lambda dt: dt.dt.month.isin([7, 8]), "Fold 3 (Jan-Jun -> Jul-Aug)"),
    (lambda dt: dt.dt.month <= 8, lambda dt: dt.dt.month.isin([9, 10]), "Fold 4 (Jan-Aug -> Sep-Oct)"),
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100.0)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": mape,
        "bias": float(np.mean(y_true - y_pred)),
    }


def assign_us_region(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Assign US geographic region from coordinates for residual diagnostics."""
    conds = [
        lon <= -104.0,
        (lat >= 37.5) & (lon >= -80.5),
        (lat >= 36.5) & (lon < -80.5) & (lon > -104.0),
    ]
    choices = ["West", "Northeast", "Midwest"]
    return pd.Series(np.select(conds, choices, default="South"), index=lat.index)


def investigate_outliers(df: pd.DataFrame) -> dict:
    """Analyze all 677 excluded rows, test [1.3, 3.7] stability across all 4 folds,
    and compare outlier strategies across all 4 chronological folds.
    """
    low = df[df["rpm"] < 1.3]
    high = df[df["rpm"] > 3.7]
    inl = df[(df["rpm"] >= 1.3) & (df["rpm"] <= 3.7)]
    excluded = df[(df["rpm"] < 1.3) | (df["rpm"] > 3.7)].copy()
    excluded["route"] = excluded["pickup"].astype(str) + "->" + excluded["delivery"].astype(str)

    # Stability of [1.3, 3.7] gap across all 4 chronological folds
    fold_stability = []
    strategy_folds: dict[str, dict[str, list[dict[str, float]]]] = {
        k: {"all": [], "inliers": []}
        for k in ["all_rows_l2", "all_rows_huber", "all_rows_l1", "winsorized_rpm", "inlier_filtered"]
    }

    for idx, (tr_fn, va_fn, label) in enumerate(TEMPORAL_FOLDS):
        tr_raw = df[tr_fn(df["date_dt"])].copy()
        va_raw = df[va_fn(df["date_dt"])].copy()

        tr_inl = filter_training_inliers(tr_raw)
        tr_low = tr_raw[tr_raw["rpm"] < 1.3]
        tr_high = tr_raw[tr_raw["rpm"] > 3.7]
        fold_stability.append(
            {
                "fold": label,
                "n_train": int(len(tr_raw)),
                "n_excluded": int(len(tr_low) + len(tr_high)),
                "excluded_pct": float((len(tr_low) + len(tr_high)) / len(tr_raw) * 100.0),
                "inlier_rpm_min": float(tr_inl["rpm"].min()),
                "inlier_rpm_max": float(tr_inl["rpm"].max()),
                "low_outlier_rpm_max": float(tr_low["rpm"].max()),
                "high_outlier_rpm_min": float(tr_high["rpm"].min()),
            }
        )

        va_inl_mask = (va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)
        y_all = va_raw["posted_rate"].to_numpy()
        y_inl = va_raw.loc[va_inl_mask, "posted_rate"].to_numpy()

        def fit_predict_strat(tr_df: pd.DataFrame, target_rpm: np.ndarray, objective: str = "regression", alpha: float = 0.05) -> np.ndarray:
            st = fit_reference_stats(tr_df)
            Xtr = build_feature_matrix(tr_df, st)
            Xva = build_feature_matrix(va_raw, st)
            gbdt_cols = [c for c in Xtr.columns if c != "t_year"]
            mu = Xtr[BACKBONE_COLS].mean()
            sd = Xtr[BACKBONE_COLS].std().replace(0.0, 1.0)
            y_log = np.log(target_rpm)
            r = Ridge(alpha=25.0).fit((Xtr[BACKBONE_COLS] - mu) / sd, y_log)
            b_tr = r.predict((Xtr[BACKBONE_COLS] - mu) / sd)
            b_va = r.predict((Xva[BACKBONE_COLS] - mu) / sd)
            kw = {"huber_alpha": alpha} if objective == "huber" else {}
            m = lgb.LGBMRegressor(
                objective=objective,
                n_estimators=600,
                learning_rate=0.035,
                num_leaves=63,
                min_child_samples=25,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
                **kw,
            )
            m.fit(Xtr[gbdt_cols], y_log - b_tr)
            return np.exp(b_va + m.predict(Xva[gbdt_cols])) * Xva["distance"].to_numpy()

        strat_preds = {
            "all_rows_l2": fit_predict_strat(tr_raw, tr_raw["rpm"].to_numpy(), objective="regression"),
            "all_rows_huber": fit_predict_strat(tr_raw, tr_raw["rpm"].to_numpy(), objective="huber", alpha=0.05),
            "all_rows_l1": fit_predict_strat(tr_raw, tr_raw["rpm"].to_numpy(), objective="regression_l1"),
            "winsorized_rpm": fit_predict_strat(tr_raw, np.clip(tr_raw["rpm"].to_numpy(), 1.3, 3.7), objective="regression"),
            "inlier_filtered": fit_predict_strat(tr_inl, tr_inl["rpm"].to_numpy(), objective="regression"),
        }
        for sname, preds in strat_preds.items():
            strategy_folds[sname]["all"].append(compute_metrics(y_all, preds))
            strategy_folds[sname]["inliers"].append(compute_metrics(y_inl, preds[va_inl_mask]))

    def avg_strat(lst: list[dict[str, float]]) -> dict[str, float]:
        return {k: float(np.mean([d[k] for d in lst])) for k in ["rmse", "mae", "r2", "mape_pct", "bias"]}

    strat_summary = {
        sname: {
            "dev_folds_1_to_3": {
                "all": avg_strat(sdata["all"][:3]),
                "inliers": avg_strat(sdata["inliers"][:3]),
            },
            "holdout_fold_4": {
                "all": sdata["all"][3],
                "inliers": sdata["inliers"][3],
            },
        }
        for sname, sdata in strategy_folds.items()
    }

    clean_months = df[df["date_dt"].dt.month.isin([1, 2, 3, 6, 9])].copy()
    cm_inl = clean_months[(clean_months["rpm"] >= 1.3) & (clean_months["rpm"] <= 3.7)]
    cm_out = clean_months[(clean_months["rpm"] < 1.3) | (clean_months["rpm"] > 3.7)]
    oracle_all = compute_metrics(
        clean_months["posted_rate"].to_numpy(),
        (clean_months["quote_signal"] * clean_months["distance"]).to_numpy(),
    )
    oracle_inl = compute_metrics(
        cm_inl["posted_rate"].to_numpy(),
        (cm_inl["quote_signal"] * cm_inl["distance"]).to_numpy(),
    )

    equip_breakdown = {
        eq: int(cnt) for eq, cnt in excluded["equipment"].value_counts().items()
    }
    top_routes = [
        {"route": str(r), "count": int(c)}
        for r, c in excluded["route"].value_counts().head(10).items()
    ]

    return {
        "counts": {
            "total_train": int(len(df)),
            "inliers": int(len(inl)),
            "low_outliers": int(len(low)),
            "high_outliers": int(len(high)),
            "total_excluded": int(len(excluded)),
            "excluded_pct": float(len(excluded) / len(df) * 100.0),
            "inlier_rpm_min": float(inl["rpm"].min()),
            "inlier_rpm_max": float(inl["rpm"].max()),
            "low_outlier_rpm_max": float(low["rpm"].max()),
            "high_outlier_rpm_min": float(high["rpm"].min()),
            "clean_month_inliers_max_q_diff": float((cm_inl["rpm"] - cm_inl["quote_signal"]).abs().max()),
            "clean_month_outliers_min_q_diff": float((cm_out["rpm"] - cm_out["quote_signal"]).abs().min()),
            "excluded_by_equipment": equip_breakdown,
            "excluded_distance_median": float(excluded["distance"].median()),
            "inlier_distance_median": float(inl["distance"].median()),
            "excluded_weight_median": float(excluded["abs_weight"].median()),
            "inlier_weight_median": float(inl["abs_weight"].median()),
            "top_excluded_routes": top_routes,
        },
        "threshold_stability_across_folds": fold_stability,
        "clean_month_oracle_bound": {"all": oracle_all, "inliers": oracle_inl},
        "strategy_comparison_4fold": strat_summary,
    }


def tune_hyperparameters(df: pd.DataFrame) -> dict:
    """Tune Ridge alpha and GBDT hyperparameters using Development Folds 1-3 ONLY."""
    tuning_folds = TEMPORAL_FOLDS[:3]
    fold_cache = []
    for tr_fn, va_fn, _ in tuning_folds:
        tr_inl = filter_training_inliers(df[tr_fn(df["date_dt"])])
        va_raw = df[va_fn(df["date_dt"])].copy()
        va_inl = va_raw.loc[(va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)].copy()
        st = fit_reference_stats(tr_inl)
        X_tr = build_feature_matrix(tr_inl, st)
        X_va = build_feature_matrix(va_inl, st)
        fold_cache.append((X_tr, tr_inl["rpm"].to_numpy(), X_va, va_inl["posted_rate"].to_numpy()))

    best_alpha, best_ridge_rmse = 10.0, float("inf")
    ridge_trials = []
    for alpha in [1.0, 5.0, 10.0, 25.0, 50.0]:
        rmses = []
        for X_tr, rpm_tr, X_va, y_va in fold_cache:
            mu = X_tr[BACKBONE_COLS].mean()
            sd = X_tr[BACKBONE_COLS].std().replace(0.0, 1.0)
            r = Ridge(alpha=alpha).fit((X_tr[BACKBONE_COLS] - mu) / sd, np.log(rpm_tr))
            p = np.exp(r.predict((X_va[BACKBONE_COLS] - mu) / sd)) * X_va["distance"].to_numpy()
            rmses.append(root_mean_squared_error(y_va, p))
        mean_rmse = float(np.mean(rmses))
        ridge_trials.append({"alpha": alpha, "dev_inlier_rmse": mean_rmse})
        if mean_rmse < best_ridge_rmse:
            best_ridge_rmse = mean_rmse
            best_alpha = alpha

    res_cache = []
    gbdt_cols = [c for c in fold_cache[0][0].columns if c != "t_year"]
    for X_tr, rpm_tr, X_va, y_va in fold_cache:
        mu = X_tr[BACKBONE_COLS].mean()
        sd = X_tr[BACKBONE_COLS].std().replace(0.0, 1.0)
        y_log = np.log(rpm_tr)
        r = Ridge(alpha=best_alpha).fit((X_tr[BACKBONE_COLS] - mu) / sd, y_log)
        res_tr = y_log - r.predict((X_tr[BACKBONE_COLS] - mu) / sd)
        b_va = r.predict((X_va[BACKBONE_COLS] - mu) / sd)
        res_cache.append((X_tr[gbdt_cols], res_tr, X_va[gbdt_cols], b_va, X_va["distance"].to_numpy(), y_va))

    def eval_gbdt(candidates: list[dict], builder) -> tuple[dict, list[dict]]:
        best_cfg, best_score = candidates[0], float("inf")
        trials = []
        for cfg in candidates:
            rmses = []
            for Xtr_g, r_tr, Xva_g, b_va, dist_va, y_va in res_cache:
                m = builder(cfg)
                m.fit(Xtr_g, r_tr)
                p = np.exp(b_va + m.predict(Xva_g)) * dist_va
                rmses.append(root_mean_squared_error(y_va, p))
            score = float(np.mean(rmses))
            trials.append({**cfg, "dev_inlier_rmse": score})
            if score < best_score:
                best_score = score
                best_cfg = cfg
        return best_cfg, trials

    best_lgb, lgb_trials = eval_gbdt(
        [
            {"n_estimators": 600, "learning_rate": 0.035, "num_leaves": 31, "min_child_samples": 25, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"n_estimators": 700, "learning_rate": 0.035, "num_leaves": 63, "min_child_samples": 25, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"n_estimators": 900, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 35, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_alpha": 0.2, "reg_lambda": 2.0},
        ],
        lambda c: lgb.LGBMRegressor(**c, random_state=42, n_jobs=-1, verbose=-1),
    )
    best_xgb, xgb_trials = eval_gbdt(
        [
            {"n_estimators": 700, "learning_rate": 0.035, "max_depth": 5, "min_child_weight": 10, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"n_estimators": 700, "learning_rate": 0.035, "max_depth": 6, "min_child_weight": 10, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"n_estimators": 900, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 15, "subsample": 0.85, "colsample_bytree": 0.8, "reg_alpha": 0.2, "reg_lambda": 2.0},
        ],
        lambda c: xgb.XGBRegressor(**c, random_state=42, n_jobs=-1, tree_method="hist"),
    )
    best_cat, cat_trials = eval_gbdt(
        [
            {"iterations": 900, "learning_rate": 0.045, "depth": 6, "l2_leaf_reg": 3.0},
            {"iterations": 1100, "learning_rate": 0.04, "depth": 6, "l2_leaf_reg": 5.0},
            {"iterations": 900, "learning_rate": 0.04, "depth": 7, "l2_leaf_reg": 4.0},
        ],
        lambda c: CatBoostRegressor(**c, random_seed=42, thread_count=-1, allow_writing_files=False, verbose=0),
    )

    return {
        "best_ridge_alpha": best_alpha,
        "best_lgb_params": best_lgb,
        "best_xgb_params": best_xgb,
        "best_cat_params": best_cat,
        "trials": {"ridge": ridge_trials, "lgb": lgb_trials, "xgb": xgb_trials, "cat": cat_trials},
    }


def _add_causal_route_features(tr_inl: pd.DataFrame, va_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal (date < t) route historical rate & count features."""
    tr = tr_inl.copy()
    va = va_df.copy()
    tr["route"] = tr["pickup"].astype(str) + "->" + tr["delivery"].astype(str)
    va["route"] = va["pickup"].astype(str) + "->" + va["delivery"].astype(str)
    tr["log_rpm"] = np.log(tr["rpm"].to_numpy())

    daily_g = tr.groupby("date_dt")["log_rpm"].agg(["sum", "count"]).sort_index()
    daily_g["cum_sum"] = daily_g["sum"].cumsum() - daily_g["sum"]
    daily_g["cum_cnt"] = daily_g["count"].cumsum() - daily_g["count"]
    global_mean_all = float(tr["log_rpm"].mean())
    daily_g["prior_global_mean"] = np.where(
        daily_g["cum_cnt"] > 0, daily_g["cum_sum"] / daily_g["cum_cnt"], global_mean_all
    )
    prior_g_map = daily_g["prior_global_mean"].to_dict()

    r_day = tr.groupby(["route", "date_dt"])["log_rpm"].agg(["sum", "count"]).sort_index()
    r_day["prior_sum"] = r_day.groupby(level=0)["sum"].cumsum() - r_day["sum"]
    r_day["prior_cnt"] = r_day.groupby(level=0)["count"].cumsum() - r_day["count"]

    tr_idx = pd.MultiIndex.from_arrays([tr["route"], tr["date_dt"]])
    tr_prior_sum = r_day["prior_sum"].reindex(tr_idx).fillna(0.0).to_numpy()
    tr_prior_cnt = r_day["prior_cnt"].reindex(tr_idx).fillna(0.0).to_numpy()
    tr_prior_g = tr["date_dt"].map(prior_g_map).fillna(global_mean_all).to_numpy()

    r_full = tr.groupby("route")["log_rpm"].agg(["sum", "count"])
    va_prior_sum = va["route"].map(r_full["sum"]).fillna(0.0).to_numpy()
    va_prior_cnt = va["route"].map(r_full["count"]).fillna(0.0).to_numpy()

    m_smooth = 10.0
    tr_route_mean = (tr_prior_sum + m_smooth * tr_prior_g) / (tr_prior_cnt + m_smooth)
    va_route_mean = (va_prior_sum + m_smooth * global_mean_all) / (va_prior_cnt + m_smooth)

    for side in ("pickup", "delivery"):
        s_day = tr.groupby([side, "date_dt"])["log_rpm"].count().sort_index()
        s_prior = s_day.groupby(level=0).cumsum() - s_day
        s_idx = pd.MultiIndex.from_arrays([tr[side], tr["date_dt"]])
        tr[f"prior_{side}_cnt"] = np.log1p(s_prior.reindex(s_idx).fillna(0.0).to_numpy())
        s_full = tr.groupby(side)["log_rpm"].count()
        va[f"prior_{side}_cnt"] = np.log1p(va[side].map(s_full).fillna(0.0).to_numpy())

    tr["prior_route_cnt"] = np.log1p(tr_prior_cnt)
    va["prior_route_cnt"] = np.log1p(va_prior_cnt)
    tr["prior_route_mean_log_rpm"] = tr_route_mean - tr_prior_g
    va["prior_route_mean_log_rpm"] = va_route_mean - global_mean_all

    cols = ["prior_route_cnt", "prior_route_mean_log_rpm", "prior_pickup_cnt", "prior_delivery_cnt"]
    return tr[cols], va[cols]


def run_causal_route_ablation(df: pd.DataFrame, tuned: dict, weights: tuple[float, float, float]) -> dict:
    """Test whether strictly causal (date < t) route statistics improve Dev CV and Holdout."""
    out = {}
    for use_route, key in [(False, "without_causal_route_stats"), (True, "with_causal_route_stats")]:
        dev_inls, f4_inl = [], {}
        for idx, (tr_fn, va_fn, _) in enumerate(TEMPORAL_FOLDS):
            tr_inl = filter_training_inliers(df[tr_fn(df["date_dt"])])
            va_raw = df[va_fn(df["date_dt"])].copy()
            st = fit_reference_stats(tr_inl)
            X_tr = build_feature_matrix(tr_inl, st)
            X_va = build_feature_matrix(va_raw, st)
            if use_route:
                r_tr, r_va = _add_causal_route_features(tr_inl, va_raw)
                X_tr = pd.concat([X_tr, r_tr], axis=1)
                X_va = pd.concat([X_va, r_va], axis=1)
            m = HybridFreightRateModel(
                ridge_alpha=tuned["best_ridge_alpha"],
                weights=weights,
                lgb_params=tuned["best_lgb_params"],
                xgb_params=tuned["best_xgb_params"],
                cat_params=tuned["best_cat_params"],
            ).fit(X_tr, tr_inl["rpm"].to_numpy())
            preds = m.predict(X_va)
            va_inl = (va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)
            met = compute_metrics(va_raw.loc[va_inl, "posted_rate"].to_numpy(), preds[va_inl])
            if idx < 3:
                dev_inls.append(met)
            else:
                f4_inl = met
        out[key] = {
            "dev_folds_1_to_3_inliers": {
                k: float(np.mean([d[k] for d in dev_inls])) for k in ["rmse", "mae", "r2", "mape_pct", "bias"]
            },
            "holdout_fold_4_inliers": f4_inl,
        }
    return out


def run_temporal_cv(df: pd.DataFrame, tuned: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run Folds 1-3 Development CV + OOF weight optimization, then evaluate on
    untouched Fold 4 Holdout, comparing OOF-optimized vs. fixed 40/30/30 weights.
    """
    model_names = ["ridge", "lgb", "xgb", "cat", "ensemble_40_30_30", "ensemble_oof"]
    per_fold = []
    fold_cache = []
    oof_comp_preds = {"lgb": [], "xgb": [], "cat": []}
    oof_y_inl = []
    oof_ens_preds = []
    f4_eval_df = None
    f4_model = None
    f4_X_va = None

    for idx, (tr_fn, va_fn, label) in enumerate(TEMPORAL_FOLDS):
        print(f"Evaluating {label}...", flush=True)
        tr_inl = filter_training_inliers(df[tr_fn(df["date_dt"])])
        va_raw = df[va_fn(df["date_dt"])].copy()
        stats = fit_reference_stats(tr_inl)

        X_tr = build_feature_matrix(tr_inl, stats)
        X_va = build_feature_matrix(va_raw, stats)

        model = HybridFreightRateModel(
            ridge_alpha=tuned["best_ridge_alpha"],
            weights=(0.4, 0.3, 0.3),
            lgb_params=tuned["best_lgb_params"],
            xgb_params=tuned["best_xgb_params"],
            cat_params=tuned["best_cat_params"],
        ).fit(X_tr, tr_inl["rpm"].to_numpy())
        preds_dict = model.predict_components(X_va)
        preds_dict["ensemble_40_30_30"] = preds_dict.pop("ensemble")

        va_inl_mask = (va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)
        if idx < 3:
            oof_y_inl.append(va_raw.loc[va_inl_mask, "posted_rate"].to_numpy())
            for k in ["lgb", "xgb", "cat"]:
                oof_comp_preds[k].append(preds_dict[k][va_inl_mask])

        fold_cache.append((label, tr_inl, va_raw, va_inl_mask, preds_dict, model, X_va))

    # Optimize simplex weights strictly on Development Folds 1-3 OOF predictions
    oof_y_arr = np.concatenate(oof_y_inl)
    w_opt = optimize_simplex_weights(
        [np.concatenate(oof_comp_preds[k]) for k in ["lgb", "xgb", "cat"]],
        oof_y_arr,
    )
    w_tuple = (float(w_opt[0]), float(w_opt[1]), float(w_opt[2]))
    print(f"OOF-optimized weights (Folds 1-3): LGB={w_tuple[0]:.4f}, XGB={w_tuple[1]:.4f}, CAT={w_tuple[2]:.4f}", flush=True)

    for idx, (label, tr_inl, va_raw, va_inl_mask, preds_dict, model, X_va) in enumerate(fold_cache):
        model.weights = w_tuple
        base = model.ridge_.predict((X_va[BACKBONE_COLS] - model.mu_) / model.sd_)
        X_gbdt = X_va[model.gbdt_cols_]
        p_ens_log = (
            w_tuple[0] * model.lgb_model_.predict(X_gbdt)
            + w_tuple[1] * model.xgb_model_.predict(X_gbdt)
            + w_tuple[2] * model.cat_model_.predict(X_gbdt)
        )
        preds_dict["ensemble_oof"] = np.exp(base + p_ens_log) * X_va["distance"].to_numpy()

        if idx < 3:
            oof_ens_preds.append(preds_dict["ensemble_oof"][va_inl_mask])

        y_all = va_raw["posted_rate"].to_numpy()
        y_inl = va_raw.loc[va_inl_mask, "posted_rate"].to_numpy()
        fold_res = {
            "fold": label,
            "split_role": "development" if idx < 3 else "final_holdout",
            "n_train_inliers": int(len(tr_inl)),
            "n_val": int(len(va_raw)),
            "n_val_inliers": int(va_inl_mask.sum()),
            "models": {},
        }
        for mname in model_names:
            p = preds_dict[mname]
            fold_res["models"][mname] = {
                "all": compute_metrics(y_all, p),
                "inliers": compute_metrics(y_inl, p[va_inl_mask]),
            }
        per_fold.append(fold_res)

        if idx == 3:
            f4_eval_df = va_raw.copy()
            for mname in model_names:
                f4_eval_df[f"pred_{mname}"] = preds_dict[mname]
            f4_model = model
            f4_X_va = X_va

    # Split-conformal 90% prediction uncertainty intervals calibrated on Folds 1-3 OOF
    oof_ens_arr = np.concatenate(oof_ens_preds)
    norm_res_oof = np.abs(oof_y_arr - oof_ens_arr) / np.maximum(oof_ens_arr, 1e-6)
    q_90 = float(np.quantile(norm_res_oof, 0.90))

    f4_inl_mask = (f4_eval_df["rpm"] >= 1.3) & (f4_eval_df["rpm"] <= 3.7)
    p4_inl = f4_eval_df.loc[f4_inl_mask, "pred_ensemble_oof"].to_numpy()
    y4_inl = f4_eval_df.loc[f4_inl_mask, "posted_rate"].to_numpy()
    lo_inl = p4_inl * (1.0 - q_90)
    hi_inl = p4_inl * (1.0 + q_90)
    cov_inl = float(np.mean((y4_inl >= lo_inl) & (y4_inl <= hi_inl)))

    p4_all = f4_eval_df["pred_ensemble_oof"].to_numpy()
    y4_all = f4_eval_df["posted_rate"].to_numpy()
    cov_all = float(np.mean((y4_all >= p4_all * (1.0 - q_90)) & (y4_all <= p4_all * (1.0 + q_90))))

    conformal_summary = {
        "target_coverage": 0.90,
        "calibrated_relative_halfwidth_q90": q_90,
        "holdout_fold4_inlier_coverage": cov_inl,
        "holdout_fold4_all_row_coverage": cov_all,
        "holdout_fold4_mean_interval_width": float(np.mean(hi_inl - lo_inl)),
    }

    # Detailed Fold 4 residual analysis by distance, equipment, month, and US region
    f4_inl_df = f4_eval_df.loc[f4_inl_mask].copy()
    f4_inl_df["region"] = assign_us_region(f4_inl_df["pickup_lat"], f4_inl_df["pickup_lon"])
    f4_inl_df["dist_bucket"] = pd.cut(
        f4_inl_df["distance"],
        bins=[0, 400, 800, 1400, 2200, 5000],
        labels=["0-400 mi", "400-800 mi", "800-1400 mi", "1400-2200 mi", "2200+ mi"],
    )
    f4_inl_df["month"] = f4_inl_df["date_dt"].dt.strftime("%Y-%m")

    def group_residual_table(group_col: str) -> dict[str, dict[str, float]]:
        out_tbl = {}
        for gval, sub in f4_inl_df.groupby(group_col, observed=False):
            out_tbl[str(gval)] = {
                "count": int(len(sub)),
                **compute_metrics(sub["posted_rate"].to_numpy(), sub["pred_ensemble_oof"].to_numpy()),
            }
        return out_tbl

    residual_breakdown = {
        "by_distance_bucket": group_residual_table("dist_bucket"),
        "by_equipment": group_residual_table("equipment"),
        "by_month": group_residual_table("month"),
        "by_pickup_region": group_residual_table("region"),
    }

    def avg_folds(subset_folds: list[dict]) -> dict:
        return {
            mname: {
                scope: {
                    metric: float(np.mean([f["models"][mname][scope][metric] for f in subset_folds]))
                    for metric in ["rmse", "mae", "r2", "mape_pct", "bias"]
                }
                for scope in ["all", "inliers"]
            }
            for mname in model_names
        }

    # Exact TreeSHAP on 2,000 Fold 4 inlier rows
    f4_inl_idx = f4_eval_df.index[f4_inl_mask]
    sample_idx = f4_inl_idx[:2000] if len(f4_inl_idx) > 2000 else f4_inl_idx
    shap_df = f4_model.compute_tree_shap(f4_X_va.loc[sample_idx])
    mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)

    return (
        {
            "oof_optimized_weights": {"lgb": w_tuple[0], "xgb": w_tuple[1], "cat": w_tuple[2]},
            "per_fold": per_fold,
            "development_cv_folds_1_to_3": avg_folds(per_fold[:3]),
            "final_holdout_fold_4": per_fold[3]["models"],
            "comparison_3fold_matching_initial_baseline": avg_folds(per_fold[1:]),
            "conformal_uncertainty_90pct": conformal_summary,
            "holdout_fold4_residual_breakdown": residual_breakdown,
            "shap_top_features": [
                {"feature": feat, "mean_abs_shap_log_rpm": float(val)}
                for feat, val in mean_abs_shap.items()
            ][:20],
            "ridge_standardized_coefs": {
                col: float(coef) for col, coef in zip(BACKBONE_COLS, f4_model.ridge_.coef_)
            },
        },
        f4_eval_df,
        shap_df,
    )


def run_unseen_city_cv(df: pd.DataFrame, tuned: dict, weights: tuple[float, float, float]) -> dict:
    """Two unseen-city experiments sampling held-out cities from union(pickup, delivery):
    1. Exp A (Known coordinate reference): unseen cities absent from training loads,
       with city_coords reference populated (simulating known geographic locations
       even when load-level coordinates are omitted).
    2. Exp B (No coordinate reference): unseen cities absent from both training loads
       and stats.city_coords — evaluated using (B1) per-load coordinates supplied with
       each load (matching validation.csv) and (B2) masked coordinates centroid fallback.
    """
    tr_base = filter_training_inliers(df[df["date_dt"].dt.month <= 8])
    va_base = df[df["date_dt"].dt.month >= 9].copy()

    all_cities = sorted(set(tr_base["pickup"]).union(set(tr_base["delivery"])))
    rng = np.random.default_rng(42)
    cities_arr = np.array(all_cities)
    rng.shuffle(cities_arr)
    city_groups = [sorted(cities_arr[i * 8 : (i + 1) * 8].tolist()) for i in range(4)]

    # Known coordinates lookup for Exp A (legitimate geographic location reference)
    full_coords = fit_reference_stats(df[df["date_dt"].dt.month <= 8]).city_coords

    fold_results = []
    for i, held in enumerate(city_groups, start=1):
        print(f"Unseen-city GroupFold {i}/4 (union of pickup & delivery)...", flush=True)
        tr_sub = tr_base[~(tr_base["pickup"].isin(held) | tr_base["delivery"].isin(held))].copy()
        st_no_ref = fit_reference_stats(tr_sub)
        st_with_ref = replace(st_no_ref, city_coords={**st_no_ref.city_coords, **{c: full_coords[c] for c in held}})

        X_tr = build_feature_matrix(tr_sub, st_no_ref)
        m = HybridFreightRateModel(
            ridge_alpha=tuned["best_ridge_alpha"],
            weights=weights,
            lgb_params=tuned["best_lgb_params"],
            xgb_params=tuned["best_xgb_params"],
            cat_params=tuned["best_cat_params"],
        ).fit(X_tr, tr_sub["rpm"].to_numpy())

        # Exp A: unseen cities with known reference coordinates (load coords dropped to test reference lookup)
        va_dropped_coords = va_base.drop(columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
        preds_exp_a = m.predict(build_feature_matrix(va_dropped_coords, st_with_ref))

        # Exp B1: unseen cities without reference lookup, using load-supplied coordinates (matches validation.csv)
        preds_exp_b1 = m.predict(build_feature_matrix(va_base, st_no_ref))

        # Exp B2: unseen cities without reference lookup AND missing load coordinates (centroid fallback)
        preds_exp_b2 = m.predict(build_feature_matrix(va_dropped_coords, st_no_ref))

        unseen_mask = va_base["pickup"].isin(held) | va_base["delivery"].isin(held)
        inl_mask = (va_base["rpm"] >= 1.3) & (va_base["rpm"] <= 3.7)
        y_unseen = va_base.loc[unseen_mask & inl_mask, "posted_rate"].to_numpy()
        y_seen = va_base.loc[(~unseen_mask) & inl_mask, "posted_rate"].to_numpy()

        fold_results.append(
            {
                "fold": i,
                "held_cities": held,
                "n_unseen_rows": int(unseen_mask.sum()),
                "seen_inliers": compute_metrics(y_seen, preds_exp_b1[(~unseen_mask) & inl_mask]),
                "exp_a_known_coord_ref_unseen": compute_metrics(y_unseen, preds_exp_a[unseen_mask & inl_mask]),
                "exp_b1_load_coords_only_unseen": compute_metrics(y_unseen, preds_exp_b1[unseen_mask & inl_mask]),
                "exp_b2_centroid_fallback_unseen": compute_metrics(y_unseen, preds_exp_b2[unseen_mask & inl_mask]),
            }
        )

    def mean_key(key: str) -> dict[str, float]:
        return {
            m: float(np.mean([f[key][m] for f in fold_results]))
            for m in ["rmse", "mae", "r2", "mape_pct", "bias"]
        }

    return {
        "n_unique_cities_union": len(all_cities),
        "folds": fold_results,
        "mean_seen_inliers": mean_key("seen_inliers"),
        "mean_exp_a_known_coord_ref_unseen": mean_key("exp_a_known_coord_ref_unseen"),
        "mean_exp_b1_load_coords_only_unseen": mean_key("exp_b1_load_coords_only_unseen"),
        "mean_exp_b2_centroid_fallback_unseen": mean_key("exp_b2_centroid_fallback_unseen"),
    }


def run_quote_signal_ablation(df: pd.DataFrame, tuned: dict, weights: tuple[float, float, float]) -> dict:
    inl = filter_training_inliers(df)
    stats = fit_reference_stats(inl)
    X_base = build_feature_matrix(inl, stats)
    X_with_q = X_base.copy()
    X_with_q["quote_signal"] = inl["quote_signal"].to_numpy()
    y = np.log(inl["rpm"].to_numpy())
    dist = inl["distance"].to_numpy()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_q = np.zeros(len(inl))
    for ia, ib in kf.split(X_with_q):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(X_with_q.iloc[ia], y[ia])
        oof_q[ib] = np.exp(m.predict(X_with_q.iloc[ib])) * dist[ib]

    tr_m8 = inl["date_dt"].dt.month <= 7
    va_m8 = inl["date_dt"].dt.month == 8
    m_with_q = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1)
    m_with_q.fit(X_with_q.loc[tr_m8], y[tr_m8])
    pred_m8_q = np.exp(m_with_q.predict(X_with_q.loc[va_m8])) * dist[va_m8]

    tr_inl_17 = inl[tr_m8].copy()
    st_17 = fit_reference_stats(tr_inl_17)
    hm = HybridFreightRateModel(
        ridge_alpha=tuned["best_ridge_alpha"],
        weights=weights,
        lgb_params=tuned["best_lgb_params"],
        xgb_params=tuned["best_xgb_params"],
        cat_params=tuned["best_cat_params"],
    ).fit(build_feature_matrix(tr_inl_17, st_17), tr_inl_17["rpm"].to_numpy())
    pred_m8_hybrid = hm.predict(build_feature_matrix(inl[va_m8], st_17))

    return {
        "random_cv_with_quote_signal": compute_metrics(inl["posted_rate"].to_numpy(), oof_q),
        "month8_naive_lgb_with_quote_signal": compute_metrics(inl.loc[va_m8, "posted_rate"].to_numpy(), pred_m8_q),
        "month8_hybrid_without_quote_signal": compute_metrics(inl.loc[va_m8, "posted_rate"].to_numpy(), pred_m8_hybrid),
    }


def save_report_figures(
    df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_out: dict,
    f4_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9DAFB3"})

    # 1. Outlier analysis figure (all 677 excluded rows vs 47,323 inliers)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=180)
    is_out = (df["rpm"] < 1.3) | (df["rpm"] > 3.7)
    inl_sub = df[~is_out].sample(n=4000, random_state=42)
    out_df = df[is_out].copy()

    axes[0].scatter(inl_sub["distance"], inl_sub["rpm"], s=5, alpha=0.25, color="#064A56", label="Inliers (n=47,323)", rasterized=True)
    axes[0].scatter(out_df["distance"], out_df["rpm"], s=10, alpha=0.7, color="#C0392B", label="Excluded (n=677)", rasterized=True)
    axes[0].axhline(1.3, color="#1B2631", linestyle="--", linewidth=1.0)
    axes[0].axhline(3.7, color="#1B2631", linestyle="--", linewidth=1.0)
    axes[0].set_title("RPM vs. Distance: All 677 Excluded Rows", fontweight="bold", loc="left")
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("Rate per Mile ($/mi)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(color="#E5ECEE")
    axes[0].spines[["top", "right"]].set_visible(False)

    # Monthly outlier % across 10 months
    m_rate = df.groupby(df["date_dt"].dt.month).apply(lambda g: ((g["rpm"] < 1.3) | (g["rpm"] > 3.7)).mean() * 100.0)
    axes[1].bar(m_rate.index, m_rate.values, color="#C0392B", alpha=0.85, width=0.65)
    axes[1].axhline(is_out.mean() * 100.0, color="#1B2631", linestyle="--", linewidth=1.0, label=f"Overall: {is_out.mean()*100:.2f}%")
    axes[1].set_title("Excluded Rate (%) by Month", fontweight="bold", loc="left")
    axes[1].set_xlabel("Month (2025)")
    axes[1].set_ylabel("Excluded Share (%)")
    axes[1].set_xticks(range(1, 11))
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", color="#E5ECEE")
    axes[1].spines[["top", "right"]].set_visible(False)

    # Excluded rows by equipment & low/high direction
    out_df["spike_dir"] = np.where(out_df["rpm"] < 1.3, "Low (<1.3)", "High (>3.7)")
    piv_eq = out_df.groupby(["equipment", "spike_dir"]).size().unstack(fill_value=0)
    piv_eq.plot(kind="bar", ax=axes[2], color=["#C0392B", "#D4AC0D"], width=0.65)
    axes[2].set_title("677 Excluded Rows by Equipment", fontweight="bold", loc="left")
    axes[2].set_xlabel("Equipment")
    axes[2].set_ylabel("Excluded Count")
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].legend(frameon=False, title=None, fontsize=8.5)
    axes[2].grid(axis="y", color="#E5ECEE")
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "outlier_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # 2. quote_signal drift chart
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    m_corrs = []
    for m in range(1, 11):
        sub = df[df["date_dt"].dt.month == m]
        m_corrs.append((m, float(sub["quote_signal"].corr(sub["rpm"])), float(sub["quote_signal"].corr(sub["distance"]))))
    for m in [11, 12]:
        sub = val_df[val_df["date_dt"].dt.month == m]
        m_corrs.append((m, np.nan, float(sub["quote_signal"].corr(sub["distance"]))))
    mc_df = pd.DataFrame(m_corrs, columns=["month", "corr_rpm", "corr_dist"])

    colors_r = ["#064A56" if c > 0.1 else ("#C0392B" if c < -0.1 else "#7F8C8D") for c in mc_df["corr_rpm"].fillna(0)]
    axes[0].bar(mc_df["month"][:10], mc_df["corr_rpm"][:10], color=colors_r[:10], width=0.65)
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].set_title("quote_signal vs. Actual RPM Correlation (Train)", fontweight="bold", loc="left")
    axes[0].set_xlabel("Month (2025)")
    axes[0].set_ylabel("Pearson r (quote_signal, RPM)")
    axes[0].set_xticks(range(1, 11))
    axes[0].grid(axis="y", color="#E5ECEE")
    axes[0].spines[["top", "right"]].set_visible(False)

    colors_d = ["#064A56" if c < -0.2 else ("#C0392B" if c > 0.2 else "#95A5A6") for c in mc_df["corr_dist"]]
    axes[1].bar(mc_df["month"], mc_df["corr_dist"], color=colors_d, width=0.65)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].axvspan(10.5, 12.5, color="#FDEBD0", alpha=0.6, label="Validation (Nov-Dec)")
    axes[1].set_title("quote_signal vs. Distance Correlation (Jan-Dec)", fontweight="bold", loc="left")
    axes[1].set_xlabel("Month (2025)")
    axes[1].set_ylabel("Pearson r (quote_signal, distance)")
    axes[1].set_xticks(range(1, 13))
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].grid(axis="y", color="#E5ECEE")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "quote_signal_drift.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Fold 4 daily tracking + Dev (Folds 1-3) vs Holdout (Fold 4)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    f4_inl = f4_df[(f4_df["rpm"] >= 1.3) & (f4_df["rpm"] <= 3.7)].copy()
    daily_f4 = f4_inl.groupby("date_dt")[["posted_rate", "pred_ensemble_oof"]].mean()
    axes[0].plot(daily_f4.index, daily_f4["posted_rate"], label="Actual Daily Mean Rate", color="#1B2631", linewidth=2.0)
    axes[0].plot(daily_f4.index, daily_f4["pred_ensemble_oof"], label="OOF-Weighted Ensemble", color="#064A56", linewidth=2.0, linestyle="--")
    axes[0].set_title("Untouched Fold 4 Holdout: Daily Mean Rate (Sep-Oct)", fontweight="bold", loc="left")
    axes[0].set_ylabel("Posted Rate ($)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color="#E5ECEE")
    axes[0].spines[["top", "right"]].set_visible(False)

    mnames = ["ridge", "lgb", "xgb", "cat", "ensemble_40_30_30", "ensemble_oof"]
    labels = ["Ridge", "LGB", "XGB", "CAT", "40/30/30\nEns", "OOF\nEns"]
    dev_rmses = [cv_out["development_cv_folds_1_to_3"][m]["inliers"]["rmse"] for m in mnames]
    f4_rmses = [cv_out["final_holdout_fold_4"][m]["inliers"]["rmse"] for m in mnames]
    x = np.arange(len(mnames))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, dev_rmses, width=w, label="Dev Folds 1-3 RMSE ($)", color="#3D9970")
    b2 = axes[1].bar(x + w / 2, f4_rmses, width=w, label="Holdout Fold 4 RMSE ($)", color="#064A56")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        axes[1].text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Development (Folds 1-3) vs. Untouched Fold 4 RMSE", fontweight="bold", loc="left")
    axes[1].set_ylabel("Inlier RMSE ($)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", color="#E5ECEE")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_cv_performance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. TreeSHAP Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)
    top_shap = shap_df.abs().mean().sort_values(ascending=True).tail(15)
    axes[0].barh(top_shap.index, top_shap.values, color="#064A56", height=0.7)
    axes[0].set_title("GBDT Residual Stage: Top 15 TreeSHAP Features", fontweight="bold", loc="left")
    axes[0].set_xlabel("Mean |SHAP value| on log(RPM) residual")
    axes[0].grid(axis="x", color="#E5ECEE")
    axes[0].spines[["top", "right"]].set_visible(False)

    coefs = pd.Series(cv_out["ridge_standardized_coefs"]).sort_values()
    c_colors = ["#C0392B" if v < 0 else "#064A56" for v in coefs.values]
    axes[1].barh(coefs.index, coefs.values, color=c_colors, height=0.7)
    axes[1].axvline(0, color="#333333", linewidth=0.8)
    axes[1].set_title("Ridge Backbone: Standardized Log-RPM Effects", fontweight="bold", loc="left")
    axes[1].set_xlabel("Standardized Coefficient (log-RPM)")
    axes[1].grid(axis="x", color="#E5ECEE")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_importance.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Residual Diagnostics (6-panel grid: scatter inliers, scatter all, hist, distxequip, region, month)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), dpi=180)
    y_all = f4_df["posted_rate"]
    p_all = f4_df["pred_ensemble_oof"]
    y_inl = f4_inl["posted_rate"]
    p_inl = f4_inl["pred_ensemble_oof"]
    res_inl = y_inl - p_inl

    axes[0, 0].scatter(p_inl, y_inl, s=5, alpha=0.25, color="#064A56", rasterized=True)
    lims = [0, max(float(y_inl.max()), float(p_inl.max())) * 1.03]
    axes[0, 0].plot(lims, lims, color="#C0392B", linestyle="--", linewidth=1.2)
    axes[0, 0].set_title("Actual vs. Predicted (Fold 4 Inliers)", fontweight="bold", loc="left")
    axes[0, 0].set_xlabel("Predicted Rate ($)")
    axes[0, 0].set_ylabel("Actual Rate ($)")
    axes[0, 0].grid(color="#E5ECEE")
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    is_f4_out = ~((f4_df["rpm"] >= 1.3) & (f4_df["rpm"] <= 3.7))
    axes[0, 1].scatter(p_all[~is_f4_out], y_all[~is_f4_out], s=5, alpha=0.2, color="#064A56", label="Inliers", rasterized=True)
    axes[0, 1].scatter(p_all[is_f4_out], y_all[is_f4_out], s=16, alpha=0.75, color="#C0392B", label="Corrupted (1.5%)", rasterized=True)
    lims_all = [0, max(float(y_all.max()), float(p_all.max())) * 1.03]
    axes[0, 1].plot(lims_all, lims_all, color="#1B2631", linestyle="--", linewidth=1.1)
    axes[0, 1].set_title("Actual vs. Predicted (All Fold 4 Rows)", fontweight="bold", loc="left")
    axes[0, 1].set_xlabel("Predicted Rate ($)")
    axes[0, 1].set_ylabel("Actual Rate ($)")
    axes[0, 1].legend(frameon=False, fontsize=8.5)
    axes[0, 1].grid(color="#E5ECEE")
    axes[0, 1].spines[["top", "right"]].set_visible(False)

    axes[0, 2].hist(res_inl, bins=55, color="#064A56", alpha=0.85, edgecolor="white")
    axes[0, 2].axvline(0, color="#C0392B", linestyle="--", linewidth=1.1)
    axes[0, 2].axvline(float(res_inl.mean()), color="#D4AC0D", linewidth=1.5, label=f"Bias: ${res_inl.mean():+.2f}")
    axes[0, 2].set_title("Inlier Residual Distribution", fontweight="bold", loc="left")
    axes[0, 2].set_xlabel("Actual - Predicted ($)")
    axes[0, 2].set_ylabel("Count")
    axes[0, 2].legend(frameon=False, fontsize=8.5)
    axes[0, 2].grid(axis="y", color="#E5ECEE")
    axes[0, 2].spines[["top", "right"]].set_visible(False)

    f4_inl["abs_err"] = np.abs(res_inl)
    f4_inl["dist_q"] = pd.qcut(f4_inl["distance"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    f4_inl.groupby(["dist_q", "equipment"], observed=False)["abs_err"].mean().unstack().plot(
        kind="bar", ax=axes[1, 0], color=["#064A56", "#3D9970", "#5DADE2"], width=0.75
    )
    axes[1, 0].set_title("MAE by Distance Quintile & Equipment", fontweight="bold", loc="left")
    axes[1, 0].set_xlabel("Distance Quintile")
    axes[1, 0].set_ylabel("MAE ($)")
    axes[1, 0].tick_params(axis="x", rotation=0)
    axes[1, 0].legend(frameon=False, title=None, fontsize=8)
    axes[1, 0].grid(axis="y", color="#E5ECEE")
    axes[1, 0].spines[["top", "right"]].set_visible(False)

    reg_tbl = cv_out["holdout_fold4_residual_breakdown"]["by_pickup_region"]
    regs = list(reg_tbl.keys())
    axes[1, 1].bar(regs, [reg_tbl[r]["mae"] for r in regs], color="#064A56", width=0.55, label="MAE ($)")
    axes[1, 1].bar(regs, [reg_tbl[r]["bias"] for r in regs], color="#D4AC0D", width=0.30, label="Bias ($)")
    axes[1, 1].axhline(0, color="#333333", linewidth=0.8)
    axes[1, 1].set_title("Fold 4 MAE & Bias by Pickup Region", fontweight="bold", loc="left")
    axes[1, 1].set_ylabel("Dollars ($)")
    axes[1, 1].legend(frameon=False, fontsize=8)
    axes[1, 1].grid(axis="y", color="#E5ECEE")
    axes[1, 1].spines[["top", "right"]].set_visible(False)

    # Monthly MAE & Bias across Folds 1-4 (by month Mar..Oct)
    m_rows = []
    for f in cv_out["per_fold"]:
        m_rows.append((f["fold"].split("->")[-1].strip(" )"), f["models"]["ensemble_oof"]["inliers"]["mae"], f["models"]["ensemble_oof"]["inliers"]["bias"]))
    m_df = pd.DataFrame(m_rows, columns=["window", "mae", "bias"])
    x_m = np.arange(len(m_df))
    axes[1, 2].bar(x_m - 0.18, m_df["mae"], width=0.35, color="#064A56", label="MAE ($)")
    axes[1, 2].bar(x_m + 0.18, m_df["bias"], width=0.35, color="#D4AC0D", label="Bias ($)")
    axes[1, 2].axhline(0, color="#333333", linewidth=0.8)
    axes[1, 2].set_xticks(x_m)
    axes[1, 2].set_xticklabels(m_df["window"])
    axes[1, 2].set_title("Inlier MAE & Bias Across Temporal Windows", fontweight="bold", loc="left")
    axes[1, 2].set_ylabel("Dollars ($)")
    axes[1, 2].legend(frameon=False, fontsize=8)
    axes[1, 2].grid(axis="y", color="#E5ECEE")
    axes[1, 2].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "residual_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", default="artifacts/evaluation_metrics.json")
    args = parser.parse_args()

    train_raw = pd.read_csv("data/train_test.csv")
    val_raw = pd.read_csv("data/validation.csv")
    df = clean_loads(train_raw)
    val_df = clean_loads(val_raw)

    print("=== 1. 4-FOLD OUTLIER AUDIT & STRATEGY COMPARISON ===", flush=True)
    outlier_out = investigate_outliers(df)

    print("=== 2. HYPERPARAMETER TUNING (DEVELOPMENT FOLDS 1-3 ONLY) ===", flush=True)
    tuned = tune_hyperparameters(df)

    print("=== 3. DEV (FOLDS 1-3) + OOF WEIGHTS + UNTOUCHED HOLDOUT (FOLD 4) ===", flush=True)
    cv_out, f4_df, shap_df = run_temporal_cv(df, tuned)
    w_opt = cv_out["oof_optimized_weights"]
    weights = (w_opt["lgb"], w_opt["xgb"], w_opt["cat"])

    print("=== 4. DUAL UNSEEN-CITY CV (UNION OF PICKUP & DELIVERY) ===", flush=True)
    city_out = run_unseen_city_cv(df, tuned, weights)

    print("=== 5. CAUSAL ROUTE-LEVEL STATS ABLATION ===", flush=True)
    route_abl = run_causal_route_ablation(df, tuned, weights)

    print("=== 6. QUOTE_SIGNAL REGIME ABLATION ===", flush=True)
    q_ablation = run_quote_signal_ablation(df, tuned, weights)

    results = {
        "outlier_investigation": outlier_out,
        "hyperparameter_tuning": tuned,
        "temporal_cv": cv_out,
        "unseen_city_cv": city_out,
        "causal_route_ablation": route_abl,
        "quote_signal_ablation": q_ablation,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    save_report_figures(df, val_df, cv_out, f4_df, shap_df, Path("artifacts/figures"))

    print("\n=== DEVELOPMENT CV (FOLDS 1-3) VS UNTOUCHED HOLDOUT (FOLD 4) ===", flush=True)
    for mname in ["ridge", "lgb", "xgb", "cat", "ensemble_40_30_30", "ensemble_oof"]:
        dev = cv_out["development_cv_folds_1_to_3"][mname]["inliers"]
        f4 = cv_out["final_holdout_fold_4"][mname]["inliers"]
        f4_all = cv_out["final_holdout_fold_4"][mname]["all"]
        print(
            f"{mname:18s} | Dev(F1-3) INL RMSE={dev['rmse']:.2f} MAE={dev['mae']:.2f} | F4 Holdout INL RMSE={f4['rmse']:.2f} MAE={f4['mae']:.2f} R2={f4['r2']:.5f} | F4 ALL RMSE={f4_all['rmse']:.2f} MAE={f4_all['mae']:.2f}",
            flush=True,
        )
    print("\n=== UNSEEN-CITY DUAL EXPERIMENTS ===", flush=True)
    print("Seen cities:                      ", city_out["mean_seen_inliers"], flush=True)
    print("Exp A (Known coord reference):    ", city_out["mean_exp_a_known_coord_ref_unseen"], flush=True)
    print("Exp B1 (Load coords only):        ", city_out["mean_exp_b1_load_coords_only_unseen"], flush=True)
    print("Exp B2 (Centroid fallback):       ", city_out["mean_exp_b2_centroid_fallback_unseen"], flush=True)
    print("\n=== 90% CONFORMAL UNCERTAINTY INTERVALS (FOLD 4) ===", flush=True)
    print(cv_out["conformal_uncertainty_90pct"], flush=True)


if __name__ == "__main__":
    main()
