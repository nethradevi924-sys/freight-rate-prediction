from __future__ import annotations

import argparse
import json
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


def investigate_outliers(df: pd.DataFrame) -> dict:
    """Quantify the 677 excluded rows and benchmark outlier strategies on Fold 4 (Sep-Oct)."""
    low = df[df["rpm"] < 1.3]
    high = df[df["rpm"] > 3.7]
    inl = df[(df["rpm"] >= 1.3) & (df["rpm"] <= 3.7)]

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

    tr_raw = df[df["date_dt"].dt.month <= 8].copy()
    va_raw = df[df["date_dt"].dt.month.isin([9, 10])].copy()
    va_inl_mask = (va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)
    y_all = va_raw["posted_rate"].to_numpy()
    y_inl = va_raw.loc[va_inl_mask, "posted_rate"].to_numpy()

    stats_all = fit_reference_stats(tr_raw)
    X_tr_all = build_feature_matrix(tr_raw, stats_all)
    X_va_all = build_feature_matrix(va_raw, stats_all)
    gbdt_cols = [c for c in X_tr_all.columns if c != "t_year"]

    # Ridge backbone fit helper
    def fit_ridge_predict_lgb(tr_df: pd.DataFrame, target_rpm: np.ndarray, objective: str = "regression", alpha: float = 0.9) -> np.ndarray:
        st = fit_reference_stats(tr_df)
        Xtr = build_feature_matrix(tr_df, st)
        Xva = build_feature_matrix(va_raw, st)
        mu = Xtr[BACKBONE_COLS].mean()
        sd = Xtr[BACKBONE_COLS].std().replace(0.0, 1.0)
        y_log = np.log(target_rpm)
        r = Ridge(alpha=10.0).fit((Xtr[BACKBONE_COLS] - mu) / sd, y_log)
        b_tr = r.predict((Xtr[BACKBONE_COLS] - mu) / sd)
        b_va = r.predict((Xva[BACKBONE_COLS] - mu) / sd)
        kw = {"huber_alpha": alpha} if objective == "huber" else {}
        m = lgb.LGBMRegressor(
            objective=objective,
            n_estimators=700,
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

    tr_inl = filter_training_inliers(tr_raw)
    strategies = {
        "all_rows_l2": fit_ridge_predict_lgb(tr_raw, tr_raw["rpm"].to_numpy(), objective="regression"),
        "all_rows_huber": fit_ridge_predict_lgb(tr_raw, tr_raw["rpm"].to_numpy(), objective="huber", alpha=0.05),
        "all_rows_l1": fit_ridge_predict_lgb(tr_raw, tr_raw["rpm"].to_numpy(), objective="regression_l1"),
        "winsorized_rpm": fit_ridge_predict_lgb(tr_raw, np.clip(tr_raw["rpm"].to_numpy(), 1.3, 3.7), objective="regression"),
        "inlier_filtered": fit_ridge_predict_lgb(tr_inl, tr_inl["rpm"].to_numpy(), objective="regression"),
    }

    strat_metrics = {}
    for sname, preds in strategies.items():
        strat_metrics[sname] = {
            "all": compute_metrics(y_all, preds),
            "inliers": compute_metrics(y_inl, preds[va_inl_mask]),
        }

    return {
        "counts": {
            "total_train": int(len(df)),
            "inliers": int(len(inl)),
            "low_outliers": int(len(low)),
            "high_outliers": int(len(high)),
            "total_excluded": int(len(low) + len(high)),
            "inlier_rpm_min": float(inl["rpm"].min()),
            "inlier_rpm_max": float(inl["rpm"].max()),
            "low_outlier_rpm_max": float(low["rpm"].max()),
            "high_outlier_rpm_min": float(high["rpm"].min()),
            "clean_month_inliers_max_q_diff": float((cm_inl["rpm"] - cm_inl["quote_signal"]).abs().max()),
            "clean_month_outliers_min_q_diff": float((cm_out["rpm"] - cm_out["quote_signal"]).abs().min()),
        },
        "clean_month_oracle_bound": {"all": oracle_all, "inliers": oracle_inl},
        "strategy_comparison_fold4": strat_metrics,
    }


def tune_hyperparameters(df: pd.DataFrame) -> dict:
    """Tune Ridge alpha and GBDT hyperparameters using temporal Folds 1-3 ONLY
    (leaving Fold 4 Sep-Oct strictly untouched as an honest temporal holdout).
    """
    tuning_folds = TEMPORAL_FOLDS[:3]
    fold_cache = []
    for tr_fn, va_fn, _ in tuning_folds:
        tr_inl = filter_training_inliers(df[tr_fn(df["date_dt"])])
        va_raw = df[va_fn(df["date_dt"])].copy()
        va_inl_mask = (va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)
        va_inl = va_raw.loc[va_inl_mask].copy()
        st = fit_reference_stats(tr_inl)
        X_tr = build_feature_matrix(tr_inl, st)
        X_va = build_feature_matrix(va_inl, st)
        fold_cache.append((X_tr, tr_inl["rpm"].to_numpy(), X_va, va_inl["posted_rate"].to_numpy()))

    # 1. Tune Ridge alpha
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
        ridge_trials.append({"alpha": alpha, "mean_inlier_rmse": mean_rmse})
        if mean_rmse < best_ridge_rmse:
            best_ridge_rmse = mean_rmse
            best_alpha = alpha

    # Precompute Ridge residuals on each tuning fold with best_alpha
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

    def eval_gbdt_candidates(candidates: list[dict], builder) -> tuple[dict, list[dict]]:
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
            trials.append({**cfg, "mean_inlier_rmse": score})
            if score < best_score:
                best_score = score
                best_cfg = cfg
        return best_cfg, trials

    lgb_cands = [
        {"n_estimators": 600, "learning_rate": 0.035, "num_leaves": 31, "min_child_samples": 25, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 700, "learning_rate": 0.035, "num_leaves": 63, "min_child_samples": 25, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 900, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 35, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_alpha": 0.2, "reg_lambda": 2.0},
        {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 95, "min_child_samples": 30, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_alpha": 0.2, "reg_lambda": 2.0},
    ]
    best_lgb, lgb_trials = eval_gbdt_candidates(
        lgb_cands, lambda c: lgb.LGBMRegressor(**c, random_state=42, n_jobs=-1, verbose=-1)
    )

    xgb_cands = [
        {"n_estimators": 700, "learning_rate": 0.035, "max_depth": 5, "min_child_weight": 10, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 700, "learning_rate": 0.035, "max_depth": 6, "min_child_weight": 10, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 900, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 15, "subsample": 0.85, "colsample_bytree": 0.8, "reg_alpha": 0.2, "reg_lambda": 2.0},
        {"n_estimators": 700, "learning_rate": 0.03, "max_depth": 7, "min_child_weight": 15, "subsample": 0.85, "colsample_bytree": 0.8, "reg_alpha": 0.2, "reg_lambda": 2.0},
    ]
    best_xgb, xgb_trials = eval_gbdt_candidates(
        xgb_cands, lambda c: xgb.XGBRegressor(**c, random_state=42, n_jobs=-1, tree_method="hist")
    )

    cat_cands = [
        {"iterations": 900, "learning_rate": 0.045, "depth": 6, "l2_leaf_reg": 3.0},
        {"iterations": 1100, "learning_rate": 0.04, "depth": 6, "l2_leaf_reg": 5.0},
        {"iterations": 900, "learning_rate": 0.04, "depth": 7, "l2_leaf_reg": 4.0},
    ]
    best_cat, cat_trials = eval_gbdt_candidates(
        cat_cands,
        lambda c: CatBoostRegressor(**c, random_seed=42, thread_count=-1, allow_writing_files=False, verbose=0),
    )

    return {
        "best_ridge_alpha": best_alpha,
        "best_lgb_params": best_lgb,
        "best_xgb_params": best_xgb,
        "best_cat_params": best_cat,
        "trials": {
            "ridge": ridge_trials,
            "lgb": lgb_trials,
            "xgb": xgb_trials,
            "cat": cat_trials,
        },
    }


def run_temporal_cv(df: pd.DataFrame, tuned: dict) -> tuple[dict, pd.DataFrame, tuple[float, float, float]]:
    """4-fold expanding-window temporal CV with leakage-free OOF simplex weight optimization."""
    model_names = ["ridge", "lgb", "xgb", "cat", "ensemble"]
    per_fold = []
    fold_preds_cache = []
    oof_comp_preds = {"lgb": [], "xgb": [], "cat": []}
    oof_y_inl = []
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
            lgb_params=tuned["best_lgb_params"],
            xgb_params=tuned["best_xgb_params"],
            cat_params=tuned["best_cat_params"],
        ).fit(X_tr, tr_inl["rpm"].to_numpy())
        preds_dict = model.predict_components(X_va)

        va_inl_mask = (va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)
        if idx < 3:
            # Strictly Folds 1-3 OOF for ensemble weight optimization (never touch Fold 4!)
            oof_y_inl.append(va_raw.loc[va_inl_mask, "posted_rate"].to_numpy())
            for k in ["lgb", "xgb", "cat"]:
                oof_comp_preds[k].append(preds_dict[k][va_inl_mask])

        fold_preds_cache.append((label, tr_inl, va_raw, va_inl_mask, preds_dict, model, X_va))

    # Optimize ensemble weights strictly on Folds 1-3 OOF predictions
    w_opt = optimize_simplex_weights(
        [np.concatenate(oof_comp_preds[k]) for k in ["lgb", "xgb", "cat"]],
        np.concatenate(oof_y_inl),
    )
    w_tuple = (float(w_opt[0]), float(w_opt[1]), float(w_opt[2]))
    print(f"OOF-optimized ensemble weights (LGB, XGB, CAT): {tuple(round(x, 4) for x in w_tuple)}", flush=True)

    for idx, (label, tr_inl, va_raw, va_inl_mask, preds_dict, model, X_va) in enumerate(fold_preds_cache):
        model.weights = w_tuple
        # Recompute ensemble prediction using OOF-optimized weights in log-RPM space
        base = model.ridge_.predict((X_va[BACKBONE_COLS] - model.mu_) / model.sd_)
        X_gbdt = X_va[model.gbdt_cols_]
        p_ens_log = (
            w_tuple[0] * model.lgb_model_.predict(X_gbdt)
            + w_tuple[1] * model.xgb_model_.predict(X_gbdt)
            + w_tuple[2] * model.cat_model_.predict(X_gbdt)
        )
        preds_dict["ensemble"] = np.exp(base + p_ens_log) * X_va["distance"].to_numpy()

        y_all = va_raw["posted_rate"].to_numpy()
        y_inl = va_raw.loc[va_inl_mask, "posted_rate"].to_numpy()
        fold_res = {
            "fold": label,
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

    # Exact TreeSHAP on 2,000 stratified Fold 4 inlier rows
    f4_inl_idx = f4_eval_df.index[(f4_eval_df["rpm"] >= 1.3) & (f4_eval_df["rpm"] <= 3.7)]
    sample_idx = f4_inl_idx[:2000] if len(f4_inl_idx) > 2000 else f4_inl_idx
    shap_df = f4_model.compute_tree_shap(f4_X_va.loc[sample_idx])
    mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
    shap_summary = [
        {"feature": feat, "mean_abs_shap_log_rpm": float(val)}
        for feat, val in mean_abs_shap.items()
    ]
    ridge_coefs = {
        col: float(coef)
        for col, coef in zip(BACKBONE_COLS, f4_model.ridge_.coef_)
    }

    return (
        {
            "oof_optimized_weights": {"lgb": w_tuple[0], "xgb": w_tuple[1], "cat": w_tuple[2]},
            "per_fold": per_fold,
            "mean_cv_4fold": avg_folds(per_fold),
            "mean_cv_3fold_matching_baseline": avg_folds(per_fold[1:]),
            "shap_top_features": shap_summary[:20],
            "ridge_standardized_coefs": ridge_coefs,
        },
        f4_eval_df,
        shap_df,
    )


def run_unseen_city_cv(df: pd.DataFrame, tuned: dict, weights: tuple[float, float, float]) -> dict:
    """4-fold city-grouped evaluation (8 held-out cities per fold, matching validation.csv)."""
    tr_base = filter_training_inliers(df[df["date_dt"].dt.month <= 8])
    va_base = df[df["date_dt"].dt.month >= 9].copy()
    cities = np.array(sorted(tr_base["pickup"].unique()))
    rng = np.random.default_rng(42)
    rng.shuffle(cities)
    city_groups = [sorted(cities[i * 8 : (i + 1) * 8].tolist()) for i in range(4)]

    fold_results = []
    for i, held in enumerate(city_groups, start=1):
        print(f"Unseen-city GroupFold {i}/4 (8 held-out cities)...", flush=True)
        tr_sub = tr_base[~(tr_base["pickup"].isin(held) | tr_base["delivery"].isin(held))].copy()
        st = fit_reference_stats(tr_sub)  # Strictly training-only!
        X_tr = build_feature_matrix(tr_sub, st)
        X_va = build_feature_matrix(va_base, st)
        m = HybridFreightRateModel(
            ridge_alpha=tuned["best_ridge_alpha"],
            weights=weights,
            lgb_params=tuned["best_lgb_params"],
            xgb_params=tuned["best_xgb_params"],
            cat_params=tuned["best_cat_params"],
        ).fit(X_tr, tr_sub["rpm"].to_numpy())
        preds = m.predict(X_va)

        unseen_mask = va_base["pickup"].isin(held) | va_base["delivery"].isin(held)
        inl_mask = (va_base["rpm"] >= 1.3) & (va_base["rpm"] <= 3.7)
        fold_results.append(
            {
                "fold": i,
                "held_cities": held,
                "n_unseen_rows": int(unseen_mask.sum()),
                "unseen_inliers": compute_metrics(
                    va_base.loc[unseen_mask & inl_mask, "posted_rate"].to_numpy(),
                    preds[unseen_mask & inl_mask],
                ),
                "seen_inliers": compute_metrics(
                    va_base.loc[(~unseen_mask) & inl_mask, "posted_rate"].to_numpy(),
                    preds[(~unseen_mask) & inl_mask],
                ),
            }
        )

    mean_unseen = {
        k: float(np.mean([f["unseen_inliers"][k] for f in fold_results]))
        for k in ["rmse", "mae", "r2", "mape_pct", "bias"]
    }
    mean_seen = {
        k: float(np.mean([f["seen_inliers"][k] for f in fold_results]))
        for k in ["rmse", "mae", "r2", "mape_pct", "bias"]
    }
    return {
        "folds": fold_results,
        "mean_unseen_inliers": mean_unseen,
        "mean_seen_inliers": mean_seen,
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

    # 1. quote_signal drift chart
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

    # 2. Fold 4 daily tracking + 4-Fold CV comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    f4_inl = f4_df[(f4_df["rpm"] >= 1.3) & (f4_df["rpm"] <= 3.7)].copy()
    daily_f4 = f4_inl.groupby("date_dt")[["posted_rate", "pred_ensemble"]].mean()
    axes[0].plot(daily_f4.index, daily_f4["posted_rate"], label="Actual Daily Mean Rate", color="#1B2631", linewidth=2.0)
    axes[0].plot(daily_f4.index, daily_f4["pred_ensemble"], label="Improved Hybrid Ensemble", color="#064A56", linewidth=2.0, linestyle="--")
    axes[0].set_title("Fold 4 Out-of-Time Holdout: Daily Mean Rate (Sep-Oct)", fontweight="bold", loc="left")
    axes[0].set_ylabel("Posted Rate ($)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color="#E5ECEE")
    axes[0].spines[["top", "right"]].set_visible(False)

    mnames = ["ridge", "lgb", "xgb", "cat", "ensemble"]
    labels = ["Ridge\nBackbone", "Hybrid\nLightGBM", "Hybrid\nXGBoost", "Hybrid\nCatBoost", "Hybrid\nEnsemble"]
    rmses = [cv_out["mean_cv_4fold"][m]["inliers"]["rmse"] for m in mnames]
    maes = [cv_out["mean_cv_4fold"][m]["inliers"]["mae"] for m in mnames]
    x = np.arange(len(mnames))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, rmses, width=w, label="Inlier RMSE ($)", color="#064A56")
    b2 = axes[1].bar(x + w / 2, maes, width=w, label="Inlier MAE ($)", color="#3D9970")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        axes[1].text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("4-Fold Expanding Temporal CV Performance", fontweight="bold", loc="left")
    axes[1].set_ylabel("Error ($)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", color="#E5ECEE")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_cv_performance.png", bbox_inches="tight")
    plt.close(fig)

    # 3. TreeSHAP Feature Importance (Top 15 GBDT Residual Features + Ridge Backbone)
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

    # 4. Residual & Actual-vs-Predicted Diagnostics (Fold 4 Sep-Oct)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=180)
    y_all = f4_df["posted_rate"]
    p_all = f4_df["pred_ensemble"]
    y_inl = f4_inl["posted_rate"]
    p_inl = f4_inl["pred_ensemble"]
    res_inl = y_inl - p_inl

    # Top-left: Actual vs Predicted (Inliers)
    axes[0, 0].scatter(p_inl, y_inl, s=6, alpha=0.25, color="#064A56", rasterized=True)
    lims = [0, max(float(y_inl.max()), float(p_inl.max())) * 1.03]
    axes[0, 0].plot(lims, lims, color="#C0392B", linestyle="--", linewidth=1.3, label="Ideal y = x")
    axes[0, 0].set_title("Actual vs. Predicted Rate (Fold 4 Inliers)", fontweight="bold", loc="left")
    axes[0, 0].set_xlabel("Predicted Rate ($)")
    axes[0, 0].set_ylabel("Actual Posted Rate ($)")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(color="#E5ECEE")
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    # Top-right: Actual vs Predicted (All Rows incl. Outliers)
    is_out = ~((f4_df["rpm"] >= 1.3) & (f4_df["rpm"] <= 3.7))
    axes[0, 1].scatter(p_all[~is_out], y_all[~is_out], s=5, alpha=0.2, color="#064A56", label="Inliers", rasterized=True)
    axes[0, 1].scatter(p_all[is_out], y_all[is_out], s=18, alpha=0.75, color="#C0392B", label="Corrupted Targets (1.5%)", rasterized=True)
    lims_all = [0, max(float(y_all.max()), float(p_all.max())) * 1.03]
    axes[0, 1].plot(lims_all, lims_all, color="#1B2631", linestyle="--", linewidth=1.2)
    axes[0, 1].set_title("Actual vs. Predicted Rate (All Fold 4 Rows)", fontweight="bold", loc="left")
    axes[0, 1].set_xlabel("Predicted Rate ($)")
    axes[0, 1].set_ylabel("Actual Posted Rate ($)")
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(color="#E5ECEE")
    axes[0, 1].spines[["top", "right"]].set_visible(False)

    # Bottom-left: Inlier Residual Distribution
    axes[1, 0].hist(res_inl, bins=60, color="#064A56", alpha=0.85, edgecolor="white")
    axes[1, 0].axvline(0, color="#C0392B", linestyle="--", linewidth=1.2)
    axes[1, 0].axvline(float(res_inl.mean()), color="#D4AC0D", linestyle="-", linewidth=1.5, label=f"Mean bias: ${res_inl.mean():+.2f}")
    axes[1, 0].set_title("Inlier Residual Distribution (Actual - Predicted)", fontweight="bold", loc="left")
    axes[1, 0].set_xlabel("Residual ($)")
    axes[1, 0].set_ylabel("Load Count")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(axis="y", color="#E5ECEE")
    axes[1, 0].spines[["top", "right"]].set_visible(False)

    # Bottom-right: MAE by Distance Quintile & Equipment
    f4_inl["abs_err"] = np.abs(res_inl)
    f4_inl["dist_q"] = pd.qcut(f4_inl["distance"], 5, labels=["Q1\nShort", "Q2", "Q3\nMed", "Q4", "Q5\nLong"])
    piv = f4_inl.groupby(["dist_q", "equipment"], observed=False)["abs_err"].mean().unstack()
    piv.plot(kind="bar", ax=axes[1, 1], color=["#064A56", "#3D9970", "#5DADE2"], width=0.75)
    axes[1, 1].set_title("Inlier MAE ($) by Distance Quintile & Equipment", fontweight="bold", loc="left")
    axes[1, 1].set_xlabel("Distance Quintile")
    axes[1, 1].set_ylabel("MAE ($)")
    axes[1, 1].tick_params(axis="x", rotation=0)
    axes[1, 1].legend(frameon=False, title=None)
    axes[1, 1].grid(axis="y", color="#E5ECEE")
    axes[1, 1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "residual_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", default="artifacts/evaluation_metrics.json")
    parser.add_argument("--baseline-json", default=None, help="Optional original metrics JSON to print comparison.")
    args = parser.parse_args()

    train_raw = pd.read_csv("data/train_test.csv")
    val_raw = pd.read_csv("data/validation.csv")
    df = clean_loads(train_raw)
    val_df = clean_loads(val_raw)

    print("=== 1. OUTLIER INVESTIGATION ===", flush=True)
    outlier_out = investigate_outliers(df)

    print("=== 2. HYPERPARAMETER TUNING (FOLDS 1-3 ONLY) ===", flush=True)
    tuned = tune_hyperparameters(df)

    print("=== 3. 4-FOLD TEMPORAL CV & OOF WEIGHT OPTIMIZATION ===", flush=True)
    cv_out, f4_df, shap_df = run_temporal_cv(df, tuned)
    w_opt = cv_out["oof_optimized_weights"]
    weights = (w_opt["lgb"], w_opt["xgb"], w_opt["cat"])

    print("=== 4. MULTI-FOLD UNSEEN-CITY CV (4 GROUPS x 8 CITIES) ===", flush=True)
    city_out = run_unseen_city_cv(df, tuned, weights)

    print("=== 5. QUOTE_SIGNAL REGIME ABLATION ===", flush=True)
    q_ablation = run_quote_signal_ablation(df, tuned, weights)

    results = {
        "outlier_investigation": outlier_out,
        "hyperparameter_tuning": tuned,
        "temporal_cv": cv_out,
        "unseen_city_cv": city_out,
        "quote_signal_ablation": q_ablation,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    save_report_figures(df, val_df, cv_out, f4_df, shap_df, Path("artifacts/figures"))

    print("\n=== MEAN 4-FOLD TEMPORAL CV ===", flush=True)
    for mname, sc in cv_out["mean_cv_4fold"].items():
        inl = sc["inliers"]
        al = sc["all"]
        print(
            f"{mname:10s} | INL RMSE={inl['rmse']:.2f} MAE={inl['mae']:.2f} R2={inl['r2']:.5f} MAPE={inl['mape_pct']:.2f}% | ALL RMSE={al['rmse']:.2f} MAE={al['mae']:.2f}",
            flush=True,
        )

    print("\n=== 3-FOLD COMPARISON VS ORIGINAL BASELINE (May-Jun, Jul-Aug, Sep-Oct) ===", flush=True)
    for mname, sc in cv_out["mean_cv_3fold_matching_baseline"].items():
        inl = sc["inliers"]
        print(f"Improved {mname:10s} | INL RMSE={inl['rmse']:.2f} MAE={inl['mae']:.2f} R2={inl['r2']:.5f}", flush=True)
    if args.baseline_json and Path(args.baseline_json).is_file():
        with open(args.baseline_json, encoding="utf-8") as bf:
            base = json.load(bf)
        b_ens = base["temporal_cv"]["mean_cv"]["ensemble"]["inliers"]
        print(f"Original ensemble   | INL RMSE={b_ens['rmse']:.2f} MAE={b_ens['mae']:.2f} R2={b_ens['r2']:.5f}", flush=True)

    print("\n=== MULTI-FOLD UNSEEN-CITY CV ===", flush=True)
    print("Mean unseen:", city_out["mean_unseen_inliers"], flush=True)
    print("Mean seen:  ", city_out["mean_seen_inliers"], flush=True)


if __name__ == "__main__":
    main()
