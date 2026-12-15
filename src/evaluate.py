from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from src.features import (
    build_feature_matrix,
    clean_loads,
    filter_training_inliers,
    fit_reference_stats,
)
from src.model import HybridFreightRateModel


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100.0)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": mape,
        "bias": float(np.mean(y_true - y_pred)),
    }


def run_temporal_cv(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    folds = [
        (df["date_dt"].dt.month <= 4, df["date_dt"].dt.month.isin([5, 6]), "Fold 1 (Jan-Apr -> May-Jun)"),
        (df["date_dt"].dt.month <= 6, df["date_dt"].dt.month.isin([7, 8]), "Fold 2 (Jan-Jun -> Jul-Aug)"),
        (df["date_dt"].dt.month <= 8, df["date_dt"].dt.month.isin([9, 10]), "Fold 3 (Jan-Aug -> Sep-Oct)"),
    ]
    model_names = ["ridge", "lgb", "xgb", "cat", "ensemble"]
    per_fold = []
    f3_eval_df = None

    for tr_mask, va_mask, label in folds:
        print(f"Evaluating {label}...", flush=True)
        tr_raw = df[tr_mask].copy()
        va_raw = df[va_mask].copy()
        tr_inl = filter_training_inliers(tr_raw)
        stats = fit_reference_stats(tr_inl)

        X_tr = build_feature_matrix(tr_inl, stats)
        X_va = build_feature_matrix(va_raw, stats)

        model = HybridFreightRateModel().fit(X_tr, tr_inl["rpm"].to_numpy())
        preds_dict = model.predict_components(X_va)

        va_inl_mask = (va_raw["rpm"] >= 1.3) & (va_raw["rpm"] <= 3.7)
        y_all = va_raw["posted_rate"].to_numpy()
        y_inl = va_raw.loc[va_inl_mask, "posted_rate"].to_numpy()

        fold_res = {"fold": label, "n_train_inliers": int(len(tr_inl)), "n_val": int(len(va_raw)), "n_val_inliers": int(va_inl_mask.sum()), "models": {}}
        for mname in model_names:
            p = preds_dict[mname]
            fold_res["models"][mname] = {
                "all": compute_metrics(y_all, p),
                "inliers": compute_metrics(y_inl, p[va_inl_mask]),
            }
        per_fold.append(fold_res)

        if label.startswith("Fold 3"):
            f3_eval_df = va_raw.copy()
            for mname in model_names:
                f3_eval_df[f"pred_{mname}"] = preds_dict[mname]

    summary = {}
    for mname in model_names:
        summary[mname] = {
            scope: {
                metric: float(np.mean([f["models"][mname][scope][metric] for f in per_fold]))
                for metric in ["rmse", "mae", "r2", "mape_pct", "bias"]
            }
            for scope in ["all", "inliers"]
        }

    return {"per_fold": per_fold, "mean_cv": summary}, f3_eval_df


def run_unseen_city_stress_test(df: pd.DataFrame) -> dict:
    tr = filter_training_inliers(df[df["date_dt"].dt.month <= 8])
    va = df[df["date_dt"].dt.month >= 9].copy()

    rng = np.random.default_rng(42)
    held_cities = sorted(rng.choice(sorted(tr["pickup"].unique()), size=8, replace=False).tolist())
    tr_sub = tr[~(tr["pickup"].isin(held_cities) | tr["delivery"].isin(held_cities))].copy()
    stats = fit_reference_stats(tr_sub, extra_coord_df=va)

    X_tr = build_feature_matrix(tr_sub, stats)
    X_va = build_feature_matrix(va, stats)
    model = HybridFreightRateModel().fit(X_tr, tr_sub["rpm"].to_numpy())
    preds = model.predict(X_va)

    unseen_mask = va["pickup"].isin(held_cities) | va["delivery"].isin(held_cities)
    inl_mask = (va["rpm"] >= 1.3) & (va["rpm"] <= 3.7)

    return {
        "held_cities": held_cities,
        "n_unseen_rows": int(unseen_mask.sum()),
        "n_seen_rows": int((~unseen_mask).sum()),
        "unseen_inliers": compute_metrics(
            va.loc[unseen_mask & inl_mask, "posted_rate"].to_numpy(),
            preds[unseen_mask & inl_mask],
        ),
        "seen_inliers": compute_metrics(
            va.loc[(~unseen_mask) & inl_mask, "posted_rate"].to_numpy(),
            preds[(~unseen_mask) & inl_mask],
        ),
    }


def run_quote_signal_ablation(df: pd.DataFrame) -> dict:
    """Demonstrate why random CV with quote_signal is misleadingly optimistic
    while out-of-time validation exposes its regime collapse in Month 8.
    """
    inl = filter_training_inliers(df)
    stats = fit_reference_stats(inl)
    X_base = build_feature_matrix(inl, stats)
    X_with_q = X_base.copy()
    X_with_q["quote_signal"] = inl["quote_signal"].to_numpy()
    y = np.log(inl["rpm"].to_numpy())
    dist = inl["distance"].to_numpy()

    # 1) Random 5-fold CV with quote_signal
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_q = np.zeros(len(inl))
    for ia, ib in kf.split(X_with_q):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(X_with_q.iloc[ia], y[ia])
        oof_q[ib] = np.exp(m.predict(X_with_q.iloc[ib])) * dist[ib]

    # 2) Temporal holdout on Month 8 (where quote_signal is pure noise, matching Nov-Dec)
    tr_m8 = inl["date_dt"].dt.month <= 7
    va_m8 = inl["date_dt"].dt.month == 8
    m_with_q = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1)
    m_with_q.fit(X_with_q.loc[tr_m8], y[tr_m8])
    pred_m8_q = np.exp(m_with_q.predict(X_with_q.loc[va_m8])) * dist[va_m8]

    # Compare with our Hybrid model trained on months 1-7 evaluated on month 8
    tr_inl_17 = inl[tr_m8].copy()
    st_17 = fit_reference_stats(tr_inl_17)
    hm = HybridFreightRateModel().fit(build_feature_matrix(tr_inl_17, st_17), tr_inl_17["rpm"].to_numpy())
    pred_m8_hybrid = hm.predict(build_feature_matrix(inl[va_m8], st_17))

    return {
        "random_cv_with_quote_signal": compute_metrics(inl["posted_rate"].to_numpy(), oof_q),
        "month8_naive_lgb_with_quote_signal": compute_metrics(inl.loc[va_m8, "posted_rate"].to_numpy(), pred_m8_q),
        "month8_hybrid_without_quote_signal": compute_metrics(inl.loc[va_m8, "posted_rate"].to_numpy(), pred_m8_hybrid),
    }


def save_report_figures(df: pd.DataFrame, val_df: pd.DataFrame, eval_out: dict, f3_df: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9DAFB3"})

    # Figure 1: quote_signal regime breakdown across Jan-Dec 2025
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    m_corrs = []
    for m in range(1, 11):
        sub = df[df["date_dt"].dt.month == m]
        m_corrs.append((m, float(sub["quote_signal"].corr(sub["rpm"])), float(sub["quote_signal"].corr(sub["distance"]))))
    for m in [11, 12]:
        sub = val_df[val_df["date_dt"].dt.month == m]
        m_corrs.append((m, np.nan, float(sub["quote_signal"].corr(sub["distance"]))))
    mc_df = pd.DataFrame(m_corrs, columns=["month", "corr_rpm", "corr_dist"])

    colors = ["#064A56" if c > 0.1 else ("#C0392B" if c < -0.1 else "#7F8C8D") for c in mc_df["corr_rpm"].fillna(0)]
    axes[0].bar(mc_df["month"][:10], mc_df["corr_rpm"][:10], color=colors[:10], width=0.65)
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

    # Figure 2: Secular trend & quarter-end surges + Fold 3 prediction accuracy
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    f3_inl = f3_df[(f3_df["rpm"] >= 1.3) & (f3_df["rpm"] <= 3.7)].copy()
    daily_f3 = f3_inl.groupby("date_dt")[["posted_rate", "pred_ensemble", "pred_ridge"]].mean()
    axes[0].plot(daily_f3.index, daily_f3["posted_rate"], label="Actual Daily Mean Rate", color="#1B2631", linewidth=2.0)
    axes[0].plot(daily_f3.index, daily_f3["pred_ensemble"], label="Hybrid Ensemble Pred", color="#064A56", linewidth=2.0, linestyle="--")
    axes[0].set_title("Fold 3 Out-of-Time Holdout: Daily Mean Rate (Sep-Oct)", fontweight="bold", loc="left")
    axes[0].set_ylabel("Posted Rate ($)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color="#E5ECEE")
    axes[0].spines[["top", "right"]].set_visible(False)

    # Model CV comparison bar chart (Inlier RMSE & MAE)
    mnames = ["ridge", "lgb", "xgb", "cat", "ensemble"]
    labels = ["Ridge\nBackbone", "Hybrid\nLightGBM", "Hybrid\nXGBoost", "Hybrid\nCatBoost", "Hybrid\nEnsemble"]
    rmses = [eval_out["mean_cv"][m]["inliers"]["rmse"] for m in mnames]
    maes = [eval_out["mean_cv"][m]["inliers"]["mae"] for m in mnames]
    x = np.arange(len(mnames))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, rmses, width=w, label="Inlier RMSE ($)", color="#064A56")
    b2 = axes[1].bar(x + w / 2, maes, width=w, label="Inlier MAE ($)", color="#3D9970")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        axes[1].text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("3-Fold Expanding Temporal CV Performance", fontweight="bold", loc="left")
    axes[1].set_ylabel("Error ($)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", color="#E5ECEE")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_cv_performance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    train_raw = pd.read_csv("data/train_test.csv")
    val_raw = pd.read_csv("data/validation.csv")
    df = clean_loads(train_raw)
    val_df = clean_loads(val_raw)

    cv_out, f3_df = run_temporal_cv(df)
    city_out = run_unseen_city_stress_test(df)
    q_ablation = run_quote_signal_ablation(df)

    results = {
        "temporal_cv": cv_out,
        "unseen_city_stress_test": city_out,
        "quote_signal_ablation": q_ablation,
    }

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with open(artifacts_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    save_report_figures(df, val_df, cv_out, f3_df, artifacts_dir / "figures")

    print("\n=== MEAN 3-FOLD TEMPORAL CV (INLIERS) ===", flush=True)
    for mname, sc in cv_out["mean_cv"].items():
        inl = sc["inliers"]
        al = sc["all"]
        print(
            f"{mname:10s} | INL RMSE={inl['rmse']:.2f} MAE={inl['mae']:.2f} R2={inl['r2']:.5f} MAPE={inl['mape_pct']:.2f}% | ALL RMSE={al['rmse']:.2f} MAE={al['mae']:.2f}",
            flush=True,
        )
    print("\n=== UNSEEN-CITY STRESS TEST ===", flush=True)
    print("Unseen cities:", city_out["unseen_inliers"], flush=True)
    print("Seen cities:  ", city_out["seen_inliers"], flush=True)
    print("\n=== QUOTE_SIGNAL ABLATION ===", flush=True)
    for k, v in q_ablation.items():
        print(f"{k:36s}: RMSE={v['rmse']:.2f}, MAE={v['mae']:.2f}, R2={v['r2']:.5f}", flush=True)


if __name__ == "__main__":
    main()
