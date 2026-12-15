from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from src.features import BACKBONE_COLS


class HybridFreightRateModel:
    """Two-stage multiplicative freight rate model on log(rate per mile):
    1. Standardized Ridge backbone captures extrapolatable temporal drift,
       quarter-end seasonality, and base continuous economics.
    2. Weighted GBDT ensemble (LightGBM + XGBoost + CatBoost) learns
       non-linear spatial, distance, weight, and market interactions on the
       detrended log-RPM residual without monotonic time features.
    """

    def __init__(
        self,
        ridge_alpha: float = 10.0,
        weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
        random_state: int = 42,
    ) -> None:
        self.ridge_alpha = ridge_alpha
        self.weights = weights
        self.random_state = random_state
        self.mu_: pd.Series | None = None
        self.sd_: pd.Series | None = None
        self.ridge_: Ridge | None = None
        self.gbdt_cols_: list[str] = []
        self.lgb_model_: lgb.LGBMRegressor | None = None
        self.xgb_model_: xgb.XGBRegressor | None = None
        self.cat_model_: CatBoostRegressor | None = None

    def fit(self, X: pd.DataFrame, rpm: np.ndarray) -> "HybridFreightRateModel":
        y_log_rpm = np.log(np.asarray(rpm, dtype=float))

        X_bb = X[BACKBONE_COLS]
        self.mu_ = X_bb.mean()
        self.sd_ = X_bb.std().replace(0.0, 1.0)
        self.ridge_ = Ridge(alpha=self.ridge_alpha)
        self.ridge_.fit((X_bb - self.mu_) / self.sd_, y_log_rpm)

        base_pred = self.ridge_.predict((X_bb - self.mu_) / self.sd_)
        residual = y_log_rpm - base_pred

        self.gbdt_cols_ = [c for c in X.columns if c != "t_year"]
        X_gbdt = X[self.gbdt_cols_]

        self.lgb_model_ = lgb.LGBMRegressor(
            n_estimators=700,
            learning_rate=0.035,
            num_leaves=63,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.lgb_model_.fit(X_gbdt, residual)

        self.xgb_model_ = xgb.XGBRegressor(
            n_estimators=700,
            learning_rate=0.035,
            max_depth=6,
            min_child_weight=10,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=self.random_state,
            n_jobs=-1,
            tree_method="hist",
        )
        self.xgb_model_.fit(X_gbdt, residual)

        self.cat_model_ = CatBoostRegressor(
            iterations=900,
            learning_rate=0.045,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=self.random_state,
            thread_count=-1,
            verbose=0,
        )
        self.cat_model_.fit(X_gbdt, residual)
        return self

    def predict_components(
        self, X: pd.DataFrame
    ) -> dict[str, np.ndarray]:
        if (
            self.ridge_ is None
            or self.mu_ is None
            or self.sd_ is None
            or self.lgb_model_ is None
            or self.xgb_model_ is None
            or self.cat_model_ is None
        ):
            raise RuntimeError("Model must be fitted before calling predict.")

        base = self.ridge_.predict((X[BACKBONE_COLS] - self.mu_) / self.sd_)
        X_gbdt = X[self.gbdt_cols_]
        p_lgb = self.lgb_model_.predict(X_gbdt)
        p_xgb = self.xgb_model_.predict(X_gbdt)
        p_cat = self.cat_model_.predict(X_gbdt)
        w1, w2, w3 = self.weights
        p_ens = w1 * p_lgb + w2 * p_xgb + w3 * p_cat
        dist = X["distance"].to_numpy(dtype=float)

        return {
            "ridge": np.exp(base) * dist,
            "lgb": np.exp(base + p_lgb) * dist,
            "xgb": np.exp(base + p_xgb) * dist,
            "cat": np.exp(base + p_cat) * dist,
            "ensemble": np.exp(base + p_ens) * dist,
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X)["ensemble"]
