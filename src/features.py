from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


EARTH_RADIUS_MILES = 3958.8
EQUIPMENT_MAP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

# Parametric linear backbone features used by Ridge to capture multiplicative
# base economics, quarter-end seasonality, and extrapolatable secular drift.
BACKBONE_COLS = [
    "log_dist",
    "inv_dist",
    "weight_10k",
    "log_mi",
    "is_reefer",
    "is_flatbed",
    "t_year",
    "qend_ramp",
    "qend_exp",
    "sin_q1",
    "cos_q1",
    "mid_lat",
    "mid_lon",
]


@dataclass
class ReferenceStats:
    """Training-derived statistics and lookup tables for inference-time cleaning."""

    weight_median: float
    market_index_median: float
    city_coords: dict[str, tuple[float, float]]
    daily_market_index: dict[str, float]


def clean_loads(df: pd.DataFrame) -> pd.DataFrame:
    """Clean load records: normalize negative weights, flag missing values,
    impute missing market_index from same-day medians, and drop quote_signal.
    """
    out = df.copy()
    out["date_dt"] = pd.to_datetime(out["date"])
    out["abs_weight"] = out["weight"].abs()
    out["weight_missing"] = out["weight"].isna().astype(float)

    if "market_index" in out.columns:
        day_mi = out.groupby("date_dt")["market_index"].transform("median")
        out["market_index_clean"] = out["market_index"].fillna(day_mi)
        out["market_index_missing"] = out["market_index"].isna().astype(float)
    else:
        out["market_index_clean"] = np.nan
        out["market_index_missing"] = 1.0

    # quote_signal is intentionally excluded: it leaks target rate in months
    # 1-3, 6, 9, is inverted in months 4-5, 7, 10, and degrades to pure
    # uncorrelated noise in month 8 and throughout Nov-Dec validation.
    if "posted_rate" in out.columns:
        out["rpm"] = out["posted_rate"] / out["distance"]
    return out


def fit_reference_stats(
    train_df: pd.DataFrame, extra_coord_df: pd.DataFrame | None = None
) -> ReferenceStats:
    """Compute medians, city coordinates, and daily market index lookup."""
    weight_median = float(train_df["abs_weight"].median())
    market_index_median = float(train_df["market_index_clean"].median())

    coord_sources = [train_df]
    if extra_coord_df is not None:
        coord_sources.append(extra_coord_df)

    city_frames = []
    for src in coord_sources:
        if {"pickup_lat", "pickup_lon"}.issubset(src.columns):
            city_frames.append(
                src[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                )
            )
        if {"delivery_lat", "delivery_lon"}.issubset(src.columns):
            city_frames.append(
                src[["delivery", "delivery_lat", "delivery_lon"]].rename(
                    columns={
                        "delivery": "city",
                        "delivery_lat": "lat",
                        "delivery_lon": "lon",
                    }
                )
            )
    coords_df = pd.concat(city_frames, ignore_index=True).drop_duplicates("city")
    city_coords = {
        row.city: (float(row.lat), float(row.lon)) for row in coords_df.itertuples()
    }

    daily_mi: dict[str, float] = {}
    for src in coord_sources:
        if "market_index_clean" in src.columns:
            day_med = (
                src.groupby(src["date_dt"].dt.strftime("%Y-%m-%d"))[
                    "market_index_clean"
                ]
                .median()
                .dropna()
            )
            for k, v in day_med.items():
                daily_mi[str(k)] = float(v)

    return ReferenceStats(
        weight_median=weight_median,
        market_index_median=market_index_median,
        city_coords=city_coords,
        daily_market_index=daily_mi,
    )


def enrich_missing_columns(df: pd.DataFrame, stats: ReferenceStats) -> pd.DataFrame:
    """Fill city coordinates and daily market_index when predicting simplified inputs
    such as data/december_chart_inputs.csv.
    """
    out = df.copy()
    if "pickup_lat" not in out.columns:
        out["pickup_lat"] = out["pickup"].map(
            lambda c: stats.city_coords[c][0]
        )
        out["pickup_lon"] = out["pickup"].map(
            lambda c: stats.city_coords[c][1]
        )
    if "delivery_lat" not in out.columns:
        out["delivery_lat"] = out["delivery"].map(
            lambda c: stats.city_coords[c][0]
        )
        out["delivery_lon"] = out["delivery"].map(
            lambda c: stats.city_coords[c][1]
        )

    if out["market_index_clean"].isna().any():
        date_keys = out["date_dt"].dt.strftime("%Y-%m-%d")
        mapped_mi = date_keys.map(stats.daily_market_index)
        out["market_index_clean"] = out["market_index_clean"].fillna(mapped_mi)
    return out


def filter_training_inliers(
    train_df: pd.DataFrame, min_rpm: float = 1.3, max_rpm: float = 3.7
) -> pd.DataFrame:
    """Exclude synthetic target corruption outliers (~1.4% of rows) during training."""
    mask = (train_df["rpm"] >= min_rpm) & (train_df["rpm"] <= max_rpm)
    return train_df.loc[mask].copy()


def build_feature_matrix(df: pd.DataFrame, stats: ReferenceStats) -> pd.DataFrame:
    """Engineer physical, spatial, market, and calendar features."""
    d = enrich_missing_columns(df, stats)
    w = d["abs_weight"].fillna(stats.weight_median).to_numpy(dtype=float)
    mi = d["market_index_clean"].fillna(stats.market_index_median).to_numpy(dtype=float)
    dist = d["distance"].to_numpy(dtype=float)

    plat = d["pickup_lat"].to_numpy(dtype=float)
    plon = d["pickup_lon"].to_numpy(dtype=float)
    dlat_c = d["delivery_lat"].to_numpy(dtype=float)
    dlon_c = d["delivery_lon"].to_numpy(dtype=float)

    lat1, lon1 = np.radians(plat), np.radians(plon)
    lat2, lon2 = np.radians(dlat_c), np.radians(dlon_c)
    a = (
        np.sin((lat2 - lat1) / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    )
    hav = 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    dt = d["date_dt"]
    doy = dt.dt.dayofyear.to_numpy(dtype=float)
    dow = dt.dt.dayofweek.to_numpy(dtype=float)
    dom = dt.dt.day.to_numpy(dtype=float)
    dim = dt.dt.days_in_month.to_numpy(dtype=float)

    q_start = dt.dt.to_period("Q").dt.start_time
    q_end = dt.dt.to_period("Q").dt.end_time
    days_in_q = (q_end - q_start).dt.days.to_numpy(dtype=float)
    doq = (dt - q_start).dt.days.to_numpy(dtype=float)
    q_prog = doq / np.maximum(days_in_q, 1.0)
    days_to_qend = (q_end - dt).dt.days.to_numpy(dtype=float)

    return pd.DataFrame(
        {
            "distance": dist,
            "log_dist": np.log(dist),
            "inv_dist": 1.0 / dist,
            "sqrt_dist": np.sqrt(dist),
            "abs_weight": w,
            "weight_10k": w / 10_000.0,
            "weight_missing": d["weight_missing"].to_numpy(dtype=float),
            "market_index": mi,
            "log_mi": np.log(np.maximum(mi, 0.1)),
            "mi_missing": d["market_index_missing"].to_numpy(dtype=float),
            "equip_code": d["equipment"].map(EQUIPMENT_MAP).astype(int),
            "is_reefer": (d["equipment"] == "Reefer").astype(float).to_numpy(),
            "is_flatbed": (d["equipment"] == "Flatbed").astype(float).to_numpy(),
            "pickup_lat": plat,
            "pickup_lon": plon,
            "delivery_lat": dlat_c,
            "delivery_lon": dlon_c,
            "mid_lat": 0.5 * (plat + dlat_c),
            "mid_lon": 0.5 * (plon + dlon_c),
            "dlat": dlat_c - plat,
            "dlon": dlon_c - plon,
            "abs_dlat": np.abs(dlat_c - plat),
            "abs_dlon": np.abs(dlon_c - plon),
            "hav_dist": hav,
            "circuity": dist / np.maximum(hav, 1.0),
            "dow": dow,
            "dom": dom,
            "month_prog": (dom - 1.0) / np.maximum(dim - 1.0, 1.0),
            "doq": doq,
            "q_prog": q_prog,
            "days_to_qend": days_to_qend,
            "qend_ramp": np.maximum(0.0, 1.0 - days_to_qend / 21.0),
            "qend_exp": np.exp(-days_to_qend / 10.0),
            "sin_q1": np.sin(2.0 * np.pi * q_prog),
            "cos_q1": np.cos(2.0 * np.pi * q_prog),
            "t_year": doy / 365.0,
        },
        index=d.index,
    )
