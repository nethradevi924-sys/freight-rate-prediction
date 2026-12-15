from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


EARTH_RADIUS_MILES = 3958.8
EQUIPMENT_MAP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
REFERENCE_DATE = pd.Timestamp("2025-01-01")
US_CENTER_LAT = 37.5
US_CENTER_LON = -92.0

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
    """Strictly training-derived statistics and lookup tables for inference."""

    weight_median: float
    market_index_median: float
    equipment_mode: str
    center_lat: float
    center_lon: float
    dow_market_index: dict[int, float]
    city_coords: dict[str, tuple[float, float]]
    daily_market_index: dict[str, float]


def _haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    a = (
        np.sin((lat2_r - lat1_r) / 2.0) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * np.sin((lon2_r - lon1_r) / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _assert_no_inf(df: pd.DataFrame, columns: list[str]) -> None:
    for col in columns:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            if np.isinf(vals).any():
                raise ValueError(f"Non-finite (infinite) values encountered in column '{col}'.")


def clean_loads(
    df: pd.DataFrame, allow_unknown_equipment: bool = False
) -> pd.DataFrame:
    """Clean load records without target leakage:
    - Validate finite positive distances and reject infinite numeric values.
    - Handle missing equipment (marked for mode imputation) and reject
      unexpected equipment categories unless allow_unknown_equipment=True.
    - Normalize sign-flipped negative weights with an explicit indicator.
    - Preserve raw market_index missingness so imputation uses training-safe
      same-day peer medians (>= 2 peers) or ReferenceStats fallbacks.
    - Exclude quote_signal downstream due to regime inversion/noise collapse.
    """
    out = df.copy()
    _assert_no_inf(
        out,
        [
            "distance",
            "weight",
            "market_index",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "posted_rate",
        ],
    )

    dist_vals = pd.to_numeric(out["distance"], errors="coerce")
    if dist_vals.isna().any() or not np.isfinite(dist_vals).all() or (dist_vals <= 0).any():
        raise ValueError("All rows must have finite positive distance.")
    out["distance"] = dist_vals.astype(float)

    equip_str = out["equipment"].where(out["equipment"].notna(), other=np.nan)
    non_null_equip = set(equip_str.dropna().astype(str))
    unknown_equip = non_null_equip - set(EQUIPMENT_MAP)
    if unknown_equip and not allow_unknown_equipment:
        raise ValueError(f"Unsupported equipment values found: {sorted(unknown_equip)}")

    out["equipment_missing"] = equip_str.isna().astype(float)
    out["equipment_unknown"] = (
        equip_str.notna() & ~equip_str.astype(str).isin(EQUIPMENT_MAP)
    ).astype(float)
    out["equipment_clean"] = equip_str.where(
        equip_str.isna() | equip_str.astype(str).isin(EQUIPMENT_MAP), other=np.nan
    )

    out["date_dt"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date_dt"].isna().any():
        raise ValueError("Invalid date values encountered in clean_loads.")

    out["weight_was_negative"] = (out["weight"] < 0).fillna(False).astype(float)
    out["abs_weight"] = out["weight"].abs()
    out["weight_missing"] = out["weight"].isna().astype(float)

    if "market_index" in out.columns:
        day_counts = out.groupby("date_dt")["market_index"].transform("count")
        day_mi = out.groupby("date_dt")["market_index"].transform("median")
        peer_mi = day_mi.where(day_counts >= 2, np.nan)
        out["market_index_clean"] = out["market_index"].fillna(peer_mi)
        out["market_index_missing"] = out["market_index"].isna().astype(float)
    else:
        out["market_index_clean"] = np.nan
        out["market_index_missing"] = 1.0

    if "posted_rate" in out.columns:
        out["rpm"] = out["posted_rate"] / out["distance"]
    return out


def fit_reference_stats(train_df: pd.DataFrame) -> ReferenceStats:
    """Compute imputation medians, equipment mode, DOW market profiles,
    city coordinates, and daily market index lookup strictly from training data.
    """
    weight_median = float(train_df["abs_weight"].median())
    market_index_median = float(train_df["market_index_clean"].median())
    equip_col = train_df["equipment_clean"] if "equipment_clean" in train_df.columns else train_df["equipment"]
    mode_series = equip_col.dropna().mode()
    equipment_mode = str(mode_series.iloc[0]) if len(mode_series) > 0 else "Dry Van"

    dow_series = (
        train_df.groupby(train_df["date_dt"].dt.dayofweek)["market_index_clean"]
        .median()
        .dropna()
    )
    dow_market_index = {int(k): float(v) for k, v in dow_series.items()}

    city_frames = []
    if {"pickup_lat", "pickup_lon"}.issubset(train_df.columns):
        city_frames.append(
            train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            )
        )
    if {"delivery_lat", "delivery_lon"}.issubset(train_df.columns):
        city_frames.append(
            train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            )
        )
    if city_frames:
        coords_df = (
            pd.concat(city_frames, ignore_index=True)
            .dropna(subset=["city", "lat", "lon"])
            .drop_duplicates("city")
        )
        city_coords = {
            row.city: (float(row.lat), float(row.lon)) for row in coords_df.itertuples()
        }
        center_lat = float(coords_df["lat"].mean()) if len(coords_df) else US_CENTER_LAT
        center_lon = float(coords_df["lon"].mean()) if len(coords_df) else US_CENTER_LON
    else:
        city_coords = {}
        center_lat = US_CENTER_LAT
        center_lon = US_CENTER_LON

    daily_mi: dict[str, float] = {}
    if "market_index_clean" in train_df.columns:
        day_med = (
            train_df.groupby(train_df["date_dt"].dt.strftime("%Y-%m-%d"))[
                "market_index_clean"
            ]
            .median()
            .dropna()
        )
        daily_mi = {str(k): float(v) for k, v in day_med.items()}

    return ReferenceStats(
        weight_median=weight_median,
        market_index_median=market_index_median,
        equipment_mode=equipment_mode,
        center_lat=center_lat,
        center_lon=center_lon,
        dow_market_index=dow_market_index,
        city_coords=city_coords,
        daily_market_index=daily_mi,
    )


def enrich_missing_columns(
    df: pd.DataFrame,
    stats: ReferenceStats,
    daily_market_index_override: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Fill missing city coordinates (falling back safely to training centroid for
    unknown cities), missing equipment (mode fallback), and missing market_index.
    """
    out = df.copy()

    # Coordinate safeguard: handles both absent coordinate columns and partial NaNs
    for side in ("pickup", "delivery"):
        lat_col, lon_col = f"{side}_lat", f"{side}_lon"
        if lat_col not in out.columns:
            out[lat_col] = np.nan
        if lon_col not in out.columns:
            out[lon_col] = np.nan

    coords_missing = (
        out["pickup_lat"].isna()
        | out["pickup_lon"].isna()
        | out["delivery_lat"].isna()
        | out["delivery_lon"].isna()
    ).astype(float)

    for side in ("pickup", "delivery"):
        lat_col, lon_col = f"{side}_lat", f"{side}_lon"
        if out[lat_col].isna().any() or out[lon_col].isna().any():
            mapped_lat = out[side].map(
                lambda c: stats.city_coords.get(c, (stats.center_lat, stats.center_lon))[0]
            )
            mapped_lon = out[side].map(
                lambda c: stats.city_coords.get(c, (stats.center_lat, stats.center_lon))[1]
            )
            out[lat_col] = out[lat_col].fillna(mapped_lat)
            out[lon_col] = out[lon_col].fillna(mapped_lon)
    out["coords_missing"] = coords_missing

    if "equipment_clean" in out.columns:
        out["equipment_clean"] = out["equipment_clean"].fillna(stats.equipment_mode)
    else:
        out["equipment_clean"] = out["equipment"].fillna(stats.equipment_mode)

    if out["market_index_clean"].isna().any():
        date_keys = out["date_dt"].dt.strftime("%Y-%m-%d")
        if daily_market_index_override is not None:
            out["market_index_clean"] = out["market_index_clean"].fillna(
                date_keys.map(daily_market_index_override)
            )
        out["market_index_clean"] = out["market_index_clean"].fillna(
            date_keys.map(stats.daily_market_index)
        )
        dow_fallback = out["date_dt"].dt.dayofweek.map(stats.dow_market_index)
        out["market_index_clean"] = out["market_index_clean"].fillna(dow_fallback)
        out["market_index_clean"] = out["market_index_clean"].fillna(
            stats.market_index_median
        )
    return out


def filter_training_inliers(
    train_df: pd.DataFrame, min_rpm: float = 1.3, max_rpm: float = 3.7
) -> pd.DataFrame:
    """Exclude synthetic target corruption outliers (~1.41% of rows) during training."""
    mask = (train_df["rpm"] >= min_rpm) & (train_df["rpm"] <= max_rpm)
    return train_df.loc[mask].copy()


def build_feature_matrix(
    df: pd.DataFrame,
    stats: ReferenceStats,
    daily_market_index_override: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Engineer physical, spatial, route-geometry, market, and calendar features."""
    d = enrich_missing_columns(
        df, stats, daily_market_index_override=daily_market_index_override
    )
    w = d["abs_weight"].fillna(stats.weight_median).to_numpy(dtype=float)
    mi = d["market_index_clean"].fillna(stats.market_index_median).to_numpy(dtype=float)
    dist = d["distance"].to_numpy(dtype=float)

    plat = d["pickup_lat"].to_numpy(dtype=float)
    plon = d["pickup_lon"].to_numpy(dtype=float)
    dlat_c = d["delivery_lat"].to_numpy(dtype=float)
    dlon_c = d["delivery_lon"].to_numpy(dtype=float)
    mid_lat = 0.5 * (plat + dlat_c)
    mid_lon = 0.5 * (plon + dlon_c)

    hav = _haversine_miles(plat, plon, dlat_c, dlon_c)
    lat1_r, lon1_r = np.radians(plat), np.radians(plon)
    lat2_r, lon2_r = np.radians(dlat_c), np.radians(dlon_c)
    dlon_r = lon2_r - lon1_r
    bearing = np.arctan2(
        np.sin(dlon_r) * np.cos(lat2_r),
        np.cos(lat1_r) * np.sin(lat2_r)
        - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon_r),
    )

    pickup_center_dist = _haversine_miles(
        plat, plon, np.full_like(plat, US_CENTER_LAT), np.full_like(plon, US_CENTER_LON)
    )
    delivery_center_dist = _haversine_miles(
        dlat_c,
        dlon_c,
        np.full_like(dlat_c, US_CENTER_LAT),
        np.full_like(dlon_c, US_CENTER_LON),
    )

    dt = d["date_dt"].dt.normalize()
    days_since_ref = (dt - REFERENCE_DATE).dt.days.to_numpy(dtype=float)
    dow = dt.dt.dayofweek.to_numpy(dtype=float)
    dom = dt.dt.day.to_numpy(dtype=float)
    dim = dt.dt.days_in_month.to_numpy(dtype=float)

    q_start = dt.dt.to_period("Q").dt.start_time.dt.normalize()
    q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
    days_in_q = (q_end - q_start).dt.days.to_numpy(dtype=float)
    doq = (dt - q_start).dt.days.to_numpy(dtype=float)
    q_prog = doq / np.maximum(days_in_q, 1.0)
    days_to_qend = (q_end - dt).dt.days.to_numpy(dtype=float)

    dlat_diff = dlat_c - plat
    dlon_diff = dlon_c - plon
    equip_clean = d["equipment_clean"]

    X = pd.DataFrame(
        {
            "distance": dist,
            "log_dist": np.log(dist),
            "inv_dist": 1.0 / dist,
            "sqrt_dist": np.sqrt(dist),
            "short_haul_250": np.maximum(0.0, 250.0 - dist) / 250.0,
            "short_haul_500": np.maximum(0.0, 500.0 - dist) / 500.0,
            "abs_weight": w,
            "weight_10k": w / 10_000.0,
            "weight_per_100mi": (w / 10_000.0) / np.maximum(dist / 100.0, 0.7),
            "weight_missing": d["weight_missing"].to_numpy(dtype=float),
            "weight_was_negative": d["weight_was_negative"].to_numpy(dtype=float),
            "market_index": mi,
            "log_mi": np.log(np.maximum(mi, 0.1)),
            "mi_missing": d["market_index_missing"].to_numpy(dtype=float),
            "equip_code": equip_clean.map(EQUIPMENT_MAP).astype(int),
            "is_reefer": (equip_clean == "Reefer").astype(float).to_numpy(),
            "is_flatbed": (equip_clean == "Flatbed").astype(float).to_numpy(),
            "equipment_missing": d["equipment_missing"].to_numpy(dtype=float),
            "coords_missing": d["coords_missing"].to_numpy(dtype=float),
            "pickup_lat": plat,
            "pickup_lon": plon,
            "delivery_lat": dlat_c,
            "delivery_lon": dlon_c,
            "mid_lat": mid_lat,
            "mid_lon": mid_lon,
            "dlat": dlat_diff,
            "dlon": dlon_diff,
            "abs_dlat": np.abs(dlat_diff),
            "abs_dlon": np.abs(dlon_diff),
            "dlat_x_dlon": dlat_diff * dlon_diff,
            "sin_bearing": np.sin(bearing),
            "cos_bearing": np.cos(bearing),
            "pickup_center_dist": pickup_center_dist,
            "delivery_center_dist": delivery_center_dist,
            "hav_dist": hav,
            "circuity": dist / np.maximum(hav, 1.0),
            "dow": dow,
            "sin_dow": np.sin(2.0 * np.pi * dow / 7.0),
            "cos_dow": np.cos(2.0 * np.pi * dow / 7.0),
            "is_weekend": (dow >= 5).astype(float),
            "dom": dom,
            "month_prog": (dom - 1.0) / np.maximum(dim - 1.0, 1.0),
            "doq": doq,
            "q_prog": q_prog,
            "days_to_qend": days_to_qend,
            "qend_ramp": np.maximum(0.0, 1.0 - days_to_qend / 21.0),
            "qend_exp": np.exp(-days_to_qend / 10.0),
            "sin_q1": np.sin(2.0 * np.pi * q_prog),
            "cos_q1": np.cos(2.0 * np.pi * q_prog),
            "t_year": days_since_ref / 365.0,
        },
        index=d.index,
    )
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    return X
