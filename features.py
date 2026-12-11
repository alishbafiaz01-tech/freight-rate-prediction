"""Cleaning and feature engineering for the freight rate model."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_MAP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

# Calendar features (month, day of year, ...) were tested and REMOVED: with a forward-in-time split they
# hurt (the model memorises the training months and cannot extrapolate to Nov/Dec). market_index already
# carries the time-varying market signal.
FEATURES = [
    "distance", "log_distance", "equipment_code", "weight_abs", "weight_missing",
    "market_index", "market_index_missing", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "haversine", "dlat", "dlon",
]


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Median market_index per date, from the FEATURE column of the given frames (never labels).

    Used to impute missing market_index values; dates with no observation are interpolated.
    """
    rows = pd.concat([f[["date", "market_index"]] for f in frames])
    daily = rows.groupby("date")["market_index"].median()
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full).interpolate(limit_direction="both")


def build_features(df: pd.DataFrame, daily_mi: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    date = pd.to_datetime(df["date"])
    out["distance"] = df["distance"].astype(float)
    out["log_distance"] = np.log(out["distance"])
    out["equipment_code"] = df["equipment"].map(EQUIPMENT_MAP).astype(float)

    # weight: ~0.6% of values are negative (sign errors; |weight| is symmetric and within 5,000-47,500),
    # so take abs. Missing stays NaN (LightGBM/HGB handle it natively) plus a missing flag.
    out["weight_abs"] = df["weight"].abs()
    out["weight_missing"] = df["weight"].isna().astype(float)

    # market_index: ~0.8% missing -> that day's median, with a flag.
    mi_daily = pd.Series(date.map(daily_mi).astype(float).values, index=df.index)
    out["market_index_missing"] = df["market_index"].isna().astype(float)
    out["market_index"] = df["market_index"].fillna(mi_daily)
    out["quote_signal"] = df["quote_signal"]

    # Coordinates / geometry instead of city names: validation contains 8 cities never seen in training.
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        out[c] = df[c]
    out["haversine"] = haversine(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    out["dlat"] = df["delivery_lat"] - df["pickup_lat"]
    out["dlon"] = df["delivery_lon"] - df["pickup_lon"]
    return out[FEATURES]


def flag_label_outliers(df: pd.DataFrame, lo: float = 1.2, hi: float = 5.0) -> pd.Series:
    """True for rows with an implausible rate per mile (corrupted labels, ~1.4% of training rows).

    Normal loads sit at roughly 1.7-3.5 $/mile; the flagged ones are ~0.3-0.45 or ~10-14 $/mile.
    """
    rpm = df["posted_rate"] / df["distance"]
    return (rpm < lo) | (rpm > hi)
