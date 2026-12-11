"""End-to-end pipeline: time-based validation -> final fit -> validation predictions -> December inputs.

Usage:  python run.py
Outputs (project root): validation_predictions.csv, data/december_chart_inputs.csv (filled),
                        reports/cv_metrics.csv, reports/holdout_metrics.txt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FEATURES, build_features, daily_market_index, flag_label_outliers

DATA = Path("data")
REPORTS = Path("reports")
MODEL_PARAMS = dict(max_iter=1200, learning_rate=0.02, max_leaf_nodes=63, min_samples_leaf=30,
                    l2_regularization=1.0, random_state=0)


def make_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**MODEL_PARAMS)


def fit(X: pd.DataFrame, rate: np.ndarray, distance: np.ndarray) -> HistGradientBoostingRegressor:
    """Target is log(rate per mile); predictions are exp(.) * distance."""
    return make_model().fit(X, np.log(rate / distance))


def predict(model, X: pd.DataFrame, distance: np.ndarray) -> np.ndarray:
    return np.exp(model.predict(X)) * distance


def metrics(y, p) -> dict:
    return {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAPE_%": 100 * np.mean(np.abs(y - p) / y), "MedAPE_%": 100 * np.median(np.abs(y - p) / y)}


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate-per-mile by equipment and distance band (benchmark to beat)."""
    bins = [0, 150, 300, 600, 1000, 1500, 2000, 5000]
    g = train.assign(b=pd.cut(train.distance, bins), r=train.posted_rate / train.distance)
    med = g.groupby(["equipment", "b"], observed=True).r.median()
    k = test.assign(b=pd.cut(test.distance, bins))
    r = k.join(med, on=["equipment", "b"]).r.fillna(g.r.median())
    return r.values * test.distance.values


def time_based_validation(tr: pd.DataFrame, X: pd.DataFrame, outlier: np.ndarray) -> pd.DataFrame:
    """Forward-chaining folds: the model only ever trains on dates strictly BEFORE the test window."""
    folds = [("train Jan-Apr -> test May-Jun", "2025-05-01", "2025-07-01"),
             ("train Jan-Jun -> test Jul-Aug", "2025-07-01", "2025-09-01"),
             ("train Jan-Aug -> test Sep-Oct (final hold-out)", "2025-09-01", "2025-11-01")]
    rows = []
    y, d = tr.posted_rate.values, tr.distance.values
    for name, start, end in folds:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        train_mask = (tr.date < start).values & ~outlier          # outlier labels excluded from training
        test_mask = ((tr.date >= start) & (tr.date < end)).values  # test keeps ALL rows (honest scoring)
        model = fit(X[train_mask], y[train_mask], d[train_mask])
        preds = {"GBM (final model)": predict(model, X[test_mask], d[test_mask]),
                 "Baseline (median $/mile)": baseline(tr[train_mask], tr[test_mask])}
        for label, p in preds.items():
            rows.append({"fold": name, "model": label, "rows": int(test_mask.sum()),
                         **{f"all_{k}": v for k, v in metrics(y[test_mask], p).items()},
                         **{f"clean_{k}": v for k, v in metrics(y[test_mask & ~outlier], p[~outlier[test_mask]]).items()}})
    return pd.DataFrame(rows)


def december_inputs(model, tr: pd.DataFrame, va: pd.DataFrame, daily_mi: pd.Series) -> pd.DataFrame:
    """Fill predicted_rate for the fixed Lexington -> Fort Wayne scenario; only the date changes.

    The CSV has no market_index / quote_signal / coordinates, so they are taken from data we do have:
    city coordinates from the training/validation files, and market_index / quote_signal as the
    per-date median across validation.csv loads, smoothed with a 7-day rolling mean (input features only -- no labels involved).
    """
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec["date"] = pd.to_datetime(dec["date"])
    coords = pd.concat([tr[["pickup", "pickup_lat", "pickup_lon"]].rename(columns=lambda c: c.replace("pickup_", "").replace("pickup", "city")),
                        va[["pickup", "pickup_lat", "pickup_lon"]].rename(columns=lambda c: c.replace("pickup_", "").replace("pickup", "city"))]
                       ).drop_duplicates("city").set_index("city")
    feat = dec.copy()
    feat["pickup_lat"], feat["pickup_lon"] = dec.pickup.map(coords["lat"]), dec.pickup.map(coords["lon"])
    feat["delivery_lat"], feat["delivery_lon"] = dec.delivery.map(coords["lat"]), dec.delivery.map(coords["lon"])
    # per-date median over validation loads, then a centred 7-day rolling mean to remove day-to-day sampling noise
    per_day = (va.groupby("date")[["market_index", "quote_signal"]].median()
                 .rolling(7, center=True, min_periods=1).mean())
    feat["market_index"] = feat.date.map(per_day["market_index"])
    feat["quote_signal"] = feat.date.map(per_day["quote_signal"])
    if feat[["pickup_lat", "delivery_lat", "market_index", "quote_signal"]].isna().any().any():
        raise SystemExit("Could not build December features (missing coordinates or per-day signals).")
    X = build_features(feat, daily_mi)
    dec["predicted_rate"] = np.round(predict(model, X, dec.distance.values.astype(float)), 2)
    return dec.assign(date=dec.date.dt.strftime("%Y-%m-%d"))


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    tr = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    va = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")

    daily_mi = daily_market_index(tr, va)
    X_tr, X_va = build_features(tr, daily_mi), build_features(va, daily_mi)
    outlier = flag_label_outliers(tr).values
    print(f"Training rows: {len(tr):,} | corrupted-label rows excluded from fitting: {outlier.sum()}")

    # 1) time-based validation
    cv = time_based_validation(tr, X_tr, outlier)
    cv.round(3).to_csv(REPORTS / "cv_metrics.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(cv.round(2).to_string(index=False))

    # 2) final model on ALL cleaned development data
    keep = ~outlier
    final = fit(X_tr[keep], tr.posted_rate.values[keep], tr.distance.values[keep])

    # 3) validation predictions, in template order
    va_pred = pd.DataFrame({"load_id": va.load_id, "predicted_rate": np.round(predict(final, X_va, va.distance.values), 2)})
    out = template[["load_id"]].merge(va_pred, on="load_id", how="left", validate="one_to_one")
    assert out.predicted_rate.notna().all() and len(out) == 12_000 and (out.predicted_rate > 0).all()
    out.to_csv("validation_predictions.csv", index=False)
    print("Saved validation_predictions.csv", out.shape)

    # 4) December chart inputs
    dec = december_inputs(final, tr, va, daily_mi)
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False)   # same file/columns as provided, predicted_rate filled
    print("Saved data/december_chart_inputs.csv (predicted_rate filled)")
    print(dec.predicted_rate.describe().round(2))


if __name__ == "__main__":
    main()
