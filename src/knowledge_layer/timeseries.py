"""Time-series view of the panel: series coverage, publication lag and a
rolling-origin (expanding-window) forecast evaluation of the DMI.

The rolling-origin protocol is leakage-safe by construction. For origin T the
models see only official values of years <= T; gaps are carried inside that
window only (at most two years, as in the main pipeline), the remaining
feature gaps are filled with training medians, and no imputer is fitted. The
target year T + 1 is forecast from predictors of year T. A persistence
forecast (DMI of year T) is the reference every model has to beat.

Since version 3.3.0 the run also scores two reference forecasts that use only
the index's own past, a random walk with drift and a pooled first-order
autoregression. They are fitted on the same expanding window, written to
rolling_origin_reference_predictions.csv and added to
rolling_origin_scores.csv, so that the knowledge graph, the competency
questions and the Power BI project carry them next to the models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from common.io import ensure_dir, write_df, write_json
from common.logging_utils import get_logger
from knowledge_layer.context import series_table

logger = get_logger("dmf.knowledge.timeseries")

CORE = [f"X{i}" for i in range(1, 11)] + ["C1", "C2"]
ORIGINS = list(range(2017, 2025))  # last training year T; forecast year T + 1
KEYS = ["country_iso3", "year"]
REFERENCES = ["drift", "ar1"]  # forecasts from the index's own past, scored next to the models


def official_values(root: Path) -> pd.DataFrame:
    """Values of the processed panel kept only where the cell is published."""
    vals = pd.read_parquet(root / "data/processed/panel_wide_imputed.parquet")
    prov = pd.read_parquet(root / "data/processed/cell_provenance.parquet")
    vals = vals.set_index(["country_iso3", "year"]).sort_index()
    prov = prov.set_index(["country_iso3", "year"]).reindex(vals.index)
    out = vals[CORE].where(prov[CORE] == "official")
    return out.reset_index()


def coverage_by_year(prov: pd.DataFrame, ids: List[str]) -> pd.DataFrame:
    long = prov.melt(id_vars=["country_iso3", "year"], value_vars=ids, var_name="indicator_id", value_name="state")
    tab = long.groupby(["year", "state"]).size().unstack(fill_value=0)
    tab["official_share"] = tab.get("official", 0) / tab.sum(axis=1)
    return tab.reset_index()


def _models(seed: int) -> Dict[str, Callable[[], Any]]:
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    return {
        "ols": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "svr": lambda: make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1)),
        "random_forest": lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "xgboost": lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=seed, n_jobs=2),
        "catboost": lambda: CatBoostRegressor(iterations=500, depth=4, learning_rate=0.05, random_seed=seed, verbose=0, thread_count=2),
    }


def _design(official: pd.DataFrame, target: pd.Series, origin: int, k: int = 2, backfill: bool = True) -> pd.DataFrame:
    """Rows (country, t) with predictors of year t-1 built from data of years <= origin.

    Gaps are carried at most ``k`` years inside the window, forward and backward as
    in the main pipeline. The backward step can give a training row a predictor
    published one or two years after its nominal year (never after ``origin``);
    ``backfill=False`` carries forward only and is used as a sensitivity check.
    """
    win = official[official["year"] <= origin].sort_values(["country_iso3", "year"]).copy()
    for c in CORE:
        if backfill:
            win[c] = win.groupby("country_iso3")[c].transform(lambda s: s.ffill(limit=k).bfill(limit=k))
        else:
            win[c] = win.groupby("country_iso3")[c].transform(lambda s: s.ffill(limit=k))
    feats = win.rename(columns={c: f"{c}_lag1" for c in CORE})
    feats["year"] = feats["year"] + 1
    df = feats.merge(target.rename("y").reset_index(), on=["country_iso3", "year"], how="inner")
    lagged_y = target.rename("y_lag1").reset_index()
    lagged_y["year"] = lagged_y["year"] + 1
    df = df.merge(lagged_y, on=["country_iso3", "year"], how="left")
    return df


def rolling_origin(root: Path, target_name: str, target: pd.Series, seed: int = 42, backfill: bool = True,
                   min_coverage: float = 0.0) -> pd.DataFrame:
    """Expanding-window forecasts of ``target`` for every origin in ``ORIGINS``.

    ``backfill`` and ``min_coverage`` exist for the sensitivity checks in
    ``scripts/robustness_checks.py``; their defaults reproduce the published run.
    A predictor observed in less than ``min_coverage`` of the training rows is
    left out for that origin instead of being filled with its training median.
    """
    official = official_values(root)
    feat_cols = [f"{c}_lag1" for c in CORE]
    preds: List[pd.DataFrame] = []
    models = _models(seed)
    for T in ORIGINS:
        df = _design(official, target, T, backfill=backfill)
        train = df[df["year"] <= T].copy()
        test = df[df["year"] == T + 1].copy()
        if test.empty:
            continue
        med = train[feat_cols].median()
        Xtr = train[feat_cols].fillna(med)
        Xte = test[feat_cols].fillna(med)
        # columns with no published value in the window carry no information
        keep = [c for c in feat_cols if Xtr[c].notna().all()]
        if min_coverage > 0:
            observed = train[feat_cols].notna().mean()
            keep = [c for c in keep if observed[c] >= min_coverage]
        Xtr, Xte = Xtr[keep], Xte[keep]
        out = test[["country_iso3", "year", "y", "y_lag1"]].copy()
        out["origin"] = T
        out["n_train"] = len(train)
        out["pred_persistence"] = test["y_lag1"].values
        for name, make in models.items():
            m = make()
            m.fit(Xtr.values, train["y"].values)
            out[f"pred_{name}"] = m.predict(Xte.values)
            # ARX variant: the same learner with the target's own lag as an extra input
            if name in ("ridge", "catboost"):
                m2 = make()
                Xtr2 = np.column_stack([Xtr.values, train["y_lag1"].values])
                Xte2 = np.column_stack([Xte.values, test["y_lag1"].values])
                ok = ~np.isnan(Xtr2).any(axis=1)
                m2.fit(Xtr2[ok], train["y"].values[ok])
                out[f"pred_{name}_arx"] = m2.predict(Xte2)
        preds.append(out)
        logger.info("rolling origin %s T=%d: train=%d test=%d", target_name, T, len(train), len(test))
    res = pd.concat(preds, ignore_index=True)
    res["target"] = target_name
    return res


def score(preds: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    models = [c[len("pred_"):] for c in preds.columns if c.startswith("pred_")]
    countries = preds["country_iso3"].unique()
    rows = []
    for tgt, g in preds.groupby("target"):
        err = {m: (g[f"pred_{m}"] - g["y"]).to_numpy() for m in models}
        base = err["persistence"]
        idx_by_c = {c: np.where(g["country_iso3"].to_numpy() == c)[0] for c in countries}
        for m in models:
            e = err[m]
            rmse = float(np.sqrt(np.mean(e ** 2)))
            mae = float(np.mean(np.abs(e)))
            per_origin = g.assign(e=e).groupby("origin")["e"].apply(lambda s: np.sqrt(np.mean(s ** 2)))
            base_origin = g.assign(e=base).groupby("origin")["e"].apply(lambda s: np.sqrt(np.mean(s ** 2)))
            wins = int((per_origin < base_origin).sum())
            # country-cluster bootstrap of RMSE(model) - RMSE(persistence)
            diffs = []
            for _ in range(n_boot):
                pick = rng.choice(countries, size=len(countries), replace=True)
                ii = np.concatenate([idx_by_c[c] for c in pick])
                diffs.append(np.sqrt(np.mean(e[ii] ** 2)) - np.sqrt(np.mean(base[ii] ** 2)))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append(
                {
                    "target": tgt,
                    "model": m,
                    "n_forecasts": int(len(e)),
                    "rmse": rmse,
                    "mae": mae,
                    "delta_rmse_vs_persistence": rmse - float(np.sqrt(np.mean(base ** 2))),
                    "delta_ci_low": float(lo),
                    "delta_ci_high": float(hi),
                    "origins_beating_persistence": wins,
                    "n_origins": int(per_origin.size),
                }
            )
    return pd.DataFrame(rows).sort_values(["target", "rmse"])


def reference_forecasts(target: pd.Series, origins: Iterable[int] = ORIGINS) -> pd.DataFrame:
    """Persistence, random walk with drift and a pooled AR(1), all fitted on years <= origin.

    The drift is the mean annual change of the index over all countries in the
    training window; the autoregression has one intercept and one slope for all
    countries, estimated by least squares on the same window. No predictor and
    no value of a later year enters either forecast.
    """
    y = target.rename("y").reset_index()
    lag = y.rename(columns={"y": "y_lag1"}).assign(year=lambda d: d["year"] + 1)
    df = y.merge(lag, on=KEYS, how="inner").dropna(subset=["y", "y_lag1"])
    rows: List[pd.DataFrame] = []
    for origin in origins:
        train, test = df[df["year"] <= origin], df[df["year"] == origin + 1].copy()
        if test.empty:
            continue
        drift = float((train["y"] - train["y_lag1"]).mean())
        slope, intercept = np.polyfit(train["y_lag1"].to_numpy(), train["y"].to_numpy(), 1)
        test["origin"] = origin
        test["pred_persistence"] = test["y_lag1"]
        test["pred_drift"] = test["y_lag1"] + drift
        test["pred_ar1"] = intercept + slope * test["y_lag1"]
        test["drift"], test["ar1_intercept"], test["ar1_slope"] = drift, float(intercept), float(slope)
        rows.append(test)
    return pd.concat(rows, ignore_index=True)


def score_references(refs: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Scores of the reference forecasts against persistence, in the layout of ``score``.

    The country-cluster bootstrap is restarted for every target and its
    resamples are shared by the two forecasts. ``score`` is left untouched, so
    the random stream behind the published intervals of the models does not
    change when the reference forecasts are added.
    """
    rows = []
    for tgt, g in refs.groupby("target", sort=False):
        g = g.reset_index(drop=True)
        rng = np.random.default_rng(seed)
        countries = g["country_iso3"].unique()
        idx = {c: np.where(g["country_iso3"].to_numpy() == c)[0] for c in countries}
        draws = [np.concatenate([idx[c] for c in rng.choice(countries, size=len(countries), replace=True)])
                 for _ in range(n_boot)]
        base = (g["pred_persistence"] - g["y"]).to_numpy()
        base_origin = g.assign(e=base).groupby("origin")["e"].apply(lambda s: np.sqrt(np.mean(s ** 2)))
        for m in REFERENCES:
            e = (g[f"pred_{m}"] - g["y"]).to_numpy()
            diffs = np.array([np.sqrt(np.mean(e[ii] ** 2)) - np.sqrt(np.mean(base[ii] ** 2)) for ii in draws])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            per_origin = g.assign(e=e).groupby("origin")["e"].apply(lambda s: np.sqrt(np.mean(s ** 2)))
            rmse = float(np.sqrt(np.mean(e ** 2)))
            rows.append(
                {
                    "target": tgt,
                    "model": m,
                    "n_forecasts": int(len(e)),
                    "rmse": rmse,
                    "mae": float(np.mean(np.abs(e))),
                    "delta_rmse_vs_persistence": rmse - float(np.sqrt(np.mean(base ** 2))),
                    "delta_ci_low": float(lo),
                    "delta_ci_high": float(hi),
                    "origins_beating_persistence": int((per_origin < base_origin).sum()),
                    "n_origins": int(per_origin.size),
                }
            )
    return pd.DataFrame(rows)


def run(project_root: Path | str) -> Dict[str, Any]:
    root = Path(project_root).resolve()
    out = ensure_dir(root / "outputs" / "knowledge_layer" / "timeseries")
    prov = pd.read_parquet(root / "data/processed/cell_provenance.parquet")
    vals = pd.read_parquet(root / "data/processed/panel_wide_imputed.parquet")
    series = series_table(prov, vals, CORE, vintage_year=2025)
    write_df(series, out / "core_series.csv")
    cov = coverage_by_year(prov, CORE)
    write_df(cov, out / "core_coverage_by_year.csv")

    dmi_v3 = pd.read_parquet(root / "data/processed/dmi_panel.parquet").set_index(["country_iso3", "year"])["DMI"]
    dmi_v3b = pd.read_parquet(root / "versions/v3b_official_only/data_processed/dmi_panel.parquet").set_index(["country_iso3", "year"])["DMI"]
    targets = {"DMI_mice": dmi_v3, "DMI_official_only": dmi_v3b}
    preds = pd.concat([rolling_origin(root, name, target) for name, target in targets.items()], ignore_index=True)
    write_df(preds, out / "rolling_origin_predictions.csv")
    refs = pd.concat([reference_forecasts(target).assign(target=name) for name, target in targets.items()], ignore_index=True)
    # the reference forecasts are scored on the same 96 forecasts and against the same persistence values
    both = preds.merge(refs[KEYS + ["target", "pred_persistence"]], on=KEYS + ["target"], how="outer", suffixes=("", "_ref"))
    assert len(both) == len(preds) == len(refs) and np.allclose(both["pred_persistence"], both["pred_persistence_ref"])
    write_df(refs, out / "rolling_origin_reference_predictions.csv")
    scores = pd.concat([score(preds), score_references(refs)], ignore_index=True).sort_values(["target", "rmse"])
    write_df(scores, out / "rolling_origin_scores.csv")
    write_json(out / "rolling_origin_protocol.json", {
        "origins": ORIGINS,
        "forecast_years": [t + 1 for t in ORIGINS],
        "features": [f"{c}_lag1" for c in CORE],
        "carry_max_years": 2,
        "feature_gap_fill": "training-set median",
        "imputer": "none",
        "bootstrap": "country-cluster, 2000 draws",
        "reference_forecasts": {
            "persistence": "DMI of year T",
            "drift": "DMI of year T plus the mean annual change of the index in the training window (all countries)",
            "ar1": "pooled first-order autoregression of the index, least squares on the training window",
            "bootstrap": "restarted per target with the same seed; the same resamples for both reference forecasts",
        },
    })
    return {"n_series": int(len(series)), "scores": scores.to_dict(orient="records")}
