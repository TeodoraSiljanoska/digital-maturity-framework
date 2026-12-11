"""Rolling-origin evaluation with a target that uses no information after the forecast origin.

    python scripts/run_knowledge_layer.py   # rolling-origin run of the main evaluation
    python scripts/point_in_time_check.py

The main evaluation forecasts a DMI whose min-max scale comes from the full sample and, on the reconstructed panel,
whose cells include values from an imputer fitted on all years. This check rebuilds the target at every origin T:

1. only published values of X1-X10 of the years up to T + 1 are used, carried forward by at most two years
   (the carry never looks ahead, and no imputer is fitted);
2. the min-max scale of every indicator comes from the years up to T only, so the value of T + 1 may fall outside
   0-100;
3. pillars and the DMI follow config/index.yaml (mean of available constituents, equal weights renormalised over the
   available pillars), as in src/index/build.py.

Predictors, models and hyperparameters are those of knowledge_layer.timeseries (predictors of year t - 1 built from
published values up to T); the reference forecasts are persistence, random walk with drift and a pooled AR(1) of the
same origin-specific target. Published values are the current vintage of every source: earlier vintages are not
archived, so data revisions after T are still present. Comparisons use the country-cluster bootstrap and Holm
adjustment of scripts/robustness_checks.py.

Writes outputs/knowledge_layer/timeseries/point_in_time.csv and point_in_time_predictions.csv.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_layer import timeseries  # noqa: E402

KL = ROOT / "outputs" / "knowledge_layer"
KEYS = ["country_iso3", "year"]
XS = [f"X{i}" for i in range(1, 11)]
CARRY = 2


def _robustness():
    spec = importlib.util.spec_from_file_location("robustness_checks", ROOT / "scripts" / "robustness_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def origin_target(panel: pd.DataFrame, origin: int, cfg: dict) -> pd.Series:
    """DMI of the years up to origin + 1 from published values, scaled on the years up to the origin."""
    win = panel[panel["year"] <= origin + 1].sort_values(KEYS).copy()
    for c in XS:
        win[c] = win.groupby("country_iso3")[c].transform(lambda s: s.ffill(limit=CARRY))
    past = win["year"] <= origin
    pillars = {}
    for name, spec in cfg["pillars"].items():
        normed = []
        for c in spec["indicators"]:
            lo, hi = win.loc[past, c].min(), win.loc[past, c].max()
            if pd.isna(lo) or pd.isna(hi):
                continue                                     # not yet published at this origin
            if hi == lo:
                normed.append(win[c].where(win[c].isna(), 50.0))
            else:
                normed.append(100.0 * (win[c] - lo) / (hi - lo))
        pillars[name] = pd.concat(normed, axis=1).mean(axis=1, skipna=True) if normed else pd.Series(np.nan, index=win.index)
    vals = pd.DataFrame(pillars)
    w = pd.Series(cfg["default_weights"], dtype=float)[vals.columns]
    avail = vals.notna()
    dmi = (vals.fillna(0.0) * w).sum(axis=1) / (avail * w).sum(axis=1)
    dmi[~avail.any(axis=1)] = np.nan
    return pd.Series(dmi.to_numpy(), index=pd.MultiIndex.from_frame(win[KEYS]), name="DMI")


def load_inputs():
    """Index configuration, published values of X1-X10 (target) and published values of the predictors."""
    cfg = yaml.safe_load(open(ROOT / "config" / "index.yaml", encoding="utf-8"))
    feats = pd.read_parquet(ROOT / "data" / "processed" / "panel_features.parquet").sort_values(KEYS).reset_index(drop=True)
    prov = pd.read_parquet(ROOT / "data" / "processed" / "cell_provenance.parquet").sort_values(KEYS).reset_index(drop=True)
    assert (feats[KEYS].values == prov[KEYS].values).all()
    panel = feats[KEYS].copy()
    for c in XS:
        panel[c] = feats[c].where(prov[c] == "official")
    return cfg, panel, timeseries.official_values(ROOT)


def forecast_origin(panel: pd.DataFrame, official: pd.DataFrame, origin: int, cfg: dict, models: dict):
    """Forecasts of origin + 1 made at the origin, and the design they were fitted on (None if nothing to forecast).

    Version 3.8.0 moved this block out of main() unchanged, so that scripts/temporal_invariance_check.py runs the
    same code on perturbed data.
    """
    feat_cols = [f"{c}_lag1" for c in timeseries.CORE]
    target = origin_target(panel, origin, cfg)
    df = timeseries._design(official, target, origin)
    df = df.dropna(subset=["y", "y_lag1"])
    train, test = df[df["year"] <= origin].copy(), df[df["year"] == origin + 1].copy()
    if test.empty:
        return None
    med = train[feat_cols].median()
    xtr, xte = train[feat_cols].fillna(med), test[feat_cols].fillna(med)
    keep = [c for c in feat_cols if xtr[c].notna().all()]
    xtr, xte = xtr[keep], xte[keep]
    out = test[KEYS + ["y", "y_lag1"]].copy()
    out["origin"] = origin
    out["pred_persistence"] = test["y_lag1"].to_numpy()
    drift = float((train["y"] - train["y_lag1"]).mean())
    slope, intercept = np.polyfit(train["y_lag1"].to_numpy(), train["y"].to_numpy(), 1)
    out["pred_drift"] = test["y_lag1"].to_numpy() + drift
    out["pred_ar1"] = intercept + slope * test["y_lag1"].to_numpy()
    for name, make in models.items():
        m = make()
        m.fit(xtr.to_numpy(), train["y"].to_numpy())
        out[f"pred_{name}"] = m.predict(xte.to_numpy())
        if name in ("ridge", "catboost"):
            m2 = make()
            m2.fit(np.column_stack([xtr.to_numpy(), train["y_lag1"].to_numpy()]), train["y"].to_numpy())
            out[f"pred_{name}_arx"] = m2.predict(np.column_stack([xte.to_numpy(), test["y_lag1"].to_numpy()]))
    design = {"x_train": xtr, "y_train": train[KEYS + ["y", "y_lag1"]], "x_test": xte}
    return out, design


def main() -> None:
    cfg, panel, official = load_inputs()
    models = timeseries._models(42)
    rows = []
    for origin in timeseries.ORIGINS:
        res = forecast_origin(panel, official, origin, cfg, models)
        if res is None:
            continue
        out, design = res
        rows.append(out)
        print(f"origin {origin}: train {len(design['x_train'])}, test {len(out)}", flush=True)
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(KL / "timeseries" / "point_in_time_predictions.csv", index=False)
    rc = _robustness()
    name = "DMI_point_in_time"
    mods = [c[len("pred_"):] for c in pred.columns if c.startswith("pred_") and c[len("pred_"):] not in ("persistence", "drift", "ar1")]
    res = pd.concat([
        rc.compare(pred, ["drift", "ar1"], "persistence", name, "point_in_time_references"),
        rc.compare(pred, mods, "persistence", name, "point_in_time_vs_persistence"),
        rc.compare(pred, mods, "ar1", name, "point_in_time_vs_ar1"),
    ], ignore_index=True)
    res.to_csv(KL / "timeseries" / "point_in_time.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.drop(columns=["n_years", "n_countries", "sign_test_p"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
