"""Classical forecasts for short series (ETS and Theta) on the 96 rolling-origin forecasts of the main evaluation.

    python scripts/run_knowledge_layer.py     # rolling_origin_reference_predictions.csv
    python scripts/classical_baselines.py

For every origin T (2017-2024), country and target (DMI_mice, DMI_official_only) three univariate methods are fitted
on the country's own index up to T (the contiguous run of years that ends at T) and forecast T + 1:

* ses: simple exponential smoothing, ETS(A,N,N);
* holt_damped: additive damped trend, ETS(A,Ad,N);
* theta: the Theta method (statsmodels ThetaModel, no seasonality).

Parameters are estimated by statsmodels on each window; nothing is tuned on later years. A window shorter than four
years falls back to persistence (counted in the output). The forecasts are compared with persistence and with the
pooled AR(1) of the main run by the country-cluster bootstrap and Holm adjustment of scripts/robustness_checks.py.

Writes outputs/knowledge_layer/timeseries/classical_baselines.csv and classical_baselines_predictions.csv.
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TS = ROOT / "outputs" / "knowledge_layer" / "timeseries"
KEYS = ["country_iso3", "year"]
METHODS = ("ses", "holt_damped", "theta")
MIN_LEN = 4


def _rc():
    spec = importlib.util.spec_from_file_location("robustness_checks", ROOT / "scripts" / "robustness_checks.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def window(series: pd.Series, origin: int) -> np.ndarray:
    """The contiguous run of observed years that ends at ``origin``."""
    s = series[series.index <= origin]
    vals = []
    for y in range(origin, int(s.index.min()) - 1, -1):
        v = s.get(y, np.nan)
        if pd.isna(v):
            break
        vals.append(float(v))
    return np.array(vals[::-1])


def forecast(h: np.ndarray, method: str) -> float:
    from statsmodels.tsa.forecasting.theta import ThetaModel
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "ses":
            return float(ExponentialSmoothing(h, trend=None, initialization_method="estimated").fit().forecast(1)[0])
        if method == "holt_damped":
            return float(ExponentialSmoothing(h, trend="add", damped_trend=True,
                                              initialization_method="estimated").fit().forecast(1)[0])
        if method == "theta":
            return float(np.asarray(ThetaModel(h, period=1, deseasonalize=False).fit().forecast(1))[0])
    raise ValueError(method)


def main() -> None:
    refs = pd.read_csv(TS / "rolling_origin_reference_predictions.csv")
    targets = {
        "DMI_mice": pd.read_parquet(ROOT / "data/processed/dmi_panel.parquet"),
        "DMI_official_only": pd.read_parquet(ROOT / "versions/v3b_official_only/data_processed/dmi_panel.parquet"),
    }
    rows, fallbacks = [], {}
    for name, panel in targets.items():
        series = {c: g.set_index("year")["DMI"].sort_index() for c, g in panel.groupby("country_iso3")}
        part = refs[refs["target"] == name].copy()
        assert len(part) == 96
        for m in METHODS:
            preds, fb = [], 0
            for r in part.itertuples(index=False):
                h = window(series[r.country_iso3], int(r.origin))
                assert len(h) and abs(h[-1] - r.y_lag1) < 1e-9          # the window ends at the persistence value
                if len(h) < MIN_LEN:
                    preds.append(float(h[-1]))
                    fb += 1
                else:
                    preds.append(forecast(h, m))
            part[f"pred_{m}"] = preds
            fallbacks[(name, m)] = fb
        rows.append(part)
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(TS / "classical_baselines_predictions.csv", index=False)
    rc = _rc()
    res = []
    for name in targets:
        p = pred[pred["target"] == name]
        for comp in ("persistence", "ar1"):
            res.append(rc.compare(p, list(METHODS), comp, name, f"classical_vs_{comp}"))
    out = pd.concat(res, ignore_index=True)
    out["persistence_fallbacks"] = [fallbacks[(t, m)] for t, m in zip(out["target"], out["model"])]
    out.to_csv(TS / "classical_baselines.csv", index=False)
    pd.set_option("display.width", 220)
    print(out[["target", "model", "comparator", "rmse", "rmse_comparator", "delta_rmse", "ci_low", "ci_high", "p_holm",
               "years_better", "persistence_fallbacks"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
