"""Temporal invariance of the rolling-origin evaluation: what is computed at origin T must not change when the data of
the years after T change.

    python scripts/temporal_invariance_check.py

Origin-specific protocol (scripts/point_in_time_check.py). For every origin T (2017-2024) the forecasts of T + 1 are
made three more times with the same code (point_in_time_check.forecast_origin):

* later_perturbed: every published value of the years after T (X1-X10 of the target, X1-X10, C1, C2 of the
  predictors) is multiplied by a random factor between 0.5 and 1.5;
* later_deleted: the values of the years after T + 1 are deleted and those of T + 1 are perturbed as above;
* control_T_perturbed (positive control): only the values of year T are perturbed.

In the first two cases the training design (predictors after the median fill and the column selection, target and
lagged target) must be identical to the unperturbed run, and every forecast (models, persistence, drift, AR(1)) must
agree within TOL = 1e-9: the random forest averages its trees in parallel (n_jobs=-1), so two runs on the same data
can differ in the last bits (about 1e-14). In the control the design must change, which shows that the comparison
can detect a dependence.

Main (retrospective) protocol. Its target comes from the pipeline: the min-max scale of 2012-2025 and, on the
reconstructed panel, an imputer fitted on all years, so it does depend on later years (stated in the paper). Only its
predictor matrices are compared here, built by knowledge_layer.timeseries._design with the median fill and the column
selection of knowledge_layer.timeseries.rolling_origin, for both targets (DMI_mice, DMI_official_only).

Revisions of the published values after T cannot be tested: earlier vintages of the sources are not archived.

Writes outputs/knowledge_layer/timeseries/temporal_invariance.csv (one row per protocol, target, scenario and origin).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_layer import timeseries  # noqa: E402

OUT = ROOT / "outputs" / "knowledge_layer" / "timeseries" / "temporal_invariance.csv"
KEYS = ["country_iso3", "year"]
SCENARIOS = ("later_perturbed", "later_deleted", "control_T_perturbed")
TOL = 1e-9


def _pit():
    spec = importlib.util.spec_from_file_location("point_in_time_check", ROOT / "scripts" / "point_in_time_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def perturb(frame: pd.DataFrame, cols, origin: int, scenario: str, rng: np.random.Generator) -> pd.DataFrame:
    """A copy of ``frame`` in which the values of the scenario's years are changed; missing cells stay missing."""
    out = frame.copy()
    if scenario == "later_perturbed":
        change = out["year"] > origin
    elif scenario == "later_deleted":
        change = out["year"] == origin + 1
    elif scenario == "control_T_perturbed":
        change = out["year"] == origin
    else:
        raise ValueError(scenario)
    for c in cols:
        m = change & out[c].notna()
        v = out.loc[m, c].to_numpy(dtype=float)
        out.loc[m, c] = v * rng.uniform(0.5, 1.5, len(v)) + np.where(v == 0, rng.uniform(0.1, 1.0, len(v)), 0.0)
        if scenario == "later_deleted":
            out.loc[out["year"] > origin + 1, c] = np.nan
    return out


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    return all(np.array_equal(a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float), equal_nan=True)
               if a[c].dtype.kind in "fiub" else a[c].equals(b[c]) for c in a.columns)


def main_design(official: pd.DataFrame, target: pd.Series, origin: int):
    """Training and forecast predictor matrices of the main protocol at one origin, as in rolling_origin."""
    feat_cols = [f"{c}_lag1" for c in timeseries.CORE]
    df = timeseries._design(official, target, origin)
    train, test = df[df["year"] <= origin], df[df["year"] == origin + 1]
    med = train[feat_cols].median()
    xtr, xte = train[feat_cols].fillna(med), test[feat_cols].fillna(med)
    keep = [c for c in feat_cols if xtr[c].notna().all()]
    return xtr[keep].reset_index(drop=True), xte[keep].reset_index(drop=True), train[KEYS + ["y_lag1"]].reset_index(drop=True)


def check_point_in_time(pit, cfg, panel, official, models, origins, seed: int = 2026) -> list:
    rows = []
    for origin in origins:
        base = pit.forecast_origin(panel, official, origin, cfg, models)
        if base is None:
            continue
        b_out, b_des = base
        pred_cols = [c for c in b_out.columns if c.startswith("pred_")]
        for k, scenario in enumerate(SCENARIOS):
            rng = np.random.default_rng(seed + 100 * origin + k)
            p2 = perturb(panel, pit.XS, origin, scenario, rng)
            o2 = perturb(official, timeseries.CORE, origin, scenario, rng)
            out, des = pit.forecast_origin(p2, o2, origin, cfg, models)
            merged = b_out[KEYS + pred_cols].merge(out[KEYS + pred_cols], on=KEYS, suffixes=("", "_p"))
            diff = max(float(np.max(np.abs(merged[c] - merged[c + "_p"]))) for c in pred_cols)
            changed = int(sum((np.abs(merged[c] - merged[c + "_p"]) > TOL).sum() for c in pred_cols))
            rows.append({
                "protocol": "origin_specific", "target": "DMI_point_in_time", "scenario": scenario, "origin": origin,
                "forecast_rows": int(len(b_out)), "rows_compared": int(len(merged)), "forecasts_compared": len(pred_cols),
                "design_identical": _same(b_des["x_train"], des["x_train"]) and _same(b_des["x_test"], des["x_test"])
                and _same(b_des["y_train"][["y", "y_lag1"]], des["y_train"][["y", "y_lag1"]]),
                "max_abs_forecast_change": diff, "changed_forecasts": changed,
            })
            print(f"origin_specific {scenario:20s} T={origin}: max |change| {diff:.3g}", flush=True)
    return rows


def check_main(official, targets: dict, origins, seed: int = 2026) -> list:
    rows = []
    for name, target in targets.items():
        for origin in origins:
            b = main_design(official, target, origin)
            for k, scenario in enumerate(SCENARIOS):
                rng = np.random.default_rng(seed + 100 * origin + k)
                p = main_design(perturb(official, timeseries.CORE, origin, scenario, rng), target, origin)
                same = all(_same(x, y) for x, y in zip(b, p))
                diff = max(float(np.nanmax(np.abs(x.to_numpy(dtype=float) - y.to_numpy(dtype=float)), initial=0.0))
                           if x.shape == y.shape else np.inf for x, y in zip(b[:2], p[:2]))
                rows.append({
                    "protocol": "main_predictors", "target": name, "scenario": scenario, "origin": origin,
                    "forecast_rows": int(len(b[1])), "rows_compared": int(len(b[0]) + len(b[1])), "forecasts_compared": 0,
                    "design_identical": same, "max_abs_forecast_change": diff, "changed_forecasts": np.nan,
                })
    return rows


def main() -> None:
    pit = _pit()
    cfg, panel, official = pit.load_inputs()
    models = timeseries._models(42)
    rows = check_point_in_time(pit, cfg, panel, official, models, timeseries.ORIGINS)
    targets = {
        "DMI_mice": pd.read_parquet(ROOT / "data/processed/dmi_panel.parquet").set_index(KEYS)["DMI"],
        "DMI_official_only": pd.read_parquet(ROOT / "versions/v3b_official_only/data_processed/dmi_panel.parquet")
        .set_index(KEYS)["DMI"],
    }
    rows += check_main(official, targets, timeseries.ORIGINS)
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    summary = res.groupby(["protocol", "scenario"]).agg(
        origins=("origin", "nunique"), design_identical=("design_identical", "all"),
        max_abs_change=("max_abs_forecast_change", "max"), forecasts=("forecasts_compared", "first"))
    pd.set_option("display.width", 200)
    print(summary.to_string())
    inv = res[res["scenario"] != "control_T_perturbed"]
    ctrl = res[res["scenario"] == "control_T_perturbed"]
    assert inv["design_identical"].all() and (inv["max_abs_forecast_change"] <= TOL).all(), "look-ahead found"
    assert not ctrl["design_identical"].any(), "the positive control did not change the design"
    pos = ctrl[ctrl["protocol"] == "origin_specific"]
    assert (pos["changed_forecasts"] > 0).all(), "the positive control did not change the forecasts"


if __name__ == "__main__":
    main()
