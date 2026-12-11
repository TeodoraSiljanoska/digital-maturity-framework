"""Tests for v3.8.0: temporal invariance of the rolling-origin evaluation (scripts/temporal_invariance_check.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("temporal_invariance_check", ROOT / "scripts" / "temporal_invariance_check.py")
tic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tic)
OUT = ROOT / "outputs" / "knowledge_layer" / "timeseries" / "temporal_invariance.csv"
DATA = ROOT / "data" / "processed" / "panel_features.parquet"


def _frame():
    return pd.DataFrame({"country_iso3": ["A"] * 6, "year": range(2015, 2021),
                         "X1": [1.0, np.nan, 3.0, 0.0, 5.0, 6.0], "X2": [2.0] * 6})


@pytest.mark.parametrize("scenario, changed, deleted", [
    ("later_perturbed", {2018, 2019, 2020}, set()),
    ("later_deleted", {2018}, {2019, 2020}),
    ("control_T_perturbed", {2017}, set()),
])
def test_perturb_changes_only_the_scenario_years(scenario, changed, deleted):
    base = _frame()
    out = tic.perturb(base, ["X1", "X2"], 2017, scenario, np.random.default_rng(0))
    for c in ("X1", "X2"):
        for y, b, o in zip(base["year"], base[c], out[c]):
            if y in deleted:
                assert np.isnan(o)
            elif np.isnan(b):
                assert np.isnan(o)                     # a missing cell stays missing
            elif y in changed:
                assert o != b                           # a zero is moved away from zero as well
            else:
                assert o == b


def test_unknown_scenario_is_an_error():
    with pytest.raises(ValueError):
        tic.perturb(_frame(), ["X1"], 2017, "earlier", np.random.default_rng(0))


@pytest.mark.skipif(not DATA.exists(), reason="processed panel not available")
def test_one_origin_with_linear_models():
    pit = tic._pit()
    cfg, panel, official = pit.load_inputs()
    models = {k: v for k, v in tic.timeseries._models(42).items() if k in ("ols", "ridge")}
    rows = tic.check_point_in_time(pit, cfg, panel, official, models, [2020])
    res = {r["scenario"]: r for r in rows}
    for s in ("later_perturbed", "later_deleted"):
        assert res[s]["design_identical"] and res[s]["max_abs_forecast_change"] <= tic.TOL
    assert not res["control_T_perturbed"]["design_identical"]
    assert res["control_T_perturbed"]["changed_forecasts"] > 0


@pytest.mark.skipif(not OUT.exists(), reason="run scripts/temporal_invariance_check.py first")
def test_reported_table():
    t = pd.read_csv(OUT)
    assert set(t["protocol"]) == {"origin_specific", "main_predictors"}
    assert t.groupby(["protocol", "scenario"]).size().to_dict() == {
        ("main_predictors", s): 16 for s in tic.SCENARIOS} | {("origin_specific", s): 8 for s in tic.SCENARIOS}
    inv = t[t["scenario"] != "control_T_perturbed"]
    assert inv["design_identical"].all() and (inv["max_abs_forecast_change"] <= tic.TOL).all()
    ctrl = t[t["scenario"] == "control_T_perturbed"]
    assert not ctrl["design_identical"].any()
    pos = ctrl[ctrl["protocol"] == "origin_specific"]
    assert (pos["changed_forecasts"] == pos["rows_compared"] * pos["forecasts_compared"]).all()
    assert inv.loc[inv["protocol"] == "origin_specific", "rows_compared"].sum() == 2 * 96
