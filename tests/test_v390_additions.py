"""Tests for v3.9.0: lineage layer, classical baselines (ETS, Theta) and synthetic scalability."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "outputs" / "knowledge_layer"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


lin = _load("lineage_layer")
cb = _load("classical_baselines")


@pytest.mark.parametrize("published, year, expected", [
    ([2012, 2015], 2013, (2012, "forward")),
    ([2012, 2015], 2014, (2012, "forward")),     # forward fill comes first, even when the later value is nearer
    ([2015, 2018], 2013, (2015, "backward")),
    ([2012, 2018], 2015, (None, None)),            # three years from both sides: reconstructed, not carried
    ([], 2015, (None, None)),
])
def test_carry_source_follows_the_pipeline_rule(published, year, expected):
    assert lin.carry_source(published, year) == expected


def test_window_is_the_contiguous_run_ending_at_the_origin():
    s = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, 6.0], index=range(2012, 2018))
    assert cb.window(s, 2017).tolist() == [4.0, 5.0, 6.0]
    assert cb.window(s, 2013).tolist() == [1.0, 2.0]


@pytest.mark.skipif(not (KL / "lineage_summary.json").exists(), reason="run scripts/lineage_layer.py first")
def test_lineage_summary():
    s = json.loads((KL / "lineage_summary.json").read_text(encoding="utf-8"))
    assert (s["published"], s["carried"], s["reconstructed"], s["constructed"]) == (2317, 432, 200, 168)
    assert s["carried_forward"] + s["carried_backward"] == 432 and s["dmi_component_links"] == 1680
    assert s["shacl_conforms"] and s["shacl_results"] == 0
    assert all(v["detected"] for v in s["controls"].values()) and len(s["controls"]) == 3


@pytest.mark.skipif(not (KL / "timeseries" / "classical_baselines.csv").exists(), reason="run classical_baselines.py")
def test_classical_baselines_table():
    t = pd.read_csv(KL / "timeseries" / "classical_baselines.csv")
    assert len(t) == 12 and set(t["model"]) == set(cb.METHODS) and (t["n_forecasts"] == 96).all()
    assert (t["persistence_fallbacks"] == 0).all()
    ar1 = t[t["comparator"] == "ar1"]
    assert (ar1["delta_rmse"] > 0).all() and (ar1["p_holm"] < 0.05).all()   # no classical method beats AR(1)


@pytest.mark.skipif(not (KL / "synthetic_scalability.csv").exists(), reason="run synthetic_scalability_check.py")
def test_synthetic_scalability_table():
    t = pd.read_csv(KL / "synthetic_scalability.csv")
    ok = t.dropna(subset=["cells"])
    assert list(ok["countries"]) == [12 * f for f in ok["factor"]]
    assert (ok["cells"] == 3117 * ok["factor"]).all()
    assert ok["hermit_consistent"].all() and ok["shacl_conforms"].all()
    assert (ok["python_peak_mb"] > 0).all() and (ok["hermit_java_peak_mb"] > 0).all()
