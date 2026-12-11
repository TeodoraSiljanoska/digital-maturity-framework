"""Tests for v3.8.0: graph values and provenance states against the acquisition records
(scripts/independent_record_check.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("independent_record_check", ROOT / "scripts" / "independent_record_check.py")
irc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(irc)
OUT = ROOT / "outputs" / "knowledge_layer" / "independent_record_summary.csv"


def _cells(rows):
    cols = ["cell", "indicator_id", "country_iso3", "year", "graph_value", "state", "source", "graph_edition",
            "graph_method"]
    return pd.DataFrame(rows, columns=cols)


REC = pd.DataFrame({
    "indicator_id": ["X6", "X6", "C1", "X6"], "country_iso3": ["MKD", "MKD", "MKD", "SRB"],
    "year": [2015, 2017, 2015, 2015], "value": [10.0, 12.0, np.e ** 3, 7.0],
    "edition": ["GII 2015", "GII 2017", "WDI vintage 2026-08-09", "GII 2015"], "method": ["pdf", "pdf", "api", "pdf"],
})


def test_states_against_records():
    cells = _cells([
        ("a", "X6", "MKD", 2015, 10.0, "official", "gii", "GII 2015", "pdf"),
        ("b", "X6", "MKD", 2016, 10.0, "carried_forward", "gii", None, None),
        ("c", "C1", "MKD", 2015, 3.0, "official", "world_bank", "WDI vintage 2026-08-09", "api"),
        ("d", "X6", "MKD", 2012, 9.0, "mice_imputed", "gii", None, None),
        ("e", "X6", "MKD", 2017, 12.5, "official", "gii", "GII 2017", "pdf"),
    ])
    res, unused = irc.check(cells, REC, {"C1": "log"})
    r = res.set_index("cell")
    assert r.loc["a", "value_ok"] and r.loc["a", "edition_ok"] and r.loc["a", "method_ok"]
    assert r.loc["c", "value_ok"]                                   # ln of the WDI value
    assert r.loc["b", "value_ok"] and r.loc["b", "direction"] == "forward" and r.loc["b", "distance"] == 1
    assert r.loc["d", "distance"] == 3 and not r.loc["d", "record_found"]
    assert not r.loc["e", "value_ok"]                               # a changed value is caught
    assert list(unused["country_iso3"]) == ["SRB"]                  # a record that never reached the graph


def test_log_transformation_is_read_from_the_configuration():
    t = irc.transformations()
    assert t["C1"] == "log" and t["X1"] == "none" and len(t) >= 12


@pytest.mark.skipif(not OUT.exists(), reason="run scripts/independent_record_check.py first")
def test_reported_summary():
    s = pd.read_csv(OUT)
    off = s[s["state"] == "official"]
    assert off["cells"].sum() == 2317 and (off["value_ok"] == off["cells"]).all()
    assert (off["edition_ok"] == off["cells"]).all() and (off["method_ok"] == off["cells"]).all()
    car = s[s["state"] == "carried_forward"]
    assert car["cells"].sum() == 432 and (car["value_ok"] == car["cells"]).all() and car["record_same_year"].sum() == 0
    assert (car[["forward_1", "forward_2", "backward_1", "backward_2"]].sum(axis=1) == car["cells"]).all()
    mice = s[s["state"] == "mice_imputed"]
    assert mice["cells"].sum() == 200 and mice["min_distance"].min() >= 3 and mice["record_same_year"].sum() == 0
    left = s[s["state"] == "record_not_in_graph"].set_index("source")["cells"].to_dict()
    assert left == {"Government AI Readiness Index 2019": 12, "NCSI 2016-2023 (legacy methodology)": 12}
    assert int(s.loc[s["state"] == "records_total", "cells"].iloc[0]) == 2341
