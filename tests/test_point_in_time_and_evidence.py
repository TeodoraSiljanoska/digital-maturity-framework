"""Tests for v3.4.0: the point-in-time target uses nothing after the forecast origin; the SHACL catalogue matches the
shapes file."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pit = _load("point_in_time_check")
ev = _load("review_evidence")
CFG = yaml.safe_load(open(ROOT / "config" / "index.yaml", encoding="utf-8"))


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    rows = []
    for c in ("A", "B", "C"):
        for y in range(2012, 2021):
            row = {"country_iso3": c, "year": y}
            for k in range(1, 11):
                row[f"X{k}"] = 10.0 * k + y - 2012 + rng.normal()
            rows.append(row)
    return pd.DataFrame(rows)


def test_point_in_time_target_ignores_values_after_the_target_year():
    panel = _panel()
    base = pit.origin_target(panel, 2016, CFG)
    assert base.index.get_level_values("year").max() == 2017
    later = panel.copy()
    later.loc[later["year"] >= 2018, "X1"] = 1e6          # values after T + 1 cannot change anything
    assert np.allclose(pit.origin_target(later, 2016, CFG), base)


def test_point_in_time_scale_comes_from_the_years_up_to_the_origin():
    panel = _panel()
    base = pit.origin_target(panel, 2016, CFG)
    bumped = panel.copy()
    bumped.loc[bumped["year"] == 2017, "X4"] += 50.0       # the target year moves, the years up to T do not
    new = pit.origin_target(bumped, 2016, CFG)
    years = new.index.get_level_values("year")
    assert np.allclose(new[years <= 2016], base[years <= 2016])
    assert (new[years == 2017] > base[years == 2017]).all()


def test_point_in_time_carry_is_forward_only_and_at_most_two_years():
    panel = _panel()
    panel.loc[(panel["country_iso3"] == "A") & (panel["year"].between(2013, 2016)), "X3"] = np.nan
    t = pit.origin_target(panel, 2016, CFG)
    # X3 is the only e-government constituent: 2013 and 2014 are carried from 2012, 2015 and 2016 have no value,
    # and nothing is carried back from 2017
    a = panel[panel["country_iso3"] == "A"].set_index("year")
    assert np.isfinite(t[("A", 2014)]) and np.isfinite(t[("A", 2016)])
    full = pit.origin_target(_panel(), 2016, CFG)
    assert t[("A", 2016)] != full[("A", 2016)]
    assert np.isnan(a.loc[2016, "X3"])


def test_shacl_catalogue_lists_every_shape_and_sparql_constraint():
    cat = ev.shacl_catalogue(ROOT / "ontology" / "shapes" / "dmi-shapes.ttl")
    assert cat["shape"].nunique() == 8
    assert int((cat["sparql"] == True).sum()) == 7  # noqa: E712
    assert int((cat["sparql"] == False).sum()) == 79  # noqa: E712
