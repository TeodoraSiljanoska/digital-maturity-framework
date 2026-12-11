"""Tests for the robustness scripts of v3.2.0: Holm, wild cluster bootstrap, reference forecasts, block mask."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from knowledge_layer.timeseries import CORE, _design

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rc = _load("robustness_checks")
bc = _load("reconstruction_backcast_check")


def test_holm_matches_hand_calculation():
    adj = rc.holm([0.01, 0.04, 0.03, 0.20])
    # sorted: 0.01*4, 0.03*3, 0.04*2 (not below the previous step), 0.20*1
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])
    assert np.allclose(rc.holm([0.5, 0.6]), [1.0, 1.0])


def _fe_panel(effect: float, n_countries: int = 6, n_years: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for c in range(n_countries):
        for t in range(n_years):
            z = rng.normal()
            rows.append({"country_iso3": f"C{c}", "year": 2012 + t, "z_std": z,
                         "DMI": 50 + 3 * c + 0.5 * t + effect * z + rng.normal(0, 0.5)})
    return pd.DataFrame(rows)


def test_wild_cluster_bootstrap_enumerates_all_sign_patterns_and_separates_effects():
    strong = rc.wild_cluster_p(*rc._lsdv(_fe_panel(effect=3.0)))
    null = rc.wild_cluster_p(*rc._lsdv(_fe_panel(effect=0.0)))
    assert strong[3] == null[3] == 2 ** 6
    assert abs(strong[0] - 3.0) < 0.3
    # the smallest attainable p-value is 2 / 2^G: the observed pattern and its mirror image
    assert strong[2] == 2 / 2 ** 6
    assert null[2] > 0.10


def test_reference_forecasts_use_only_the_past_of_the_target():
    years = list(range(2012, 2026))
    target = pd.Series({(c, y): level + 2.0 * (y - 2012) for c, level in (("A", 10.0), ("B", 30.0)) for y in years})
    target.index = target.index.set_names(["country_iso3", "year"])
    ref = rc.reference_forecasts(target, origins=[2017, 2020])
    assert sorted(ref["year"].unique()) == [2018, 2021]
    # a series that grows by exactly two points a year: drift and AR(1) are exact, persistence is two points short
    assert np.allclose(ref["pred_drift"], ref["y"])
    assert np.allclose(ref["pred_ar1"], ref["y"])
    assert np.allclose(ref["y"] - ref["pred_persistence"], 2.0)
    changed = target.copy()
    changed[("A", 2024)] = 999.0
    assert np.allclose(rc.reference_forecasts(changed, origins=[2017, 2020])["pred_ar1"], ref["pred_ar1"])


def test_block_mask_scores_only_cells_beyond_the_carry_reach():
    rows = [{"country_iso3": c, "year": y, "X1": float(y - 2000), "X5": np.nan}
            for c in ("A", "B") for y in range(2012, 2026)]
    pre = pd.DataFrame(rows)
    official = pd.Series(True, index=pre.index)
    official[(pre["country_iso3"] == "B") & (pre["year"] == 2013)] = False
    masked, idx = bc.block_mask(pre, official, "X1", cutoff=2019, max_gap=2)
    scored = pre.loc[idx, ["country_iso3", "year"]]
    # 2018 and 2019 are refilled by the carry rule, 2012-2017 stay empty; B-2013 is not a published value
    assert masked.loc[(masked["country_iso3"] == "A") & (masked["year"].isin([2018, 2019])), "X1"].tolist() == [20.0, 20.0]
    assert scored[scored["country_iso3"] == "A"]["year"].tolist() == list(range(2012, 2018))
    assert scored[scored["country_iso3"] == "B"]["year"].tolist() == [2012, 2014, 2015, 2016, 2017]
    fills = bc.reference_fills(masked, "X1", idx)
    assert np.allclose(fills["carry_back"], 20.0)


def test_forward_only_design_never_fills_a_predictor_from_a_later_year():
    years = list(range(2012, 2021))
    official = pd.DataFrame({"country_iso3": ["A"] * len(years), "year": years})
    for c in CORE:
        official[c] = 1.0
    official["X7"] = [np.nan] * 6 + [60.0, 61.0, 62.0]  # first published in 2018
    target = pd.Series(50.0, index=pd.MultiIndex.from_product([["A"], years], names=["country_iso3", "year"]))
    two_way = _design(official, target, origin=2020).set_index("year")["X7_lag1"]
    forward = _design(official, target, origin=2020, backfill=False).set_index("year")["X7_lag1"]
    # two-way carry gives the rows of 2017 and 2018 the value published in 2018
    assert two_way.loc[[2017, 2018]].tolist() == [60.0, 60.0]
    assert forward.loc[[2017, 2018]].isna().all()
    assert forward.loc[2019] == two_way.loc[2019] == 60.0
