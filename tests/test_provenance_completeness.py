"""Tests for v3.5.0: value types of the provenance-completeness table and the requirements it reports."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("provenance_completeness", ROOT / "scripts" / "provenance_completeness.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)
OUT = ROOT / "outputs" / "knowledge_layer" / "provenance_completeness.csv"


@pytest.mark.parametrize("indicator, provenance, expected", [
    ("X3", "official", "published_edition"),
    ("C2", "official", "published_edition"),
    ("X1", "official", "published_api"),
    ("Z4", "official", "published_api"),
    ("X5", "carried_forward", "carried"),
    ("X7", "mice_imputed", "reconstructed"),
    ("DMI", "constructed", "constructed"),
])
def test_value_type(indicator, provenance, expected):
    assert pc.value_type(SimpleNamespace(indicator_id=indicator, provenance=provenance)) == expected


def test_unknown_state_is_an_error():
    with pytest.raises(KeyError):
        pc.value_type(SimpleNamespace(indicator_id="X1", provenance="missing"))


@pytest.mark.skipif(not OUT.exists(), reason="run scripts/provenance_completeness.py first")
def test_reported_table():
    t = pd.read_csv(OUT)
    cells = t.groupby("value_type")["cells"].first().to_dict()
    assert cells == {"published_edition": 561, "published_api": 1756, "carried": 432, "reconstructed": 200,
                     "constructed": 168}
    assert t["graph"].between(0, 1).all() and t["records"].between(0, 1).all()
    # the carried-from link is recorded nowhere, and the table has no aggregate row
    carried = t[(t["value_type"] == "carried") & t["requirement"].str.startswith("published value")]
    assert len(carried) == 1 and carried["graph"].iloc[0] == 0 and carried["records"].iloc[0] == 0
    assert set(t["value_type"]) == set(cells)
    # the records hold at least what the graph holds; the WDI retrieval time is one timestamp per vintage in the graph
    lower = t[t["records"] < t["graph"] - 1e-12]
    assert lower["requirement"].eq("retrieval time").all(), lower
