"""Tests for v3.6.0: the dataframe baseline passes on the unmodified tables and finds every injected fault."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dataframe_baseline", ROOT / "scripts" / "dataframe_baseline.py")
db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(db)
NEEDED = ROOT / "outputs" / "knowledge_layer" / "ontology" / "cells.csv"

pytestmark = pytest.mark.skipif(not NEEDED.exists(), reason="run scripts/run_knowledge_layer.py first")


def test_negative_control_and_faults():
    out = db.run().set_index("case")
    assert not out.loc["F0 unmodified tables (negative control)", "detected"]
    faults = out.drop(index="F0 unmodified tables (negative control)")
    assert len(faults) == 10 and faults["detected"].all()


@pytest.mark.parametrize("case, rule", [
    ("F1 duplicate cell with a different value", "R1 key unique"),
    ("F2 year outside 2012-2025", "R2 year in 2012-2025"),
    ("F5 context indicator placed in a DMI pillar", "R5 context indicators outside the composite"),
    ("F8 country also typed as indicator", "R8 indicator and country ids disjoint"),
    ("F10 cell linked to another country's series", "R10 cell and series agree"),
])
def test_fault_found_by_its_rule(case, rule):
    out = db.run().set_index("case")
    assert rule in out.loc[case, "rules"]
