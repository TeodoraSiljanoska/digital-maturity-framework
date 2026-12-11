"""Tests for v3.7.0: integrity constraints on the faulty copies (reads the output of scripts/integrity_on_faults.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

OUT = Path(__file__).resolve().parents[1] / "outputs" / "knowledge_layer" / "integrity_on_faults.csv"
pytestmark = pytest.mark.skipif(not OUT.exists(), reason="run scripts/integrity_on_faults.py first")


def test_negative_control_and_duplicate():
    t = pd.read_csv(OUT).set_index("case").fillna({"violated": ""})
    assert len(t) == 11 and (t["reps"] == 5).all()
    assert not t.loc["F0 unmodified graph (negative control)", "detected"]
    assert t.loc["F1 duplicate cell with a different value", "violated"] == "IC-12"
    others = t.drop(index=["F0 unmodified graph (negative control)", "F1 duplicate cell with a different value"])
    assert not others["detected"].any()          # the other faults are not cube-structure errors
