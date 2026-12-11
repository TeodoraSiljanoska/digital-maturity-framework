"""Tests for v3.3.0: the reference forecasts as part of the main run, and the OWL API metrics."""

from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
import pytest

from knowledge_layer import timeseries, validate
from knowledge_layer.graph import MODEL_EXTRA


def _panel(noise: float = 0.0) -> pd.Series:
    rng = np.random.default_rng(7)
    years = list(range(2012, 2026))
    data = {(c, y): level + 2.0 * (y - 2012) + (rng.normal(0, noise) if noise else 0.0)
            for c, level in (("A", 10.0), ("B", 30.0), ("C", 55.0)) for y in years}
    s = pd.Series(data)
    s.index = s.index.set_names(["country_iso3", "year"])
    return s


def test_reference_scores_have_the_layout_of_the_model_scores():
    refs = pd.concat([timeseries.reference_forecasts(_panel(noise=1.0)).assign(target=t) for t in ("T1", "T2")],
                     ignore_index=True)
    scores = timeseries.score_references(refs, n_boot=200)
    assert list(scores["model"]) == ["drift", "ar1", "drift", "ar1"]
    assert list(scores.columns) == ["target", "model", "n_forecasts", "rmse", "mae", "delta_rmse_vs_persistence",
                                    "delta_ci_low", "delta_ci_high", "origins_beating_persistence", "n_origins"]
    assert (scores["n_forecasts"] == 3 * len(timeseries.ORIGINS)).all()
    assert (scores["delta_ci_low"] <= scores["delta_ci_high"]).all()
    # the bootstrap restarts for every target, so equal targets give equal intervals
    t1, t2 = scores[scores.target == "T1"], scores[scores.target == "T2"]
    assert np.allclose(t1["delta_ci_low"].to_numpy(), t2["delta_ci_low"].to_numpy())
    assert np.allclose(scores["delta_ci_low"], timeseries.score_references(refs, n_boot=200)["delta_ci_low"])


def test_reference_forecasts_beat_persistence_on_a_trending_index():
    refs = timeseries.reference_forecasts(_panel(noise=0.2)).assign(target="T")
    scores = timeseries.score_references(refs, n_boot=200).set_index("model")
    # the index grows by two points a year: persistence is two points short, the other two are not
    assert (scores["delta_rmse_vs_persistence"] < -1.0).all()
    assert (scores["delta_ci_high"] < 0).all()
    assert (scores["origins_beating_persistence"] == scores["n_origins"]).all()


def test_reference_forecasts_are_registered_as_models_of_the_predict_phase():
    for name in timeseries.REFERENCES:
        phase, purpose = MODEL_EXTRA[name]
        assert phase == "predict" and purpose.startswith("Reference forecast")


def _jdk_available() -> bool:
    """Source-file mode needs the compiler module, which a runtime-only Java does not have."""
    try:
        res = subprocess.run([validate.JAVA, "--list-modules"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "jdk.compiler" in res.stdout


@pytest.mark.skipif(not _jdk_available(), reason="needs a JDK 11+ (source-file mode)")
def test_owl_metrics_counts_axioms_with_the_owl_api(tmp_path):
    owl = tmp_path / "tiny.owl"
    owl.write_text(
        """<?xml version="1.0"?>
<rdf:RDF xmlns="http://example.org/t#" xml:base="http://example.org/t"
     xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
     xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
  <owl:Ontology rdf:about="http://example.org/t"/>
  <owl:Class rdf:about="http://example.org/t#A"/>
  <owl:Class rdf:about="http://example.org/t#B"><rdfs:subClassOf rdf:resource="http://example.org/t#A"/></owl:Class>
  <owl:NamedIndividual rdf:about="http://example.org/t#x"><rdf:type rdf:resource="http://example.org/t#B"/></owl:NamedIndividual>
</rdf:RDF>
""",
        encoding="utf-8",
    )
    m = validate.owl_metrics(owl)
    assert m["available"], m
    assert (m["classes"], m["individuals"], m["subclass_of"], m["class_assertions"], m["declarations"]) == (2, 1, 1, 1, 3)
    assert m["axioms"] == 5 and m["logical_axioms"] == 2
