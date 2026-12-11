"""How reasoning and validation time grow with the size of the knowledge graph.

    python scripts/scalability_check.py

Sub-graphs of the published graph (outputs/knowledge_layer/ontology/dmi-kg.ttl)
are built by keeping the cells and series of 3, 6, 9 and 12 countries; the four
analytic groups are added one at a time. The ontology and every other
individual (indicators, sources, estimates, views, competency questions) stay
in place, so each sub-graph is a valid graph of a smaller panel. HermiT
(consistency, classification and realisation, three runs) and the SHACL
validation (one run) are timed on each sub-graph with the functions of
``knowledge_layer.validate``. The exponent of the growth is the slope of
log(time) on log(number of cells) over the four sizes.

Writes outputs/knowledge_layer/scalability.csv and scalability_summary.json.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph
from rdflib.namespace import OWL, RDF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_layer import validate  # noqa: E402
from knowledge_layer.graph import DMI  # noqa: E402

KL = ROOT / "outputs" / "knowledge_layer"
GROUPS = [["MKD", "SRB", "SVN"], ["DEU", "FRA", "GBR"], ["AUS", "CAN", "USA"], ["ARG", "BRA", "IND"]]
HERMIT_RUNS = 3


def subgraph(full: Graph, keep: set) -> Graph:
    """The graph without the cells and series of the countries outside ``keep``."""
    drop = set()
    for pred in (DMI.entryCountry, DMI.seriesCountry):
        for s, o in full.subject_objects(pred):
            if str(o).rsplit("_", 1)[-1] not in keep:
                drop.add(s)
    g = Graph()
    for prefix, ns in full.namespaces():
        g.bind(prefix, ns)
    for s, p, o in full:
        if s not in drop and o not in drop:
            g.add((s, p, o))
    return g


def main() -> None:
    full = Graph().parse(KL / "ontology" / "dmi-kg.ttl", format="turtle")
    shapes = ROOT / "ontology" / "shapes" / "dmi-shapes.ttl"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(1, len(GROUPS) + 1):
            keep = {c for grp in GROUPS[:k] for c in grp}
            g = subgraph(full, keep)
            owl = Path(tmp) / f"kg_{len(keep)}.owl"
            g.serialize(owl, format="xml")
            runs = [validate.hermit(owl) for _ in range(HERMIT_RUNS)]
            s = validate.shacl(g, shapes)
            rows.append({
                "countries": len(keep),
                "triples": len(g),
                "individuals": len(set(g.subjects(RDF.type, OWL.NamedIndividual))),
                "cells": len(set(g.subjects(RDF.type, DMI.ScoreEntry))),
                "series": len(set(g.subjects(RDF.type, DMI.TimeSeries))),
                "hermit_consistent": all(r["consistent"] for r in runs),
                "hermit_reason_s": float(np.median([r["reason_s"] for r in runs])),
                "hermit_reason_s_runs": ";".join(str(r["reason_s"]) for r in runs),
                "shacl_conforms": s["conforms"],
                "shacl_s": s["seconds"],
            })
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(KL / "scalability.csv", index=False)
    x = np.log(table["cells"].to_numpy(float))
    summary = {
        "sizes_countries": table["countries"].tolist(),
        "hermit_runs_per_size": HERMIT_RUNS,
        "growth_exponent_hermit": float(np.polyfit(x, np.log(table["hermit_reason_s"].to_numpy(float)), 1)[0]),
        "growth_exponent_shacl": float(np.polyfit(x, np.log(table["shacl_s"].to_numpy(float)), 1)[0]),
        "note": "exponent b of time ~ cells^b, least squares on the logarithms over the four sizes",
    }
    (KL / "scalability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
