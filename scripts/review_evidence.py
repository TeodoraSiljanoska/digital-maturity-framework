"""Evidence for the description of the knowledge layer: query latency, SHACL catalogue, provenance coverage,
row counts and the official metadata of the context indicators.

    python scripts/run_knowledge_layer.py   # graph, cells and Power BI data
    python scripts/review_evidence.py [--offline]

* cq_latency.csv: every competency question run 30 times on the graph already loaded in memory (graph loading
  excluded), after one warm-up run; median, interquartile range, minimum and maximum in milliseconds.
* shacl_constraints.csv: one row per constraint of ontology/shapes/dmi-shapes.ttl (shape, target, path, constraint
  and value, SPARQL-based or not, message).
* provenance_coverage.csv: for every provenance state of the cells, the share that carries each provenance attribute
  in the graph.
* count_reconciliation.json: cells in the graph, rows of the Power BI cell table and empty context positions.
* context/wdi_indicator_metadata.json: name, unit, source and definition of Z1-Z6 from the World Bank API (skipped
  with --offline).
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from rdflib import BNode, Graph  # noqa: E402
from rdflib.namespace import RDF, SH  # noqa: E402

from knowledge_layer import cq  # noqa: E402

KL = ROOT / "outputs" / "knowledge_layer"
REPEATS = 30


def latency(g: Graph) -> pd.DataFrame:
    rows = []
    for cid, spec in cq.CQS.items():
        list(g.query(spec["sparql"]))                         # warm-up
        times = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            list(g.query(spec["sparql"]))
            times.append((time.perf_counter() - t0) * 1000)
        q = statistics.quantiles(times, n=4)
        rows.append({"cq": cid, "runs": REPEATS, "median_ms": statistics.median(times), "q1_ms": q[0], "q3_ms": q[2],
                     "iqr_ms": q[2] - q[0], "min_ms": min(times), "max_ms": max(times)})
    return pd.DataFrame(rows)


def local(term) -> str:
    if term is None:
        return ""
    if isinstance(term, BNode):
        return "_"
    s = str(term)
    return s.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


PARAMS = [SH.minCount, SH.maxCount, SH.datatype, SH["class"], SH["in"], SH.hasValue, SH.minInclusive, SH.maxInclusive,
          SH.minExclusive, SH.maxExclusive, SH.pattern, SH.nodeKind, SH.node, SH.qualifiedMaxCount, SH.qualifiedMinCount,
          SH.equals, SH.disjoint, SH.lessThan, SH.uniqueLang, SH.languageIn]


def shacl_catalogue(path: Path) -> pd.DataFrame:
    sg = Graph().parse(path, format="turtle")
    rows = []
    shapes = set(sg.subjects(RDF.type, SH.NodeShape))
    for shape in sorted(shapes, key=str):
        targets = []
        for p in (SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf):
            targets += [f"{local(p)}={local(o)}" for o in sg.objects(shape, p)]
        target = "; ".join(targets)
        for prop in sg.objects(shape, SH.property):
            for p in PARAMS:
                for o in sg.objects(prop, p):
                    value = local(o)
                    if p == SH["in"]:
                        from rdflib.collection import Collection
                        value = ", ".join(local(x) for x in Collection(sg, o))
                    rows.append({"shape": local(shape), "target": target, "path": local(sg.value(prop, SH.path)),
                                 "constraint": local(p), "value": value, "sparql": False,
                                 "message": str(sg.value(prop, SH.message) or "")})
        for c in sg.objects(shape, SH.sparql):
            rows.append({"shape": local(shape), "target": target, "path": "", "constraint": "sparql", "value": "",
                         "sparql": True, "message": str(sg.value(c, SH.message) or "")})
        for p in PARAMS:
            for o in sg.objects(shape, p):
                rows.append({"shape": local(shape), "target": target, "path": "", "constraint": local(p),
                             "value": local(o), "sparql": False, "message": str(sg.value(shape, SH.message) or "")})
    return pd.DataFrame(rows)


def provenance_coverage(cells: pd.DataFrame) -> pd.DataFrame:
    attrs = {"edition": "edition", "retrieval_method": "method", "verification": "verification",
             "reconstruction_scope": "scope", "source": "source_id", "phase": "phase"}
    out = []
    for state, g in cells.groupby("provenance"):
        row = {"provenance": state, "cells": len(g)}
        for name, col in attrs.items():
            row[name] = float(g[col].notna().mean()) if col in g.columns else None
        out.append(row)
    return pd.DataFrame(out)


def wdi_metadata(codes: dict) -> dict:
    out = {}
    for z, code in codes.items():
        req = urllib.request.Request(f"https://api.worldbank.org/v2/indicator/{code}?format=json",
                                     headers={"User-Agent": "dmf-review-evidence"})
        with urllib.request.urlopen(req, timeout=60) as fh:
            meta = json.load(fh)[1][0]
        out[z] = {"code": meta["id"], "name": meta["name"], "unit": meta.get("unit", ""),
                  "source": meta["source"]["value"], "source_organization": meta.get("sourceOrganization", ""),
                  "definition": meta.get("sourceNote", ""), "retrieved": time.strftime("%Y-%m-%d")}
        time.sleep(1)
    return out


def main() -> None:
    offline = "--offline" in sys.argv
    g = Graph().parse(KL / "ontology" / "dmi-kg.ttl", format="turtle")
    lat = latency(g)
    lat.to_csv(KL / "cq_latency.csv", index=False)
    cat = shacl_catalogue(ROOT / "ontology" / "shapes" / "dmi-shapes.ttl")
    cat.to_csv(KL / "shacl_constraints.csv", index=False)
    cells = pd.read_csv(KL / "ontology" / "cells.csv")
    cov = provenance_coverage(cells)
    cov.to_csv(KL / "provenance_coverage.csv", index=False)
    fact = pd.read_csv(KL / "powerbi" / "data" / "fact_cell.csv")
    empty = int(fact["value"].isna().sum()) if "value" in fact.columns else None
    rec = {"graph_cells": int(len(cells)), "powerbi_cell_rows": int(len(fact)), "powerbi_empty_values": empty,
           "graph_cells_equal_rows_minus_empty": int(len(cells)) == int(len(fact)) - (empty or 0),
           "graph_score_entries": int(len(set(g.subjects(RDF.type, g.namespace_manager.expand_curie("dmi:ScoreEntry")))))}
    (KL / "count_reconciliation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    if not offline:
        zc = yaml.safe_load(open(ROOT / "config" / "context_indicators.yaml", encoding="utf-8"))["indicators"]
        meta = wdi_metadata({z: spec["code"] for z, spec in zc.items()})
        (KL / "context" / "wdi_indicator_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(lat.round(1).to_string(index=False))
    print(cat.groupby(["shape", "sparql"]).size().to_string())
    print(cov.round(3).to_string(index=False))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
