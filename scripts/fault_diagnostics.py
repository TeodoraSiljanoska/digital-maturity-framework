"""Diagnostics of the fault-injection test: which constraint or axiom reports each planted fault.

    python scripts/run_knowledge_layer.py   # builds outputs/knowledge_layer/ontology/dmi-kg.ttl
    python scripts/fault_diagnostics.py

The ten faults of ``knowledge_layer.validate.faults`` are planted one at a time in copies of the graph, exactly as in
run_fault_injection.py. For every copy the script records the HermiT verdict with the start of its explanation and
every SHACL validation result (source shape, constraint component, path and focus node). The unmodified graph is
checked first as a negative control: it must be consistent and conform. Each finished case is appended to a partial
file, so an interrupted run continues with the next case.

Writes outputs/knowledge_layer/fault_diagnostics.csv (one row per SHACL result, or one row without a result) and
fault_diagnostics_summary.csv (one row per case).
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from rdflib import Graph  # noqa: E402
from rdflib.namespace import RDF, SH  # noqa: E402

from knowledge_layer import validate  # noqa: E402

KL = ROOT / "outputs" / "knowledge_layer"
PARTIAL = KL / "fault_diagnostics.partial.csv"
COLS = ["case", "kind", "hermit_consistent", "hermit_message", "shacl_conforms", "shacl_results", "source_shape",
        "component", "path", "focus_node", "hermit_s", "shacl_s"]


def local(term) -> str:
    s = str(term) if term is not None else ""
    return s.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def check(case: str, kind: str, graph: Graph, shapes: Path, workdir: Path) -> list[dict]:
    owl = workdir / "case.owl"
    graph.serialize(owl, format="xml")
    r = validate.hermit(owl)
    from pyshacl import validate as shacl_validate
    import time

    sg = Graph().parse(shapes, format="turtle")
    t0 = time.perf_counter()
    conforms, report, _ = shacl_validate(graph, shacl_graph=sg, inference="none", advanced=True, allow_warnings=True)
    dt = round(time.perf_counter() - t0, 2)
    base = {"case": case, "kind": kind, "hermit_consistent": r["consistent"],
            "hermit_message": (r["error"] or "").replace("\n", " ")[:200], "shacl_conforms": bool(conforms),
            "hermit_s": r["reason_s"], "shacl_s": dt}
    results = list(report.subjects(RDF.type, SH.ValidationResult))
    rows = []
    for res in results:
        shape = report.value(res, SH.sourceShape)
        parent = next(iter(sg.subjects(SH.property, shape)), None) if shape is not None else None
        rows.append({**base, "shacl_results": len(results),
                     "source_shape": local(parent) + "/" + local(sg.value(shape, SH.path)) if parent is not None else local(shape),
                     "component": local(report.value(res, SH.sourceConstraintComponent)),
                     "path": local(report.value(res, SH.resultPath)), "focus_node": local(report.value(res, SH.focusNode))})
    return rows or [{**base, "shacl_results": 0, "source_shape": "", "component": "", "path": "", "focus_node": ""}]


def main() -> None:
    done = set()
    if PARTIAL.exists():
        done = {row["case"] for row in csv.DictReader(open(PARTIAL, encoding="utf-8"))}
    g = Graph().parse(KL / "ontology" / "dmi-kg.ttl", format="turtle")
    shapes = ROOT / "ontology" / "shapes" / "dmi-shapes.ttl"
    cases = [("F0 unmodified graph (negative control)", "control", None)]
    cases += [(name, kind, mutate) for name, (kind, mutate) in validate.faults(g).items()]
    with tempfile.TemporaryDirectory() as tmp:
        for name, kind, mutate in cases:
            if name in done:
                continue
            h = Graph()
            for t in g:
                h.add(t)
            if mutate is not None:
                mutate(h)
            rows = check(name, kind, h, shapes, Path(tmp))
            new = not PARTIAL.exists()
            with open(PARTIAL, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLS)
                if new:
                    w.writeheader()
                w.writerows(rows)
            print(name, "done", flush=True)
    df = pd.read_csv(PARTIAL)
    order = [c[0] for c in cases]
    df["order"] = df["case"].map(order.index)
    df = df.sort_values(["order", "source_shape", "focus_node"]).drop(columns="order")
    assert list(dict.fromkeys(df["case"])) == order, "not every case was run"
    df.to_csv(KL / "fault_diagnostics.csv", index=False)
    summary = (df.groupby("case", sort=False)
                 .agg(kind=("kind", "first"), hermit_consistent=("hermit_consistent", "first"),
                      shacl_conforms=("shacl_conforms", "first"), shacl_results=("shacl_results", "first"),
                      shapes=("source_shape", lambda s: "; ".join(sorted({x for x in s if isinstance(x, str) and x}))),
                      components=("component", lambda s: "; ".join(sorted({x for x in s if isinstance(x, str) and x}))),
                      hermit_s=("hermit_s", "first"), shacl_s=("shacl_s", "first"))
                 .reset_index())
    summary.to_csv(KL / "fault_diagnostics_summary.csv", index=False)
    PARTIAL.unlink()
    print(summary.to_string())


if __name__ == "__main__":
    main()
