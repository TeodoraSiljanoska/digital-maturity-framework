"""RDF Data Cube integrity constraints on the faulty copies of the fault-injection test.

    python scripts/run_knowledge_layer.py   # outputs/knowledge_layer/ontology/dmi-kg.ttl, ontology/dmi-qb-structure.ttl
    python scripts/integrity_on_faults.py

The main run checks the seven integrity constraints (IC-1, IC-2, IC-3, IC-4, IC-11, IC-12, IC-14) only on the unmodified
graph. This script loads the same graph and cube structure, applies each fault of knowledge_layer.validate.faults to a
copy and runs the seven constraints of validate.qb_integrity on it five times; the unmodified graph is the negative
control. Writes outputs/knowledge_layer/integrity_on_faults.csv (violated constraints, median and interquartile range of
the time of the seven queries together).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knowledge_layer import validate  # noqa: E402

REPS = 5


def run(reps: int = REPS) -> pd.DataFrame:
    base = Graph()
    base.parse(ROOT / "outputs" / "knowledge_layer" / "ontology" / "dmi-kg.ttl", format="turtle")
    qbs = Graph()
    qbs.parse(ROOT / "ontology" / "dmi-qb-structure.ttl", format="turtle")
    cases = {"F0 unmodified graph (negative control)": None, **validate.faults(base)}
    rows = []
    for name, spec in cases.items():
        h = Graph()
        for t in base:
            h.add(t)
        for t in qbs:
            h.add(t)
        if spec is not None:
            spec[1](h)
        times, res = [], {}
        for _ in range(reps):
            start = time.perf_counter()
            res = validate.qb_integrity(h)
            times.append(time.perf_counter() - start)
        q1, med, q3 = np.percentile(times, [25, 50, 75])
        violated = [k.split(" ")[0] for k, v in res.items() if v["violated"]]
        rows.append({"case": name, "detected": bool(violated), "violated": "; ".join(violated),
                     "median_s": round(float(med), 2), "iqr_s": round(float(q3 - q1), 2), "reps": reps})
    return pd.DataFrame(rows)


def main() -> None:
    out = run()
    out.to_csv(ROOT / "outputs" / "knowledge_layer" / "integrity_on_faults.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
