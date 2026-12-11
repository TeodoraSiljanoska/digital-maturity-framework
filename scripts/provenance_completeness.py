"""Provenance completeness of the cells of the knowledge graph, by value type and applicable requirement.

    python scripts/run_knowledge_layer.py   # outputs/knowledge_layer/ontology/cells.csv
    python scripts/provenance_completeness.py

Every cell of the graph is assigned one value type: a published value read from a publisher's edition (X3, X5, X6,
X7, X10, C2), a published value retrieved from the World Bank WDI API (X1, X2, X4, X8, X9, C1, Z1-Z6), a carried
value, a reconstructed value or a constructed DMI value. Each type has its own list of applicable provenance
requirements. For every requirement the script reports the share of cells that meet it in the graph and in the
pipeline's provenance records (data/raw/*/*_panel_value_provenance.csv, the WDI vintage files and their metadata).

A requirement that is recorded nowhere (for example, the published value from which a carried cell was carried)
gets coverage 0 in both columns. The script does not average the requirements into one percentage: the result is a
list of what is and is not recorded.

Writes outputs/knowledge_layer/provenance_completeness.csv.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "outputs" / "knowledge_layer"
EDITION_IDS = {"X3", "X5", "X6", "X7", "X10", "C2"}
KEYS = ["indicator_id", "country_iso3", "year"]


def value_type(row) -> str:
    if row.provenance == "official":
        return "published_edition" if row.indicator_id in EDITION_IDS else "published_api"
    return {"carried_forward": "carried", "mice_imputed": "reconstructed", "constructed": "constructed"}[row.provenance]


def main() -> None:
    cells = pd.read_csv(KL / "ontology" / "cells.csv")
    cells["type"] = cells.apply(value_type, axis=1)
    rec = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "data" / "raw" / "*" / "*_panel_value_provenance.csv"))],
                    ignore_index=True).rename(columns={"reference_year": "year"})
    rec = rec.drop_duplicates(KEYS, keep="last")
    wdi = pd.concat([pd.read_csv(ROOT / "data" / "raw" / "world_bank" / "wdi_vintage_20260809.csv"),
                     pd.read_csv(ROOT / "data" / "raw" / "world_bank_context" / "wdi_context_vintage_20261008.csv")],
                    ignore_index=True).drop_duplicates(KEYS, keep="last")
    ctx_meta = {m["indicator_id"]: m for m in json.load(open(ROOT / "data" / "raw" / "world_bank_context" /
                                                             "wdi_context_vintage_20261008_metadata.json", encoding="utf-8"))}
    ed = cells.merge(rec, on=KEYS, how="left", suffixes=("", "_rec"))
    api = cells.merge(wdi[KEYS + ["retrieved_at"]], on=KEYS, how="left")
    rows = []

    def add(t, requirement, graph, records, note=""):
        g = cells[cells["type"] == t]
        rows.append({"value_type": t, "cells": int(len(g)), "requirement": requirement, "graph": graph, "records": records,
                     "note": note})

    common = [("provenance state", "provenance"), ("source", "source_id"), ("processing phase", "phase")]
    for t in ("published_edition", "published_api", "carried", "reconstructed", "constructed"):
        g = cells[cells["type"] == t]
        for name, col in common:
            share = float(g[col].notna().mean())
            add(t, name, share, share)
    for t, frame in (("published_edition", ed), ("published_api", api)):
        g = frame[frame["type"] == t]
        add(t, "edition", float(g["edition"].notna().mean()), float(g["edition"].notna().mean()))
        add(t, "retrieval method", float(g["method"].notna().mean()), float(g["method"].notna().mean()))
    g = ed[ed["type"] == "published_edition"]
    add("published_edition", "verification", float(g["verification"].notna().mean()),
        float(g["verification_rec"].notna().mean() if "verification_rec" in g else g["verification"].notna().mean()))
    for name, col in (("edition date", "vintage_date"), ("source URL", "source_url"), ("retrieval time", "retrieved_at"),
                      ("file checksum (SHA-256)", "file_sha256")):
        add("published_edition", name, 0.0, float(g[col].notna().mean()))
    g = api[api["type"] == "published_api"]
    add("published_api", "retrieval time", 1.0, float(g["retrieved_at"].notna().mean()),
        "graph: dmi:retrievedAt of the WDI source (one timestamp per vintage)")
    z = g["indicator_id"].str.startswith("Z")
    add("published_api", "request URL and response checksum", 0.0, float(z.mean()),
        "recorded per request for Z1-Z6 only (vintage metadata); not recorded for the main WDI vintage")
    assert all(ctx_meta[i].get("response_sha256") and ctx_meta[i].get("request_url") for i in ctx_meta)
    add("carried", "published value it was carried from", 0.0, 0.0, "not recorded")
    g = cells[cells["type"] == "reconstructed"]
    add("reconstructed", "position of the reconstruction", float(g["scope"].notna().mean()), float(g["scope"].notna().mean()))
    add("reconstructed", "imputer and its parameters", 0.0, 1.0, "dataset level: config/imputation.yaml and results/imputation")
    add("constructed", "constituent values and weights", 0.0, 1.0, "dataset level: config/index.yaml and the cells of X1-X10")
    out = pd.DataFrame(rows)
    out.to_csv(KL / "provenance_completeness.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
