"""Values and provenance states of the knowledge graph checked against the acquisition records, without the
pipeline's processed tables.

    python scripts/run_knowledge_layer.py      # outputs/knowledge_layer/ontology/dmi-kg.ttl
    python scripts/independent_record_check.py

The competency questions are compared with pandas answers computed from outputs/knowledge_layer/ontology/cells.csv,
the table from which the graph itself is generated, so that comparison checks the graph and the queries but not the
data. This check takes its expected values from the records written when the data were acquired, before validation,
processing, carrying, imputation and graph generation:

* data/raw/world_bank/wdi_vintage_20260809.csv: X1, X2, X4, X8, X9, C1 (WDI API, vintage of 9 August 2026);
* data/raw/world_bank_context/wdi_context_vintage_20261008.csv: Z1-Z6 (WDI API, 8 October 2026);
* data/raw/*/*_panel_value_provenance.csv: X3, X5, X6, X7, X10, C2, read from the publishers' editions.

The only rule taken from the configuration is the transformation in config/indicators.yaml (natural logarithm of
C1). The graph is read with rdflib from outputs/knowledge_layer/ontology/dmi-kg.ttl. For every cell of the 18 measured
indicators:

* published: a record of the same indicator, country and year (and edition, where a year has several) with the same
  value after the transformation (relative tolerance 1e-9), and the same edition and retrieval method;
* carried: no record of an edition used in the graph for that year, and a record of the same country and indicator
  at most two years away whose value equals the carried value (the direction and distance are reported);
* reconstructed: the distance to the nearest record of a used edition is reported (carrying covers up to two years).

Records with a value that do not appear as published cells are reported with their edition. The check verifies the
steps after acquisition; whether a record equals the number printed in the publisher's edition is verified by the
SHA-256 of the downloaded file and, for 561 values, by a second channel of the publisher or by arithmetic (column
"verification" of the records).

Writes outputs/knowledge_layer/independent_record_check.csv (one row per cell) and independent_record_summary.csv.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
KL = ROOT / "outputs" / "knowledge_layer"
DMI_NS = "http://purl.org/dmi-framework#"
KEYS = ["indicator_id", "country_iso3", "year"]
RTOL = 1e-9
CARRY = 2


def transformations() -> dict:
    """Indicator id -> transformation of config/indicators.yaml (the context indicators Z1-Z6 are not transformed)."""
    cfg = yaml.safe_load(open(ROOT / "config" / "indicators.yaml", encoding="utf-8"))
    return {spec["indicator_id"]: spec.get("transformation", "none") for spec in cfg["indicators"]}


def records() -> pd.DataFrame:
    """Acquisition records with a value: one row per indicator, country, year and edition."""
    wdi = pd.read_csv(RAW / "world_bank" / "wdi_vintage_20260809.csv").assign(
        edition="WDI vintage 2026-08-09", method="api")
    ctx = pd.read_csv(RAW / "world_bank_context" / "wdi_context_vintage_20261008.csv").assign(
        edition="WDI vintage 2026-10-08")
    eds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RAW / "*" / "*_panel_value_provenance.csv")))],
                    ignore_index=True).rename(columns={"reference_year": "year"})
    cols = KEYS + ["value", "edition", "method"]
    rec = pd.concat([wdi[cols], ctx[cols], eds[cols]], ignore_index=True)
    rec = rec[rec["value"].notna()].copy()
    rec["year"] = rec["year"].astype(int)
    return rec.reset_index(drop=True)


def graph_cells() -> pd.DataFrame:
    import rdflib

    g = rdflib.Graph()
    g.parse(KL / "ontology" / "dmi-kg.ttl", format="turtle")
    q = """
    PREFIX dmi: <%s>
    SELECT ?e ?ind ?c ?y ?v ?p ?s ?ed ?m WHERE {
      ?e a dmi:ScoreEntry ; dmi:entryIndicator ?ind ; dmi:entryCountry ?c ; dmi:year ?y ; dmi:matrixValue ?v ;
         dmi:hasProvenance ?p ; dmi:entrySource ?s .
      OPTIONAL { ?e dmi:edition ?ed } OPTIONAL { ?e dmi:retrievalMethod ?m }
    }""" % DMI_NS
    tail = lambda x: str(x).rsplit("#", 1)[-1] if x is not None else None  # noqa: E731
    rows = [{"cell": tail(r.e), "indicator_id": tail(r.ind).removeprefix("Ind_"),
             "country_iso3": tail(r.c).removeprefix("Country_"), "year": int(r.y), "graph_value": float(r.v),
             "state": tail(r.p).removeprefix("Prov_"), "source": tail(r.s).removeprefix("Source_"),
             "graph_edition": str(r.ed) if r.ed is not None else None,
             "graph_method": str(r.m) if r.m is not None else None} for r in g.query(q)]
    return pd.DataFrame(rows)


def check(cells: pd.DataFrame, rec: pd.DataFrame, trans: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rec = rec.copy()
    rec["expected"] = [np.log(v) if trans.get(i) == "log" else float(v) for i, v in zip(rec["indicator_id"], rec["value"])]
    measured = cells[cells["indicator_id"].isin(set(rec["indicator_id"]))].copy()
    used_editions = set(measured.loc[measured["state"] == "official", "graph_edition"].dropna())
    used = rec[rec["edition"].isin(used_editions)]
    by_series = {k: v for k, v in used.groupby(["indicator_id", "country_iso3"])}
    by_key = {k: v for k, v in rec.groupby(KEYS)}
    out = []
    for r in measured.itertuples(index=False):
        row = r._asdict()
        same = by_key.get((r.indicator_id, r.country_iso3, r.year))
        series = by_series.get((r.indicator_id, r.country_iso3))
        if r.state == "official":
            cand = same if same is not None else rec.iloc[0:0]
            if len(cand) > 1:
                cand = cand[cand["edition"] == r.graph_edition]
            ok_rec = len(cand) == 1
            exp = float(cand["expected"].iloc[0]) if ok_rec else np.nan
            row.update(record_found=ok_rec, expected=exp,
                       value_ok=bool(ok_rec and np.isclose(r.graph_value, exp, rtol=RTOL, atol=0.0)),
                       edition_ok=bool(ok_rec and cand["edition"].iloc[0] == r.graph_edition),
                       method_ok=bool(ok_rec and cand["method"].iloc[0] == r.graph_method),
                       distance=0, direction="same year")
        else:
            same_used = 0 if same is None else int(same["edition"].isin(used_editions).sum())
            near = None
            if series is not None:
                near = series.assign(dist=(series["year"] - r.year).abs()).sort_values(["dist", "year"])
            if r.state == "carried_forward":
                hit = None
                if near is not None:
                    m = near[(near["dist"] <= CARRY) & (near["dist"] > 0)
                             & np.isclose(near["expected"], r.graph_value, rtol=RTOL, atol=0.0)]
                    hit = m.iloc[0] if len(m) else None
                row.update(record_found=same_used > 0, expected=float(hit["expected"]) if hit is not None else np.nan,
                           value_ok=hit is not None, edition_ok=np.nan, method_ok=np.nan,
                           candidates=int(len(m)) if near is not None else 0,
                           distance=int(hit["dist"]) if hit is not None else np.nan,
                           direction=("forward" if hit["year"] < r.year else "backward") if hit is not None else "none")
            else:  # mice_imputed
                d = int(near["dist"].min()) if near is not None and len(near) else np.nan
                row.update(record_found=same_used > 0, expected=np.nan, value_ok=np.nan, edition_ok=np.nan,
                           method_ok=np.nan, distance=d, direction="nearest record")
        out.append(row)
    res = pd.DataFrame(out)
    official = res[res["state"] == "official"]
    matched = set(zip(official["indicator_id"], official["country_iso3"], official["year"], official["graph_edition"]))
    unused = rec[[k not in matched for k in zip(rec["indicator_id"], rec["country_iso3"], rec["year"], rec["edition"])]]
    return res, unused


def summarise(res: pd.DataFrame, unused: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (state, source), g in res.groupby(["state", "source"]):
        rows.append({
            "state": state, "source": source, "cells": len(g),
            "record_same_year": int(g["record_found"].sum()),
            "value_ok": int((g["value_ok"] == True).sum()),  # noqa: E712
            "edition_ok": int((g["edition_ok"] == True).sum()),  # noqa: E712
            "method_ok": int((g["method_ok"] == True).sum()),  # noqa: E712
            "forward_1": int(((g["direction"] == "forward") & (g["distance"] == 1)).sum()),
            "forward_2": int(((g["direction"] == "forward") & (g["distance"] == 2)).sum()),
            "backward_1": int(((g["direction"] == "backward") & (g["distance"] == 1)).sum()),
            "backward_2": int(((g["direction"] == "backward") & (g["distance"] == 2)).sum()),
            "min_distance": float(g["distance"].min()) if g["distance"].notna().any() else np.nan,
            "several_candidates": int((g["candidates"] > 1).sum()) if "candidates" in g else 0,
        })
    for ed, g in unused.groupby("edition"):
        rows.append({"state": "record_not_in_graph", "source": ed, "cells": len(g)})
    rows.append({"state": "records_total", "source": "all", "cells": len(rec)})
    return pd.DataFrame(rows)


def main() -> None:
    rec = records()
    cells = graph_cells()
    res, unused = check(cells, rec, transformations())
    res.to_csv(KL / "independent_record_check.csv", index=False)
    summary = summarise(res, unused, rec)
    summary.to_csv(KL / "independent_record_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(summary.to_string(index=False))
    off = res[res["state"] == "official"]
    car = res[res["state"] == "carried_forward"]
    mice = res[res["state"] == "mice_imputed"]
    print(f"published {len(off)}: value {int(off['value_ok'].sum())}, edition {int(off['edition_ok'].sum())}, "
          f"method {int(off['method_ok'].sum())}; carried {len(car)}: source value found {int(car['value_ok'].sum())}, "
          f"several candidates {int((car['candidates'] > 1).sum())}, "
          f"same-year record {int(car['record_found'].sum())}; reconstructed {len(mice)}: nearest record "
          f"{mice['distance'].min()}-{mice['distance'].max()} years, same-year record {int(mice['record_found'].sum())}")


if __name__ == "__main__":
    main()
