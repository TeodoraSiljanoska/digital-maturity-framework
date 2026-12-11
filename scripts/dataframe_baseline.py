"""Baseline without a semantic layer: the ten faults of the fault-injection test applied to the pipeline tables and
checked with ten pandas rules.

    python scripts/run_knowledge_layer.py   # cells.csv and the Power BI tables
    python scripts/dataframe_baseline.py

The graph of the knowledge layer is built from the same tables. Each fault of knowledge_layer.validate.faults is
mirrored as a change of a table: F1 a second row for X2-MKD-2020 with value 99, F2 the year 2031, F3 an empty
provenance state, F4 the context cell Z1-MKD-2020 marked as reconstructed, F5 Z4 placed in the composite, F6 the series
X1-MKD with three published years, F7 a p-value of 1.7, F8 MKD added to the indicator table, F9 a second row for
X2-MKD-2020 with another provenance state, F10 the cell X2-MKD-2020 linked to the series X2-SRB. The unmodified tables
are the negative control. For every case the script records which rules report a violation and the time of the check.

Writes outputs/knowledge_layer/dataframe_baseline.csv.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "outputs" / "knowledge_layer"
KEYS = ["indicator_id", "country_iso3", "year"]
CELL = ("X2", "MKD", 2020)


def load() -> Dict[str, pd.DataFrame]:
    cells = pd.read_csv(KL / "ontology" / "cells.csv")
    cells["series_id"] = cells["indicator_id"] + "_" + cells["country_iso3"]
    data = KL / "powerbi" / "data"
    return {"cells": cells,
            "series": pd.read_csv(data / "fact_series.csv"),
            "indicators": pd.read_csv(data / "dim_indicator.csv"),
            "estimates": pd.read_csv(data / "fact_estimate.csv"),
            "countries": pd.read_csv(data / "dim_country.csv")}


def rules(t: Dict[str, pd.DataFrame]) -> Dict[str, int]:
    """Number of violating rows per rule (0 = the rule holds)."""
    c, s, ind = t["cells"], t["series"], t["indicators"]
    context = set(ind.loc[ind["family"].str.startswith("Context"), "indicator_id"])
    official = c[c["provenance"] == "official"].groupby(["indicator_id", "country_iso3"]).size().rename("cells_official")
    agg = s.merge(official, left_on=["indicator_id", "country_iso3"], right_index=True, how="left").fillna({"cells_official": 0})
    # the 228 series of the graph: the 216 indicator series of fact_series and one DMI series per country
    all_series = pd.concat([s[["indicator_id", "country_iso3"]],
                            t["countries"][["country_iso3"]].assign(indicator_id="DMI")], ignore_index=True)
    series_key = (all_series["indicator_id"] + "_" + all_series["country_iso3"]).to_frame("series_id").assign(
        s_ind=all_series["indicator_id"].to_numpy(), s_cty=all_series["country_iso3"].to_numpy())
    linked = c.merge(series_key, on="series_id", how="left")
    return {
        "R1 key unique": int(c.duplicated(KEYS, keep=False).sum()),
        "R2 year in 2012-2025": int((~c["year"].between(2012, 2025)).sum()),
        "R3 provenance present": int(c["provenance"].isna().sum()),
        "R4 context cells not reconstructed": int((c["indicator_id"].isin(context) & (c["provenance"] == "mice_imputed")).sum()),
        "R5 context indicators outside the composite": int((ind["indicator_id"].isin(context) & ind["in_composite"].astype(bool)).sum()),
        "R6 published-year count matches cells": int((agg["n_official"] != agg["cells_official"]).sum()),
        "R7 p-value in [0, 1]": int((~t["estimates"]["pvalue"].between(0, 1)).sum()),
        "R8 indicator and country ids disjoint": int(ind["indicator_id"].isin(t["countries"]["country_iso3"]).sum()),
        "R9 one provenance state per cell": int((c.groupby(KEYS)["provenance"].nunique() > 1).sum()),
        "R10 cell and series agree": int(((linked["s_ind"] != linked["indicator_id"]) | (linked["s_cty"] != linked["country_iso3"])).sum()),
    }


def _row(t, key=CELL):
    c = t["cells"]
    return (c["indicator_id"] == key[0]) & (c["country_iso3"] == key[1]) & (c["year"] == key[2])


def faults() -> Dict[str, Callable[[Dict[str, pd.DataFrame]], None]]:
    def dup(t):
        r = t["cells"][_row(t)].assign(value=99.0)
        t["cells"] = pd.concat([t["cells"], r], ignore_index=True)

    def year_out(t):
        t["cells"].loc[_row(t), "year"] = 2031

    def no_prov(t):
        t["cells"].loc[_row(t), "provenance"] = None

    def ctx_imputed(t):
        m = _row(t, ("Z1", "MKD", 2020))
        t["cells"].loc[m, "provenance"] = "mice_imputed"
        t["cells"].loc[m, "scope"] = "interior"

    def ctx_in_pillar(t):
        t["indicators"].loc[t["indicators"]["indicator_id"] == "Z4", "in_composite"] = True

    def n_official(t):
        s = t["series"]
        s.loc[(s["indicator_id"] == "X1") & (s["country_iso3"] == "MKD"), "n_official"] = 3

    def p_out(t):
        e = t["estimates"]
        e.loc[(e["indicator_id"] == "X2") & (e["arm"] == "FE, pooled over 10 imputations"), "pvalue"] = 1.7

    def two_types(t):
        t["indicators"] = pd.concat([t["indicators"], pd.DataFrame([{"indicator_id": "MKD", "family": "Core (X)",
                                                                     "in_composite": False}])], ignore_index=True)

    def two_prov(t):
        r = t["cells"][_row(t)].assign(provenance="carried_forward")
        t["cells"] = pd.concat([t["cells"], r], ignore_index=True)

    def wrong_series(t):
        t["cells"].loc[_row(t), "series_id"] = "X2_SRB"

    return {"F1 duplicate cell with a different value": dup, "F2 year outside 2012-2025": year_out,
            "F3 cell without provenance": no_prov, "F4 context cell marked as reconstructed": ctx_imputed,
            "F5 context indicator placed in a DMI pillar": ctx_in_pillar,
            "F6 series count disagrees with its cells": n_official, "F7 p-value outside [0, 1]": p_out,
            "F8 country also typed as indicator": two_types, "F9 cell with two provenance states": two_prov,
            "F10 cell linked to another country's series": wrong_series}


def run() -> pd.DataFrame:
    base = load()
    cases = {"F0 unmodified tables (negative control)": lambda t: None, **faults()}
    rows: List[dict] = []
    for name, mutate in cases.items():
        t = {k: v.copy() for k, v in base.items()}
        mutate(t)
        start = time.perf_counter()
        res = rules(t)
        ms = 1000 * (time.perf_counter() - start)
        hit = [k for k, v in res.items() if v]
        rows.append({"case": name, "detected": bool(hit), "rules": "; ".join(hit), "violations": sum(res.values()),
                     "check_ms": round(ms, 1)})
    return pd.DataFrame(rows)


def main() -> None:
    out = run()
    out.to_csv(KL / "dataframe_baseline.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
