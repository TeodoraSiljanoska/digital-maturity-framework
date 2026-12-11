"""Lineage layer of the knowledge graph: PROV-O derivations and activities for every cell, in a separate file.

    python scripts/run_knowledge_layer.py     # outputs/knowledge_layer/ontology/dmi-kg.ttl and cells.csv
    python scripts/lineage_layer.py

The graph records the provenance of each value (state, source, phase; edition and retrieval method of published
values). This script adds its lineage, without changing the graph:

* published cell  -> prov:wasDerivedFrom the source file it was read from (dmi:SourceFile with SHA-256, URL or local
  path, edition date and retrieval time), taken from the acquisition records (data/raw);
* carried cell    -> prov:wasDerivedFrom the published cell it was carried from, prov:wasGeneratedBy
  dmi:Activity_Carry, with distance and direction. The source follows the pipeline's rule
  (preprocessing.pipeline._gap_limited_fill_series and knowledge_layer.context): forward fill of at most two years
  first, then backward fill of at most two years;
* reconstructed   -> prov:wasGeneratedBy dmi:Activity_MICE (prov:used the panel, parameters of config/imputation.yaml);
* DMI             -> prov:wasDerivedFrom the component cells of the same country and year (pillars of
  config/index.yaml), prov:wasGeneratedBy dmi:Activity_Index.

The layer is checked with its own SHACL shapes (ontology/shapes/dmi-lineage-shapes.ttl) on the graph plus the layer,
and three positive controls (a carried cell without its source, a carried cell pointing to a reconstructed cell, a
source file without its checksum) must be detected.

Writes outputs/knowledge_layer/ontology/dmi-lineage.ttl and outputs/knowledge_layer/lineage_summary.json.
"""

from __future__ import annotations

import glob
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import yaml
from rdflib import XSD, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCAT, DCTERMS, PROV, RDF, RDFS

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "outputs" / "knowledge_layer"
RAW = ROOT / "data" / "raw"
DMI = Namespace("http://purl.org/dmi-framework#")
SHAPES = ROOT / "ontology" / "shapes" / "dmi-lineage-shapes.ttl"
CARRY = 2
WDI_FILE = RAW / "world_bank" / "wdi_vintage_20260809.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(ind: str, iso: str, year: int) -> URIRef:
    return DMI[f"SE_{ind}_{iso}_{int(year)}"]


def carry_source(published_years, year: int):
    """Year and direction the pipeline carries ``year`` from: forward fill first, then backward fill (two years)."""
    before = [y for y in published_years if y < year]
    if before and year - max(before) <= CARRY:
        return max(before), "forward"
    after = [y for y in published_years if y > year]
    if after and min(after) - year <= CARRY:
        return min(after), "backward"
    return None, None


def build() -> tuple[Graph, dict]:
    cells = pd.read_csv(KL / "ontology" / "cells.csv")
    g = Graph()
    for p, ns in (("dmi", DMI), ("prov", PROV), ("dcat", DCAT), ("dcterms", DCTERMS), ("xsd", XSD), ("rdfs", RDFS)):
        g.bind(p, ns)
    g.add((DMI.SourceFile, RDFS.subClassOf, PROV.Entity))
    g.add((DMI.SourceFile, RDFS.subClassOf, DCAT.Distribution))
    stats = {"published": 0, "carried": 0, "reconstructed": 0, "constructed": 0, "dmi_component_links": 0,
             "carried_forward": 0, "carried_backward": 0}

    def activity(name, label, cfg_file, parameters=None):
        a = DMI[name]
        g.add((a, RDF.type, PROV.Activity))
        g.add((a, RDFS.label, Literal(label, lang="en")))
        g.add((a, DMI.configFile, Literal(cfg_file)))
        g.add((a, DMI.configSha256, Literal(sha256(ROOT / cfg_file))))
        if parameters is not None:
            g.add((a, DMI.parameters, Literal(json.dumps(parameters, sort_keys=True, default=str))))
        return a

    carry = activity("Activity_Carry", "Carry of published values, forward then backward, at most two years",
                     "config/preprocessing.yaml", {"max_gap_years": CARRY, "order": "forward fill, then backward fill"})
    imp_cfg = yaml.safe_load(open(ROOT / "config" / "imputation.yaml", encoding="utf-8"))
    mice = activity("Activity_MICE", "Reconstruction with chained equations (IterativeImputer, random forest)",
                    "config/imputation.yaml", imp_cfg)
    g.add((mice, PROV.used, DMI.Dataset_panel))
    idx_cfg = yaml.safe_load(open(ROOT / "config" / "index.yaml", encoding="utf-8"))
    index = activity("Activity_Index", "Construction of the DMI: min-max scaling, pillar means, weighted mean",
                     "config/index.yaml", {"pillars": idx_cfg["pillars"], "weights": idx_cfg["default_weights"]})

    # source files of the published values
    def source_file(key, sha, issued, retrieved, url=None, path=None):
        s = DMI[f"SourceFile_{key}"]
        if (s, RDF.type, DMI.SourceFile) not in g:
            g.add((s, RDF.type, DMI.SourceFile))
            g.add((s, DMI.sha256, Literal(sha)))
            if issued is not None and not pd.isna(issued):
                g.add((s, DCTERMS.issued, Literal(str(issued))))
            if retrieved is not None and not pd.isna(retrieved):
                g.add((s, DMI.retrievedAt, Literal(str(retrieved), datatype=XSD.dateTime)))
            if url:
                g.add((s, DCAT.downloadURL, URIRef(url)))
            if path:
                g.add((s, DMI.localPath, Literal(path)))
        return s

    src = {}
    eds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RAW / "*" / "*_panel_value_provenance.csv")))],
                    ignore_index=True)
    for r in eds.itertuples(index=False):
        s = source_file(r.file_sha256[:16], r.file_sha256, r.vintage_date, r.retrieved_at, url=r.source_url)
        src[(r.indicator_id, r.country_iso3, int(r.reference_year), r.edition)] = s
    ctx = pd.read_csv(RAW / "world_bank_context" / "wdi_context_vintage_20261008.csv")
    for r in ctx.itertuples(index=False):
        s = source_file(r.response_sha256[:16], r.response_sha256, r.wdi_lastupdated, r.retrieved_at, url=r.source_url)
        src[(r.indicator_id, r.country_iso3, int(r.year), "WDI vintage 2026-10-08")] = s
    wdi = pd.read_csv(WDI_FILE)
    s_wdi = source_file("wdi_vintage_20260809", sha256(WDI_FILE), "2026-08-09", wdi["retrieved_at"].iloc[0],
                        path=str(WDI_FILE.relative_to(ROOT)).replace("\\", "/"))
    g.add((s_wdi, DCAT.accessURL, URIRef("https://api.worldbank.org/v2/")))
    for r in wdi.itertuples(index=False):
        src[(r.indicator_id, r.country_iso3, int(r.year), "WDI vintage 2026-08-09")] = s_wdi

    official = cells[cells["provenance"] == "official"]
    years = {k: sorted(v["year"].astype(int)) for k, v in official.groupby(["indicator_id", "country_iso3"])}
    value = {(r.indicator_id, r.country_iso3, int(r.year)): float(r.value) for r in cells.itertuples(index=False)}
    pillars = [i for spec in idx_cfg["pillars"].values() for i in spec["indicators"]]
    for r in cells.itertuples(index=False):
        c, y = cell(r.indicator_id, r.country_iso3, r.year), int(r.year)
        if r.provenance == "official":
            g.add((c, PROV.wasDerivedFrom, src[(r.indicator_id, r.country_iso3, y, r.edition)]))
            stats["published"] += 1
        elif r.provenance == "carried_forward":
            sy, direction = carry_source(years.get((r.indicator_id, r.country_iso3), []), y)
            assert sy is not None, (r.indicator_id, r.country_iso3, y)
            assert value[(r.indicator_id, r.country_iso3, sy)] == float(r.value), (r.indicator_id, r.country_iso3, y)
            g.add((c, PROV.wasDerivedFrom, cell(r.indicator_id, r.country_iso3, sy)))
            g.add((c, PROV.wasGeneratedBy, carry))
            g.add((c, DMI.carryDistance, Literal(abs(y - sy), datatype=XSD.integer)))
            g.add((c, DMI.carryDirection, Literal(direction)))
            stats["carried"] += 1
            stats[f"carried_{direction}"] += 1
        elif r.provenance == "mice_imputed":
            g.add((c, PROV.wasGeneratedBy, mice))
            stats["reconstructed"] += 1
        elif r.provenance == "constructed":
            for ind in pillars:
                if (ind, r.country_iso3, y) in value:
                    g.add((c, PROV.wasDerivedFrom, cell(ind, r.country_iso3, y)))
                    stats["dmi_component_links"] += 1
            g.add((c, PROV.wasGeneratedBy, index))
            stats["constructed"] += 1
    stats["source_files"] = len(set(g.subjects(RDF.type, DMI.SourceFile)))
    stats["triples"] = len(g)
    return g, stats


def shacl(data: Graph) -> tuple[bool, int, float]:
    from pyshacl import validate

    t0 = time.perf_counter()
    conforms, report, _ = validate(data, shacl_graph=Graph().parse(SHAPES, format="turtle"), inference="none",
                                   advanced=True, allow_warnings=True)
    from rdflib.namespace import SH
    return bool(conforms), len(set(report.subjects(RDF.type, SH.ValidationResult))), time.perf_counter() - t0


def main() -> None:
    kg = Graph().parse(KL / "ontology" / "dmi-kg.ttl", format="turtle")
    lin, stats = build()
    assert all((c, RDF.type, DMI.ScoreEntry) in kg for c in set(lin.subjects(PROV.wasDerivedFrom, None))
               | {o for o in lin.objects(None, PROV.wasDerivedFrom) if str(o).startswith(str(DMI) + "SE_")})
    lin.serialize(KL / "ontology" / "dmi-lineage.ttl", format="turtle")
    data = kg + lin
    conforms, n, sec = shacl(data)
    controls = {}
    carried = sorted(set(lin.subjects(DMI.carryDistance, None)))
    c0 = carried[0]
    src0 = next(lin.objects(c0, PROV.wasDerivedFrom))
    mice0 = sorted(set(lin.subjects(PROV.wasGeneratedBy, DMI.Activity_MICE)))[0]
    sf0 = sorted(set(lin.subjects(RDF.type, DMI.SourceFile)))[0]
    for name, remove, add in [
        ("carried cell without its source", [(c0, PROV.wasDerivedFrom, src0)], []),
        ("carried cell derived from a reconstructed cell", [(c0, PROV.wasDerivedFrom, src0)],
         [(c0, PROV.wasDerivedFrom, mice0)]),
        ("source file without its checksum", list(lin.triples((sf0, DMI.sha256, None))), []),
    ]:
        d = kg + lin
        for t in remove:
            d.remove(t)
        for t in add:
            d.add(t)
        ok, k, _ = shacl(d)
        controls[name] = {"detected": not ok, "results": k}
    summary = stats | {"shacl_conforms": conforms, "shacl_results": n, "shacl_s": round(sec, 1),
                       "controls": controls, "graph_triples": len(kg)}
    (KL / "lineage_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    assert conforms and all(v["detected"] for v in controls.values())


if __name__ == "__main__":
    main()
