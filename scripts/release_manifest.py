"""Manifest of the artifacts behind the reported results: path, size, SHA-256 and the version that wrote them.

    python scripts/release_manifest.py

Lists the code, configuration, ontology and shapes, the knowledge graph, the Power BI project and the validation and
evaluation reports, so that the files of a release can be compared with the ones used for the manuscript. Writes
outputs/release_manifest.json. The DOI of a release is not known before it is archived and is not written here.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "code": ["src/knowledge_layer/*.py", "src/knowledge_layer/*.java", "scripts/*.py", "run_pipeline.py"],
    "configuration": ["config/*.yaml"],
    "ontology_and_shapes": ["ontology/*.ttl", "ontology/shapes/*.ttl"],
    "knowledge_graph": ["outputs/knowledge_layer/ontology/dmi-kg.ttl", "outputs/knowledge_layer/ontology/dmi-kg.owl",
                        "outputs/knowledge_layer/ontology/cells.csv", "outputs/knowledge_layer/ontology/owl_metrics.json",
                        "outputs/knowledge_layer/metadata/dataset.jsonld"],
    "powerbi_project": ["outputs/knowledge_layer/powerbi/DMI_VDA.pbip", "outputs/knowledge_layer/powerbi/data/*.csv",
                        "outputs/knowledge_layer/powerbi/project_summary.json"],
    "validation_reports": ["outputs/knowledge_layer/knowledge_layer_summary.json", "outputs/knowledge_layer/fault_injection.csv",
                           "outputs/knowledge_layer/fault_diagnostics*.csv", "outputs/knowledge_layer/scalability*",
                           "outputs/knowledge_layer/cq_latency.csv", "outputs/knowledge_layer/shacl_constraints.csv",
                           "outputs/knowledge_layer/provenance_*.csv", "outputs/knowledge_layer/count_reconciliation.json",
                           "outputs/knowledge_layer/dataframe_baseline.csv",
                           "outputs/knowledge_layer/integrity_on_faults.csv",
                           "outputs/knowledge_layer/independent_record_*.csv",
                           "outputs/knowledge_layer/lineage_summary.json", "outputs/knowledge_layer/ontology/dmi-lineage.ttl",
                           "ontology/shapes/dmi-lineage-shapes.ttl", "outputs/knowledge_layer/synthetic_scalability*"],
    "figures": ["outputs/knowledge_layer/figures/*.png", "outputs/knowledge_layer/powerbi/screenshots/*.png",
                "outputs/knowledge_layer/ontology/screenshots/*.png"],
    "evaluation_reports": ["outputs/knowledge_layer/timeseries/*.csv", "outputs/knowledge_layer/multiplicity.csv",
                           "outputs/knowledge_layer/association/*.csv", "results/imputation/backcast_validation*"],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    summary = json.loads((ROOT / "outputs/knowledge_layer/knowledge_layer_summary.json").read_text(encoding="utf-8"))
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version = next(line.split(":", 1)[1].strip() for line in cff.splitlines() if line.startswith("version:"))
    files = {}
    for group, patterns in GROUPS.items():
        found = sorted({p for pat in patterns for p in ROOT.glob(pat) if p.is_file()})
        files[group] = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p),
                         "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))} for p in found]
    manifest = {"code_version": version, "knowledge_layer_run_version": summary.get("version"),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "doi": None,
                "note": "doi is null until the release is archived in Zenodo", "files": files}
    (ROOT / "outputs" / "release_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(version, summary.get("version"), {k: len(v) for k, v in files.items()})


if __name__ == "__main__":
    main()
