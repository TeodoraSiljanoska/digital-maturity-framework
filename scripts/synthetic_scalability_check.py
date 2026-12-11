"""Reasoning and validation time and peak memory on synthetic graphs larger than the published one.

    python scripts/synthetic_scalability_check.py            # factors 1, 2, 4 and 8 (12, 24, 48 and 96 countries)

The cells and series of the 12 countries of outputs/knowledge_layer/ontology/dmi-kg.ttl, and the country individuals
themselves, are copied k - 1 times under new IRIs (suffix _r1, _r2, ...), so a graph with factor k holds 12k countries
with the same values; the ontology and every other individual stay as they are. The copies are valid data for the
SHACL shapes and the ontology (every key indicator-country-year is new), so the run measures cost, not correctness.

Each factor runs in its own Python process. HermiT (consistency, classification and realisation) is run three times (once for 96 countries, with a Java heap of 4000 MB instead of the Owlready2 default of 2000 MB)
with knowledge_layer.validate.hermit; the peak working set of the Java process is polled every 0.2 s. The SHACL
validation (knowledge_layer.validate.shacl, the shapes of the published graph) is run once; the peak working set of
the Python process (graph in rdflib plus pySHACL) is read at the end. Windows only (psapi), no extra packages.

Writes outputs/knowledge_layer/synthetic_scalability.csv and synthetic_scalability_summary.json.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
KL = ROOT / "outputs" / "knowledge_layer"
FACTORS = (1, 2, 4, 8)
HERMIT_RUNS = 3
LARGE = {8: {"runs": 1, "java_heap_mb": 4000}}   # 96 countries: one HermiT run, Java heap 4000 MB (Owlready2 default 2000)


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


class _PE(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)
_k32.OpenProcess.restype = wt.HANDLE
_k32.GetCurrentProcess.restype = wt.HANDLE
_k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
_k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
_k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
_k32.CloseHandle.argtypes = [wt.HANDLE]
_k32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(_PE)]
_k32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(_PE)]
_psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]


def peak_mb(handle) -> float:
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    if not _psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        return float("nan")
    return pmc.PeakWorkingSetSize / 2 ** 20


def _children(name: str = "java.exe") -> list:
    snap = _k32.CreateToolhelp32Snapshot(0x2, 0)
    pe, out = _PE(), []
    pe.dwSize = ctypes.sizeof(_PE)
    ok = _k32.Process32FirstW(snap, ctypes.byref(pe))
    while ok:
        if pe.th32ParentProcessID == os.getpid() and pe.szExeFile.lower() == name:
            out.append(pe.th32ProcessID)
        ok = _k32.Process32NextW(snap, ctypes.byref(pe))
    _k32.CloseHandle(snap)
    return out


class JavaPeak(threading.Thread):
    """Largest peak working set (MB) of the Java processes started by this process while the thread runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.peak, self.handles = threading.Event(), 0.0, {}

    def run(self):
        while not self.stop.is_set():
            for pid in _children():
                if pid not in self.handles:
                    h = _k32.OpenProcess(0x1000 | 0x0010, False, pid)
                    if h:
                        self.handles[pid] = h
            for h in self.handles.values():
                v = peak_mb(h)
                if v == v:
                    self.peak = max(self.peak, v)
            time.sleep(0.2)
        for h in self.handles.values():
            v = peak_mb(h)
            if v == v:
                self.peak = max(self.peak, v)
            _k32.CloseHandle(h)


def synthetic(factor: int):
    from rdflib import Graph, URIRef
    from knowledge_layer.graph import DMI

    full = Graph().parse(KL / "ontology" / "dmi-kg.ttl", format="turtle")
    countries = set(full.objects(None, DMI.entryCountry)) | set(full.objects(None, DMI.seriesCountry))
    local = set(countries)
    for pred in (DMI.entryCountry, DMI.seriesCountry):
        local |= set(full.subjects(pred, None))
    g = Graph()
    for prefix, ns in full.namespaces():
        g.bind(prefix, ns)
    for t in full:
        g.add(t)
    own = [t for t in full if t[0] in local]
    for r in range(1, factor):
        ren = lambda n: URIRef(f"{n}_r{r}") if n in local else n  # noqa: E731
        for s, p, o in own:
            g.add((ren(s), p, ren(o)))
    return g, len(countries) * factor


def child(factor: int, out: Path) -> None:
    from rdflib.namespace import OWL, RDF
    from knowledge_layer import validate
    from knowledge_layer.graph import DMI

    assert peak_mb(_k32.GetCurrentProcess()) > 0          # fail fast if the memory API cannot be read
    t0 = time.perf_counter()
    g, n_countries = synthetic(factor)
    build_s = time.perf_counter() - t0
    row = {"factor": factor, "countries": n_countries, "triples": len(g),
           "individuals": len(set(g.subjects(RDF.type, OWL.NamedIndividual))),
           "cells": len(set(g.subjects(RDF.type, DMI.ScoreEntry))), "build_s": round(build_s, 1)}
    with tempfile.TemporaryDirectory() as tmp:
        owl = Path(tmp) / f"kg_x{factor}.owl"
        g.serialize(owl, format="xml")
        import owlready2.reasoning as orr
        orr.JAVA_MEMORY = LARGE.get(factor, {}).get("java_heap_mb", orr.JAVA_MEMORY)
        row["java_heap_mb"] = orr.JAVA_MEMORY
        runs, peaks = [], []
        for _ in range(LARGE.get(factor, {}).get("runs", HERMIT_RUNS)):
            jp = JavaPeak()
            jp.start()
            try:
                runs.append(validate.hermit(owl))
            finally:
                jp.stop.set()
                jp.join()
            peaks.append(round(jp.peak, 1))
    row.update({"hermit_consistent": all(r.get("consistent") for r in runs),
                "hermit_reason_s": sorted(r["reason_s"] for r in runs)[len(runs) // 2],
                "hermit_reason_s_runs": ";".join(str(r["reason_s"]) for r in runs),
                "hermit_java_peak_mb": max(peaks), "hermit_java_peak_mb_runs": ";".join(map(str, peaks))})
    s = validate.shacl(g, ROOT / "ontology" / "shapes" / "dmi-shapes.ttl")
    row.update({"shacl_conforms": s["conforms"], "shacl_s": s["seconds"],
                "python_peak_mb": round(peak_mb(_k32.GetCurrentProcess()), 1)})
    out.write_text(json.dumps(row), encoding="utf-8")
    print(row, flush=True)


def main() -> None:
    import numpy as np
    import pandas as pd

    rows = []
    for k in FACTORS:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "row.json"
            t0 = time.perf_counter()
            res = subprocess.run([sys.executable, __file__, "--factor", str(k), "--out", str(out)], timeout=5400)
            if res.returncode != 0 or not out.exists():
                rows.append({"factor": k, "error": f"exit {res.returncode}", "wall_s": round(time.perf_counter() - t0)})
            else:
                rows.append(json.loads(out.read_text(encoding="utf-8")) | {"wall_s": round(time.perf_counter() - t0)})
        pd.DataFrame(rows).to_csv(KL / "synthetic_scalability.csv", index=False)
    syn = pd.DataFrame(rows).dropna(subset=["cells"])
    cells = syn["cells"].to_numpy(float)
    fit = lambda y: float(np.polyfit(np.log(cells), np.log(y), 1)[0])  # noqa: E731
    summary = {
        "factors": list(FACTORS), "hermit_runs_per_size": HERMIT_RUNS,
        "growth_exponent_hermit": fit(syn["hermit_reason_s"].to_numpy(float)),
        "growth_exponent_shacl": fit(syn["shacl_s"].to_numpy(float)),
        "note": "exponent b of time ~ cells^b over the four synthetic sizes (factor 1 is the published graph)",
    }
    (KL / "synthetic_scalability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if "--factor" in sys.argv:
        child(int(sys.argv[sys.argv.index("--factor") + 1]), Path(sys.argv[sys.argv.index("--out") + 1]))
    else:
        main()
