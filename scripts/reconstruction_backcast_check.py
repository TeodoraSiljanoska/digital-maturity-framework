"""Block validation of the reconstruction that follows the real missingness pattern.

    python scripts/reconstruction_backcast_check.py

The masked-cell benchmark of the pipeline (results/imputation/
imputation_validation*.csv) hides cells scattered inside the series, so it
measures interpolation. In the panel, however, 195 of the 200 reconstructed
cells lie before the first publication of two indices: the Government AI
Readiness Index (X7, first retained edition 2020) and NCSI 3.0 (X5, first
values 2023-2025). This script reproduces those two patterns on the indicators
whose early values are published. All values of one indicator up to a cut-off
year are hidden for every country, the pipeline's carry rule (at most
``max_gap_years`` in each direction) is applied, and the cells that stay empty
are reconstructed with the configured imputer and compared with the published
values. X5 and X7 keep their real gaps, so the imputer faces three early
blocks at once.

Patterns
    x7_first_edition_2020   hides years <= 2019, reconstructs 2012-2017
    x5_first_values_2023    hides years <= 2022, reconstructs 2012-2020

Reference fills on the same cells: the first retained value carried back
without limit, and the country mean of the retained values. Errors are RMSE
divided by the standard deviation of the indicator, as in the pipeline's
benchmark; the imputer is run with five seeds.

Reads data/processed/panel_wide_preimputation.parquet, cell_provenance.parquet
and the two YAML configurations; writes
results/imputation/backcast_validation.csv (per pattern, indicator and method)
and results/imputation/backcast_validation_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imputation.mice import DEFAULT_INDICATORS, apply_mice_imputation, imputation_kwargs_from_config  # noqa: E402
from preprocessing.pipeline import _gap_limited_fill_series  # noqa: E402

PATTERNS: Dict[str, int] = {"x7_first_edition_2020": 2019, "x5_first_values_2023": 2022}
RECONSTRUCTED_ONLY = ("X5", "X7")  # no published early values to score against
SEEDS = range(42, 47)
MIN_SCORED = 24


def load_panel() -> Tuple[pd.DataFrame, pd.DataFrame]:
    pre = pd.read_parquet(ROOT / "data" / "processed" / "panel_wide_preimputation.parquet")
    prov = pd.read_parquet(ROOT / "data" / "processed" / "cell_provenance.parquet")
    pre = pre.sort_values(["country_iso3", "year"]).reset_index(drop=True)
    prov = prov.sort_values(["country_iso3", "year"]).reset_index(drop=True)
    assert (pre[["country_iso3", "year"]].values == prov[["country_iso3", "year"]].values).all()
    return pre, prov


def block_mask(pre: pd.DataFrame, official: pd.Series, col: str, cutoff: int, max_gap: int) -> Tuple[pd.DataFrame, np.ndarray]:
    """Hide ``col`` up to ``cutoff`` for every country and apply the carry rule.

    Returns the masked panel and the positions that are scored: hidden, still
    empty after the carry step, published in the real panel, and belonging to a
    country that keeps at least one value (so the reference fills exist).
    """
    masked = pre.copy()
    hidden = (masked["year"] <= cutoff).to_numpy()
    masked.loc[hidden, col] = np.nan
    masked[col] = masked.groupby("country_iso3", group_keys=False)[col].transform(
        lambda s: _gap_limited_fill_series(s, max_gap))
    keeps_value = masked.groupby("country_iso3")[col].transform(lambda s: s.notna().any()).to_numpy()
    scored = hidden & masked[col].isna().to_numpy() & official.to_numpy() & keeps_value
    return masked, np.flatnonzero(scored)


def reference_fills(masked: pd.DataFrame, col: str, idx: np.ndarray) -> Dict[str, np.ndarray]:
    by_country = masked.groupby("country_iso3")[col]
    return {
        "carry_back": by_country.transform(lambda s: s.bfill()).to_numpy(float)[idx],
        "country_mean": by_country.transform("mean").to_numpy(float)[idx],
    }


def run_check() -> Tuple[pd.DataFrame, dict]:
    pre, prov = load_panel()
    imp_cfg = yaml.safe_load(open(ROOT / "config" / "imputation.yaml", encoding="utf-8"))
    pre_cfg = yaml.safe_load(open(ROOT / "config" / "preprocessing.yaml", encoding="utf-8"))
    kwargs = imputation_kwargs_from_config({"imputation": imp_cfg})
    kwargs.pop("seed", None)
    max_gap = int((pre_cfg.get("missing_values") or {}).get("max_gap_years", 2))
    tested = [c for c in DEFAULT_INDICATORS if c not in RECONSTRUCTED_ONLY]

    rows = []
    for pattern, cutoff in PATTERNS.items():
        for col in tested:
            masked, idx = block_mask(pre, prov[col] == "official", col, cutoff, max_gap)
            if len(idx) < MIN_SCORED:
                continue
            truth = pre[col].to_numpy(float)[idx]
            sd = float(np.nanstd(pre[col].to_numpy(float)))
            years = masked["year"].to_numpy()[idx]
            base = {"pattern": pattern, "cutoff_year": cutoff, "indicator_id": col, "n_scored": int(len(idx)),
                    "first_year": int(years.min()), "last_year": int(years.max())}
            nrmse = []
            for seed in SEEDS:
                imputed, _mask, _report = apply_mice_imputation(masked, DEFAULT_INDICATORS, seed=int(seed), **kwargs)
                err = imputed[col].to_numpy(float)[idx] - truth
                nrmse.append(float(np.sqrt(np.mean(err ** 2)) / sd))
            rows.append({**base, "method": "mice_country_aware", "nrmse_sd": float(np.mean(nrmse)),
                         "nrmse_sd_min": float(np.min(nrmse)), "nrmse_sd_max": float(np.max(nrmse)), "n_seeds": len(nrmse)})
            for name, pred in reference_fills(masked, col, idx).items():
                value = float(np.sqrt(np.mean((pred - truth) ** 2)) / sd)
                rows.append({**base, "method": name, "nrmse_sd": value, "nrmse_sd_min": value, "nrmse_sd_max": value,
                             "n_seeds": 1})
    table = pd.DataFrame(rows)

    summary: dict = {"max_gap_years": max_gap, "seeds": list(SEEDS), "patterns": {}}
    wide_all = table.pivot_table(index=["pattern", "indicator_id"], columns="method", values="nrmse_sd")
    for pattern, cutoff in PATTERNS.items():
        wide = wide_all.loc[pattern]
        part = table[(table["pattern"] == pattern) & (table["method"] == "mice_country_aware")]
        summary["patterns"][pattern] = {
            "cutoff_year": cutoff,
            "reconstructed_years": [int(part["first_year"].min()), int(part["last_year"].max())],
            "indicators": list(wide.index),
            "cells_scored": int(part["n_scored"].sum()),
            "overall_nrmse_by_method": {m: float(wide[m].mean()) for m in wide.columns},
            "median_nrmse_by_method": {m: float(wide[m].median()) for m in wide.columns},
            "mice_better_than_carry_back": int((wide["mice_country_aware"] < wide["carry_back"]).sum()),
            "mice_better_than_country_mean": int((wide["mice_country_aware"] < wide["country_mean"]).sum()),
            "n_indicators": int(len(wide)),
        }
    # the pipeline's random benchmark on the same indicators, for reference
    ref_path = ROOT / "results" / "imputation" / "imputation_validation_official.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        ref = ref[ref["variable"].isin(tested)]
        summary["random_mask_published_pool_same_indicators"] = {
            k: float(v) for k, v in ref.groupby("configuration")["nrmse_sd"].mean().items()}
    return table, summary


def main() -> None:
    table, summary = run_check()
    out = ROOT / "results" / "imputation"
    table.to_csv(out / "backcast_validation.csv", index=False)
    (out / "backcast_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(table.pivot_table(index=["pattern", "indicator_id"], columns="method", values="nrmse_sd").round(3).to_string())
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
