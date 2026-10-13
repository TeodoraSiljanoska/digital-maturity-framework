"""Multiplicity check for the knowledge-layer comparisons.

    python scripts/multiplicity_check.py

Rolling-origin evaluation: for each target, a two-sided country-cluster
bootstrap p-value of RMSE(model) - RMSE(persistence), with the same 2,000
resamples for every model (seed 42), and Holm adjustment over the eight
comparisons. Context association: Holm adjustment of the Driscoll-Kraay,
country-clustered and first-difference p-values over the six indicators.

Reads outputs/knowledge_layer/timeseries/rolling_origin_predictions.csv and
outputs/knowledge_layer/association/context_association.csv; writes
outputs/knowledge_layer/multiplicity.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "outputs" / "knowledge_layer"


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


def forecasts(n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    preds = pd.read_csv(KL / "timeseries" / "rolling_origin_predictions.csv")
    models = [c[len("pred_"):] for c in preds.columns if c.startswith("pred_") and c != "pred_persistence"]
    rng = np.random.default_rng(seed)
    rows = []
    for tgt, g in preds.groupby("target"):
        countries = g["country_iso3"].unique()
        idx = {c: np.where(g["country_iso3"].to_numpy() == c)[0] for c in countries}
        base = (g["pred_persistence"] - g["y"]).to_numpy()
        draws = [np.concatenate([idx[c] for c in rng.choice(countries, size=len(countries), replace=True)])
                 for _ in range(n_boot)]
        part = []
        for m in models:
            e = (g[f"pred_{m}"] - g["y"]).to_numpy()
            d = np.array([np.sqrt(np.mean(e[ii] ** 2)) - np.sqrt(np.mean(base[ii] ** 2)) for ii in draws])
            part.append({"family": f"rolling_origin:{tgt}", "item": m,
                         "estimate": float(np.sqrt(np.mean(e ** 2)) - np.sqrt(np.mean(base ** 2))),
                         "p": float(min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean())))})
        part = pd.DataFrame(part)
        part["p_holm"] = holm(part["p"])
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def context() -> pd.DataFrame:
    a = pd.read_csv(KL / "association" / "context_association.csv")
    rows = []
    for col, fam in (("p_driscoll_kraay", "context:driscoll_kraay"), ("p_cluster_country", "context:cluster_country"),
                     ("fd_p", "context:first_difference")):
        rows.append(pd.DataFrame({"family": fam, "item": a["indicator_id"],
                                  "estimate": a["fd_pearson_r"] if col == "fd_p" else a["beta_per_sd"],
                                  "p": a[col], "p_holm": holm(a[col])}))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    out = pd.concat([forecasts(), context()], ignore_index=True)
    out.to_csv(KL / "multiplicity.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
