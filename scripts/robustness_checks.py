"""Robustness checks for the knowledge-layer results.

    python scripts/robustness_checks.py

Context association (model 2, two-way fixed effects, lagged indicator per SD):
with 12 country clusters the asymptotic clustered p-values are optimistic, so
each indicator also gets (a) the CR1 t-statistic referred to t(G - 1), (b) a
wild cluster restricted bootstrap with Rademacher weights over all 2^G sign
patterns (exact, no random draws), both with Holm adjustment over the six
indicators, (c) the range of the coefficient when one country is left out and
(d) the same model with the DMI computed from published values only.

Rolling-origin evaluation. Every comparison uses the country-cluster bootstrap
of the main run (2,000 resamples, seed 42, the same resamples for all models)
and Holm adjustment within its family:

``main_run``                the published run, counts only (its intervals are
                            in rolling_origin_scores.csv, its Holm-adjusted
                            p-values in multiplicity.csv);
``without_2025``            the main run without the 2025 forecasts, in which
                            most target cells are carried;
``references``              two forecasts that use only the index's own past, a
                            random walk with drift (pooled mean annual change
                            of the training window) and a pooled first-order
                            autoregression, each against persistence. Since
                            version 3.3.0 they belong to the main run
                            (knowledge_layer.timeseries); here they are scored
                            again, also on the carry-only target, and the rows
                            of the two main targets must equal those of
                            rolling_origin_scores.csv;
``vs_autoregression``       the models of the main run against that
                            autoregression;
``ols_with_lagged_index``   ordinary least squares on the predictors of the
                            main run plus the lagged DMI, against the
                            autoregression: the lagged index enters without any
                            penalty, so a gap to the AR(1) cannot come from the
                            ridge penalty of the Ridge + lagged DMI model;
``carry_only_target``       the models on a DMI whose reconstructed cells are
                            carried from the nearest published value instead of
                            modelled, so that no target value is produced by
                            the imputer;
``forward_carry``           predictors carried forward only inside the training
                            window (no backward step);
``forward_carry_min_cov``   the same, with predictors observed in less than
                            half of the training rows left out.

Each row also reports in how many forecast years and countries the model has
a lower RMSE than its comparator, with a two-sided sign test over countries.

Reads the knowledge-layer outputs and the processed panels; writes
outputs/knowledge_layer/association/context_small_cluster.csv and
outputs/knowledge_layer/timeseries/rolling_origin_robustness.csv. The reference
predictions of the two main targets are written by the knowledge layer itself
(timeseries/rolling_origin_reference_predictions.csv).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
import yaml
from linearmodels.panel import PanelOLS
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.build import build_dmi_panel  # noqa: E402
from knowledge_layer import timeseries  # noqa: E402

KL = ROOT / "outputs" / "knowledge_layer"
ZIDS = [f"Z{i}" for i in range(1, 7)]
KEYS = ["country_iso3", "year"]


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------- context association
def _official_context() -> pd.DataFrame:
    vals = pd.read_csv(KL / "context" / "context_panel.csv")
    prov = pd.read_csv(KL / "context" / "context_provenance.csv")
    assert (vals[["country_iso3", "year"]].values == prov[["country_iso3", "year"]].values).all()
    for z in ZIDS:
        vals[z] = vals[z].where(prov[z] == "official")
    return vals


def _design(dmi: pd.DataFrame, zoff: pd.DataFrame, z: str, drop: str | None = None) -> pd.DataFrame:
    # same sample and scaling as knowledge_layer.association.fe_association
    lag = zoff[["country_iso3", "year", z]].copy()
    lag["year"] = lag["year"] + 1
    df = dmi.merge(lag, on=["country_iso3", "year"], how="inner").dropna(subset=[z, "DMI"])
    if drop is not None:
        df = df[df["country_iso3"] != drop]
    df["z_std"] = (df[z] - df[z].mean()) / df[z].std(ddof=1)
    return df


def _lsdv(df: pd.DataFrame):
    d = pd.get_dummies(df["country_iso3"]).to_numpy(float)
    t = pd.get_dummies(df["year"].astype(str), drop_first=True).to_numpy(float)
    x0 = np.column_stack([d, t])
    return np.column_stack([df["z_std"].to_numpy(), x0]), x0, df["DMI"].to_numpy(float), df["country_iso3"].to_numpy()


def _cr1(x: np.ndarray, y: np.ndarray, g: np.ndarray):
    xtx = np.linalg.pinv(x.T @ x)
    b = xtx @ x.T @ y
    u = y - x @ b
    meat = np.zeros((x.shape[1], x.shape[1]))
    clusters = np.unique(g)
    for c in clusters:
        s = x[g == c].T @ u[g == c]
        meat += np.outer(s, s)
    n_g, n, k = len(clusters), len(y), np.linalg.matrix_rank(x)
    v = xtx @ meat @ xtx * n_g / (n_g - 1) * (n - 1) / (n - k)
    return float(b[0]), float(b[0] / np.sqrt(v[0, 0]))


def wild_cluster_p(x: np.ndarray, x0: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[float, float, float, int]:
    """Coefficient, CR1 t and the wild cluster restricted bootstrap p-value of the first column of ``x``.

    The null is imposed (``x0`` is the model without the tested regressor) and
    the restricted residuals are sign-flipped by cluster over all 2^G patterns.
    """
    clusters = np.unique(g)
    beta, t = _cr1(x, y, g)
    y_r = x0 @ (np.linalg.pinv(x0.T @ x0) @ x0.T @ y)
    u_r = y - y_r
    pos = np.searchsorted(clusters, g)
    t_star = np.array([_cr1(x, y_r + u_r * np.asarray(s)[pos], g)[1]
                       for s in itertools.product((-1.0, 1.0), repeat=len(clusters))])
    return beta, t, float(np.mean(np.abs(t_star) >= abs(t) - 1e-12)), int(len(t_star))


def context_small_cluster() -> pd.DataFrame:
    zoff = _official_context()
    dmi = pd.read_parquet(ROOT / "data" / "processed" / "analysis_panel.parquet")[["country_iso3", "year", "DMI"]]
    dmi_off = (pd.read_parquet(ROOT / "versions" / "v3b_official_only" / "data_processed" / "dmi_panel.parquet")
               .reset_index()[["country_iso3", "year", "DMI"]])
    rows = []
    for z in ZIDS:
        df = _design(dmi, zoff, z)
        x, x0, y, g = _lsdv(df)
        clusters = np.unique(g)
        beta, t, p_wild, n_patterns = wild_cluster_p(x, x0, y, g)
        loo = {}
        for c in clusters:
            x_c, _, y_c, g_c = _lsdv(_design(dmi, zoff, z, drop=c))
            loo[c] = _cr1(x_c, y_c, g_c)[0]
        off = _design(dmi_off, zoff, z).set_index(["country_iso3", "year"])
        mod = PanelOLS(off["DMI"], off[["z_std"]], entity_effects=True, time_effects=True)
        dk, cl = mod.fit(cov_type="kernel"), mod.fit(cov_type="clustered", cluster_entity=True)
        rows.append({
            "indicator_id": z,
            "n_obs": int(len(df)),
            "n_countries": int(len(clusters)),
            "beta_per_sd": beta,
            "t_cr1": t,
            "p_cr1_t_g_minus_1": float(2 * stats.t.sf(abs(t), len(clusters) - 1)),
            "p_wild_rademacher": p_wild,
            "n_sign_patterns": n_patterns,
            "loo_beta_min": min(loo.values()),
            "loo_beta_max": max(loo.values()),
            "loo_drop_for_min": min(loo, key=loo.get),
            "loo_drop_for_max": max(loo, key=loo.get),
            "official_only_beta_per_sd": float(dk.params["z_std"]),
            "official_only_p_driscoll_kraay": float(dk.pvalues["z_std"]),
            "official_only_p_cluster_country": float(cl.pvalues["z_std"]),
        })
    out = pd.DataFrame(rows)
    out.insert(out.columns.get_loc("p_wild_rademacher") + 1, "p_wild_holm", holm(out["p_wild_rademacher"]))
    out.insert(out.columns.get_loc("p_cr1_t_g_minus_1") + 1, "p_cr1_t_holm", holm(out["p_cr1_t_g_minus_1"]))
    return out


# ---------------------------------------------------------------- rolling origin
def _rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2)))


def compare(frame: pd.DataFrame, models: Sequence[str], comparator: str, target: str, check: str,
            n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """RMSE(model) - RMSE(comparator) with a country-cluster bootstrap, Holm-adjusted over ``models``.

    With ``n_boot=0`` only the point values and the counts of years and countries are returned.
    """
    g = frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    countries = g["country_iso3"].unique()
    idx = {c: np.where(g["country_iso3"].to_numpy() == c)[0] for c in countries}
    draws = [np.concatenate([idx[c] for c in rng.choice(countries, size=len(countries), replace=True)])
             for _ in range(n_boot)]
    base = (g[f"pred_{comparator}"] - g["y"]).to_numpy()
    rows = []
    for m in models:
        e = (g[f"pred_{m}"] - g["y"]).to_numpy()
        d = np.array([_rmse(e[ii]) - _rmse(base[ii]) for ii in draws]) if draws else np.array([np.nan])
        lo, hi = np.percentile(d, [2.5, 97.5]) if draws else (np.nan, np.nan)
        by_year = g.assign(e=e, b=base).groupby("year").apply(lambda s: _rmse(s["e"].to_numpy()) < _rmse(s["b"].to_numpy()), include_groups=False)
        by_country = g.assign(e=e, b=base).groupby("country_iso3").apply(lambda s: _rmse(s["e"].to_numpy()) < _rmse(s["b"].to_numpy()), include_groups=False)
        k = int(by_country.sum())
        rows.append({"target": target, "check": check, "model": m, "comparator": comparator, "n_forecasts": int(len(e)),
                     "rmse": _rmse(e), "rmse_comparator": _rmse(base), "delta_rmse": _rmse(e) - _rmse(base),
                     "ci_low": float(lo), "ci_high": float(hi),
                     "p": float(min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))) if draws else np.nan,
                     "years_better": int(by_year.sum()), "n_years": int(len(by_year)),
                     "countries_better": k, "n_countries": int(len(by_country)),
                     "sign_test_p": float(stats.binomtest(k, len(by_country)).pvalue)})
    out = pd.DataFrame(rows)
    out.insert(out.columns.get_loc("p") + 1, "p_holm", holm(out["p"]) if draws else np.nan)
    return out


# Persistence, random walk with drift and a pooled AR(1); part of the main run since version 3.3.0.
reference_forecasts = timeseries.reference_forecasts


def carry_only_dmi() -> pd.Series:
    """DMI with every reconstructed cell replaced by the nearest published value of the same country."""
    cfg = yaml.safe_load(open(ROOT / "config" / "index.yaml", encoding="utf-8"))
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_features.parquet").sort_values(KEYS).reset_index(drop=True)
    prov = pd.read_parquet(ROOT / "data" / "processed" / "cell_provenance.parquet").sort_values(KEYS).reset_index(drop=True)
    assert (panel[KEYS].values == prov[KEYS].values).all()
    stored = pd.read_parquet(ROOT / "data" / "processed" / "dmi_panel.parquet").set_index(KEYS)["DMI"].sort_index()
    rebuilt = build_dmi_panel(panel, cfg, seed=42)[0].set_index(KEYS)["DMI"].sort_index()
    assert float((rebuilt - stored).abs().max()) < 1e-9, "the index builder does not reproduce the stored DMI"
    for c in [f"X{i}" for i in range(1, 11)]:
        modelled = (prov[c] == "mice_imputed").to_numpy()
        if modelled.any():
            panel[c] = panel[c].where(~modelled).groupby(panel["country_iso3"]).transform(lambda s: s.bfill().ffill())
    return build_dmi_panel(panel, cfg, seed=42)[0].set_index(KEYS)["DMI"].sort_index()


def lagged_index_models(target: pd.Series) -> pd.DataFrame:
    """OLS and Ridge on the predictors of the main run plus the lagged DMI, built exactly as the ARX variants there.

    ``pred_ridge_arx_check`` repeats the Ridge + lagged DMI model of the main run, so the caller can verify that this
    function prepares the window in the same way; ``pred_ols_arx`` is the same model without the penalty.
    """
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    official = timeseries.official_values(ROOT)
    feat_cols = [f"{c}_lag1" for c in timeseries.CORE]
    rows: List[pd.DataFrame] = []
    for origin in timeseries.ORIGINS:
        df = timeseries._design(official, target, origin)
        train, test = df[df["year"] <= origin], df[df["year"] == origin + 1].copy()
        med = train[feat_cols].median()
        xtr, xte = train[feat_cols].fillna(med), test[feat_cols].fillna(med)
        keep = [c for c in feat_cols if xtr[c].notna().all()]
        a = np.column_stack([xtr[keep].to_numpy(), train["y_lag1"].to_numpy()])
        b = np.column_stack([xte[keep].to_numpy(), test["y_lag1"].to_numpy()])
        ok = ~np.isnan(a).any(axis=1)
        y = train["y"].to_numpy()[ok]
        test["pred_ols_arx"] = make_pipeline(StandardScaler(), LinearRegression()).fit(a[ok], y).predict(b)
        test["pred_ridge_arx_check"] = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(a[ok], y).predict(b)
        rows.append(test[KEYS + ["y", "pred_ols_arx", "pred_ridge_arx_check"]])
    return pd.concat(rows, ignore_index=True)


def _same_as_main_run(part: pd.DataFrame, name: str) -> None:
    """The reference rows scored here must be the rows the knowledge layer wrote for the graph."""
    path = KL / "timeseries" / "rolling_origin_scores.csv"
    stored = pd.read_csv(path)
    stored = stored[(stored["target"] == name) & stored["model"].isin(timeseries.REFERENCES)].set_index("model")
    if stored.empty:  # scores written before version 3.3.0
        return
    here = part.set_index("model").loc[stored.index]
    for mine, theirs in (("rmse", "rmse"), ("delta_rmse", "delta_rmse_vs_persistence"), ("ci_low", "delta_ci_low"),
                         ("ci_high", "delta_ci_high")):
        assert np.allclose(here[mine], stored[theirs], atol=1e-9), (name, mine)
    assert (here["years_better"] == stored["origins_beating_persistence"]).all(), name


def rolling_origin_robustness() -> pd.DataFrame:
    preds = pd.read_csv(KL / "timeseries" / "rolling_origin_predictions.csv")
    models = [c[len("pred_"):] for c in preds.columns if c.startswith("pred_") and c != "pred_persistence"]
    targets = {
        "DMI_mice": pd.read_parquet(ROOT / "data" / "processed" / "dmi_panel.parquet").set_index(KEYS)["DMI"],
        "DMI_official_only": pd.read_parquet(ROOT / "versions" / "v3b_official_only" / "data_processed" / "dmi_panel.parquet").set_index(KEYS)["DMI"],
        "DMI_carry_only": carry_only_dmi(),
    }
    parts: List[pd.DataFrame] = []
    for name, target in targets.items():
        ref = reference_forecasts(target).assign(target=name)
        parts.append(compare(ref, timeseries.REFERENCES, "persistence", name, "references"))
        if name == "DMI_carry_only":
            run = timeseries.rolling_origin(ROOT, name, target)
            parts.append(compare(run, models, "persistence", name, "carry_only_target"))
            continue
        _same_as_main_run(parts[-1], name)
        main = preds[preds["target"] == name]
        parts.append(compare(main, models, "persistence", name, "main_run", n_boot=0))
        parts.append(compare(main[main["year"] < 2025], models, "persistence", name, "without_2025"))
        joined = main.merge(ref[KEYS + ["pred_drift", "pred_ar1"]], on=KEYS, how="inner")
        assert len(joined) == len(main)
        parts.append(compare(joined, models, "ar1", name, "vs_autoregression"))
        lagged = joined.merge(lagged_index_models(target).drop(columns="y"), on=KEYS, how="inner")
        assert len(lagged) == len(main)
        assert np.allclose(lagged["pred_ridge_arx_check"], lagged["pred_ridge_arx"], atol=1e-9), name
        parts.append(compare(lagged, ["ols_arx"], "ar1", name, "ols_with_lagged_index"))
        forward = timeseries.rolling_origin(ROOT, name, target, backfill=False)
        parts.append(compare(forward, models, "persistence", name, "forward_carry"))
        forward_cov = timeseries.rolling_origin(ROOT, name, target, backfill=False, min_coverage=0.5)
        parts.append(compare(forward_cov, models, "persistence", name, "forward_carry_min_cov"))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ctx = context_small_cluster()
    ctx.to_csv(KL / "association" / "context_small_cluster.csv", index=False)
    ro = rolling_origin_robustness()
    ro.to_csv(KL / "timeseries" / "rolling_origin_robustness.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(ctx.round(4).to_string(index=False))
    print()
    print(ro.drop(columns=["n_forecasts", "n_years", "n_countries"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
