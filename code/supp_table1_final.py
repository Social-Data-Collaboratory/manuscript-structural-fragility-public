#!/usr/bin/env python3
"""
supp_table1_final.py

Supplementary Table 1: monotonic trend tests (Mann-Kendall) and slopes
(Theil-Sen) for all fragility indicators, 2014-2022.

Also reproduces every ordinary least squares model reported in the main-text
Results: the LCC ratio and Louvain modularity regressed on year (Community
Fragility), and the activity-adjusted models of Health amplification regressed
on year while controlling for the annual number of participating Health
accounts (Robustness to Activity Intensity).  All use complete years
2014-2022.

Indicator sources
-----------------
Community / topology  -> baseline_yearly_summary.csv (same series as
                         Main Table 2: modularity, LCC ratio, k-core depth)
Community (homophily) -> recomputed from the edge list + final account-level
                         classifications
Core                  -> deepest k-core composition, recomputed
Positional            -> node_metrics_by_year_labeled.csv

Method notes
------------
- Mann-Kendall uses tie-adjusted variance and the standard continuity
  correction; p-values are two-sided normal approximations.
- Theil-Sen is the median of all pairwise annual slopes.
- OLS models use CLASSICAL standard errors, matching the published confidence
  intervals.  Because annual network measures may be serially dependent, these
  standard errors do not adjust for temporal dependence; see the manuscript
  Methods (Statistics and reproducibility).
- Category assortativity is computed on the UNWEIGHTED undirected projection
  after removing self-loops, matching the main analysis.
- Within-category retweet share is event-weighted on the directed graph.
- Top-1% shares are within-category concentration measures using
  ceil(0.01 * n) accounts.
- 2023 is a partial year (January-April) and is excluded from all inference.
- User IDs are normalized (stripped, lowercased) on load.  The script assumes
  clean, standardized inputs: any reconciliation of spreadsheet-mangled handles
  and any de-identification are assumed to have been applied beforehand.

Inputs
------
Expected input schema (data not included in this repository):
    edge_list.csv               postedTime, from_user, to_user (+ optional year)
    node_metrics_by_year_labeled.csv    year, user, category, metrics
    baseline_yearly_summary.csv year, modularity, lcc_ratio, k_core_max, ...

Usage
-----
python supp_table1_final.py \
    --edges edge_list.csv \
    --node-metrics node_metrics_by_year_labeled.csv \
    --baseline baseline_yearly_summary.csv \
    --out-dir out

Outputs
-------
out/supp_table1_final.csv          Supplementary Table 1 (15 rows)
out/supp_table1_annual_series.csv  underlying annual series for every indicator
out/ols_trend_models.csv           all main-text OLS models (community-fragility
                                   trends and activity-adjusted amplification)
out/health_activity_correlations.csv Pearson correlations between annual Health
                                   account count and mean amplification metrics
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import statsmodels.api as sm
from scipy import stats

YEARS = list(range(2014, 2023))

CATEGORIES = ["Health", "Vape Community", "Commercial", "Organic", "Other"]


def norm_id(s):
    return s.astype(str).str.strip().str.lower()


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


# ---------------------------------------------------------------- statistics

def mann_kendall(x):
    """Tie-adjusted Mann-Kendall with continuity correction. Returns (z, p)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    s = 0
    for k in range(n - 1):
        for j in range(k + 1, n):
            s += np.sign(x[j] - x[k])

    ties = pd.Series(x).value_counts()
    ties = ties[ties > 1]
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    for t in ties:
        var_s -= t * (t - 1) * (2 * t + 5) / 18.0

    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0

    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


def theil_sen(years, values):
    """Median of all pairwise slopes."""
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    slopes = [
        (values[j] - values[i]) / (years[j] - years[i])
        for i in range(len(values) - 1)
        for j in range(i + 1, len(values))
    ]
    return float(np.median(slopes))


def ols_trend(years, values, label, covariate=None, covariate_name=None):
    """
    OLS regression of an annual indicator on year, with classical standard
    errors.  Time is centred at the first study year so the intercept is
    interpretable; the slope and its confidence interval are unaffected by
    centring.

    If `covariate` is supplied it enters as an additional regressor, and the
    reported slope is the partial year effect holding that covariate fixed.
    This reproduces the activity-adjusted models in the main-text Results,
    which control for the annual number of participating Health accounts.
    """
    t = np.asarray(years, dtype=float) - min(years)
    y = np.asarray(values, dtype=float)

    if covariate is None:
        X = sm.add_constant(t)
        model_label = "OLS on year, classical SE"
    else:
        X = sm.add_constant(np.column_stack([t, np.asarray(covariate, float)]))
        model_label = f"OLS on year + {covariate_name}, classical SE"

    model = sm.OLS(y, X).fit()

    lo, hi = model.conf_int()[1]
    return {
        "Indicator": label,
        "Model": model_label,
        "n": len(y),
        "beta_per_year": round(float(model.params[1]), 4),
        "SE": round(float(model.bse[1]), 4),
        "CI_lower": round(float(lo), 4),
        "CI_upper": round(float(hi), 4),
        "p": round(float(model.pvalues[1]), 4),
        "R_squared": round(float(model.rsquared), 4),
    }


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return np.nan
    cum = x.cumsum()
    n = len(x)
    return (n + 1 - 2 * (cum.sum() / cum[-1])) / n


def top_share(x, frac=0.01):
    """Share of total held by the top ceil(frac * n) units."""
    x = np.sort(np.asarray(x, dtype=float))[::-1]
    if x.sum() == 0:
        return np.nan
    k = int(np.ceil(frac * len(x)))
    return x[:k].sum() / x.sum()


# ------------------------------------------------------------ annual series

def annual_network_series(edges, cats):
    """Assortativity, within-category share, and deepest-core composition."""
    assortativity, within, health_core, vape_core = [], [], [], []

    for year in YEARS:
        ey = edges[edges["year"] == year]
        dyads = ey.groupby(["from_user", "to_user"], as_index=False).size()

        # Unweighted undirected projection, self-loops removed.
        graph = nx.Graph()
        graph.add_nodes_from(
            pd.unique(pd.concat([dyads["from_user"], dyads["to_user"]],
                                ignore_index=True))
        )
        for a, b in zip(dyads["from_user"], dyads["to_user"]):
            if a != b:
                graph.add_edge(a, b)

        labels = cats[cats["year"] == year].set_index("user")["category"]
        nx.set_node_attributes(
            graph,
            {u: (labels.get(u) if pd.notna(labels.get(u)) else "Other")
             for u in graph.nodes()},
            "category",
        )
        assortativity.append(
            nx.attribute_assortativity_coefficient(graph, "category")
        )

        # Event-weighted within-category share on the directed graph.
        f = ey["from_user"].map(labels)
        t = ey["to_user"].map(labels)
        eligible = f.notna() & t.notna()
        within.append((f[eligible] == t[eligible]).sum() / eligible.sum())

        core_no = nx.core_number(graph)
        kmax = max(core_no.values())
        deepest = [u for u, k in core_no.items() if k == kmax]
        comp = labels.reindex(deepest)
        health_core.append((comp == "Health").sum() / len(deepest))
        vape_core.append((comp == "Vape Community").sum() / len(deepest))

    return assortativity, within, health_core, vape_core


def positional_series(nodes):
    """Health-category positional and concentration series."""
    health = nodes[nodes["category"] == "Health"]
    out = {}

    out["eig_mass"] = [
        health[health.year == y].eigenvector.sum()
        / nodes[nodes.year == y].eigenvector.sum()
        for y in YEARS
    ]
    out["pr_mass"] = [
        health[health.year == y].pagerank.sum()
        / nodes[nodes.year == y].pagerank.sum()
        for y in YEARS
    ]
    for key, col in (("eig", "eigenvector"),
                     ("pr", "pagerank"),
                     ("ins", "in_strength")):
        out[f"{key}_gini"] = [
            gini(health[health.year == y][col].values) for y in YEARS
        ]
        out[f"{key}_top1"] = [
            top_share(health[health.year == y][col].values) for y in YEARS
        ]
    return out


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True)
    ap.add_argument("--node-metrics", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(args.baseline)
    baseline = baseline[baseline.year.isin(YEARS)].sort_values("year")
    if len(baseline) != len(YEARS):
        raise ValueError(f"Baseline file must contain one row per year {YEARS}.")

    nodes = pd.read_csv(args.node_metrics, dtype={"user": str})
    nodes["user"] = norm_id(nodes["user"])
    if "category" not in nodes.columns:
        raise ValueError(
            "node-metrics file must contain a 'category' column with the "
            f"canonical actor categories {CATEGORIES}."
        )
    nodes["category"] = nodes["category"].astype("string").str.strip()
    unknown = set(nodes["category"].dropna().unique()) - set(CATEGORIES)
    if nodes["category"].isna().any() or unknown:
        raise ValueError(
            f"node-metrics 'category' must use canonical labels {CATEGORIES}; "
            f"found unexpected/missing values: {sorted(unknown)}."
        )

    conflicts = nodes.groupby("user")["category"].nunique()
    if (conflicts > 1).any():
        n_bad = int((conflicts > 1).sum())
        raise ValueError(
            f"{n_bad} users carry more than one actor category across years. "
            "Account classification is time-invariant by design; "
            "resolve label conflicts before running."
        )

    edges = read_table(args.edges)
    edges["from_user"] = norm_id(edges["from_user"])
    edges["to_user"] = norm_id(edges["to_user"])
    if "year" in edges.columns:
        edges["year"] = pd.to_numeric(edges["year"], errors="coerce")
    else:
        edges["year"] = pd.to_datetime(
            edges["postedTime"], errors="coerce", utc=True
        ).dt.year

    cats = (
        nodes[["year", "user", "category"]]
        .dropna()
        .drop_duplicates(["year", "user"])
    )

    assortativity, within, health_core, vape_core = annual_network_series(
        edges, cats
    )
    pos = positional_series(nodes)

    rows = [
        ("Community/topology", "Louvain modularity", baseline.modularity.values),
        ("Community/topology", "Largest connected component ratio", baseline.lcc_ratio.values),
        ("Community/topology", "Deepest k-core depth (k*)", baseline.k_core_max.values),
        ("Community", "Category assortativity", assortativity),
        ("Community", "Within-category retweet share", within),
        ("Core", "Health share of deepest k-core", health_core),
        ("Core", "Vape Community share of deepest k-core", vape_core),
        ("Positional", "Health share of eigenvector mass", pos["eig_mass"]),
        ("Positional", "Health share of PageRank mass", pos["pr_mass"]),
        ("Positional", "Health eigenvector Gini", pos["eig_gini"]),
        ("Positional", "Health eigenvector top-1% share", pos["eig_top1"]),
        ("Positional", "Health PageRank Gini", pos["pr_gini"]),
        ("Positional", "Health PageRank top-1% share", pos["pr_top1"]),
        ("Positional", "Health in-strength Gini", pos["ins_gini"]),
        ("Positional", "Health in-strength top-1% share", pos["ins_top1"]),
    ]

    records, series_records = [], []
    for dimension, indicator, series in rows:
        z, p = mann_kendall(series)
        slope = theil_sen(YEARS, series)
        records.append({
            "Dimension": dimension,
            "Indicator": indicator,
            "Years": "2014-2022",
            "n": len(YEARS),
            "MK z": round(z, 3),
            "MK p": round(p, 4),
            "Theil-Sen slope/year": round(slope, 4),
        })
        for year, value in zip(YEARS, series):
            series_records.append({
                "Indicator": indicator, "year": year, "value": float(value)
            })

    # ----------------------------------------------------------------
    # Main-text OLS trend models (Results, Community Fragility)
    # ----------------------------------------------------------------
    health = nodes[nodes["category"] == "Health"]
    activity = (
        health[health["year"].isin(YEARS)]
        .groupby("year")
        .agg(mean_in_degree=("in_degree", "mean"),
             mean_in_strength=("in_strength", "mean"),
             n_health=("user", "size"))
        .reindex(YEARS)
    )

    if activity.isna().any().any():
        raise ValueError(
            "Health activity series contains missing values for one or more "
            "complete years 2014-2022."
        )

    # Pearson correlations reported in the main-text robustness analysis.
    r_degree, p_degree = stats.pearsonr(
        activity["n_health"].values, activity["mean_in_degree"].values
    )
    r_strength, p_strength = stats.pearsonr(
        activity["n_health"].values, activity["mean_in_strength"].values
    )
    corr_table = pd.DataFrame([
        {
            "Outcome": "Health mean in-degree",
            "n": len(activity),
            "Pearson_r": float(r_degree),
            "p": float(p_degree),
        },
        {
            "Outcome": "Health mean in-strength",
            "n": len(activity),
            "Pearson_r": float(r_strength),
            "p": float(p_strength),
        },
    ])

    ols_rows = [
        ols_trend(YEARS, baseline.lcc_ratio.values, "LCC ratio"),
        ols_trend(YEARS, baseline.modularity.values, "Louvain modularity"),
        ols_trend(YEARS, activity["mean_in_degree"].values,
                  "Health mean in-degree (activity-adjusted)",
                  covariate=activity["n_health"].values,
                  covariate_name="n_health"),
        ols_trend(YEARS, activity["mean_in_strength"].values,
                  "Health mean in-strength (activity-adjusted)",
                  covariate=activity["n_health"].values,
                  covariate_name="n_health"),
    ]
    activity.to_csv(out_dir / "health_activity_series.csv")
    corr_table.to_csv(out_dir / "health_activity_correlations.csv", index=False)
    ols_table = pd.DataFrame(ols_rows)
    ols_table.to_csv(out_dir / "ols_trend_models.csv", index=False)

    table = pd.DataFrame(records)
    table.to_csv(out_dir / "supp_table1_final.csv", index=False)
    pd.DataFrame(series_records).to_csv(
        out_dir / "supp_table1_annual_series.csv", index=False
    )

    print("=" * 78)
    print("MAIN-TEXT OLS MODELS (Results)")
    print("=" * 78)
    print(ols_table.to_string(index=False))
    print()
    print("=" * 78)
    print("HEALTH ACTIVITY CORRELATIONS (Results)")
    print("=" * 78)
    print(corr_table.to_string(index=False))
    print()
    print("=" * 78)
    print("SUPPLEMENTARY TABLE 1 (Mann-Kendall / Theil-Sen)")
    print("=" * 78)
    print(table.to_string(index=False))

    # Check against the values reported in the manuscript.
    expected = {
        "LCC ratio": (-0.054, -0.076, -0.033, 0.835),
        "Louvain modularity": (0.059, 0.014, 0.105, 0.577),
        # Activity-adjusted models: manuscript reports slope and CI only.
        "Health mean in-degree (activity-adjusted)": (-10.059, -13.059, -7.059, None),
        "Health mean in-strength (activity-adjusted)": (-13.289, -18.362, -8.215, None),
    }
    print()
    print("[CHECK] OLS models versus published values")
    ok = True
    for r in ols_rows:
        b, lo, hi, r2 = expected[r["Indicator"]]
        tol = 0.0006 if abs(b) < 1 else 0.01
        good = (abs(r["beta_per_year"] - b) < tol
                and abs(r["CI_lower"] - lo) < tol
                and abs(r["CI_upper"] - hi) < tol
                and (r2 is None or abs(r["R_squared"] - r2) < 0.0006))
        ok &= good
        print(f"  {r['Indicator']:<20} beta={r['beta_per_year']:+.4f} "
              f"CI[{r['CI_lower']:+.4f},{r['CI_upper']:+.4f}] "
              f"p={r['p']:.4f} R2={r['R_squared']:.4f}   "
              f"{'match' if good else 'MISMATCH'}")
    print("[CHECK] " + ("OLS models reproduce the published values."
                        if ok else "one or more OLS models DIVERGE - investigate."))

    # The manuscript reports these correlations rounded to two decimals.
    corr_expected = {
        "Health mean in-degree": 0.10,
        "Health mean in-strength": 0.02,
    }
    print("\n[CHECK] Health activity correlations versus published values")
    corr_ok = True
    for _, r in corr_table.iterrows():
        expected_r = corr_expected[r["Outcome"]]
        good = round(float(r["Pearson_r"]), 2) == expected_r
        corr_ok &= good
        print(
            f"  {r['Outcome']:<24} r={float(r['Pearson_r']):+.4f} "
            f"(published {expected_r:+.2f})   "
            f"{'match' if good else 'MISMATCH'}"
        )
    print(
        "[CHECK] "
        + (
            "Pearson correlations reproduce the published rounded values."
            if corr_ok
            else "one or more Pearson correlations DIVERGE - investigate."
        )
    )

    print(f"\n[OK] wrote {out_dir / 'supp_table1_final.csv'}")
    print(f"[OK] wrote {out_dir / 'supp_table1_annual_series.csv'}")
    print(f"[OK] wrote {out_dir / 'ols_trend_models.csv'}")
    print(f"[OK] wrote {out_dir / 'health_activity_series.csv'}")
    print(f"[OK] wrote {out_dir / 'health_activity_correlations.csv'}")


if __name__ == "__main__":
    main()
