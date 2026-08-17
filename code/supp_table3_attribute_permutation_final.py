#!/usr/bin/env python3
"""
supp_table3_attribute_permutation_final.py

Attribute-permutation null model for the structural-fragility paper.

Inputs
------
1. edge_list.csv with:
   postedTime, from_user, to_user
2. node_metrics_by_year_labeled.csv with:
   year, user, pagerank, eigenvector, category

The final node-metric file is the final source of actor classification.
The edge-level category columns are intentionally ignored.

This script assumes clean, standardized inputs and applies only strip/lowercase
normalization on load.  Any reconciliation of spreadsheet-mangled identifiers
and any de-identification are assumed to have been applied to the input files
beforehand; edge and node-metric identifiers must come from one reconciled
source so that they join exactly.

Metrics
-------
- Category assortativity: unweighted categorical assortativity on the
  self-loop-free undirected projection, matching the main analysis.
- Within-category retweet share: retweet-count-weighted directed share.
- Health/Vape deepest-k-core shares: deepest k-core of the self-loop-free
  undirected projection.
- Health PageRank/eigenvector mass: final node-metric values from the
  final node-metrics file.

Null
----
Within each year, category labels are permuted across the fixed node set
1,000 times. Topology and category counts are preserved. Empirical p-values
are two-sided, using absolute deviation from the null mean.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

CATS = ["Health", "Vape Community", "Commercial", "Organic", "Other"]
CIDX = {c: i for i, c in enumerate(CATS)}

def read_edges(path):
    p = Path(path)
    if p.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(p, dtype={"from_user": str, "to_user": str})
    else:
        df = pd.read_csv(p, dtype={"from_user": str, "to_user": str})
    df["year"] = pd.to_datetime(df["postedTime"], errors="coerce").dt.year
    for col in ("from_user", "to_user"):
        df[col] = df[col].astype(str).str.strip().str.lower()
    return df

def read_nodes(path):
    nm = pd.read_csv(path, dtype={"user": str})
    nm["user"] = nm["user"].astype(str).str.strip().str.lower()
    if "category" not in nm.columns:
        raise ValueError(
            "node-metrics file must contain a 'category' column with the "
            f"canonical actor categories {CATS}."
        )
    nm["category"] = nm["category"].astype("string").str.strip()
    unknown = set(nm["category"].dropna().unique()) - set(CATS)
    if nm["category"].isna().any() or unknown:
        raise ValueError(
            f"node-metrics 'category' must use canonical labels {CATS}; "
            f"found unexpected/missing values: {sorted(unknown)}."
        )
    conflicts = nm.groupby("user")["category"].nunique()
    if (conflicts > 1).any():
        raise ValueError("At least one user has conflicting actor categories.")
    return nm

def run_year(edges, nodes_df, year, n_perm, seed):
    y = edges[edges["year"] == year]
    g = y.groupby(["from_user", "to_user"]).size().reset_index(name="weight")

    nodes = pd.Index(pd.unique(np.r_[g["from_user"].values, g["to_user"].values]))
    nidx = {u: i for i, u in enumerate(nodes)}
    fi = g["from_user"].map(nidx).to_numpy()
    ti = g["to_user"].map(nidx).to_numpy()
    weights = g["weight"].to_numpy(float)

    nmy = nodes_df[nodes_df["year"] == year].drop_duplicates("user").set_index("user")
    missing = set(nodes) - set(nmy.index)
    if missing:
        raise ValueError(
            f"{len(missing)} yearly network users are absent from the final node-metrics file. "
            "Edge and node-metric identifiers must be drawn from the same "
            "reconciled source so that they join exactly."
        )

    cat = np.array([CIDX[nmy.loc[u, "category"]] for u in nodes], dtype=np.int8)
    pagerank = np.array([float(nmy.loc[u, "pagerank"]) for u in nodes])
    eigenvector = np.array([float(nmy.loc[u, "eigenvector"]) for u in nodes])

    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for a, b, w in zip(g["from_user"], g["to_user"], weights):
        G.add_edge(a, b, weight=float(w))

    Gu = G.to_undirected()
    Gu.remove_edges_from(nx.selfloop_edges(Gu))

    core = nx.core_number(Gu)
    kmax = max(core.values())
    deepest_idx = np.array(
        [nidx[u] for u, kval in core.items() if kval == kmax], dtype=int
    )

    und_edges = np.array([(nidx[a], nidx[b]) for a, b in Gu.edges()], dtype=np.int32)
    ui, uj = und_edges[:, 0], und_edges[:, 1]
    k = len(CATS)
    health_i = CIDX["Health"]
    vape_i = CIDX["Vape Community"]

    def assortativity(categories):
        a = categories[ui]
        b = categories[uj]
        pairs = np.r_[a * k + b, b * k + a]
        counts = np.bincount(pairs, minlength=k * k).reshape(k, k).astype(float)
        e = counts / counts.sum()
        row = e.sum(axis=1)
        col = e.sum(axis=0)
        ab = (row * col).sum()
        return (np.trace(e) - ab) / (1 - ab)

    def within_share(categories):
        return weights[categories[fi] == categories[ti]].sum() / weights.sum()

    def mass(values, categories, target):
        return values[categories == target].sum() / values.sum()

    def core_share(categories, target):
        return np.mean(categories[deepest_idx] == target)

    obs = {
        "Category assortativity": assortativity(cat),
        "Health share of PageRank mass": mass(pagerank, cat, health_i),
        "Health share of deepest k-core": core_share(cat, health_i),
        "Health share of eigenvector mass": mass(eigenvector, cat, health_i),
        "Vape Comm. share of deepest k-core": core_share(cat, vape_i),
        "Within-category retweet share": within_share(cat),
    }

    rng = np.random.default_rng(seed + year)
    nulls = {name: np.empty(n_perm) for name in obs}
    for p in range(n_perm):
        perm = cat[rng.permutation(len(cat))]
        nulls["Category assortativity"][p] = assortativity(perm)
        nulls["Health share of PageRank mass"][p] = mass(pagerank, perm, health_i)
        nulls["Health share of deepest k-core"][p] = core_share(perm, health_i)
        nulls["Health share of eigenvector mass"][p] = mass(eigenvector, perm, health_i)
        nulls["Vape Comm. share of deepest k-core"][p] = core_share(perm, vape_i)
        nulls["Within-category retweet share"][p] = within_share(perm)

    rows = []
    for indicator, observed in obs.items():
        nd = nulls[indicator]
        mu = nd.mean()
        sd = nd.std(ddof=1)
        z = (observed - mu) / sd if sd > 0 else np.nan
        p_emp = (np.sum(np.abs(nd - mu) >= abs(observed - mu)) + 1) / (n_perm + 1)
        lo, hi = np.percentile(nd, [2.5, 97.5])
        rows.append({
            "year": year, "indicator": indicator, "observed": observed,
            "null_mean": mu, "null_lo95": lo, "null_hi95": hi,
            "z": z, "p_emp": p_emp,
        })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True)
    ap.add_argument("--node-metrics", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260526)
    ap.add_argument("--start-year", type=int, default=2014)
    ap.add_argument("--end-year", type=int, default=2022)
    args = ap.parse_args()

    edges = read_edges(args.edges)
    nodes = read_nodes(args.node_metrics)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for year in range(args.start_year, args.end_year + 1):
        rows.extend(run_year(edges, nodes, year, args.n_perm, args.seed))

    pd.DataFrame(rows).to_csv(
        out / "null_attribute_permutation_results.csv", index=False
    )

if __name__ == "__main__":
    main()
