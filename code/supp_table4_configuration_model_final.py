#!/usr/bin/env python3
"""
supp_table4_configuration_model_final.py

Degree-preserving configuration-model null for Supplementary Table 4
of the structural-fragility paper.

Important
---------
- This script does NOT use actor categories. Supplementary Table 4 is purely
  topology-based, so the category-label harmonization issue affecting Tables 2
  and 3 is irrelevant here.
- For internal consistency of the null comparison, observed and randomized
  modularity values in this analysis were computed using the same igraph
  multilevel implementation; corresponding main-text modularity values were
  computed using python-louvain and may differ slightly numerically. This
  does not indicate a discrepancy in the underlying network.
- The default rewiring intensity is 5 attempted degree-preserving swaps per
  observed edge, matching the analysis specification used for this robustness
  model. A separate mixing-sensitivity check can be run with a larger factor
  without changing the primary reproduction settings.
- The canonical input is edge_list.csv (columns: postedTime, from_user,
  to_user). User IDs do not affect Table 4 because this analysis uses topology
  only, but node identities should be consistent with the other scripts' inputs.

Required packages
-----------------
pandas
numpy
python-igraph
openpyxl   # only if reading .xlsx

Example
-------
python supp_table4_configuration_model_final.py \
    --edges edge_list.csv \
    --out-dir "supp_table4_rerun" \
    --n-perm 500 \
    --seed 20260526
"""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import igraph as ig


def read_edges(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(p)
    else:
        df = pd.read_csv(p)

    required = {"postedTime", "from_user", "to_user"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["year"] = pd.to_datetime(df["postedTime"], errors="coerce").dt.year

    # Normalize node identifiers before any grouping/comparison.
    # Inputs are assumed already reconciled; this strip is a defensive no-op on
    # already-clean input.
    df["from_user"] = df["from_user"].astype(str).str.strip()
    df["to_user"] = df["to_user"].astype(str).str.strip()

    return df


def build_undirected_graph(ydf: pd.DataFrame) -> ig.Graph:
    """
    Build an undirected weighted projection from annual directed retweet edges.

    Rules:
    - preserve every observed endpoint as a node;
    - aggregate duplicate directed dyads first;
    - remove self-loops from the projected topology;
    - collapse reciprocal directed dyads into one undirected edge by summing weight.
    """
    dyads = (
        ydf.groupby(["from_user", "to_user"], dropna=False, sort=False)
           .size()
           .reset_index(name="weight")
    )

    # Convert IDs to strings only for stable indexing; values themselves are not analyzed.
    from_ids = dyads["from_user"].astype(str)
    to_ids = dyads["to_user"].astype(str)

    all_nodes = pd.Index(
        pd.unique(pd.concat([from_ids, to_ids], ignore_index=True))
    )
    node_index = {u: i for i, u in enumerate(all_nodes)}

    undirected_weights = defaultdict(float)

    for a, b, w in zip(from_ids, to_ids, dyads["weight"]):
        ia = node_index[a]
        ib = node_index[b]

        # Self-loops do not enter the undirected projection, but the node remains.
        if ia == ib:
            continue

        key = (ia, ib) if ia < ib else (ib, ia)
        undirected_weights[key] += float(w)

    G = ig.Graph(
        n=len(all_nodes),
        edges=list(undirected_weights.keys()),
        directed=False,
    )
    G.es["weight"] = list(undirected_weights.values())
    return G


def compute_metrics(G: ig.Graph) -> dict:
    if G.vcount() == 0 or G.ecount() == 0:
        return {
            "Louvain modularity": np.nan,
            "LCC ratio": 0.0,
            "Deepest k-core (k_max)": 0.0,
        }

    component_sizes = G.connected_components().sizes()
    lcc_ratio = max(component_sizes) / G.vcount()

    # Use the same implementation for observed and null graphs.
    partition = G.community_multilevel(weights=G.es["weight"])
    modularity = float(partition.modularity)

    kcore_max = int(max(G.coreness()))

    return {
        "Louvain modularity": modularity,
        "LCC ratio": float(lcc_ratio),
        "Deepest k-core (k_max)": float(kcore_max),
    }


def rewire_and_reassign_weights(
    G: ig.Graph,
    np_rng: np.random.Generator,
    rewire_factor: int,
) -> ig.Graph:
    """
    Degree-preserving topology randomization plus weight reassignment.

    The degree sequence is preserved through igraph edge rewiring.
    The observed edge-weight multiset is randomly reassigned to rewired edges.
    """
    H = G.copy()

    observed_weights = np.asarray(G.es["weight"], dtype=float).copy()

    # Degree-preserving simple-graph rewiring.
    # igraph API compatibility: newer versions accept mode="simple";
    # older versions use the default simple rewiring when mode is omitted.
    # igraph >= 0.10: use allowed_edge_types; mode='simple' is deprecated.
    try:
        H.rewire(n=rewire_factor * H.ecount(), allowed_edge_types="simple")
    except TypeError:
        H.rewire(n=rewire_factor * H.ecount(), mode="simple")

    np_rng.shuffle(observed_weights)
    H.es["weight"] = observed_weights.tolist()

    return H


def run_year(
    ydf: pd.DataFrame,
    year: int,
    n_perm: int,
    base_seed: int,
    rewire_factor: int,
) -> list[dict]:
    G = build_undirected_graph(ydf)

    # Seed both RNG systems BEFORE computing observed modularity.
    # igraph community_multilevel() is stochastic, so the observed graph
    # must be evaluated after setting the igraph RNG as well.
    year_seed = base_seed + year
    ig.set_random_number_generator(random.Random(year_seed))
    np_rng = np.random.default_rng(year_seed)

    observed = compute_metrics(G)

    null_values = {
        metric: np.empty(n_perm, dtype=float)
        for metric in observed
    }

    for p in range(n_perm):
        H = rewire_and_reassign_weights(
            G,
            np_rng=np_rng,
            rewire_factor=rewire_factor,
        )
        null_metrics = compute_metrics(H)

        for metric, value in null_metrics.items():
            null_values[metric][p] = value

    rows = []

    for metric, observed_value in observed.items():
        nd = null_values[metric]
        nd = nd[~np.isnan(nd)]

        null_mean = float(nd.mean())
        null_sd = float(nd.std(ddof=1))

        z = (
            (observed_value - null_mean) / null_sd
            if null_sd > 0
            else np.nan
        )

        # Two-sided empirical p-value around the center of the null distribution.
        p_emp = (
            np.sum(
                np.abs(nd - null_mean)
                >= abs(observed_value - null_mean)
            )
            + 1
        ) / (len(nd) + 1)

        lo95, hi95 = np.percentile(nd, [2.5, 97.5])

        rows.append({
            "year": year,
            "metric": metric,
            "observed": observed_value,
            "null_mean": null_mean,
            "null_lo95": float(lo95),
            "null_hi95": float(hi95),
            "z": float(z) if not np.isnan(z) else np.nan,
            "p_emp": float(p_emp),
            "n_nodes": G.vcount(),
            "n_edges": G.ecount(),
            "n_perm": n_perm,
            "seed": year_seed,
            "rewire_factor": rewire_factor,
            "modularity_implementation": "igraph.community_multilevel",
        })

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--edges",
        required=True,
        help="edge_list.csv (columns: postedTime, from_user, to_user); .csv or .xlsx.",
    )
    parser.add_argument(
        "--out-dir",
        default="supp_table4_rerun",
        help="Directory for output CSV files.",
    )
    parser.add_argument(
        "--n-perm",
        type=int,
        default=500,
        help="Number of degree-preserving randomizations per year. Default=500.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260526,
        help="Base random seed.",
    )
    parser.add_argument(
        "--rewire-factor",
        type=int,
        default=5,
        help="Number of attempted rewiring operations per observed edge. Default=5.",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2014,
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2022,
    )

    args = parser.parse_args()

    if args.n_perm <= 0:
        raise ValueError("--n-perm must be > 0")
    if args.rewire_factor <= 0:
        raise ValueError("--rewire-factor must be > 0")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    edges = read_edges(args.edges)

    all_rows = []

    for year in range(args.start_year, args.end_year + 1):
        ydf = edges[edges["year"] == year]

        if ydf.empty:
            print(f"[warning] No data for {year}; skipped.")
            continue

        print(f"[{year}] running {args.n_perm} null randomizations...")

        all_rows.extend(
            run_year(
                ydf=ydf,
                year=year,
                n_perm=args.n_perm,
                base_seed=args.seed,
                rewire_factor=args.rewire_factor,
            )
        )

    results = pd.DataFrame(all_rows)

    order = {
        "Deepest k-core (k_max)": 0,
        "LCC ratio": 1,
        "Louvain modularity": 2,
    }

    results["_order"] = results["metric"].map(order)
    results = (
        results.sort_values(["_order", "year"])
               .drop(columns="_order")
               .reset_index(drop=True)
    )

    raw_path = out_dir / "null_configuration_model_results.csv"
    results.to_csv(raw_path, index=False)

    # Manuscript-ready rounded version.
    display = results[
        [
            "year",
            "metric",
            "observed",
            "null_mean",
            "null_lo95",
            "null_hi95",
            "z",
            "p_emp",
        ]
    ].copy()

    display["observed"] = display["observed"].round(4)
    display["null_mean"] = display["null_mean"].round(4)
    display["null_lo95"] = display["null_lo95"].round(4)
    display["null_hi95"] = display["null_hi95"].round(4)
    display["z"] = display["z"].round(1)
    display["p_emp"] = display["p_emp"].round(4)

    display_path = out_dir / "supp_table4_manuscript_ready.csv"
    display.to_csv(display_path, index=False)

    print(f"[OK] wrote {raw_path}")
    print(f"[OK] wrote {display_path}")


if __name__ == "__main__":
    main()
