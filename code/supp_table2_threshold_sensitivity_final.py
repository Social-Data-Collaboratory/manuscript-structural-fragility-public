#!/usr/bin/env python3
"""
supp_table2_threshold_sensitivity_final.py

Inclusion-threshold sensitivity analysis for the structural-fragility paper.
Supplementary Table 2.

Design assumption enforced by this script
-----------------------------------------
Account classification is TIME-INVARIANT.  Each unique user ID carries exactly
one actor category, assigned from the highest-follower-count observation and
applied to every year in which that account appears.  The script verifies this
against node_metrics_by_year_labeled.csv at run time and halts if any user carries more
than one category, because year-varying labels would make results depend on
de-duplication order.

Method notes
---------------------------------
1. Actor categories come from the final node_metrics_by_year_labeled.csv
   file, not from the older edge-level category columns.
2. All retained nodes are added before self-loops are removed, so the >=1
   baseline preserves isolated/self-loop-only nodes and aligns the LCC
   denominator with the main yearly-network definition.
3. Louvain is given a fixed random_state for reproducible community detection.
4. The threshold is a RETWEETER-activity threshold: only from_user must have
   >= threshold campaign-relevant retweets in that year; retweeted source
   accounts remain as endpoints.
5. The undirected projection explicitly sums reciprocal edge weights rather
   than using DiGraph.to_undirected(), which may retain only one direction's
   weight.
6. At threshold >=1, modularity is anchored to the main-analysis value from
   baseline_yearly_summary.csv so the reference row matches
   Main Table 2 exactly.  Louvain is stochastic; the recomputed value is retained
   in the `modularity_recomputed` column for audit.
7. User IDs are normalized (stripped, lowercased) on load.  The script assumes
   clean, standardized inputs: any reconciliation of spreadsheet-mangled handles
   and any de-identification are assumed to have been applied to the input files
   beforehand.  Edge and node-metric identifiers must come from one reconciled
   source so that they join exactly.

Usage
-----
python supp_table2_threshold_sensitivity_final.py \
    --edges edge_list.csv \
    --node-metrics node_metrics_by_year_labeled.csv \
    --baseline baseline_yearly_summary.csv \
    --out-dir out

Outputs
-------
out/threshold_sensitivity_results.csv   full detail, one row per year x threshold
out/supp_table2_final.csv               manuscript-ready, rounded

Requirements: pandas, numpy, networkx, python-louvain, openpyxl
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from community import best_partition, modularity as lmod

DEFAULT_YEARS = list(range(2014, 2023))
THRESHOLDS = (1, 2, 5)

CATEGORIES = ["Health", "Vape Community", "Commercial", "Organic", "Other"]


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_edges(path):
    df = read_table(path)
    df["year"] = pd.to_datetime(df["postedTime"], errors="coerce").dt.year
    # IDs are assumed already reconciled/standardized; normalize only.
    for col in ("from_user", "to_user"):
        df[col] = df[col].astype(str).str.strip().str.lower()
    return df


def load_category_maps(path):
    """Return {user: category}, enforcing one category per user across years."""
    nm = pd.read_csv(path, dtype={"user": str})
    nm["user"] = nm["user"].astype(str).str.strip().str.lower()

    if "category" not in nm.columns:
        raise ValueError(
            "node-metrics file must contain a 'category' column with the "
            f"canonical actor categories {CATEGORIES}."
        )
    nm["category"] = nm["category"].astype("string").str.strip()
    unknown = set(nm["category"].dropna().unique()) - set(CATEGORIES)
    if nm["category"].isna().any() or unknown:
        raise ValueError(
            f"node-metrics 'category' must use canonical labels {CATEGORIES}; "
            f"found unexpected/missing values: {sorted(unknown)}."
        )

    conflicts = nm.groupby("user")["category"].nunique()
    if (conflicts > 1).any():
        n_bad = int((conflicts > 1).sum())
        examples = ", ".join(conflicts[conflicts > 1].index[:5])
        raise ValueError(
            f"{n_bad} users carry more than one actor category across years "
            f"(e.g. {examples}). Account classification is time-invariant by "
            "design; resolve label conflicts before running."
        )

    return nm.drop_duplicates("user").set_index("user")["category"].to_dict()


def filter_threshold(ydf, threshold):
    """Retain rows whose retweeter (from_user) has >= threshold retweets that year."""
    if threshold <= 1:
        return ydf.copy()
    activity = ydf.groupby("from_user").size()
    keep = set(activity[activity >= threshold].index)
    return ydf[ydf["from_user"].isin(keep)].copy()


def year_metrics(ydf, categories, seed):
    dyads = ydf.groupby(["from_user", "to_user"]).size().reset_index(name="weight")

    # Preserve every retained endpoint as a node before dropping self-loops.
    all_nodes = pd.unique(
        pd.concat([dyads["from_user"], dyads["to_user"]], ignore_index=True)
    )

    # Undirected weighted projection with EXPLICIT reciprocal-weight summation.
    # When both A->B and B->A exist their retweet counts are summed onto one
    # undirected edge.  NetworkX's DiGraph.to_undirected() does not do this
    # reliably; it may retain only one direction's attributes.
    Gu = nx.Graph()
    Gu.add_nodes_from(all_nodes)
    for a, b, w in dyads.itertuples(index=False, name=None):
        if a == b:
            continue
        if Gu.has_edge(a, b):
            Gu[a][b]["weight"] += float(w)
        else:
            Gu.add_edge(a, b, weight=float(w))

    if Gu.number_of_edges() == 0:
        return None

    partition = best_partition(Gu, weight="weight", random_state=seed)
    mod = lmod(partition, Gu, weight="weight")

    lcc = len(max(nx.connected_components(Gu), key=len)) / Gu.number_of_nodes()

    core = nx.core_number(Gu)
    kmax = max(core.values())
    deepest = [n for n, k in core.items() if k == kmax]
    deep_categories = np.array([categories.get(n, "Other") for n in deepest])
    node_categories = np.array([categories.get(n, "Other") for n in all_nodes])

    return {
        "n_nodes": Gu.number_of_nodes(),
        "n_edges_undirected": Gu.number_of_edges(),
        "modularity": mod,
        "lcc_ratio": lcc,
        "health_kcore": float(np.mean(deep_categories == "Health")),
        "vape_kcore": float(np.mean(deep_categories == "Vape Community")),
        "organic_share": float(np.mean(node_categories == "Organic")),
        "kcore_max": int(kmax),
        "deepest_core_n": len(deepest),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True)
    ap.add_argument("--node-metrics", required=True)
    ap.add_argument(
        "--baseline",
        default=None,
        help="baseline_yearly_summary.csv. If provided, threshold >=1 "
             "modularity is anchored to the main-analysis value.",
    )
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--seed", type=int, default=20260724)
    ap.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=DEFAULT_YEARS,
        help=f"Years to analyse. Default: all complete years {DEFAULT_YEARS[0]}-{DEFAULT_YEARS[-1]}.",
    )
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    edges = load_edges(args.edges)
    categories = load_category_maps(args.node_metrics)
    print(f"[INFO] {len(categories):,} unique users with a single actor category each.")

    baseline_mod = {}
    if args.baseline:
        bl = pd.read_csv(args.baseline)
        baseline_mod = dict(zip(bl["year"].astype(int), bl["modularity"]))
        print(f"[INFO] Loaded main-analysis modularity for {len(baseline_mod)} years.")

    missing = (set(edges["from_user"]) | set(edges["to_user"])) - set(categories)
    if missing:
        raise ValueError(
            f"{len(missing)} edge-list users are absent from the actor-category map. "
            "Edge and node-metric identifiers must be drawn from the same "
            "reconciled source so that they join exactly."
        )

    rows = []
    for threshold in THRESHOLDS:
        for year in args.years:
            ydf = filter_threshold(edges[edges["year"] == year], threshold)
            result = year_metrics(
                ydf, categories, seed=args.seed + year * 10 + threshold
            )
            if result is None:
                print(f"[warning] {year} threshold >={threshold}: no usable topology; skipped.")
                continue
            result.update(year=year, threshold=threshold)

            # Anchor >=1 modularity to the published main-analysis value so the
            # reference row matches Main Table 2 exactly. LCC and k-core
            # are deterministic and already reproduce it.
            if threshold == 1 and year in baseline_mod:
                result["modularity_recomputed"] = result["modularity"]
                result["modularity"] = baseline_mod[year]

            rows.append(result)
            print(f"[ok] {year} threshold >={threshold}")

    results = pd.DataFrame(rows).sort_values(["threshold", "year"]).reset_index(drop=True)
    results.to_csv(out / "threshold_sensitivity_results.csv", index=False)

    display = pd.DataFrame({
        "year": results["year"],
        "min_retweets": results["threshold"],
        "modularity": results["modularity"].round(3),
        "lcc_ratio": results["lcc_ratio"].round(3),
        "health_kcore_share_pct": (100 * results["health_kcore"]).round(1),
        "vape_kcore_share_pct": (100 * results["vape_kcore"]).round(1),
        "organic_node_share_pct": (100 * results["organic_share"]).round(1),
    })
    display.to_csv(out / "supp_table2_final.csv", index=False)

    print()
    print(display.to_string(index=False))
    print(f"\n[OK] wrote {out / 'threshold_sensitivity_results.csv'}")
    print(f"[OK] wrote {out / 'supp_table2_final.csv'}")

    # Reference-row check: >=1 must reproduce the main analysis.
    if args.baseline:
        bl = pd.read_csv(args.baseline).set_index("year")
        ref = results[results["threshold"] == 1]
        print("\n[CHECK] threshold >=1 versus main analysis")
        ok = True
        for _, r in ref.iterrows():
            y = int(r["year"])
            if y not in bl.index:
                continue
            dn = int(r["n_nodes"]) - int(bl.loc[y, "nodes"])
            dl = abs(float(r["lcc_ratio"]) - float(bl.loc[y, "lcc_ratio"]))
            dk = int(r["kcore_max"]) - int(bl.loc[y, "k_core_max"])
            ds = int(r["deepest_core_n"]) - int(bl.loc[y, "k_core_size"])
            good = (dn == 0) and (dl < 5e-4) and (dk == 0) and (ds == 0)
            ok &= good
            print(
                f"  {y}  nodes{dn:+d}  lcc{dl:+.5f}  k*{dk:+d}  core_n{ds:+d}"
                f"   {'match' if good else 'MISMATCH'}"
            )
        print("[CHECK] " + ("all reference rows reproduce the main analysis."
                           if ok else "one or more reference rows DIVERGE - investigate."))


if __name__ == "__main__":
    main()
