# annual_network_metrics_final.py
# ------------------------------------------------------------
# Baselines by year (2014-2023): nodes, edges, densities, LCC ratio,
# Louvain modularity, k-core; optional per-node metrics.
# Usage:
#   python annual_network_metrics_final.py -i edge_list.csv -o outdir
# Requires: networkx, pandas, numpy, python-louvain
#
# The per-node output (node_metrics_by_year_unlabeled.csv) is intentionally
# UNLABELED: it holds only in_degree, in_strength, pagerank, and eigenvector.
# The final `category` field is joined separately within the restricted analytic
# environment to build the labeled node-metrics file used by the downstream
# analyses. That labeled file is not distributed because it pairs account IDs
# with classifications.
# ------------------------------------------------------------

import argparse, sys
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx
try:
    from community import best_partition, modularity  # python-louvain
except Exception as e:
    raise RuntimeError("python-louvain is required: pip install python-louvain") from e

def build_graph(df):
    G = nx.DiGraph()
    for row in df.itertuples(index=False):
        a = getattr(row, "from_user")
        b = getattr(row, "to_user")
        w = getattr(row, "weight", 1)
        if pd.isna(a) or pd.isna(b): 
            continue
        try: w = float(w)
        except Exception: w = 1.0
        if G.has_edge(a, b): G[a][b]['weight'] += w
        else: G.add_edge(a, b, weight=w)
    return G

def compute_year_metrics(G, seed=42):
    n_nodes, n_edges = G.number_of_nodes(), G.number_of_edges()
    dens_dir = nx.density(G)
    G_und = G.to_undirected().copy()
    G_und.remove_edges_from(nx.selfloop_edges(G_und))
    dens_und = nx.density(G_und)

    if n_nodes > 0:
        lcc_nodes = set(G_und.nodes()) if nx.is_connected(G_und) else set(max(nx.connected_components(G_und), key=len))
        lcc_ratio = len(lcc_nodes)/n_nodes
    else:
        lcc_ratio = 0.0

    if n_nodes > 0 and G_und.number_of_edges() > 0:
        # Louvain is stochastic; a fixed seed makes this run reproducible. Published
        # modularity is one unseeded draw; seeded values differ by <=0.001
        # and change no reported conclusion. LCC, k-core, and node counts are exact.
        part = best_partition(G_und, weight="weight", random_state=seed)
        mod = modularity(part, G_und, weight="weight")
        n_comms = len(set(part.values()))
    else:
        part, mod, n_comms = {}, float("nan"), 0

    if n_nodes > 0 and G_und.number_of_edges() > 0:
        core_numbers = nx.core_number(G_und)
        max_k = int(max(core_numbers.values()))
        main_core_size = int(sum(1 for _ in (n for n, k in core_numbers.items() if k == max_k)))
    else:
        core_numbers, max_k, main_core_size = {}, 0, 0

    return dict(
        nodes=int(n_nodes), edges=int(n_edges),
        density_directed=float(dens_dir), density_undirected=float(dens_und),
        lcc_ratio=float(lcc_ratio), communities=int(n_comms),
        modularity=float(mod) if not np.isnan(mod) else np.nan,
        k_core_max=int(max_k), k_core_size=int(main_core_size)
    )

def compute_node_metrics(G):
    G_und = G.to_undirected().copy()
    if G_und.number_of_edges() > 0 and not nx.is_connected(G_und):
        lcc_nodes = max(nx.connected_components(G_und), key=len)
        G_und = G_und.subgraph(lcc_nodes).copy()
    in_degree = dict(G.in_degree())
    in_strength = dict(G.in_degree(weight="weight"))
    pagerank = nx.pagerank(G, weight="weight")
    try:
        eigen = nx.eigenvector_centrality_numpy(G_und, weight="weight") if G_und.number_of_nodes() > 0 else {}
    except Exception:
        eigen = nx.eigenvector_centrality(G_und, max_iter=5000, tol=1e-6, weight="weight")
    rows = []
    for u in G.nodes():
        rows.append({"user": u,
                     "in_degree": int(in_degree.get(u, 0)),
                     "in_strength": float(in_strength.get(u,0.0)),
                     "pagerank": float(pagerank.get(u,0.0)),
                     "eigenvector": float(eigen.get(u,0.0))})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i","--edge_csv", required=True)
    ap.add_argument("-o","--out_dir", default=".")
    ap.add_argument("--start_year", type=int, default=2014)
    ap.add_argument("--end_year", type=int, default=2023)
    ap.add_argument("--seed", type=int, default=42,
                    help="Fixed random_state for Louvain community detection.")
    ap.add_argument("--skip_node_metrics", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    edge_path = Path(args.edge_csv)
    if not edge_path.exists():
        print(f"[ERROR] not found: {edge_path}", file=sys.stderr); sys.exit(1)

    first_cols = list(pd.read_csv(edge_path, nrows=1).columns)
    parse_dt = ["postedTime"] if "postedTime" in first_cols else None
    df = pd.read_csv(edge_path, parse_dates=parse_dt)

    for c in ["from_user","to_user"]:
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' not in CSV")

    if "weight" not in df.columns:
        df["weight"] = 1

    if "postedTime" in df.columns:
        df["year"] = pd.to_datetime(df["postedTime"]).dt.year
    elif "year" not in df.columns:
        raise ValueError("No 'postedTime' or 'year' column found to split by year.")

    yearly_rows, node_rows_all = [], []
    for year in range(args.start_year, args.end_year+1):
        ydf = df[df["year"]==year][["from_user","to_user","weight"]].copy()
        if ydf.empty:
            yearly_rows.append({"year":year,"nodes":0,"edges":0,
                                "density_directed":0.0,"density_undirected":0.0,
                                "lcc_ratio":0.0,"communities":0,"modularity":np.nan,
                                "k_core_max":0,"k_core_size":0})
            continue
        G = build_graph(ydf)
        metrics = compute_year_metrics(G, seed=args.seed); metrics["year"]=year
        yearly_rows.append(metrics)
        if not args.skip_node_metrics:
            nd = compute_node_metrics(G); nd.insert(0,"year",year); node_rows_all.append(nd)

    yearly_df = pd.DataFrame(yearly_rows)[["year","nodes","edges",
                                           "density_directed","density_undirected",
                                           "lcc_ratio","communities","modularity",
                                           "k_core_max","k_core_size"]]
    yearly_df.to_csv(out_dir/"baseline_yearly_summary.csv", index=False)
    if not args.skip_node_metrics and node_rows_all:
        pd.concat(node_rows_all, ignore_index=True).to_csv(out_dir/"node_metrics_by_year_unlabeled.csv", index=False)
    print(f"[OK] wrote {out_dir/'baseline_yearly_summary.csv'}")
    if not args.skip_node_metrics: print(f"[OK] wrote {out_dir/'node_metrics_by_year_unlabeled.csv'}")

if __name__=="__main__":
    main()
