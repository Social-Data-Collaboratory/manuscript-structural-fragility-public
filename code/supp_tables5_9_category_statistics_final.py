#!/usr/bin/env python3
"""
supp_tables5_9_category_statistics_final.py

Supplementary Tables 5-9: descriptive network statistics by actor category
(Health, Commercial, Vape Community, Organic, Other), 2014-2023.


Reported rows
-------------
Accounts (n)                              count of category members that year
In-strength share                         category in-strength / all in-strength
Total in-degree per 1,000 members         mean in-degree x 1,000
Accounts retweeted by >=1 other account   share with in_degree > 0
PageRank share                            category PageRank mass / total
Deepest k-core share (%)                  category share of deepest k-core

Notes
-----
- "In-degree" counts DISTINCT retweeting accounts; "in-strength" counts total
  retweet volume.  Both are reported and are not interchangeable.
- Deepest k-core is computed on the unweighted undirected projection of the
  full annual network after removing self-loops.
- 2023 covers January-April only.  Account counts are reported descriptively
  for 2023; all other indicators are reported for complete years 2014-2022.
- User IDs are normalized (stripped, lowercased) on load.  The script assumes
  clean, standardized inputs: any reconciliation of spreadsheet-mangled handles
  and any de-identification are assumed to have been applied beforehand.

Usage
-----
python supp_tables5_9_category_statistics_final.py \
    --edges edge_list.csv \
    --node-metrics node_metrics_by_year_labeled.csv \
    --out-dir out
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

COMPLETE_YEARS = list(range(2014, 2023))
ALL_YEARS = list(range(2014, 2024))

CATEGORIES = ["Health", "Commercial", "Vape Community", "Organic", "Other"]
TABLE_NUMBER = {
    "Health": 5,
    "Commercial": 6,
    "Vape Community": 7,
    "Organic": 8,
    "Other": 9,
}

def norm_id(s):
    return s.astype(str).str.strip().str.lower()


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def deepest_core_composition(edges, cats):
    """Percent of deepest-k-core membership held by each category, per year."""
    out = {}
    for year in COMPLETE_YEARS:
        dyads = (
            edges[edges["year"] == year]
            .groupby(["from_user", "to_user"], as_index=False)
            .size()
        )
        graph = nx.Graph()
        graph.add_nodes_from(
            pd.unique(pd.concat([dyads["from_user"], dyads["to_user"]],
                                ignore_index=True))
        )
        for a, b in zip(dyads["from_user"], dyads["to_user"]):
            if a != b:
                graph.add_edge(a, b)

        core_no = nx.core_number(graph)
        kmax = max(core_no.values())
        deepest = [u for u, k in core_no.items() if k == kmax]

        labels = cats[cats["year"] == year].set_index("user")["category"]
        comp = labels.reindex(deepest)
        out[year] = {
            "kmax": int(kmax),
            "n": len(deepest),
            "shares": {
                cat: 100.0 * (comp == cat).sum() / len(deepest)
                for cat in CATEGORIES
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True)
    ap.add_argument("--node-metrics", required=True)
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    core = deepest_core_composition(edges, cats)

    long_rows = []
    for category in CATEGORIES:
        for year in ALL_YEARS:
            members = nodes[
                (nodes["category"] == category) & (nodes["year"] == year)
            ]
            all_year = nodes[nodes["year"] == year]

            row = {
                "table": TABLE_NUMBER[category],
                "category": category,
                "year": year,
                "partial_year": year == 2023,
                "accounts_n": len(members),
            }

            if year in COMPLETE_YEARS and len(members) > 0:
                row.update({
                    "in_strength_share": round(
                        members.in_strength.sum() / all_year.in_strength.sum(), 2
                    ),
                    "total_in_degree_per_1000": int(
                        round(members.in_degree.mean() * 1000)
                    ),
                    "pct_retweeted_by_1plus": round(
                        100.0 * (members.in_degree > 0).sum() / len(members), 1
                    ),
                    "pagerank_share": round(
                        members.pagerank.sum() / all_year.pagerank.sum(), 2
                    ),
                    "deepest_kcore_share_pct": round(
                        core[year]["shares"][category], 1
                    ),
                })
            else:
                # Partial 2023: account counts only, per manuscript convention.
                row.update({
                    "in_strength_share": np.nan,
                    "total_in_degree_per_1000": np.nan,
                    "pct_retweeted_by_1plus": np.nan,
                    "pagerank_share": np.nan,
                    "deepest_kcore_share_pct": np.nan,
                })

            long_rows.append(row)

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_dir / "supp_tables5_9_long.csv", index=False)

    ROW_LABELS = [
        ("accounts_n", "Accounts (n)"),
        ("in_strength_share", "In-strength share"),
        ("total_in_degree_per_1000", "Total in-degree per 1,000 members"),
        ("pct_retweeted_by_1plus", "Accounts retweeted by >=1 other account (%)"),
        ("pagerank_share", "PageRank share"),
        ("deepest_kcore_share_pct", "Deepest k-core share (%)"),
    ]

    for category in CATEGORIES:
        sub = long_df[long_df["category"] == category].set_index("year")
        table = pd.DataFrame(
            {label: sub[col] for col, label in ROW_LABELS}
        ).T
        table.columns = [
            f"{y}*" if y == 2023 else str(y) for y in table.columns
        ]
        num = TABLE_NUMBER[category]
        path = out_dir / f"supp_table{num}_{category.replace(' ', '_').lower()}_final.csv"
        table.to_csv(path)
        print(f"\n=== Supplementary Table {num}. {category} ===")
        print(table.to_string())
        print(f"[OK] wrote {path}")

    # k-core provenance for cross-checking against Main Table 2 and Figure 5.
    core_df = pd.DataFrame([
        {"year": y, "kmax": core[y]["kmax"], "deepest_core_n": core[y]["n"],
         **{c: round(core[y]["shares"][c], 1) for c in CATEGORIES}}
        for y in COMPLETE_YEARS
    ])
    core_df.to_csv(out_dir / "deepest_kcore_composition_check.csv", index=False)
    print(f"\n[OK] wrote {out_dir / 'deepest_kcore_composition_check.csv'}")
    print(f"[OK] wrote {out_dir / 'supp_tables5_9_long.csv'}")


if __name__ == "__main__":
    main()
