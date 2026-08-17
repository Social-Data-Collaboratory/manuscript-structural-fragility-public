#!/usr/bin/env python3
"""
make_figures_final.py

Generate main-text Figures 1–5 for:
"Structural fragility in digital public health communication"

Public-release note
-------------------
This repository contains analysis code only. The underlying Twitter/X data and
derived study datasets are not distributed. This script expects restricted
study inputs to be available in the local analytic environment.

Required inputs
---------------
--edges
    Restricted retweet edge/event file (CSV/XLSX) with:
      from_user, to_user, and either year or postedTime
      optional weight

--nodes
    Restricted node-metrics/classification file with:
      year, user, in_strength, pagerank, eigenvector, category
      (category uses the canonical actor categories)

--baseline
    Derived annual network-summary file with:
      year, modularity, lcc_ratio

Outputs
-------
Figure 1:
  fig1_network_2014_2022.[png/pdf/svg]
  figure1_network_QC.csv

Figure 2:
  fig2_modularity_lcc_2014_2022.[png/pdf/svg]

Figure 3:
  fig3_within_category_share_2014_2023.[png/pdf/svg]
  figure3_within_category_share_final.csv

Figure 4:
  fig4_positional_metrics_2014_2022.[png/pdf/svg]
  figure4_positional_metrics_final.csv

Figure 5:
  fig5_kcore_composition_2014_2022.[png/pdf/svg]
  figure5_kcore_composition_final.csv

By default all five figures are generated. Use --figures to select a subset,
for example:
  python make_figures_final.py --figures 2 3 4 5

Figure 1 is computationally heavier because it computes spring layouts.
Use --fig1-qc-only to run Figure 1 QC without plotting.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.colors import to_rgba


# ---------------------------------------------------------------------------
# Shared configuration
# ---------------------------------------------------------------------------

PUB_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 120,
}
mpl.rcParams.update(PUB_STYLE)

YEARS_COMPLETE = list(range(2014, 2023))
YEARS_ALL = list(range(2014, 2024))

CATS = ["Health", "Vape Community", "Commercial", "Organic", "Other"]

COLORS = {
    "Health": "#3366CC",
    "Vape Community": "#ED0000",
    "Commercial": "#8B0000",
    "Organic": "#AFAFAF",
    "Other": "#D0D0D0",
}
BG_NODE = "#D0D0D0"

FIG4_STYLE = {
    "Health": dict(color=COLORS["Health"], lw=2.5, marker="o", ms=5.8, zorder=4),
    "Vape Community": dict(color=COLORS["Vape Community"], lw=2.5, marker="o", ms=5.8, zorder=4),
    "Commercial": dict(color=COLORS["Commercial"], lw=2.2, marker="o", ms=5.5, zorder=4),
    "Organic": dict(color=COLORS["Organic"], lw=1.9, alpha=.8, ls="--", marker="o", ms=5.2, zorder=3),
    "Other": dict(color=COLORS["Other"], lw=1.9, alpha=.75, ls=":", marker="o", ms=5.2, zorder=2),
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def read_table(path):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format: {path.suffix}")


def load_id_map(path):
    if path is None:
        return {}
    df = pd.read_csv(path, dtype=str)
    required = {"raw_id", "canonical_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ID map missing columns: {sorted(missing)}")
    return dict(
        zip(
            df["raw_id"].astype(str).str.strip().str.lower(),
            df["canonical_id"].astype(str).str.strip().str.lower(),
        )
    )


def normalize_id(series, id_map):
    out = series.astype(str).str.strip().str.lower()
    if id_map:
        out = out.replace(id_map)
    return out


def build_final_categories(nodes, id_map):
    required = {"year", "user", "category"}
    missing = required - set(nodes.columns)
    if missing:
        raise ValueError(f"Node file missing required columns: {sorted(missing)}")

    out = nodes.copy()
    out["user"] = normalize_id(out["user"], id_map)
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")

    cat = out["category"].astype("string").str.strip()
    unknown = set(cat.dropna().unique()) - set(CATS)
    if unknown:
        raise ValueError(
            f"Node file 'category' must use the canonical categories {CATS}; "
            f"found unexpected values: {sorted(unknown)}."
        )
    out["category_final"] = cat
    return out


def prepare_edges(edges, id_map):
    required = {"from_user", "to_user"}
    missing = required - set(edges.columns)
    if missing:
        raise ValueError(f"Edge file missing required columns: {sorted(missing)}")

    e = edges.copy()
    e["from_user"] = normalize_id(e["from_user"], id_map)
    e["to_user"] = normalize_id(e["to_user"], id_map)

    if "year" in e.columns:
        e["year"] = pd.to_numeric(e["year"], errors="coerce").astype("Int64")
    elif "postedTime" in e.columns:
        e["year"] = pd.to_datetime(
            e["postedTime"], errors="coerce"
        ).dt.year.astype("Int64")
    else:
        raise ValueError("Edge file must contain either 'year' or 'postedTime'.")

    if "weight" in e.columns:
        e["event_weight"] = pd.to_numeric(
            e["weight"], errors="coerce"
        ).fillna(0.0)
    else:
        e["event_weight"] = 1.0

    return e


def save_figure(basepath, fig):
    base = Path(basepath)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.15)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.15)
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.15)


def build_full_undirected_graph(edge_year):
    """
    Build the self-loop-free undirected annual projection.

    Directed retweet events are aggregated to directed dyads. Reciprocal
    directed dyads are combined on the undirected edge.
    """
    dy = (
        edge_year.groupby(
            ["from_user", "to_user"],
            sort=False,
            as_index=False,
        )["event_weight"]
        .sum()
    )

    all_nodes = pd.Index(
        pd.unique(
            pd.concat([dy["from_user"], dy["to_user"]], ignore_index=True)
        )
    )

    G = nx.Graph()
    G.add_nodes_from(all_nodes)

    for a, b, w in zip(dy["from_user"], dy["to_user"], dy["event_weight"]):
        if a == b:
            continue
        if G.has_edge(a, b):
            G[a][b]["weight"] += float(w)
        else:
            G.add_edge(a, b, weight=float(w))

    return G


# ---------------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------------

def make_figure1(edges, nodes, out_dir, qc_only=False, layout_iterations=30):
    YEAR_1, YEAR_2 = 2014, 2022
    top_n = {2014: 3000, 2022: 800}
    layout_seed = 42

    base_node_size = 10
    scale_factor = 2200
    edge_alpha = {2014: 0.06, 2022: 0.15}
    edge_width = {2014: 0.20, 2022: 0.40}
    bg_node_alpha = 0.55
    edge_color = "0.80"

    required_nodes = {"year", "user", "in_strength", "category_final"}
    missing_nodes = required_nodes - set(nodes.columns)
    if missing_nodes:
        raise ValueError(f"Figure 1 node data missing: {sorted(missing_nodes)}")

    nd = nodes[nodes["year"].isin([YEAR_1, YEAR_2])].copy()
    nd["in_strength"] = pd.to_numeric(nd["in_strength"], errors="coerce").fillna(0.0)

    if nd["category_final"].isna().any():
        raise ValueError("Figure 1 contains missing final actor categories.")

    def deepest_core(G):
        if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
            return 0, set()
        core_num = nx.core_number(G)
        kmax = max(core_num.values())
        return int(kmax), {n for n, k in core_num.items() if k == kmax}

    def node_color(category):
        if category in {"Health", "Vape Community", "Commercial"}:
            return to_rgba(COLORS[category], 0.85)
        return to_rgba(BG_NODE, bg_node_alpha)

    def node_size(strength, global_max):
        strength = max(float(strength), 0.0)
        if global_max <= 0:
            return base_node_size
        scaled = np.sqrt(strength) / np.sqrt(global_max)
        return base_node_size + scale_factor * scaled

    year_objects = {}
    qc_rows = []

    for year in [YEAR_1, YEAR_2]:
        ey = edges[edges["year"] == year].copy()
        if ey.empty:
            raise ValueError(f"Figure 1: no edge records found for {year}.")

        G_full = build_full_undirected_graph(ey)
        kmax, core_members = deepest_core(G_full)

        metrics_y = (
            nd[nd["year"] == year]
            .drop_duplicates("user")
            .set_index("user")
        )

        eligible_metrics = metrics_y.loc[
            metrics_y.index.intersection(G_full.nodes())
        ].copy()

        top_nodes = set(
            eligible_metrics
            .sort_values("in_strength", ascending=False)
            .head(top_n[year])
            .index
        )
        core_added = core_members - top_nodes
        display_nodes = top_nodes | core_members
        G_display = G_full.subgraph(display_nodes).copy()

        qc_rows.append({
            "year": year,
            "full_network_nodes": G_full.number_of_nodes(),
            "full_network_edges_undirected": G_full.number_of_edges(),
            "kmax_full_network": kmax,
            "deepest_core_n_full_network": len(core_members),
            "top_n_requested": top_n[year],
            "core_members_added_to_display": len(core_added),
            "final_display_nodes": len(display_nodes),
            "final_display_edges": G_display.number_of_edges(),
        })

        year_objects[year] = {
            "G_display": G_display,
            "core_members": core_members,
            "metrics": metrics_y,
        }

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(out_dir / "figure1_network_QC.csv", index=False)

    if qc_only:
        print("[OK] Figure 1 QC only")
        return

    global_max_strength = max(
        year_objects[YEAR_1]["metrics"]["in_strength"].max(),
        year_objects[YEAR_2]["metrics"]["in_strength"].max(),
        1.0,
    )

    positions = {}
    for year in [YEAR_1, YEAR_2]:
        Gd = year_objects[year]["G_display"]
        positions[year] = nx.spring_layout(
            Gd,
            seed=layout_seed,
            iterations=layout_iterations,
            weight="weight",
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1))
    fig.suptitle(
        "Reconfiguration of the Retweet Diffusion Network (2014 vs. 2022)",
        y=0.98,
    )

    for ax, year in zip(axes, [YEAR_1, YEAR_2]):
        ax.axis("off")
        Gd = year_objects[year]["G_display"]
        core = year_objects[year]["core_members"]
        metrics_y = year_objects[year]["metrics"]
        pos = positions[year]

        ax.set_title(
            f"{year}: Retweet Network Structure (display n={Gd.number_of_nodes():,})",
            pad=10,
        )

        nx.draw_networkx_edges(
            Gd,
            pos,
            ax=ax,
            edge_color=edge_color,
            alpha=edge_alpha[year],
            width=edge_width[year],
        )

        nodelist = list(Gd.nodes())
        sizes, colors = [], []
        for n in nodelist:
            if n in metrics_y.index:
                strength = metrics_y.loc[n, "in_strength"]
                category = metrics_y.loc[n, "category_final"]
            else:
                strength = 0.0
                category = "Other"
            sizes.append(node_size(strength, global_max_strength))
            colors.append(node_color(category))

        nx.draw_networkx_nodes(
            Gd,
            pos,
            ax=ax,
            nodelist=nodelist,
            node_size=sizes,
            node_color=colors,
            linewidths=0.0,
            edgecolors="none",
        )

        core_display = [n for n in core if n in Gd]
        core_sizes, core_colors = [], []
        for n in core_display:
            if n in metrics_y.index:
                strength = metrics_y.loc[n, "in_strength"]
                category = metrics_y.loc[n, "category_final"]
            else:
                strength = 0.0
                category = "Other"
            core_sizes.append(node_size(strength, global_max_strength))
            core_colors.append(node_color(category))

        nx.draw_networkx_nodes(
            Gd,
            pos,
            ax=ax,
            nodelist=core_display,
            node_size=core_sizes,
            node_color=core_colors,
            linewidths=1.25,
            edgecolors="black",
        )

    legend_handles = [
        mlines.Line2D([], [], color=COLORS["Health"], marker="o", linestyle="None",
                      markersize=7, label="Health"),
        mlines.Line2D([], [], color=COLORS["Vape Community"], marker="o", linestyle="None",
                      markersize=7, label="Vape Community"),
        mlines.Line2D([], [], color=COLORS["Commercial"], marker="o", linestyle="None",
                      markersize=7, label="Commercial"),
        mlines.Line2D([], [], color=BG_NODE, marker="o", linestyle="None",
                      markersize=7, label="Organic / Other"),
        mlines.Line2D([], [], color="black", marker="o", markerfacecolor="white",
                      linestyle="None", markersize=7, label="Full-network deepest k-core"),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
    )

    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    save_figure(out_dir / "fig1_network_2014_2022", fig)
    plt.close(fig)
    print("[OK] Figure 1")


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------

def make_figure2(baseline, out_dir):
    required = {"year", "modularity", "lcc_ratio"}
    missing = required - set(baseline.columns)
    if missing:
        raise ValueError(f"Figure 2 baseline file missing: {sorted(missing)}")

    df = (
        baseline.loc[
            baseline["year"].between(2014, 2022),
            ["year", "modularity", "lcc_ratio"],
        ]
        .sort_values("year")
        .copy()
    )

    if df["year"].tolist() != YEARS_COMPLETE:
        raise ValueError("Figure 2 expected one row per year 2014–2022.")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 6.2), sharex=True,
        gridspec_kw={"hspace": 0.15}
    )
    yticks = np.arange(0, 1.01, 0.2)

    ax1.plot(df["year"], df["modularity"], marker="o", color=COLORS["Health"])
    ax1.set_ylabel("Modularity")
    ax1.set_ylim(0, 1)
    ax1.set_yticks(yticks)
    ax1.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax1.text(-0.10, 1.02, "a", transform=ax1.transAxes,
             fontsize=14, fontweight="bold", va="bottom")

    ax2.plot(df["year"], df["lcc_ratio"], marker="o", color=COLORS["Vape Community"])
    ax2.set_ylabel("LCC ratio")
    ax2.set_xlabel("Year")
    ax2.set_ylim(0, 1)
    ax2.set_yticks(yticks)
    ax2.set_xticks(YEARS_COMPLETE)
    ax2.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax2.text(-0.10, 1.02, "b", transform=ax2.transAxes,
             fontsize=14, fontweight="bold", va="bottom")

    fig.suptitle("Network Fragmentation: Modularity and LCC (2014–2022)", y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(out_dir / "fig2_modularity_lcc_2014_2022", fig)
    plt.close(fig)
    print("[OK] Figure 2")


# ---------------------------------------------------------------------------
# Figure 3
# ---------------------------------------------------------------------------

def compute_within_category_share(edges, cats):
    e = edges.drop(
        columns=[c for c in ["from_category", "to_category"] if c in edges.columns],
        errors="ignore",
    ).copy()

    from_cats = cats.rename(
        columns={"user": "from_user", "category_final": "from_category"}
    )
    to_cats = cats.rename(
        columns={"user": "to_user", "category_final": "to_category"}
    )

    e = e.merge(from_cats, on=["year", "from_user"], how="left")
    e = e.merge(to_cats, on=["year", "to_user"], how="left")

    eligible = e["from_category"].notna() & e["to_category"].notna()
    e = e.loc[eligible].copy()
    e["same_category"] = e["from_category"].eq(e["to_category"])

    rows = []
    for year in YEARS_ALL:
        y = e[e["year"] == year]
        total = float(y["event_weight"].sum())
        within = float(y.loc[y["same_category"], "event_weight"].sum())
        share = within / total if total > 0 else np.nan
        rows.append({
            "year": year,
            "eligible_retweet_weight": total,
            "within_category_retweet_weight": within,
            "within_category_retweet_share": share,
            "within_category_retweet_share_pct": 100 * share if pd.notna(share) else np.nan,
        })
    return pd.DataFrame(rows)


def make_figure3(edges, nodes, out_dir):
    cats = (
        nodes.loc[
            nodes["year"].between(2014, 2023),
            ["year", "user", "category_final"],
        ]
        .dropna(subset=["year", "user", "category_final"])
        .drop_duplicates(["year", "user"])
    )

    annual = compute_within_category_share(
        edges[edges["year"].between(2014, 2023)].copy(),
        cats,
    )
    annual.to_csv(
        out_dir / "figure3_within_category_share_final.csv",
        index=False,
    )

    complete = annual[annual["year"].between(2014, 2022)]
    partial = annual[annual["year"] == 2023]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(
        complete["year"],
        complete["within_category_retweet_share_pct"],
        marker="o",
        color=COLORS["Health"],
    )

    if not partial.empty and partial["within_category_retweet_share_pct"].notna().any():
        ax.scatter(
            partial["year"],
            partial["within_category_retweet_share_pct"],
            s=70,
            color=COLORS["Health"],
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )

    ax.set_xlabel("Year")
    ax.set_ylabel("Within-category retweet share (%)")
    ax.set_title("Homophily: Within-category Retweet Share, 2014–2023")
    ax.set_xticks(YEARS_ALL)
    ax.set_ylim(0, 60)
    ax.set_yticks(np.arange(0, 61, 10))
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)

    plt.tight_layout()
    save_figure(out_dir / "fig3_within_category_share_2014_2023", fig)
    plt.close(fig)
    print("[OK] Figure 3")


# ---------------------------------------------------------------------------
# Figure 4
# ---------------------------------------------------------------------------

def share_by_category(df, value_col):
    tmp = df[df["year"].isin(YEARS_COMPLETE)][
        ["year", "category_final", value_col]
    ].copy()
    g = tmp.groupby(["year", "category_final"], as_index=False)[value_col].sum()
    totals = g.groupby("year")[value_col].transform("sum").replace(0, np.nan)
    g["value"] = (g[value_col] / totals).fillna(0)

    idx = pd.MultiIndex.from_product(
        [YEARS_COMPLETE, CATS],
        names=["year", "category_final"],
    )
    g = (
        g.set_index(["year", "category_final"])
        .reindex(idx)
        .reset_index()
    )
    g["value"] = g["value"].fillna(0)
    return g.rename(columns={"category_final": "category"})[
        ["year", "category", "value"]
    ]


def mean_by_category(df, value_col):
    tmp = df[df["year"].isin(YEARS_COMPLETE)][
        ["year", "category_final", value_col]
    ].copy()
    g = (
        tmp.groupby(["year", "category_final"], as_index=False)[value_col]
        .mean()
        .rename(columns={value_col: "value"})
    )
    idx = pd.MultiIndex.from_product(
        [YEARS_COMPLETE, CATS],
        names=["year", "category_final"],
    )
    g = (
        g.set_index(["year", "category_final"])
        .reindex(idx)
        .reset_index()
    )
    g["value"] = g["value"].fillna(0)
    return g.rename(columns={"category_final": "category"})[
        ["year", "category", "value"]
    ]


def make_figure4(nodes, out_dir):
    required = {"year", "in_strength", "pagerank", "eigenvector", "category_final"}
    missing = required - set(nodes.columns)
    if missing:
        raise ValueError(f"Figure 4 node file missing: {sorted(missing)}")

    df = nodes[nodes["year"].isin(YEARS_COMPLETE)].copy()
    if df["category_final"].isna().any():
        raise ValueError("Figure 4 contains missing final actor categories.")

    ins = share_by_category(df, "in_strength")
    pr = share_by_category(df, "pagerank")
    eig = mean_by_category(df, "eigenvector")

    # QC: PageRank and in-strength category shares should sum to 1 each year.
    for label, dat in [("in-strength", ins), ("PageRank", pr)]:
        sums = dat.groupby("year")["value"].sum()
        if not np.allclose(sums.values, 1.0, atol=1e-8):
            raise RuntimeError(f"Figure 4 {label} shares do not sum to 1 by year.")

    tidy = pd.concat([
        ins.assign(metric="In-strength share"),
        pr.assign(metric="PageRank share"),
        eig.assign(metric="Mean eigenvector centrality"),
    ], ignore_index=True)[["metric", "year", "category", "value"]]
    tidy.to_csv(out_dir / "figure4_positional_metrics_final.csv", index=False)

    fig, axes = plt.subplots(1, 3, sharex=True, figsize=(16, 5.2))
    titles = ["In-strength share", "PageRank share", "Mean eigenvector centrality"]
    ylabels = ["Share", "Share", "Mean eigenvector centrality"]
    datasets = [ins, pr, eig]

    for i, (ax, title, ylabel, dat) in enumerate(
        zip(axes, titles, ylabels, datasets)
    ):
        ax.set_title(title, pad=10)
        ax.text(
            -.10, 1.03, chr(ord("a") + i),
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            va="bottom",
        )

        for cat in CATS:
            d = dat[dat["category"] == cat].sort_values("year")
            ax.plot(d["year"], d["value"], label=cat, **FIG4_STYLE[cat])

        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_xlim(2013.75, 2022.25)
        ax.set_xticks(YEARS_COMPLETE)
        ax.grid(axis="y", alpha=.15, linewidth=.5)

        if ylabel == "Share":
            ax.set_ylim(0, 1)
            ax.set_yticks(np.arange(0, 1.01, .2))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(.5, -.01),
    )
    fig.tight_layout(rect=[0, .08, 1, 1])
    save_figure(out_dir / "fig4_positional_metrics_2014_2022", fig)
    plt.close(fig)
    print("[OK] Figure 4")


# ---------------------------------------------------------------------------
# Figure 5
# ---------------------------------------------------------------------------

def make_figure5(edges, nodes, out_dir):
    nd = nodes[nodes["year"].between(2014, 2022)].copy()
    if nd["category_final"].isna().any():
        raise ValueError("Figure 5 contains missing final actor categories.")

    long_rows = []

    for year in YEARS_COMPLETE:
        y = edges[edges["year"] == year].copy()
        if y.empty:
            raise ValueError(f"Figure 5: no edge records found for {year}.")

        G = build_full_undirected_graph(y)
        if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
            raise ValueError(f"Figure 5: {year} graph has no usable topology.")

        core_numbers = nx.core_number(G)
        kmax = max(core_numbers.values())
        deepest = [u for u, k in core_numbers.items() if k == kmax]

        labels = (
            nd[nd["year"] == year]
            .drop_duplicates("user")
            .set_index("user")["category_final"]
        )

        missing = set(deepest) - set(labels.index)
        if missing:
            raise ValueError(
                f"Figure 5: {year} has {len(missing)} deepest-core users "
                "without final classifications."
            )

        core_categories = labels.loc[deepest]

        for cat in CATS:
            count = int((core_categories == cat).sum())
            share = count / len(deepest)
            long_rows.append({
                "year": year,
                "category": cat,
                "count": count,
                "share": share,
                "share_pct": 100 * share,
                "deepest_core_n": len(deepest),
                "kmax": int(kmax),
            })

    dat = pd.DataFrame(long_rows)

    dat.to_csv(out_dir / "figure5_kcore_composition_final.csv", index=False)

    pivot = (
        dat.pivot(index="year", columns="category", values="share_pct")
        .reindex(columns=CATS)
        .fillna(0)
    )
    n_by_year = dat.groupby("year")["deepest_core_n"].first()

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bottom = np.zeros(len(pivot))

    for cat in CATS:
        vals = pivot[cat].to_numpy()
        ax.bar(
            pivot.index,
            vals,
            bottom=bottom,
            label=cat,
            color=COLORS[cat],
            width=0.72,
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += vals

    for year in pivot.index:
        ax.text(
            year,
            102.0,
            f"n={int(n_by_year.loc[year])}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xlabel("Year")
    ax.set_ylabel("Deepest k-core composition (%)")
    ax.set_title("k-Core Composition by Category, 2014–2022", pad=12)
    ax.set_ylim(0, 108)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(YEARS_COMPLETE)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax.set_axisbelow(True)

    ax.legend(
        title="Category",
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_figure(out_dir / "fig5_kcore_composition_2014_2022", fig)
    plt.close(fig)
    print("[OK] Figure 5")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="edge_list.csv")
    ap.add_argument("--nodes", default="node_metrics_by_year_labeled.csv")
    ap.add_argument("--baseline", default="baseline_yearly_summary.csv")
    ap.add_argument("--id-map", default=None,
                    help="Optional restricted local CSV: raw_id, canonical_id.")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument(
        "--figures",
        nargs="+",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5],
        help="Figures to generate; default all five.",
    )
    ap.add_argument("--fig1-qc-only", action="store_true")
    ap.add_argument("--layout-iterations", type=int, default=30)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    id_map = load_id_map(args.id_map)

    edges = prepare_edges(read_table(args.edges), id_map)
    nodes = build_final_categories(read_table(args.nodes), id_map)

    baseline = None
    if 2 in args.figures:
        baseline = pd.read_csv(args.baseline)
        baseline["year"] = pd.to_numeric(baseline["year"], errors="coerce")

    if 1 in args.figures:
        make_figure1(
            edges,
            nodes,
            out_dir,
            qc_only=args.fig1_qc_only,
            layout_iterations=args.layout_iterations,
        )

    if 2 in args.figures:
        make_figure2(baseline, out_dir)

    if 3 in args.figures:
        make_figure3(edges, nodes, out_dir)

    if 4 in args.figures:
        make_figure4(nodes, out_dir)

    if 5 in args.figures:
        make_figure5(edges, nodes, out_dir)


if __name__ == "__main__":
    main()
