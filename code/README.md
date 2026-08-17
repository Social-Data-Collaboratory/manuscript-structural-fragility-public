# Structural Fragility — Analysis Code

Analysis code for the structural-fragility paper: the yearly-baseline builder,
the supplementary-table scripts, and the main-text figure generator. Each script
reads standardized input files and writes its tables, summaries, or figures.

> **Input data is not included in this repository.** The underlying data
> contains identifiable social-media account information and is not
> redistributed here. These scripts are published as a record of the analysis
> methods and can be run against inputs matching the schema below.

## Expected input files

Each script uses one canonical name per input:

| Canonical file | Columns (minimum) | Role |
|---|---|---|
| `edge_list.csv` | `postedTime, from_user, to_user` (directed retweet edges) | primary input to all scripts |
| `node_metrics_by_year_labeled.csv` | `year, user, category, in_degree, in_strength, pagerank, eigenvector` | tables 1–3, 5–9; figures 1, 3, 4, 5 |
| `baseline_yearly_summary.csv` | `year, modularity, lcc_ratio, k_core_max, k_core_size, nodes` | tables 1, 2; figure 2 — produced by `annual_network_metrics_final.py` |

User IDs are normalized (strip + lowercase) on load; inputs are assumed already
standardized. The labeled node-metrics input is restricted and is produced as
described under **Restricted actor-classification join** below.

## Restricted actor-classification join

`annual_network_metrics_final.py` generates annual network summaries and an
unlabeled node-level metrics file containing:

- `year`
- `user`
- `in_degree`
- `in_strength`
- `pagerank`
- `eigenvector`

The script does not assign actor categories.

For the category-based analyses reported in the article, the final account-level
actor classifications were joined to these node metrics within the restricted
analytic environment. This produces the labeled node-metrics input required by
downstream scripts, with the additional field:

- `category`

The actor categories are `Health`, `Vape Community`, `Commercial`,
`Organic`, and `Other`.

The labeled node-metrics file is not distributed because it contains Twitter/X
account identifiers together with account-level classifications. Accordingly,
downstream category-based scripts require access to this restricted labeled
input and cannot be executed from the public repository alone; access follows
the process in the manuscript's Data Availability statement.

## Scripts

| Script | Produces |
|---|---|
| `annual_network_metrics_final.py` | `baseline_yearly_summary.csv` + `node_metrics_by_year_unlabeled.csv`, from `edge_list.csv` |
| `supp_table1_final.py` | Supplementary Table 1 (Mann–Kendall / Theil–Sen trend tests) |
| `supp_table2_threshold_sensitivity_final.py` | Supplementary Table 2 (inclusion-threshold sensitivity) |
| `supp_table3_attribute_permutation_final.py` | Supplementary Table 3 (attribute-permutation null) |
| `supp_table4_configuration_model_final.py` | Supplementary Table 4 (configuration-model null) |
| `supp_tables5_9_category_statistics_final.py` | Supplementary Tables 5–9 (by-category statistics) |
| `make_figures_final.py` | Main-text Figures 1–5 (+ QC CSVs) |

## Running

### 1. Build the yearly baseline

```bash
python annual_network_metrics_final.py -i edge_list.csv -o .
```

### 2. Supplementary tables

Category-based tables require the restricted labeled node-metrics file (see
above).

```bash
python supp_table1_final.py \
    --edges edge_list.csv \
    --node-metrics node_metrics_by_year_labeled.csv \
    --baseline baseline_yearly_summary.csv \
    --out-dir out

python supp_table2_threshold_sensitivity_final.py \
    --edges edge_list.csv \
    --node-metrics node_metrics_by_year_labeled.csv \
    --baseline baseline_yearly_summary.csv \
    --out-dir out

python supp_table3_attribute_permutation_final.py \
    --edges edge_list.csv \
    --node-metrics node_metrics_by_year_labeled.csv \
    --out-dir out

python supp_table4_configuration_model_final.py \
    --edges edge_list.csv \
    --out-dir out

python supp_tables5_9_category_statistics_final.py \
    --edges edge_list.csv \
    --node-metrics node_metrics_by_year_labeled.csv \
    --out-dir out
```

### 3. Figures

```bash
python make_figures_final.py \
    --edges edge_list.csv \
    --nodes node_metrics_by_year_labeled.csv \
    --baseline baseline_yearly_summary.csv \
    --out-dir figures
```

`make_figures_final.py` also accepts `--figures 2 3 4 5` to select a subset, and an
optional `--id-map` CSV (`raw_id, canonical_id`) that is kept out of version
control.

## Requirements

Tested with **Python 3.14**. Install pinned dependencies with:

```bash
pip install -r requirements.txt
```

`annual_network_metrics_final.py` and `supp_table2` need `python-louvain` (imported as
`community`); `supp_table4` needs `igraph` (python-igraph); `make_figures_final.py`
needs `matplotlib`; `.xlsx` inputs need `openpyxl`.
