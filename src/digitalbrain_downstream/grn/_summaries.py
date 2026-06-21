"""DataFrame summaries for staged Grn results."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ._results import DataStage, GraphBuildStage, GrnResult, NetworkBuildStage
from ._utils import build_gene_module_lookup, summarize_finite_values


def build_module_summary_from_parts(
    consensus_graph,
    module_members: Mapping[int, np.ndarray],
) -> pd.DataFrame:
    """Per-module size and consensus-graph degree (mean / max).

    Inputs example:
        consensus_graph csr_matrix and module_members={0: np.array([1, 5, 9])}.
    Outputs example:
        DataFrame columns module, size, mean_degree, max_degree.
    """
    degrees = np.array(consensus_graph.astype(bool).sum(axis=1)).ravel()
    rows = []
    for module_id, members in sorted(module_members.items()):
        members = np.asarray(members, dtype=np.int32)
        rows.append({
            "module": int(module_id),
            "size": int(len(members)),
            "mean_degree": float(degrees[members].mean()) if len(members) else 0.0,
            "max_degree": int(degrees[members].max()) if len(members) else 0,
        })
    return pd.DataFrame(rows)


def build_module_summary_table(graph: GraphBuildStage) -> pd.DataFrame:
    """Per-module size and consensus-graph degree (mean / max).

    Inputs example:
        graph is GraphBuildStage from GrnBuilder.build_graph().
    Outputs example:
        DataFrame columns module, size, mean_degree, max_degree.
    """
    return build_module_summary_from_parts(graph.consensus_graph, graph.module_members)


def build_module_score_summary_table(
    graph: GraphBuildStage,
    data: DataStage,
    edge_scores: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Per-module edge-score distribution (mean / median / quantiles).

    Inputs example:
        graph.edge_rows/edge_cols identify consensus edges; edge_scores maps
        score names to np.ndarray(n_edge).
    Outputs example:
        DataFrame columns module, score_type, n_edges, n_positive, n_negative,
        mean, median, q05, q95.
    """
    gene_to_module = build_gene_module_lookup(graph.module_members, len(data.genes))
    edge_module = gene_to_module[graph.edge_rows]
    same_module = (edge_module >= 0) & (edge_module == gene_to_module[graph.edge_cols])

    rows = []
    for score_name, values in edge_scores.items():
        for module_id in sorted(graph.module_members):
            mask = same_module & (edge_module == int(module_id)) & np.isfinite(values)
            if not mask.any():
                rows.append({
                    "module": int(module_id),
                    "score_type": score_name,
                    "n_edges": 0,
                })
                continue
            module_values = values[mask]
            row = {
                "module": int(module_id),
                "score_type": score_name,
                "n_edges": int(mask.sum()),
                "n_positive": int((module_values > 0).sum()),
                "n_negative": int((module_values < 0).sum()),
            }
            row.update({key: value for key, value in summarize_finite_values(module_values).items() if key != "n_finite"})
            rows.append(row)
    return pd.DataFrame(rows)


def build_module_score_summary_from_result(result: GrnResult) -> pd.DataFrame:
    """Per-module edge-score distribution from the biological GrnResult structure.

    Inputs example:
        result populated by GrnBuilder.run() or GrnBuilder.score_genes().
    Outputs example:
        DataFrame columns module, score_type, n_edges, n_positive, n_negative,
        mean, median, q05, q95.
    """
    gene_to_module = build_gene_module_lookup(result.modules.members, len(result.data.genes))
    edge_module = gene_to_module[result.edges.rows]
    same_module = (edge_module >= 0) & (edge_module == gene_to_module[result.edges.cols])

    rows = []
    for score_name, values in result.edges.scores.items():
        for module_id in sorted(result.modules.members):
            mask = same_module & (edge_module == int(module_id)) & np.isfinite(values)
            if not mask.any():
                rows.append({
                    "module": int(module_id),
                    "score_type": score_name,
                    "n_edges": 0,
                })
                continue
            module_values = values[mask]
            row = {
                "module": int(module_id),
                "score_type": score_name,
                "n_edges": int(mask.sum()),
                "n_positive": int((module_values > 0).sum()),
                "n_negative": int((module_values < 0).sum()),
            }
            row.update({key: value for key, value in summarize_finite_values(module_values).items() if key != "n_finite"})
            rows.append(row)
    return pd.DataFrame(rows)


def build_edge_stats_table(
    graph: GraphBuildStage,
    data: DataStage,
    network: NetworkBuildStage,
    edge_scores: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """One row per consensus edge with genes, modules, support, and scores.

    Inputs example:
        graph/data/network are build stages; edge_scores maps score names to
        np.ndarray(n_edge).
    Outputs example:
        DataFrame columns edge_index, gene_a, gene_b, module_a, module_b,
        edge_scope, consensus_clr, donor_support, donor_observed, plus scores.
    """
    genes = data.genes
    gene_to_module = build_gene_module_lookup(graph.module_members, len(genes))
    module_a = gene_to_module[graph.edge_rows]
    module_b = gene_to_module[graph.edge_cols]
    edge_scope = np.where((module_a >= 0) & (module_a == module_b), "intra", "inter")
    consensus_weight = np.asarray(graph.consensus_graph[graph.edge_rows, graph.edge_cols]).ravel()

    table = pd.DataFrame({
        "edge_index": np.arange(len(graph.edge_rows), dtype=np.int32),
        "gene_a": genes[graph.edge_rows].astype(str),
        "gene_b": genes[graph.edge_cols].astype(str),
        "gene_a_idx": graph.edge_rows.astype(np.int32),
        "gene_b_idx": graph.edge_cols.astype(np.int32),
        "module_a": module_a.astype(np.int32),
        "module_b": module_b.astype(np.int32),
        "edge_scope": edge_scope,
        "consensus_clr": consensus_weight.astype(np.float32),
        "donor_support": graph.edge_donor_support[graph.edge_rows, graph.edge_cols].astype(np.int16),
        "donor_observed": network.donor_count_by_edge[graph.edge_rows, graph.edge_cols].astype(np.int16),
    })
    for score_name, values in edge_scores.items():
        table[score_name] = values.astype(np.float32)
    return table


def build_edge_stats_table_from_result(result: GrnResult) -> pd.DataFrame:
    """One row per consensus edge from the biological GrnResult structure.

    Inputs example:
        result has data.genes, modules.members, edges endpoints/support/scores,
        and network consensus fields.
    Outputs example:
        DataFrame columns edge_index, gene_a, gene_b, module_a, module_b,
        edge_scope, consensus_clr, donor_support, donor_observed, plus scores.
    """
    genes = result.data.genes
    rows = result.edges.rows
    cols = result.edges.cols
    gene_to_module = build_gene_module_lookup(result.modules.members, len(genes))
    module_a = gene_to_module[rows]
    module_b = gene_to_module[cols]
    edge_scope = np.where((module_a >= 0) & (module_a == module_b), "intra", "inter")
    consensus_weight = np.asarray(result.network.consensus_graph[rows, cols]).ravel()

    table = pd.DataFrame({
        "edge_index": np.arange(len(rows), dtype=np.int32),
        "gene_a": genes[rows].astype(str),
        "gene_b": genes[cols].astype(str),
        "gene_a_idx": rows.astype(np.int32),
        "gene_b_idx": cols.astype(np.int32),
        "module_a": module_a.astype(np.int32),
        "module_b": module_b.astype(np.int32),
        "edge_scope": edge_scope,
        "consensus_clr": consensus_weight.astype(np.float32),
        "donor_support": result.edges.donor_support[rows, cols].astype(np.int16),
        "donor_observed": result.network.donor_count_by_edge[rows, cols].astype(np.int16),
    })
    for score_name, values in result.edges.scores.items():
        table[score_name] = values.astype(np.float32)
    return table


def build_edge_scope_summary_table(edge_stats: pd.DataFrame, score_names: Sequence[str]) -> pd.DataFrame:
    """Intra-module vs. inter-module edge counts and score means.

    Inputs example:
        edge_stats from build_edge_stats_table_from_result(); score_names=["edge_condition_rho"].
    Outputs example:
        DataFrame columns edge_scope, n_edges, <score>_n, <score>_mean, <score>_median.
    """
    score_cols = [col for col in edge_stats.columns if col in score_names]
    rows = []
    for scope, sub in edge_stats.groupby("edge_scope"):
        row = {"edge_scope": scope, "n_edges": int(len(sub))}
        for score_col in score_cols:
            finite = sub[score_col].to_numpy(dtype=float)
            finite = finite[np.isfinite(finite)]
            row[f"{score_col}_n"] = int(len(finite))
            if len(finite):
                row[f"{score_col}_mean"] = float(finite.mean())
                row[f"{score_col}_median"] = float(np.median(finite))
        rows.append(row)
    return pd.DataFrame(rows)


def build_module_pair_summary_table(edge_stats: pd.DataFrame, score_names: Sequence[str]) -> pd.DataFrame:
    """Edge counts and mean scores for each module pair.

    Inputs example:
        edge_stats has module_a/module_b/edge_scope and selected score columns.
    Outputs example:
        DataFrame columns module_a, module_b, edge_scope, n_edges, and <score>_mean.
    """
    score_cols = [col for col in edge_stats.columns if col in score_names]
    rows = []
    group_cols = ["module_a", "module_b", "edge_scope"]
    for keys, sub in edge_stats.groupby(group_cols, dropna=False):
        module_a, module_b, edge_scope = keys
        row = {
            "module_a": int(module_a),
            "module_b": int(module_b),
            "edge_scope": str(edge_scope),
            "n_edges": int(len(sub)),
        }
        for score_col in score_cols:
            finite = sub[score_col].to_numpy(dtype=float)
            finite = finite[np.isfinite(finite)]
            row[f"{score_col}_mean"] = float(finite.mean()) if len(finite) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_gene_summary_table(gene_zdc_ranking: pd.DataFrame) -> pd.DataFrame:
    """Per-score summary of gene-level z_DC rankings.

    Inputs example:
        gene_zdc_ranking from result.genes.zdc_ranking.
    Outputs example:
        DataFrame with one row per score_type and summary columns for z_dc,
        dc_raw, and degree_intra.
    """
    columns = [
        "score_type",
        "n_ranked_genes",
        "n_ranked_modules",
        "n_negative_z_dc",
        "n_positive_z_dc",
        "z_dc_n_finite",
        "z_dc_mean",
        "z_dc_median",
        "z_dc_q05",
        "z_dc_q95",
        "dc_raw_n_finite",
        "dc_raw_mean",
        "dc_raw_median",
        "dc_raw_q05",
        "dc_raw_q95",
        "degree_intra_n_finite",
        "degree_intra_mean",
        "degree_intra_median",
        "degree_intra_q05",
        "degree_intra_q95",
    ]
    if gene_zdc_ranking.empty:
        return pd.DataFrame(columns=columns)

    ranking = gene_zdc_ranking.copy()
    if "score_type" not in ranking.columns:
        ranking["score_type"] = "default"

    rows = []
    for score_type, sub in ranking.groupby("score_type", dropna=False):
        z_dc = sub["z_dc"].to_numpy(dtype=float) if "z_dc" in sub.columns else np.array([], dtype=float)
        row = {
            "score_type": str(score_type),
            "n_ranked_genes": int(len(sub)),
            "n_ranked_modules": int(sub["module"].nunique()) if "module" in sub.columns else 0,
            "n_negative_z_dc": int(np.sum(z_dc < 0)),
            "n_positive_z_dc": int(np.sum(z_dc > 0)),
        }
        for prefix, col in [
            ("z_dc", "z_dc"),
            ("dc_raw", "dc_raw"),
            ("degree_intra", "degree_intra"),
        ]:
            summary = summarize_finite_values(sub[col].to_numpy(dtype=float) if col in sub.columns else [])
            for key, value in summary.items():
                row[f"{prefix}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def build_top_zdc_table(result: GrnResult, top_n: int = 25, zdc_ascending: bool = False) -> pd.DataFrame:
    """Top z_DC genes per score type.

    Inputs example:
        result.genes.zdc_ranking has score_type and z_dc; top_n=25.
    Outputs example:
        DataFrame with up to top_n rows per score_type from zdc_ranking.
    """
    if result.genes.zdc_ranking.empty:
        return result.genes.zdc_ranking.copy()
    return (
        result.genes.zdc_ranking
        .sort_values(["score_type", "z_dc"], ascending=[True, bool(zdc_ascending)])
        .groupby("score_type", group_keys=False)
        .head(top_n)
        .reset_index(drop=True)
    )


__all__ = [
    "build_module_summary_from_parts",
    "build_module_summary_table",
    "build_module_score_summary_table",
    "build_module_score_summary_from_result",
    "build_edge_stats_table",
    "build_edge_stats_table_from_result",
    "build_edge_scope_summary_table",
    "build_module_pair_summary_table",
    "build_gene_summary_table",
    "build_top_zdc_table",
]
