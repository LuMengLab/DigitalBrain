"""CSV output helpers for Grn results."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
import scipy.sparse as sp

from ._results import GrnResult
from ._summaries import (
    build_edge_stats_table_from_result,
    build_edge_scope_summary_table,
    build_gene_summary_table,
    build_module_summary_from_parts,
    build_module_pair_summary_table,
    build_module_score_summary_from_result,
    build_top_zdc_table,
)
from ._utils import summarize_finite_values, write_csv_tables


DEFAULT_RESULT_CHECKPOINT = "grn_result.pkl"


def _resolve_result_checkpoint_path(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix:
        return path
    return path / DEFAULT_RESULT_CHECKPOINT


def save_grn_result(result: GrnResult, path: str | Path) -> str:
    """Pickle a full GrnResult checkpoint for Python-side reloads.

    Inputs example:
        result from GrnBuilder.run(); path="/tmp/run1" or "/tmp/run1/grn_result.pkl".
    Outputs example:
        string path to the written pickle checkpoint.
    """
    checkpoint_path = _resolve_result_checkpoint_path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return str(checkpoint_path)


def load_grn_result(path: str | Path) -> GrnResult:
    """Load a full GrnResult checkpoint saved by save_grn_result.

    Inputs example:
        path="/tmp/run1" or "/tmp/run1/grn_result.pkl".
    Outputs example:
        GrnResult with data, network, modules, edges, and genes restored.
    """
    checkpoint_path = _resolve_result_checkpoint_path(path)
    with checkpoint_path.open("rb") as handle:
        result = pickle.load(handle)
    if not isinstance(result, GrnResult):
        raise TypeError(f"Expected a GrnResult checkpoint, got {type(result).__name__}.")
    return result


def _build_run_summary_table(result: GrnResult) -> pd.DataFrame:
    """Build a one-row run summary table.

    Inputs example:
        result has populated data, network, modules, edges, and genes stages.
    Outputs example:
        DataFrame columns n_donors, n_genes, n_consensus_edges, n_modules,
        n_zdc_rows, score_types.
    """
    return pd.DataFrame([{
        "n_donors": len(result.data.donor_ids),
        "n_genes": len(result.data.genes),
        "n_consensus_edges": int(sp.triu(result.network.consensus_graph, k=1).nnz),
        "n_modules": len(result.modules.members),
        "n_zdc_rows": len(result.genes.zdc_ranking),
        "score_types": ";".join(result.edges.scores),
    }])


def _build_module_members_table(result: GrnResult) -> pd.DataFrame:
    """Build a long table of module membership by gene.

    Inputs example:
        result.modules.members={0: np.array([1, 5])}, result.data.genes has names.
    Outputs example:
        DataFrame columns module, gene_index, gene.
    """
    rows = []
    for module_id, members in sorted(result.modules.members.items()):
        for gene_index in members:
            rows.append({
                "module": int(module_id),
                "gene_index": int(gene_index),
                "gene": str(result.data.genes[gene_index]),
            })
    return pd.DataFrame(rows)


def _build_edge_score_summary_table(result: GrnResult) -> pd.DataFrame:
    """Summarize each edge score array with finite-value statistics.

    Inputs example:
        result.edges.scores={"edge_condition_rho": np.ndarray(n_edge)}.
    Outputs example:
        DataFrame columns score_type, n_finite, mean, median, q05, q95.
    """
    rows = []
    for score_name, values in result.edges.scores.items():
        row = {"score_type": score_name}
        row.update(summarize_finite_values(values))
        rows.append(row)
    return pd.DataFrame(rows)


def save_core_tables(result: GrnResult, output_dir: str | Path, *, zdc_ascending: bool = False) -> dict[str, str]:
    """Save compact run, module, and top-gene summary CSVs.

    Inputs example:
        result from GrnBuilder.run(); output_dir="/tmp/grn_out".
    Outputs example:
        {"run_summary": ".../core/phase/run_summary.csv", ...}.
    """
    return write_csv_tables(
        Path(output_dir) / "core",
        {
            "run_summary": ("phase/run_summary.csv", _build_run_summary_table(result)),
            "module_summary": (
                "module/module_summary.csv",
                build_module_summary_from_parts(result.network.consensus_graph, result.modules.members),
            ),
            "gene_summary": ("gene/gene_summary.csv", build_gene_summary_table(result.genes.zdc_ranking)),
            "top_zdc": ("gene/top_zdc_genes.csv", build_top_zdc_table(result, zdc_ascending=zdc_ascending)),
        },
    )


def save_data_tables(result: GrnResult, output_dir: str | Path) -> dict[str, str]:
    """Save core data-level CSVs for genes, modules, and edges.

    Inputs example:
        result has zdc_ranking, module members, and edge score arrays.
    Outputs example:
        {"gene_zdc_ranking": ".../data/gene/gene_zdc_ranking.csv", ...}.
    """
    return write_csv_tables(
        Path(output_dir) / "data",
        {
            "gene_zdc_ranking": ("gene/gene_zdc_ranking.csv", result.genes.zdc_ranking),
            "module_members": ("module/module_members.csv", _build_module_members_table(result)),
            "edge_stats": ("edge/edge_stats.csv", build_edge_stats_table_from_result(result)),
        },
    )


def save_stats_tables(result: GrnResult, output_dir: str | Path) -> dict[str, str]:
    """Save donor, edge, and module summary statistic CSVs.

    Inputs example:
        result has donor_qc, donor_network_stats, edges.scores, and modules.
    Outputs example:
        {"donor_qc": ".../stats/phase/donor_qc.csv", ...}.
    """
    edge_stats = build_edge_stats_table_from_result(result)
    score_names = list(result.edges.scores)
    return write_csv_tables(
        Path(output_dir) / "stats",
        {
            "donor_qc": ("phase/donor_qc.csv", result.data.donor_qc),
            "donor_network_stats": ("edge/donor_network_stats.csv", result.network.donor_network_stats),
            "edge_score_summary": ("edge/edge_score_summary.csv", _build_edge_score_summary_table(result)),
            "edge_scope_summary": ("edge/edge_scope_summary.csv", build_edge_scope_summary_table(edge_stats, score_names)),
            "module_pair_summary": ("edge/module_pair_summary.csv", build_module_pair_summary_table(edge_stats, score_names)),
            "module_score_summary": ("module/module_score_summary.csv", build_module_score_summary_from_result(result)),
        },
    )


def save_enrichment_tables(result: GrnResult, output_dir: str | Path) -> dict[str, str]:
    """Save optional enrichment and TF panel CSVs if present on result.genes.

    Inputs example:
        result.genes.pathway_enrichment and/or result.genes.tf_panel are DataFrames.
    Outputs example:
        dict of written enrich table names to CSV paths; empty if nothing is present.
    """
    specs = {}
    if result.genes.pathway_enrichment is not None:
        specs["pathway_enrichment"] = ("gene/pathway_enrichment.csv", result.genes.pathway_enrichment)
    if result.genes.enrichment_failures is not None and len(result.genes.enrichment_failures):
        specs["enrichment_failures"] = ("gene/enrichment_failures.csv", result.genes.enrichment_failures)
    if result.genes.tf_panel is not None:
        specs["tf_panel"] = ("gene/tf_panel.csv", result.genes.tf_panel)
    return write_csv_tables(Path(output_dir) / "enrich", specs)


def save_analysis_tables(analysis: object, output_dir: str | Path) -> dict[str, str]:
    """Save standard GrnAnalyzer output tables when they are present.

    Inputs example:
        analysis can be GrnAnalyzer or analyzer.analysis.
    Outputs example:
        {"module_edge_score_deviation": ".../analysis/module/module_edge_score_deviation.csv"}.
    """
    analysis_result = getattr(analysis, "analysis", analysis)
    specs = {}
    for group_name, tables in [
        ("network", {"network_directionality": "network/network_directionality.csv"}),
        (
            "modules",
            {
                "module_edge_score_deviation": "module/module_edge_score_deviation.csv",
                "module_connectivity_score": "module/module_connectivity_score.csv",
            },
        ),
        ("edges", {"pathway_edge_score": "edge/pathway_edge_score.csv"}),
        (
            "genes",
            {
                "neighbor_edge_score": "gene/neighbor_edge_score.csv",
                "driver_tier": "gene/driver_tier.csv",
            },
        ),
    ]:
        group = getattr(analysis_result, group_name, None)
        if group is None:
            continue
        for field_name, relative_path in tables.items():
            table = getattr(group, field_name, None)
            if table is not None:
                specs[field_name] = (relative_path, table)
    return write_csv_tables(Path(output_dir) / "analysis", specs)


def save_all_tables(
    result: GrnResult,
    output_dir: str | Path,
    *,
    analysis: object | None = None,
    zdc_ascending: bool = False,
) -> dict[str, str]:
    """Save all standard Grn output tables under output_dir.

    Inputs example:
        result from GrnBuilder.run(); optional analysis from GrnAnalyzer.
    Outputs example:
        merged dict of table names to written CSV paths from core/data/stats/enrich/analysis saves.
    """
    paths = {}
    paths.update(save_core_tables(result, output_dir, zdc_ascending=zdc_ascending))
    paths.update(save_data_tables(result, output_dir))
    paths.update(save_stats_tables(result, output_dir))
    paths.update(save_enrichment_tables(result, output_dir))
    if analysis is not None:
        paths.update(save_analysis_tables(analysis, output_dir))
    return paths


__all__ = [
    "save_grn_result",
    "load_grn_result",
    "save_core_tables",
    "save_data_tables",
    "save_stats_tables",
    "save_enrichment_tables",
    "save_analysis_tables",
    "save_all_tables",
]
