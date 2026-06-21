"""Shared Grn build and analysis code for downstream notebooks."""

from ._builder import GrnBuilder
from ._config import (
    AnalysisConfig,
    BuildConfig,
    DriverTierConfig,
    GraphConfig,
    LeidenConfig,
    ZDCConfig,
)
from ._enrichment import build_tf_panel, load_tf_universes, run_pathway_enrichment
from ._graph_building import build_mknn_plus_graph, compute_recursive_leiden_labels
from ._inputs import compute_grn_donor_network
from ._results import (
    DataResult,
    DataStage,
    EdgeResult,
    EdgeScoreStage,
    GeneResult,
    GeneScoreStage,
    GraphBuildStage,
    GrnResult,
    ModuleResult,
    NetworkBuildStage,
    NetworkResult,
)
from ._saving import (
    load_grn_result,
    save_analysis_tables,
    save_all_tables,
    save_core_tables,
    save_data_tables,
    save_enrichment_tables,
    save_grn_result,
    save_stats_tables,
)
from ._stats import GrnAnalyzer, PermutationScoreFn, adapt_builder_to_permutation_score_fn
from ._summaries import build_gene_summary_table, build_top_zdc_table
from .score_functions import (
    ContrastSpec,
    compute_ols_hc3_contrasts_grouped,
    compute_ols_hc3_grouped,
    compute_presence_codes,
    continuous_condition_score,
    ols_condition_score,
    ols_hc3_perm_score,
    partial_spearman_perm_score,
)

__all__ = [
    # Builder (core pipeline)
    "GrnBuilder",
    # Input adapters
    "compute_grn_donor_network",
    # Analyzer (post-build statistics)
    "GrnAnalyzer",
    # Result containers
    "GrnResult",
    "DataResult",
    "NetworkResult",
    "ModuleResult",
    "EdgeResult",
    "GeneResult",
    # Internal build stages
    "DataStage",
    "NetworkBuildStage",
    "GraphBuildStage",
    "EdgeScoreStage",
    "GeneScoreStage",
    # Config
    "BuildConfig",
    "GraphConfig",
    "LeidenConfig",
    "ZDCConfig",
    "AnalysisConfig",
    "DriverTierConfig",
    # Score functions (use functools.partial to bind keyword args before passing to BuildConfig.edge_score_fn)
    "ContrastSpec",
    "continuous_condition_score",
    "ols_condition_score",
    # Permutation-native score functions for GrnAnalyzer.analyze_network_directionality
    "partial_spearman_perm_score",
    "ols_hc3_perm_score",
    "PermutationScoreFn",
    "adapt_builder_to_permutation_score_fn",
    # Low-level statistical helpers
    "compute_ols_hc3_grouped",
    "compute_ols_hc3_contrasts_grouped",
    "compute_presence_codes",
    # Result-table helpers
    "build_gene_summary_table",
    "build_top_zdc_table",
    # Graph helpers
    "build_mknn_plus_graph",
    "compute_recursive_leiden_labels",
    # Enrichment
    "load_tf_universes",
    "run_pathway_enrichment",
    "build_tf_panel",
    # Saving (granular + all-in-one)
    "save_grn_result",
    "load_grn_result",
    "save_core_tables",
    "save_data_tables",
    "save_stats_tables",
    "save_enrichment_tables",
    "save_analysis_tables",
    "save_all_tables",
]
