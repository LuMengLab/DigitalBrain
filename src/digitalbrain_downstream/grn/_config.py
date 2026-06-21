"""Config objects for donor-level Grn analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence


@dataclass
class GraphConfig:
    k: int = 20
    extra_union_edges_per_node: int = 1
    max_edges_per_node_after_pruning: int | None = 15
    min_weight: float = 0.0
    add_min_weight: float = 0.0
    min_support: int = 2


@dataclass
class LeidenConfig:
    base_res: float = 1.0
    seed: int = 42
    max_depth: int = 2
    min_size_to_split: int = 300
    max_module_fraction: float = 0.05
    min_submodule_size: int = 40
    resolution_multiplier: float = 1.25
    min_split_modularity: float = 0.20
    min_submodules: int = 2
    min_module_size: int = 20


@dataclass
class ZDCConfig:
    n_permutations: int = 500
    min_module_tested_intra_edges: int = 3
    min_gene_intra_edges: int = 3
    seed: int = 42


@dataclass
class DriverTierConfig:
    tier1_z_dc_quantile: float | None = None
    default_tier1_z_dc_quantile: float = 0.10
    global_z_dc_quantile: float = 0.05
    module_edge_score_fdr_threshold: float = 0.05
    driver_tier_context_query: str | None = None


@dataclass
class AnalysisConfig:
    """Parameters for the post-build `analyze_*` methods.

    Distinct from BuildConfig so notebooks can keep one shared build config
    and swap statistical analysis parameters per run.
    """
    condition_col: str | None = None
    group_col: str | None = None
    
    # Donor-shuffle null for network-level directionality in edge weights.
    permutation_score_fn: Callable | None = None
    permutation_metric_name: str = "edge_condition_score"
    network_directionality_n_permutations: int = 1000
    network_directionality_n_workers: int | None = None
    network_directionality_seed: int = 42
    
    # Edge-label permutation for per-module mean edge score.
    module_score_n_permutations: int = 1000
    module_score_seed: int = 42
    module_score_min_intra_edges: int = 5
    
    # Donor-level module connectivity score.
    module_connectivity_min_present_genes: int = 5
    module_connectivity_min_valid_donors: int | None = None
    
    # Per-gene mean score among consensus-neighbor edges.
    gene_neighbor_min_neighbors: int = 3
    gene_neighbor_min_tested_edges: int = 3
    
    # Gene driver-tier assignment thresholds and context.
    gene_driver_tier: DriverTierConfig = field(default_factory=DriverTierConfig)


@dataclass
class BuildConfig:
    """Parameters owned by GrnBuilder's build/QC pipeline."""

    # --- data prep ---
    min_cells: int = 50
    min_cells_by_group: Mapping[str, int] = field(default_factory=dict)
    gene_min_donors: int = 5
    donor_col: str = "donor_ID"
    qc_group_col: str | None = None
    cell_count_col: str = "cell_count"

    # --- build (graph -> modules -> edge scores -> gene z_DC) ---
    graph: GraphConfig = field(default_factory=GraphConfig)
    leiden: LeidenConfig = field(default_factory=LeidenConfig)
    zdc: ZDCConfig = field(default_factory=ZDCConfig)
    edge_score_fn: Callable | None = None
    
    # --- runtime ---
    show_progress: bool = True
    verbose: bool = False

__all__ = [
    "GraphConfig",
    "LeidenConfig",
    "ZDCConfig",
    "DriverTierConfig",
    "AnalysisConfig",
    "BuildConfig"
]
