"""Internal build stages and external Grn result containers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class DataResult:
    donor_qc: pd.DataFrame
    filtered_donor_networks: dict[str, dict]
    genes: np.ndarray
    gene_to_index: dict[str, int]
    donor_info: pd.DataFrame
    aligned_networks: np.ndarray
    gene_present: np.ndarray

    @property
    def donor_ids(self) -> list[str]:
        return self.donor_info["donor"].tolist()

    @property
    def donor_cell_count(self) -> np.ndarray:
        return self.donor_info["cell_count"].to_numpy(dtype=np.float64)


@dataclass
class DataStage(DataResult):
    """Internal prepare_data output; external GrnResult uses DataResult."""


@dataclass
class NetworkBuildStage:
    clr_networks: np.ndarray
    consensus_clr: np.ndarray
    donor_count_by_edge: np.ndarray


@dataclass
class GraphBuildStage:
    donor_graphs: list[sp.csr_matrix]
    donor_network_stats: pd.DataFrame
    edge_donor_support: np.ndarray
    consensus_graph: sp.csr_matrix
    module_labels: np.ndarray
    module_members: dict[int, np.ndarray]
    edge_rows: np.ndarray
    edge_cols: np.ndarray
    edge_present: np.ndarray
    edge_weights: np.ndarray


@dataclass
class EdgeScoreStage:
    edge_scores: dict[str, np.ndarray]


@dataclass
class GeneScoreStage:
    zdc_ranking: pd.DataFrame


@dataclass
class NetworkResult:
    clr_networks: np.ndarray
    consensus_clr: np.ndarray
    donor_count_by_edge: np.ndarray
    donor_graphs: list[sp.csr_matrix]
    donor_network_stats: pd.DataFrame
    consensus_graph: sp.csr_matrix


@dataclass
class ModuleResult:
    labels: np.ndarray
    members: dict[int, np.ndarray]


@dataclass
class EdgeResult:
    rows: np.ndarray
    cols: np.ndarray
    weights: np.ndarray
    present: np.ndarray
    donor_support: np.ndarray
    scores: dict[str, np.ndarray]


@dataclass
class GeneResult:
    zdc_ranking: pd.DataFrame
    pathway_enrichment: pd.DataFrame | None = None
    enrichment_failures: pd.DataFrame | None = None
    tf_panel: pd.DataFrame | None = None


@dataclass
class GrnResult:
    data: DataResult
    network: NetworkResult
    modules: ModuleResult
    edges: EdgeResult
    genes: GeneResult


__all__ = [
    "DataResult",
    "NetworkResult",
    "ModuleResult",
    "EdgeResult",
    "GeneResult",
    "GrnResult",
    "DataStage",
    "NetworkBuildStage",
    "GraphBuildStage",
    "EdgeScoreStage",
    "GeneScoreStage",
]
