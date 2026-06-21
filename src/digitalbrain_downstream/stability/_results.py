"""Data containers for bootstrap network stability.

Holds the public result dataclasses returned by the stability functions, the
internal per-worker partial-result carrier, and the immutable per-run
``BootstrapConfig`` shared by the single- and multi-process drivers. Kept
dependency-free (numpy only) so every other stability module can import it
without cycles.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt


EmbeddingInput = Union[Sequence[np.ndarray], npt.NDArray[np.floating]]


@dataclass
class _PartialBootstrapResult:
    bootstrap_indices: npt.NDArray[np.int64]
    observed_count: npt.NDArray[np.uint32]
    support_count_abs: npt.NDArray[np.uint32]
    weight_sum: npt.NDArray[np.float64]
    weight_sq_sum: npt.NDArray[np.float64]
    gene_present_count: npt.NDArray[np.uint32]
    node_strength_by_bootstrap: npt.NDArray[np.float64]
    hub_count: dict[int, npt.NDArray[np.uint32]]
    reference_batch_spearman: Optional[np.ndarray]
    reference_strong_edge_spearman: Optional[np.ndarray]


@dataclass
class ReferenceStats:
    cosine_similarity_matrix: np.ndarray


@dataclass
class EdgeStats:
    edge_support_rate_abs: np.ndarray
    edge_presence_rate: np.ndarray
    edge_weight_mean: np.ndarray
    edge_weight_std: np.ndarray


@dataclass
class GeneStats:
    gene_presence_rate: np.ndarray
    node_strength_mean: np.ndarray
    node_strength_std: np.ndarray
    node_strength_by_bootstrap: np.ndarray


@dataclass
class GlobalStability:
    reference_batch_spearman: Optional[np.ndarray]
    reference_strong_edge_spearman: Optional[np.ndarray]


@dataclass
class HubStats:
    hub_selection_freq: dict[str, np.ndarray]


@dataclass
class RunMeta:
    n_bootstraps: int
    sample_size: int
    edge_threshold: float
    topk_list: tuple[int, ...]
    strength_abs: bool
    spearman_mode: str
    spearman_chunk_target_bytes: int
    spearman_chunk_size: int
    bootstrap_workers: int
    numba_threads_per_worker: Optional[int]
    reference_strong_edge_threshold: Optional[float]
    gene_col: str
    cell_col: str


@dataclass
class BootstrapResult:
    """Structured result of :func:`compute_bootstrap_network_stability`."""

    genes: np.ndarray
    reference: ReferenceStats
    edge_stats: EdgeStats
    gene_stats: GeneStats
    global_stability: GlobalStability
    hub_stats: HubStats
    meta: RunMeta

    def to_dict(self) -> dict[str, Any]:
        """Return the legacy nested-dict view (convenience for serialization)."""
        return {
            "genes": self.genes,
            "reference": {"cosine_similarity_matrix": self.reference.cosine_similarity_matrix},
            "edge_stats": {
                "edge_support_rate_abs": self.edge_stats.edge_support_rate_abs,
                "edge_presence_rate": self.edge_stats.edge_presence_rate,
                "edge_weight_mean": self.edge_stats.edge_weight_mean,
                "edge_weight_std": self.edge_stats.edge_weight_std,
            },
            "gene_stats": {
                "gene_presence_rate": self.gene_stats.gene_presence_rate,
                "node_strength_mean": self.gene_stats.node_strength_mean,
                "node_strength_std": self.gene_stats.node_strength_std,
                "node_strength_by_bootstrap": self.gene_stats.node_strength_by_bootstrap,
            },
            "global_stability": {
                "reference_batch_spearman": self.global_stability.reference_batch_spearman,
                "reference_strong_edge_spearman": self.global_stability.reference_strong_edge_spearman,
            },
            "hub_stats": {"hub_selection_freq": self.hub_stats.hub_selection_freq},
            "meta": asdict(self.meta),
        }


@dataclass
class BootstrapConfig:
    """Immutable per-run configuration shared by single- and multi-process drivers.

    Replaces the previous ~25-key ``dict[str, Any]`` processing state, giving
    type-checked attribute access in workers instead of stringly-typed lookups.
    """

    meta_rows: list[dict[str, Any]]
    embeddings_list: EmbeddingInput
    cell_to_record_indices: dict[str, list[int]]
    cell_ids: np.ndarray
    gene_col: str
    cell_col: str
    diagonal_value: float
    edge_threshold: float
    topk_values: tuple[int, ...]
    strength_abs: bool
    device: str
    gene_to_index: dict[str, int]
    n_genes: int
    n_edges: int
    should_compute_full_spearman: bool
    should_compute_masked_spearman: bool
    reference_centered: Optional[np.ndarray]
    reference_sum_squares: float
    masked_indices: Optional[np.ndarray]
    masked_ref_centered: Optional[np.ndarray]
    masked_ref_ss: float
    spearman_chunk_size: int
