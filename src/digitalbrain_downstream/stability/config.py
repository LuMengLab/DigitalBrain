"""Configuration for bootstrap network stability analyses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StabilityConfig:
    # Shared with SimilarityConfig (the reference network is built via the same
    # cosine backend, so these must stay name/default compatible).
    gene_col: str = "gene_symbol"
    cell_col: str = "cell_obs_name"
    diagonal_value: float = 0.0
    tqdm_disable: bool = False
    log_disable: bool = False
    device: str = "cuda"
    # Bootstrap run parameters.
    n_bootstraps: int = 100
    sample_size: int | None = None
    seed: int | None = None
    # Network / statistics tuning.
    edge_threshold: float = 0.1
    topk_list: tuple[int, ...] = (20, 50, 100, 200)
    strength_abs: bool = True
    spearman_mode: str = "full"
    spearman_chunk_target_bytes: int = 8 * 1024 * 1024 * 1024
    reference_strong_edge_threshold: float | None = None
    # Execution / parallelism.
    bootstrap_workers: int = 1
    numba_threads_per_worker: int | None = None


__all__ = ["StabilityConfig"]
