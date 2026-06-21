"""Core bootstrap network stability: orchestrator and finalization.

Holds the readable top half of the computation — the three standalone
matrix-stability functions, the :func:`compute_bootstrap_network_stability`
orchestrator, and the streaming-statistics finalization. The heavy machinery lives in
sibling modules (``_results``, ``_packed``, ``_spearman_stream``,
``_bootstrap_parallel``); the package ``__init__`` re-exports the public names
from here.
"""

from __future__ import annotations
from typing import Any, Optional, Sequence

import numpy as np
import numpy.typing as npt

from digitalbrain_downstream.utils.spearman import (
    prepare_reference_spearman,
    spearman_against_reference_chunk,
)
from digitalbrain_downstream.utils.similarity import compute_gene_cosine_matrix
from .config import StabilityConfig
from ._bootstrap_parallel import _BootstrapAccumulator, _run_bootstrap_processing
from ._packed import (
    _as_bootstrap_matrix_stack,
    _as_square_float_matrix,
    _mean_std_from_sums,
    _node_strength,
    _packed_upper_size,
    _packed_upper_to_dense_symmetric,
    _to_numpy_array,
    _topk_indices_sorted,
    _validate_topk_list,
)
from ._results import (
    BootstrapConfig,
    BootstrapResult,
    EdgeStats,
    EmbeddingInput,
    GeneStats,
    GlobalStability,
    HubStats,
    ReferenceStats,
    RunMeta,
    _PartialBootstrapResult,
)
from ._spearman_stream import _SpearmanContext, _prepare_spearman_context

# StabilityConfig is the single source of truth for user-facing
# defaults; this mirrors its field default for the public matrix-function
# signature below.
_DEFAULT_TOPK_LIST: tuple[int, ...] = StabilityConfig().topk_list


def _spearman_vs_reference(
    reference_vector: np.ndarray,
    batch_matrix: np.ndarray,
) -> np.ndarray:
    """One-shot tie-aware Spearman of each ``batch_matrix`` row vs the reference."""
    reference_centered, reference_ss = prepare_reference_spearman(reference_vector)
    return spearman_against_reference_chunk(
        reference_centered,
        reference_ss,
        batch_matrix,
    )


def compute_global_network_stability(
    reference_matrix: np.ndarray,
    bootstrap_matrices: Sequence[np.ndarray] | np.ndarray,
) -> np.ndarray:
    """Compute bootstrap-vs-reference Spearman over upper-triangle edge weights."""
    reference = _as_square_float_matrix(reference_matrix, name="reference_matrix")
    bootstrap_stack = _as_bootstrap_matrix_stack(
        bootstrap_matrices,
        n_genes=int(reference.shape[0]),
    )

    row_indices, col_indices = np.triu_indices(reference.shape[0], k=1)
    reference_edges = np.ascontiguousarray(reference[row_indices, col_indices], dtype=np.float64)
    bootstrap_edges = np.ascontiguousarray(
        bootstrap_stack[:, row_indices, col_indices],
        dtype=np.float64,
    )
    return _spearman_vs_reference(reference_edges, bootstrap_edges)


def compute_node_strength_stability(
    reference_matrix: np.ndarray,
    bootstrap_matrices: Sequence[np.ndarray] | np.ndarray,
) -> np.ndarray:
    """Compute bootstrap-vs-reference Spearman over absolute node strengths."""
    reference = _as_square_float_matrix(reference_matrix, name="reference_matrix")
    bootstrap_stack = _as_bootstrap_matrix_stack(
        bootstrap_matrices,
        n_genes=int(reference.shape[0]),
    )

    reference_strength = _node_strength(reference)
    bootstrap_strength = np.ascontiguousarray(
        _node_strength(bootstrap_stack),
        dtype=np.float64,
    )
    return _spearman_vs_reference(reference_strength, bootstrap_strength)


def compute_hub_overlap_stability(
    reference_matrix: np.ndarray,
    bootstrap_matrices: Sequence[np.ndarray] | np.ndarray,
    *,
    topk_list: tuple[int, ...] = _DEFAULT_TOPK_LIST,
) -> dict[str, np.ndarray]:
    """Compute top-K absolute node-strength hub overlap for each bootstrap matrix."""
    reference = _as_square_float_matrix(reference_matrix, name="reference_matrix")
    bootstrap_stack = _as_bootstrap_matrix_stack(
        bootstrap_matrices,
        n_genes=int(reference.shape[0]),
    )
    topk_values = _validate_topk_list(topk_list, int(reference.shape[0]))

    n_genes = int(reference.shape[0])
    reference_strength = _node_strength(reference)
    bootstrap_strength = _node_strength(bootstrap_stack)
    overlap_by_k: dict[str, np.ndarray] = {}
    for k in topk_values:
        reference_hub_mask = np.zeros(n_genes, dtype=bool)
        reference_hub_mask[_topk_indices_sorted(reference_strength, k)] = True
        # Top-k gene indices per bootstrap (membership only; order irrelevant).
        bootstrap_topk = np.argpartition(bootstrap_strength, -k, axis=1)[:, -k:]
        overlap_counts = reference_hub_mask[bootstrap_topk].sum(axis=1)
        overlap_by_k[f"K={k}"] = (overlap_counts / float(k)).astype(np.float32)
    return overlap_by_k


def _build_cell_to_indices(
    meta_rows: Sequence[dict[str, Any]],
    cell_col: str,
) -> dict[str, list[int]]:
    cell_to_record_indices: dict[str, list[int]] = {}
    for index, row in enumerate(meta_rows):
        if cell_col not in row:
            raise KeyError(
                f"meta_rows entries must contain '{cell_col}'",
            )
        cell_name = str(row[cell_col])
        cell_to_record_indices.setdefault(cell_name, []).append(index)
    return cell_to_record_indices


def _prepare_reference_network(
    meta_rows: list[dict[str, Any]],
    embeddings_list: EmbeddingInput,
    *,
    gene_col: str,
    cell_col: str,
    diagonal_value: float,
    tqdm_disable: bool,
    log_disable: bool,
    device: str,
) -> tuple[npt.NDArray[Any], np.ndarray]:
    genes, reference_matrix_raw = compute_gene_cosine_matrix(
        meta_rows,
        embeddings_list,
        gene_col,
        cell_col,
        diagonal_value,
        tqdm_disable=tqdm_disable,
        log_disable=log_disable,
        device=device,
    )
    reference_matrix = np.ascontiguousarray(
        _to_numpy_array(reference_matrix_raw),
        dtype=np.float32,
    )
    return np.asarray(genes), reference_matrix


def _make_bootstrap_sampling_plan(
    cells: Sequence[str],
    *,
    n_bootstraps: int,
    sample_size: int,
    seed: Optional[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sampled_cell_indices = np.ascontiguousarray(
        rng.integers(0, len(cells), size=(n_bootstraps, sample_size), dtype=np.int64),
    )
    cell_ids = np.asarray(cells, dtype=object)
    all_bootstrap_indices = np.arange(n_bootstraps, dtype=np.int64)
    return cell_ids, sampled_cell_indices, all_bootstrap_indices


def _merge_partial_results(
    partial_results: Sequence[_PartialBootstrapResult],
    *,
    accumulator: _BootstrapAccumulator,
    spearman_context: _SpearmanContext,
) -> None:
    for partial in partial_results:
        accumulator.merge_partial(partial)

        partial_bootstrap_indices = partial.bootstrap_indices
        if (
            spearman_context.reference_batch_spearman is not None
            and partial.reference_batch_spearman is not None
        ):
            spearman_context.reference_batch_spearman[partial_bootstrap_indices] = partial.reference_batch_spearman
        if (
            spearman_context.reference_strong_edge_spearman is not None
            and partial.reference_strong_edge_spearman is not None
        ):
            spearman_context.reference_strong_edge_spearman[partial_bootstrap_indices] = partial.reference_strong_edge_spearman


def _finalize_edge_stats(
    accumulator: _BootstrapAccumulator,
    *,
    n_genes: int,
    n_edges: int,
    n_bootstraps: int,
) -> EdgeStats:
    """Per-edge presence/support rates and weight mean/std, as dense matrices."""
    observed_float = accumulator.observed_count.astype(np.float64)

    packed_presence_rate = (observed_float / float(n_bootstraps)).astype(np.float32)

    packed_support_rate_abs = np.zeros(n_edges, dtype=np.float32)
    np.divide(
        accumulator.support_count_abs,
        observed_float,
        out=packed_support_rate_abs,
        where=observed_float > 0.0,
    )

    packed_weight_mean, packed_weight_std = _mean_std_from_sums(
        accumulator.weight_sum,
        accumulator.weight_sq_sum,
        observed_float,
    )

    def _dense(packed: np.ndarray, dtype: np.dtype) -> np.ndarray:
        return _packed_upper_to_dense_symmetric(
            packed, n_genes, diagonal_value=0.0, dtype=dtype,
        )

    return EdgeStats(
        edge_support_rate_abs=_dense(packed_support_rate_abs, np.float32),
        edge_presence_rate=_dense(packed_presence_rate, np.float32),
        edge_weight_mean=_dense(packed_weight_mean, np.float64).astype(np.float32),
        edge_weight_std=_dense(packed_weight_std, np.float64).astype(np.float32),
    )


def _finalize_gene_stats(
    accumulator: _BootstrapAccumulator,
    *,
    n_bootstraps: int,
) -> GeneStats:
    """Per-gene presence rate and node-strength statistics."""
    gene_presence_rate = (
        accumulator.gene_present_count.astype(np.float64) / float(n_bootstraps)
    ).astype(np.float32)
    node_strength_by_bootstrap = np.ascontiguousarray(
        accumulator.node_strength_by_bootstrap,
        dtype=np.float64,
    )
    node_strength_mean = np.mean(node_strength_by_bootstrap, axis=0)
    node_strength_std = np.std(node_strength_by_bootstrap, axis=0, ddof=0)
    return GeneStats(
        gene_presence_rate=gene_presence_rate,
        node_strength_mean=node_strength_mean,
        node_strength_std=node_strength_std,
        node_strength_by_bootstrap=node_strength_by_bootstrap,
    )


def _finalize_hub_stats(
    accumulator: _BootstrapAccumulator,
    *,
    n_bootstraps: int,
) -> HubStats:
    """Per-K hub-selection frequency across bootstraps."""
    return HubStats(
        hub_selection_freq={
            f"K={k}": (counts.astype(np.float64) / float(n_bootstraps)).astype(np.float32)
            for k, counts in accumulator.hub_count.items()
        }
    )


def _build_run_meta(
    *,
    spearman_context: _SpearmanContext,
    n_bootstraps: int,
    sample_size: int,
    edge_threshold: float,
    topk_values: tuple[int, ...],
    strength_abs: bool,
    spearman_chunk_target_bytes: int,
    n_bootstrap_workers: int,
    numba_threads_per_worker: Optional[int],
    reference_strong_edge_threshold: Optional[float],
    gene_col: str,
    cell_col: str,
) -> RunMeta:
    return RunMeta(
        n_bootstraps=int(n_bootstraps),
        sample_size=int(sample_size),
        edge_threshold=float(edge_threshold),
        topk_list=tuple(int(k) for k in topk_values),
        strength_abs=bool(strength_abs),
        spearman_mode=spearman_context.resolved_mode,
        spearman_chunk_target_bytes=int(spearman_chunk_target_bytes),
        spearman_chunk_size=int(spearman_context.spearman_chunk_size),
        bootstrap_workers=int(n_bootstrap_workers),
        numba_threads_per_worker=(
            int(numba_threads_per_worker)
            if numba_threads_per_worker is not None
            else None
        ),
        reference_strong_edge_threshold=(
            float(reference_strong_edge_threshold)
            if reference_strong_edge_threshold is not None
            else None
        ),
        gene_col=gene_col,
        cell_col=cell_col,
    )


def _finalize_bootstrap_result(
    *,
    genes: np.ndarray,
    reference_matrix: np.ndarray,
    accumulator: _BootstrapAccumulator,
    spearman_context: _SpearmanContext,
    n_bootstraps: int,
    sample_size: int,
    edge_threshold: float,
    topk_values: tuple[int, ...],
    strength_abs: bool,
    spearman_chunk_target_bytes: int,
    n_bootstrap_workers: int,
    numba_threads_per_worker: Optional[int],
    reference_strong_edge_threshold: Optional[float],
    gene_col: str,
    cell_col: str,
    diagonal_value: float,
) -> BootstrapResult:
    n_genes = int(genes.size)
    n_edges = _packed_upper_size(n_genes)

    edge_stats = _finalize_edge_stats(
        accumulator, n_genes=n_genes, n_edges=n_edges, n_bootstraps=n_bootstraps,
    )
    gene_stats = _finalize_gene_stats(accumulator, n_bootstraps=n_bootstraps)
    hub_stats = _finalize_hub_stats(accumulator, n_bootstraps=n_bootstraps)

    # Edge-stat matrices already carry a 0.0 diagonal from packing; only the
    # reference matrix needs its diagonal set to the requested value.
    np.fill_diagonal(reference_matrix, diagonal_value)

    return BootstrapResult(
        genes=genes,
        reference=ReferenceStats(cosine_similarity_matrix=reference_matrix),
        edge_stats=edge_stats,
        gene_stats=gene_stats,
        global_stability=GlobalStability(
            reference_batch_spearman=spearman_context.reference_batch_spearman,
            reference_strong_edge_spearman=spearman_context.reference_strong_edge_spearman,
        ),
        hub_stats=hub_stats,
        meta=_build_run_meta(
            spearman_context=spearman_context,
            n_bootstraps=n_bootstraps,
            sample_size=sample_size,
            edge_threshold=edge_threshold,
            topk_values=topk_values,
            strength_abs=strength_abs,
            spearman_chunk_target_bytes=spearman_chunk_target_bytes,
            n_bootstrap_workers=n_bootstrap_workers,
            numba_threads_per_worker=numba_threads_per_worker,
            reference_strong_edge_threshold=reference_strong_edge_threshold,
            gene_col=gene_col,
            cell_col=cell_col,
        ),
    )


def _validate_bootstrap_inputs(
    meta_rows: Sequence[dict[str, Any]],
    embeddings_list: EmbeddingInput,
    *,
    n_bootstraps: int,
    edge_threshold: float,
    spearman_chunk_target_bytes: int,
    bootstrap_workers: int,
    numba_threads_per_worker: Optional[int],
    reference_strong_edge_threshold: Optional[float],
) -> tuple[int, int, int, Optional[int]]:
    if len(meta_rows) != len(embeddings_list):
        raise ValueError("meta_rows and embeddings_list must have the same length.")
    if len(meta_rows) == 0:
        raise ValueError("meta_rows and embeddings_list must not be empty.")
    if n_bootstraps <= 0:
        raise ValueError("n_bootstraps must be positive.")
    if edge_threshold < 0:
        raise ValueError("edge_threshold must be non-negative.")
    if int(spearman_chunk_target_bytes) <= 0:
        raise ValueError("spearman_chunk_target_bytes must be positive.")
    if int(bootstrap_workers) <= 0:
        raise ValueError("bootstrap_workers must be positive.")
    if numba_threads_per_worker is not None and int(numba_threads_per_worker) <= 0:
        raise ValueError("numba_threads_per_worker must be positive.")
    if reference_strong_edge_threshold is not None and reference_strong_edge_threshold < 0:
        raise ValueError("reference_strong_edge_threshold must be non-negative.")

    normalized_n_bootstraps = int(n_bootstraps)
    normalized_spearman_chunk_target_bytes = int(spearman_chunk_target_bytes)
    normalized_bootstrap_workers = int(bootstrap_workers)
    normalized_numba_threads_per_worker = (
        int(numba_threads_per_worker)
        if numba_threads_per_worker is not None
        else None
    )
    return (
        normalized_n_bootstraps,
        normalized_spearman_chunk_target_bytes,
        normalized_bootstrap_workers,
        normalized_numba_threads_per_worker,
    )


def _build_bootstrap_config(
    *,
    meta_rows: list[dict[str, Any]],
    embeddings_list: EmbeddingInput,
    cell_to_record_indices: dict[str, list[int]],
    cell_ids: np.ndarray,
    gene_col: str,
    cell_col: str,
    diagonal_value: float,
    edge_threshold: float,
    topk_values: tuple[int, ...],
    strength_abs: bool,
    device: str,
    gene_to_index: dict[str, int],
    n_genes: int,
    n_edges: int,
    spearman_context: _SpearmanContext,
) -> BootstrapConfig:
    return BootstrapConfig(
        meta_rows=meta_rows,
        embeddings_list=embeddings_list,
        cell_to_record_indices=cell_to_record_indices,
        cell_ids=cell_ids,
        gene_col=gene_col,
        cell_col=cell_col,
        diagonal_value=diagonal_value,
        edge_threshold=edge_threshold,
        topk_values=topk_values,
        strength_abs=strength_abs,
        device=device,
        gene_to_index=gene_to_index,
        n_genes=n_genes,
        n_edges=n_edges,
        should_compute_full_spearman=spearman_context.should_compute_full_spearman,
        should_compute_masked_spearman=spearman_context.should_compute_masked_spearman,
        reference_centered=spearman_context.reference_centered,
        reference_sum_squares=spearman_context.reference_sum_squares,
        masked_indices=spearman_context.masked_indices,
        masked_ref_centered=spearman_context.masked_ref_centered,
        masked_ref_ss=spearman_context.masked_ref_ss,
        spearman_chunk_size=spearman_context.spearman_chunk_size,
    )


def compute_bootstrap_network_stability(
    meta_rows: list[dict[str, Any]],
    embeddings_list: EmbeddingInput,
    *,
    n_bootstraps: Optional[int] = None,
    sample_size: Optional[int] = None,
    seed: Optional[int] = None,
    gene_col: Optional[str] = None,
    cell_col: Optional[str] = None,
    diagonal_value: Optional[float] = None,
    edge_threshold: Optional[float] = None,
    topk_list: Optional[tuple[int, ...]] = None,
    strength_abs: Optional[bool] = None,
    spearman_mode: Optional[str] = None,
    spearman_chunk_target_bytes: Optional[int] = None,
    reference_strong_edge_threshold: Optional[float] = None,
    tqdm_disable: Optional[bool] = None,
    log_disable: Optional[bool] = None,
    device: Optional[str] = None,
    bootstrap_workers: Optional[int] = None,
    numba_threads_per_worker: Optional[int] = None,
    config: Optional[StabilityConfig] = None,
) -> BootstrapResult:
    """
    Compute a bootstrap network summary without storing all bootstrap matrices.

    Parameters
    ----------
    spearman_mode:
        Single control for the bootstrap-vs-reference Spearman outputs. One of
        ``"none"``, ``"full"``, ``"masked"``, or ``"full+masked"``:

        * ``"full"`` (default) — full-edge global stability Spearman.
        * ``"masked"`` — only over reference strong edges (requires
          ``reference_strong_edge_threshold``).
        * ``"full+masked"`` — both.
        * ``"none"`` — skip the (expensive) Spearman metrics entirely.
    spearman_chunk_target_bytes:
        Approximate memory budget, in bytes, for chunked Spearman buffers.
        Larger values allow more bootstrap vectors per flush, which can help
        numba's row-wise CPU parallelism at the cost of higher peak memory use.
    reference_strong_edge_threshold:
        Absolute-weight threshold defining the fixed reference-edge mask for the
        masked Spearman. Required when ``spearman_mode`` includes ``"masked"``.
    device:
        Torch device for the cosine-similarity backend. Defaults to ``"cuda"``.
        The backend does **not** raise on CUDA-less machines: it silently falls
        back to CPU (``torch.device(device if torch.cuda.is_available() else
        "cpu")``). Pass ``"cpu"`` explicitly to make that intent visible rather
        than relying on the silent downgrade.
    bootstrap_workers:
        Number of bootstrap worker processes to use. Values greater than 1
        enable an experimental spawn-based multiprocessing path that keeps all
        workers on the same requested device.
    numba_threads_per_worker:
        Optional fixed numba thread count to apply inside each worker. When
        provided, the same setting is also applied to the single-process path.
    config:
        Optional :class:`StabilityConfig` supplying defaults for every tuning
        parameter above. Any keyword passed explicitly overrides the matching
        config field; an omitted keyword (``None``) falls back to the config.
        Defaults to ``StabilityConfig()`` when not provided.
    """
    config = config or StabilityConfig()
    n_bootstraps = config.n_bootstraps if n_bootstraps is None else n_bootstraps
    sample_size = config.sample_size if sample_size is None else sample_size
    seed = config.seed if seed is None else seed
    gene_col = config.gene_col if gene_col is None else gene_col
    cell_col = config.cell_col if cell_col is None else cell_col
    diagonal_value = config.diagonal_value if diagonal_value is None else diagonal_value
    edge_threshold = config.edge_threshold if edge_threshold is None else edge_threshold
    topk_list = config.topk_list if topk_list is None else topk_list
    strength_abs = config.strength_abs if strength_abs is None else strength_abs
    spearman_mode = config.spearman_mode if spearman_mode is None else spearman_mode
    spearman_chunk_target_bytes = (
        config.spearman_chunk_target_bytes
        if spearman_chunk_target_bytes is None
        else spearman_chunk_target_bytes
    )
    reference_strong_edge_threshold = (
        config.reference_strong_edge_threshold
        if reference_strong_edge_threshold is None
        else reference_strong_edge_threshold
    )
    tqdm_disable = config.tqdm_disable if tqdm_disable is None else tqdm_disable
    log_disable = config.log_disable if log_disable is None else log_disable
    device = config.device if device is None else device
    bootstrap_workers = (
        config.bootstrap_workers if bootstrap_workers is None else bootstrap_workers
    )
    numba_threads_per_worker = (
        config.numba_threads_per_worker
        if numba_threads_per_worker is None
        else numba_threads_per_worker
    )

    (
        n_bootstraps,
        spearman_chunk_target_bytes,
        bootstrap_workers,
        numba_threads_per_worker,
    ) = _validate_bootstrap_inputs(
        meta_rows,
        embeddings_list,
        n_bootstraps=n_bootstraps,
        edge_threshold=edge_threshold,
        spearman_chunk_target_bytes=spearman_chunk_target_bytes,
        bootstrap_workers=bootstrap_workers,
        numba_threads_per_worker=numba_threads_per_worker,
        reference_strong_edge_threshold=reference_strong_edge_threshold,
    )

    cell_to_record_indices = _build_cell_to_indices(meta_rows, cell_col)
    cells = list(cell_to_record_indices.keys())
    n_cells = len(cells)
    if n_cells == 0:
        raise ValueError("No cells found in meta_rows.")

    if sample_size is None:
        sample_size = n_cells
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    n_bootstrap_workers = min(bootstrap_workers, n_bootstraps)

    genes, reference_matrix = _prepare_reference_network(
        meta_rows,
        embeddings_list,
        gene_col=gene_col,
        cell_col=cell_col,
        diagonal_value=diagonal_value,
        tqdm_disable=tqdm_disable,
        log_disable=log_disable,
        device=device,
    )

    n_genes = int(genes.size)
    n_edges = _packed_upper_size(n_genes)
    topk_values = _validate_topk_list(topk_list, n_genes)
    gene_to_index = {str(gene): index for index, gene in enumerate(genes.tolist())}
    spearman_context = _prepare_spearman_context(
        reference_matrix,
        n_bootstraps=n_bootstraps,
        n_edges=n_edges,
        spearman_mode=spearman_mode,
        spearman_chunk_target_bytes=spearman_chunk_target_bytes,
        reference_strong_edge_threshold=reference_strong_edge_threshold,
    )

    accumulator = _BootstrapAccumulator(
        n_edges=n_edges,
        n_genes=n_genes,
        n_bootstraps=n_bootstraps,
        topk_values=topk_values,
    )

    cell_ids, sampled_cell_indices, all_bootstrap_indices = (
        _make_bootstrap_sampling_plan(
            cells,
            n_bootstraps=n_bootstraps,
            sample_size=sample_size,
            seed=seed,
        )
    )

    processing_config = _build_bootstrap_config(
        meta_rows=meta_rows,
        embeddings_list=embeddings_list,
        cell_to_record_indices=cell_to_record_indices,
        cell_ids=cell_ids,
        gene_col=gene_col,
        cell_col=cell_col,
        diagonal_value=diagonal_value,
        edge_threshold=edge_threshold,
        topk_values=topk_values,
        strength_abs=strength_abs,
        device=device,
        gene_to_index=gene_to_index,
        n_genes=n_genes,
        n_edges=n_edges,
        spearman_context=spearman_context,
    )

    partial_results = _run_bootstrap_processing(
        n_bootstraps=n_bootstraps,
        all_bootstrap_indices=all_bootstrap_indices,
        sampled_cell_indices=sampled_cell_indices,
        processing_config=processing_config,
        n_bootstrap_workers=n_bootstrap_workers,
        numba_threads_per_worker=numba_threads_per_worker,
        tqdm_disable=tqdm_disable,
    )
    _merge_partial_results(
        partial_results,
        accumulator=accumulator,
        spearman_context=spearman_context,
    )

    return _finalize_bootstrap_result(
        genes=genes,
        reference_matrix=reference_matrix,
        accumulator=accumulator,
        spearman_context=spearman_context,
        n_bootstraps=n_bootstraps,
        sample_size=sample_size,
        edge_threshold=edge_threshold,
        topk_values=topk_values,
        strength_abs=strength_abs,
        spearman_chunk_target_bytes=spearman_chunk_target_bytes,
        n_bootstrap_workers=n_bootstrap_workers,
        numba_threads_per_worker=numba_threads_per_worker,
        reference_strong_edge_threshold=reference_strong_edge_threshold,
        gene_col=gene_col,
        cell_col=cell_col,
        diagonal_value=diagonal_value,
    )
