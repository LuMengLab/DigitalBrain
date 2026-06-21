"""Bootstrap execution: per-chunk compute and the multiprocessing driver.

Owns everything that runs *inside* the bootstrap loop — sample materialization,
the streaming :class:`_BootstrapAccumulator`, the pure per-chunk compute
(:func:`_process_bootstrap_chunk`), and the spawn-based ``ProcessPoolExecutor``
driver with its progress-queue plumbing. The core driver hands it a
:class:`BootstrapConfig` and gets back ``_PartialBootstrapResult`` objects.
"""

from __future__ import annotations
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import defaultdict
import multiprocessing as mp
from queue import Empty
from typing import Any, Callable, Optional, Sequence

import numpy as np
import numpy.typing as npt
from tqdm.auto import tqdm

from digitalbrain_downstream.utils.similarity import compute_gene_cosine_matrix
from ._packed import (
    _local_matrix_to_packed_edges,
    _map_genes_to_reference_indices,
    _node_strength,
    _to_numpy_array,
    _topk_indices_sorted,
)
from ._results import BootstrapConfig, EmbeddingInput, _PartialBootstrapResult
from ._spearman_stream import _SpearmanChunkCollector


# Driver-only knobs for the multiprocessing progress display.
_PROGRESS_POLL_TIMEOUT_SECONDS = 0.1
_BOOTSTRAP_TQDM_POSITION = 2
_BOOTSTRAP_PARALLEL_STATE: Optional["BootstrapConfig"] = None
_BOOTSTRAP_PROGRESS_QUEUE: Optional[Any] = None


def _materialize_bootstrap_sample(
    meta_rows: Sequence[dict[str, Any]],
    embeddings_list: EmbeddingInput,
    cell_to_record_indices: dict[str, list[int]],
    sampled_cells: np.ndarray,
    cell_col: str,
) -> tuple[list[dict[str, Any]], EmbeddingInput]:
    occurrence_count: dict[str, int] = defaultdict(int)
    bootstrap_meta: list[dict[str, Any]] = []
    bootstrap_record_indices: list[int] = []

    for cell_name in sampled_cells.tolist():
        occurrence = occurrence_count[cell_name]
        occurrence_count[cell_name] += 1
        bootstrap_cell_name = cell_name if occurrence == 0 else f"{cell_name}_dup{occurrence}"

        for record_idx in cell_to_record_indices[cell_name]:
            meta_row_copy = dict(meta_rows[record_idx])
            meta_row_copy[cell_col] = bootstrap_cell_name
            bootstrap_meta.append(meta_row_copy)
            bootstrap_record_indices.append(record_idx)

    if isinstance(embeddings_list, np.ndarray):
        if embeddings_list.ndim != 2:
            raise ValueError(
                "When `embeddings_list` is a numpy array, it must have shape (n_records, embedding_dim).",
            )
        bootstrap_embeddings: EmbeddingInput = embeddings_list[bootstrap_record_indices]
    else:
        bootstrap_embeddings = [
            np.asarray(embeddings_list[record_idx])
            for record_idx in bootstrap_record_indices
        ]
    return bootstrap_meta, bootstrap_embeddings


class _BootstrapAccumulator:
    def __init__(
        self,
        *,
        n_edges: int,
        n_genes: int,
        n_bootstraps: int,
        topk_values: tuple[int, ...],
    ) -> None:
        self.n_genes = n_genes
        self.topk_values = topk_values
        self.observed_count = np.zeros(n_edges, dtype=np.uint32)
        self.support_count_abs = np.zeros(n_edges, dtype=np.uint32)
        self.weight_sum = np.zeros(n_edges, dtype=np.float64)
        self.weight_sq_sum = np.zeros(n_edges, dtype=np.float64)
        self.gene_present_count = np.zeros(n_genes, dtype=np.uint32)
        self.node_strength_by_bootstrap = np.zeros(
            (n_bootstraps, n_genes),
            dtype=np.float64,
        )
        self.hub_count = {
            k: np.zeros(n_genes, dtype=np.uint32)
            for k in topk_values
        }

    def add_network(
        self,
        *,
        present_indices: npt.NDArray[np.int64],
        packed_edge_ids: npt.NDArray[np.int64],
        edge_values: npt.NDArray[np.float64],
        batch_matrix: np.ndarray,
        edge_threshold: float,
        strength_abs: bool,
        bootstrap_position: int,
    ) -> None:
        if present_indices.size == 0:
            return

        self.gene_present_count[present_indices] += 1
        if packed_edge_ids.size > 0:
            self.observed_count[packed_edge_ids] += 1
            self.support_count_abs[packed_edge_ids] += (
                np.abs(edge_values) >= edge_threshold
            ).astype(np.uint32)
            self.weight_sum[packed_edge_ids] += edge_values
            self.weight_sq_sum[packed_edge_ids] += edge_values * edge_values

        node_strength = _node_strength(batch_matrix, absolute=strength_abs)
        self.node_strength_by_bootstrap[bootstrap_position, present_indices] = node_strength

        if self.topk_values:
            eligible_strength = np.full(self.n_genes, -np.inf, dtype=np.float64)
            eligible_strength[present_indices] = node_strength
            for k in self.topk_values:
                effective_k = min(k, present_indices.size)
                if effective_k == 0:
                    continue
                hub_idx = _topk_indices_sorted(eligible_strength, effective_k)
                self.hub_count[k][hub_idx] += 1

    def merge_partial(self, partial: _PartialBootstrapResult) -> None:
        self.observed_count += partial.observed_count
        self.support_count_abs += partial.support_count_abs
        self.weight_sum += partial.weight_sum
        self.weight_sq_sum += partial.weight_sq_sum
        self.gene_present_count += partial.gene_present_count
        self.node_strength_by_bootstrap[partial.bootstrap_indices] = (
            partial.node_strength_by_bootstrap
        )
        for k in self.topk_values:
            self.hub_count[k] += partial.hub_count[k]

    def to_partial_result(
        self,
        *,
        bootstrap_indices: npt.NDArray[np.int64],
        reference_batch_spearman: Optional[np.ndarray],
        reference_strong_edge_spearman: Optional[np.ndarray],
    ) -> _PartialBootstrapResult:
        return _PartialBootstrapResult(
            bootstrap_indices=np.ascontiguousarray(bootstrap_indices, dtype=np.int64),
            observed_count=self.observed_count,
            support_count_abs=self.support_count_abs,
            weight_sum=self.weight_sum,
            weight_sq_sum=self.weight_sq_sum,
            gene_present_count=self.gene_present_count,
            node_strength_by_bootstrap=self.node_strength_by_bootstrap,
            hub_count=self.hub_count,
            reference_batch_spearman=reference_batch_spearman,
            reference_strong_edge_spearman=reference_strong_edge_spearman,
        )


def _configure_parallel_runtime(numba_threads_per_worker: Optional[int]) -> None:
    if numba_threads_per_worker is not None:
        if int(numba_threads_per_worker) <= 0:
            raise ValueError("numba_threads_per_worker must be positive.")
        try:
            from numba import set_num_threads
        except ImportError as exc:
            raise RuntimeError(
                "numba_threads_per_worker requires numba to be installed.",
            ) from exc
        set_num_threads(int(numba_threads_per_worker))

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except (AttributeError, RuntimeError):
        pass


def _init_bootstrap_parallel_worker(
    config: BootstrapConfig,
    progress_queue: Optional[Any],
    numba_threads_per_worker: Optional[int],
) -> None:
    global _BOOTSTRAP_PARALLEL_STATE, _BOOTSTRAP_PROGRESS_QUEUE
    _BOOTSTRAP_PARALLEL_STATE = config
    _BOOTSTRAP_PROGRESS_QUEUE = progress_queue
    _configure_parallel_runtime(numba_threads_per_worker)


def _drain_parallel_progress_queue(
    progress_queue: Any,
    progress_bar: Any,
    *,
    wait_for_item: bool,
) -> int:
    if progress_queue is None or progress_bar is None:
        return 0

    updated = 0
    if wait_for_item:
        try:
            progress_bar.update(int(progress_queue.get(timeout=_PROGRESS_POLL_TIMEOUT_SECONDS)))
            updated += 1
        except Empty:
            return 0

    while True:
        try:
            progress_bar.update(int(progress_queue.get_nowait()))
            updated += 1
        except Empty:
            break
    return updated


def _process_bootstrap_chunk(
    bootstrap_indices: npt.NDArray[np.int64],
    sampled_cell_index_chunk: npt.NDArray[np.int64],
    config: BootstrapConfig,
    *,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> _PartialBootstrapResult:
    """Pure per-chunk compute. Progress is reported only via ``progress_callback``;
    this function knows nothing about tqdm, queues, or worker processes."""
    accumulator = _BootstrapAccumulator(
        n_edges=config.n_edges,
        n_genes=config.n_genes,
        n_bootstraps=int(bootstrap_indices.size),
        topk_values=config.topk_values,
    )
    local_n_bootstraps = int(bootstrap_indices.size)
    spearman = _SpearmanChunkCollector(config, local_n_bootstraps=local_n_bootstraps)
    triangle_cache: dict[int, tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]] = {}

    for local_pos in range(local_n_bootstraps):
        sampled_cells = config.cell_ids[sampled_cell_index_chunk[local_pos]]
        bootstrap_meta, bootstrap_embeddings = _materialize_bootstrap_sample(
            config.meta_rows,
            config.embeddings_list,
            config.cell_to_record_indices,
            sampled_cells,
            config.cell_col,
        )

        batch_genes, batch_matrix_raw = compute_gene_cosine_matrix(
            bootstrap_meta,
            bootstrap_embeddings,
            config.gene_col,
            config.cell_col,
            config.diagonal_value,
            tqdm_disable=True,
            log_disable=True,
            device=config.device,
        )

        batch_matrix = np.ascontiguousarray(_to_numpy_array(batch_matrix_raw), dtype=np.float32)
        present_indices = _map_genes_to_reference_indices(batch_genes, config.gene_to_index)

        packed_edge_ids = np.empty(0, dtype=np.int64)
        edge_values = np.empty(0, dtype=np.float64)
        if present_indices.size > 0:
            packed_edge_ids, edge_values = _local_matrix_to_packed_edges(
                batch_matrix,
                present_indices,
                config.n_genes,
                triangle_cache,
            )

        accumulator.add_network(
            present_indices=present_indices,
            packed_edge_ids=packed_edge_ids,
            edge_values=edge_values,
            batch_matrix=batch_matrix,
            edge_threshold=config.edge_threshold,
            strength_abs=config.strength_abs,
            bootstrap_position=local_pos,
        )
        spearman.add(local_pos, packed_edge_ids, edge_values)

        if progress_callback is not None:
            progress_callback(1)

    reference_batch_spearman, reference_strong_edge_spearman = spearman.finalize()
    return accumulator.to_partial_result(
        bootstrap_indices=bootstrap_indices,
        reference_batch_spearman=reference_batch_spearman,
        reference_strong_edge_spearman=reference_strong_edge_spearman,
    )


def _run_bootstrap_parallel_worker(
    task: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]],
) -> _PartialBootstrapResult:
    if _BOOTSTRAP_PARALLEL_STATE is None:
        raise RuntimeError("Bootstrap parallel worker state has not been initialized.")

    progress_queue = _BOOTSTRAP_PROGRESS_QUEUE
    progress_callback = (
        (lambda n: progress_queue.put(n)) if progress_queue is not None else None
    )
    bootstrap_indices, sampled_cell_index_chunk = task
    return _process_bootstrap_chunk(
        np.asarray(bootstrap_indices, dtype=np.int64),
        np.asarray(sampled_cell_index_chunk, dtype=np.int64),
        _BOOTSTRAP_PARALLEL_STATE,
        progress_callback=progress_callback,
    )


def _run_bootstrap_processing(
    *,
    n_bootstraps: int,
    all_bootstrap_indices: npt.NDArray[np.int64],
    sampled_cell_indices: npt.NDArray[np.int64],
    processing_config: BootstrapConfig,
    n_bootstrap_workers: int,
    numba_threads_per_worker: Optional[int],
    tqdm_disable: bool,
) -> list[_PartialBootstrapResult]:
    partial_results: list[_PartialBootstrapResult] = []
    if n_bootstrap_workers == 1:
        if numba_threads_per_worker is not None:
            _configure_parallel_runtime(numba_threads_per_worker)
        progress_bar = (
            None
            if tqdm_disable
            else tqdm(
                total=n_bootstraps,
                desc="Bootstrapping networks",
                leave=False,
                position=_BOOTSTRAP_TQDM_POSITION,
            )
        )
        progress_callback = (
            (lambda n: progress_bar.update(n)) if progress_bar is not None else None
        )
        try:
            partial_results.append(
                _process_bootstrap_chunk(
                    all_bootstrap_indices,
                    sampled_cell_indices,
                    processing_config,
                    progress_callback=progress_callback,
                ),
            )
        finally:
            if progress_bar is not None:
                progress_bar.close()
        return partial_results

    task_indices = [
        np.ascontiguousarray(chunk, dtype=np.int64)
        for chunk in np.array_split(all_bootstrap_indices, n_bootstrap_workers)
        if chunk.size > 0
    ]
    tasks = [
        (
            chunk_indices,
            np.ascontiguousarray(sampled_cell_indices[chunk_indices], dtype=np.int64),
        )
        for chunk_indices in task_indices
    ]

    ctx = mp.get_context("spawn")
    progress_queue = ctx.Queue()

    progress_bar = (
        tqdm(
            total=n_bootstraps,
            desc=f"Bootstrapping networks ({n_bootstrap_workers} workers)",
            leave=False,
            position=_BOOTSTRAP_TQDM_POSITION,
        )
        if not tqdm_disable
        else None
    )
    try:
        with ProcessPoolExecutor(
            max_workers=n_bootstrap_workers,
            mp_context=ctx,
            initializer=_init_bootstrap_parallel_worker,
            initargs=(processing_config, progress_queue, numba_threads_per_worker),
        ) as executor:
            pending_futures = {
                executor.submit(_run_bootstrap_parallel_worker, task)
                for task in tasks
            }
            while pending_futures:
                done, pending_futures = wait(
                    pending_futures,
                    timeout=_PROGRESS_POLL_TIMEOUT_SECONDS,
                    return_when=FIRST_COMPLETED,
                )
                _drain_parallel_progress_queue(
                    progress_queue,
                    progress_bar,
                    wait_for_item=not done,
                )
                for future in done:
                    partial_results.append(future.result())
            _drain_parallel_progress_queue(
                progress_queue,
                progress_bar,
                wait_for_item=False,
            )
    finally:
        if progress_bar is not None:
            progress_bar.close()
        progress_queue.close()
        progress_queue.join_thread()

    return partial_results
