"""Streaming bootstrap-vs-reference Spearman.

Resolves the ``spearman_mode`` knob into a prepared :class:`_SpearmanContext`
and streams per-bootstrap edge vectors through :class:`_SpearmanChunkCollector`,
which reuses scratch buffers and flushes batched correlations so the reference
matrices never have to be stored. This is the densest subsystem in the package;
it is isolated here so the core loop stays readable.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt

from digitalbrain_downstream.utils.spearman import (
    prepare_reference_spearman,
    spearman_against_reference_chunk,
)
from .config import StabilityConfig
from ._packed import _dense_to_packed_upper
from ._results import BootstrapConfig


_ALLOWED_SPEARMAN_MODES = frozenset(("none", "masked", "full", "full+masked"))
# Mirror of the StabilityConfig field default for the internal helper signature.
_DEFAULT_SPEARMAN_CHUNK_TARGET_BYTES = StabilityConfig().spearman_chunk_target_bytes


@dataclass
class _SpearmanContext:
    resolved_mode: str
    use_ref_batch_spearman: bool
    use_ref_strong_edge_spearman: bool
    reference_centered: Optional[np.ndarray]
    reference_sum_squares: float
    masked_indices: Optional[np.ndarray]
    masked_ref_centered: Optional[np.ndarray]
    masked_ref_ss: float
    spearman_chunk_size: int
    reference_batch_spearman: Optional[np.ndarray]
    reference_strong_edge_spearman: Optional[np.ndarray]
    should_compute_full_spearman: bool
    should_compute_masked_spearman: bool


def _resolve_spearman_mode(
    spearman_mode: str,
    *,
    reference_strong_edge_threshold: Optional[float],
) -> tuple[str, bool, bool]:
    """Resolve the single ``spearman_mode`` string into (mode, use_full, use_masked)."""
    resolved = str(spearman_mode).strip().lower()
    if resolved not in _ALLOWED_SPEARMAN_MODES:
        raise ValueError(
            f"spearman_mode must be one of {sorted(_ALLOWED_SPEARMAN_MODES)}.",
        )

    use_full = resolved in {"full", "full+masked"}
    use_masked = resolved in {"masked", "full+masked"}
    if use_masked and reference_strong_edge_threshold is None:
        raise ValueError(
            "reference_strong_edge_threshold must be provided when masked Spearman is enabled.",
        )

    return resolved, use_full, use_masked


def _suggest_spearman_chunk_size(
    vector_length: int,
    total_bootstrap: int,
    *,
    target_bytes: int = _DEFAULT_SPEARMAN_CHUNK_TARGET_BYTES,
) -> int:
    if total_bootstrap <= 0:
        raise ValueError("total_bootstrap must be positive.")
    if vector_length <= 0:
        return 1

    bytes_per_vector = vector_length * np.dtype(np.float64).itemsize
    if bytes_per_vector <= 0:
        return 1

    return max(1, min(total_bootstrap, target_bytes // bytes_per_vector))


def _prepare_spearman_context(
    reference_matrix: np.ndarray,
    *,
    n_bootstraps: int,
    n_edges: int,
    spearman_mode: str,
    spearman_chunk_target_bytes: int,
    reference_strong_edge_threshold: Optional[float],
) -> _SpearmanContext:
    resolved_mode, use_ref_batch_spearman, use_ref_strong_edge_spearman = (
        _resolve_spearman_mode(
            spearman_mode,
            reference_strong_edge_threshold=reference_strong_edge_threshold,
        )
    )
    use_any_spearman = use_ref_batch_spearman or use_ref_strong_edge_spearman

    reference_centered: Optional[np.ndarray] = None
    reference_sum_squares: float = 0.0
    ref_triu: Optional[np.ndarray] = None
    if use_any_spearman:
        ref_triu = np.ascontiguousarray(_dense_to_packed_upper(reference_matrix), dtype=np.float64)
        if use_ref_batch_spearman:
            reference_centered, reference_sum_squares = prepare_reference_spearman(ref_triu)

    masked_indices: Optional[np.ndarray] = None
    masked_ref_centered: Optional[np.ndarray] = None
    masked_ref_ss: float = 0.0
    if use_ref_strong_edge_spearman:
        if ref_triu is None:
            raise RuntimeError("ref_triu must be available when masked Spearman is enabled.")
        masked_indices = np.flatnonzero(np.abs(ref_triu) >= reference_strong_edge_threshold)
        if masked_indices.size >= 2:
            masked_ref_centered, masked_ref_ss = prepare_reference_spearman(
                ref_triu[masked_indices],
            )

    reference_batch_spearman = (
        np.full(n_bootstraps, np.nan, dtype=np.float64)
        if use_ref_batch_spearman
        else None
    )
    reference_strong_edge_spearman = (
        np.full(n_bootstraps, np.nan, dtype=np.float64)
        if use_ref_strong_edge_spearman
        else None
    )

    should_compute_full_spearman = (
        reference_batch_spearman is not None
        and reference_centered is not None
        and reference_sum_squares > 0.0
    )
    should_compute_masked_spearman = (
        reference_strong_edge_spearman is not None
        and masked_indices is not None
        and masked_indices.size >= 2
        and masked_ref_centered is not None
        and masked_ref_ss > 0.0
    )
    if should_compute_full_spearman:
        spearman_vector_length = int(n_edges)
    elif should_compute_masked_spearman and masked_indices is not None:
        spearman_vector_length = int(masked_indices.size)
    else:
        spearman_vector_length = 0

    spearman_chunk_size = (
        _suggest_spearman_chunk_size(
            spearman_vector_length,
            n_bootstraps,
            target_bytes=spearman_chunk_target_bytes,
        )
        if spearman_vector_length > 0
        else 1
    )

    return _SpearmanContext(
        resolved_mode=resolved_mode,
        use_ref_batch_spearman=use_ref_batch_spearman,
        use_ref_strong_edge_spearman=use_ref_strong_edge_spearman,
        reference_centered=reference_centered,
        reference_sum_squares=reference_sum_squares,
        masked_indices=masked_indices,
        masked_ref_centered=masked_ref_centered,
        masked_ref_ss=masked_ref_ss,
        spearman_chunk_size=spearman_chunk_size,
        reference_batch_spearman=reference_batch_spearman,
        reference_strong_edge_spearman=reference_strong_edge_spearman,
        should_compute_full_spearman=should_compute_full_spearman,
        should_compute_masked_spearman=should_compute_masked_spearman,
    )


def _flush_spearman_chunk(
    bootstrap_indices: list[int],
    *,
    full_buffer: list[np.ndarray],
    masked_buffer: list[np.ndarray],
    reference_batch_spearman: Optional[np.ndarray],
    reference_centered: Optional[np.ndarray],
    reference_sum_squares: float,
    reference_strong_edge_spearman: Optional[np.ndarray],
    masked_indices: Optional[np.ndarray],
    masked_ref_centered: Optional[np.ndarray],
    masked_ref_ss: float,
) -> None:
    if not bootstrap_indices:
        return

    bootstrap_idx_arr = np.asarray(bootstrap_indices, dtype=np.int64)
    full_chunk: Optional[np.ndarray] = None

    if reference_batch_spearman is not None:
        if reference_centered is None:
            raise RuntimeError(
                "Reference centered ranks must be available when full Spearman is enabled.",
            )
        if not full_buffer:
            raise RuntimeError("full_buffer must be populated when full Spearman is enabled.")
        full_chunk = np.ascontiguousarray(np.stack(full_buffer, axis=0), dtype=np.float64)
        reference_batch_spearman[bootstrap_idx_arr] = spearman_against_reference_chunk(
            reference_centered,
            reference_sum_squares,
            full_chunk,
        )

    if (
        reference_strong_edge_spearman is not None
        and masked_ref_centered is not None
        and masked_ref_ss > 0.0
    ):
        if full_chunk is not None:
            if masked_indices is None:
                raise RuntimeError("masked_indices must be available when masked Spearman is enabled.")
            masked_chunk = np.ascontiguousarray(full_chunk[:, masked_indices], dtype=np.float64)
        else:
            if not masked_buffer:
                raise RuntimeError(
                    "masked_buffer must be populated when masked-only Spearman is enabled.",
                )
            masked_chunk = np.ascontiguousarray(np.stack(masked_buffer, axis=0), dtype=np.float64)

        reference_strong_edge_spearman[bootstrap_idx_arr] = spearman_against_reference_chunk(
            masked_ref_centered,
            masked_ref_ss,
            masked_chunk,
        )


def _update_masked_scratch_from_edges(
    masked_scratch: np.ndarray,
    masked_indices: np.ndarray,
    packed_edge_ids: np.ndarray,
    edge_values: np.ndarray,
) -> np.ndarray:
    """Scatter ``edge_values`` into ``masked_scratch`` at the masked positions.

    ``masked_indices`` is the sorted set of packed edge ids that fall inside the
    reference strong-edge mask. We need the intersection of this bootstrap's
    ``packed_edge_ids`` with that set, mapped to scratch positions. ``searchsorted``
    finds each edge's insertion point; an exact match means the edge is in the
    mask, and its insertion point is exactly its scratch position. Returns the
    scratch positions touched, so the caller can reset only those next iteration.
    """
    current_masked_touched = np.empty(0, dtype=np.int64)
    if packed_edge_ids.size == 0 or masked_indices.size == 0:
        return current_masked_touched

    candidate_positions = np.searchsorted(masked_indices, packed_edge_ids)
    valid_candidate_mask = candidate_positions < masked_indices.size
    if not np.any(valid_candidate_mask):
        return current_masked_touched

    valid_positions = candidate_positions[valid_candidate_mask]
    exact_match_mask = masked_indices[valid_positions] == packed_edge_ids[valid_candidate_mask]
    if not np.any(exact_match_mask):
        return current_masked_touched

    current_masked_touched = valid_positions[exact_match_mask].astype(np.int64, copy=False)
    masked_scratch[current_masked_touched] = edge_values[valid_candidate_mask][exact_match_mask]
    return current_masked_touched


class _SpearmanChunkCollector:
    """Streams per-bootstrap edge vectors and computes Spearman-vs-reference.

    Encapsulates the scratch-buffer micro-optimization that previously lived
    inline in the bootstrap loop: a dense edge vector is reused across
    iterations and only the positions touched by the *previous* bootstrap are
    reset to zero (instead of reallocating each step). Completed vectors are
    buffered and flushed in chunks so the correlation runs on batched matrices.

    The caller drives it with :meth:`add` per bootstrap and :meth:`finalize`
    once; the two result arrays are exposed as attributes.
    """

    def __init__(self, config: BootstrapConfig, *, local_n_bootstraps: int) -> None:
        self._full = config.should_compute_full_spearman
        self._masked = config.should_compute_masked_spearman
        self._ref_centered = config.reference_centered
        self._ref_ss = config.reference_sum_squares
        self._masked_indices = config.masked_indices
        self._masked_ref_centered = config.masked_ref_centered
        self._masked_ref_ss = config.masked_ref_ss
        self._chunk_size = config.spearman_chunk_size

        self.reference_batch_spearman = (
            np.full(local_n_bootstraps, np.nan, dtype=np.float64) if self._full else None
        )
        self.reference_strong_edge_spearman = (
            np.full(local_n_bootstraps, np.nan, dtype=np.float64) if self._masked else None
        )

        self._chunk_indices: list[int] = []
        self._full_buffer: list[np.ndarray] = []
        self._masked_buffer: list[np.ndarray] = []
        self._full_scratch = (
            np.zeros(config.n_edges, dtype=np.float64) if self._full else None
        )
        self._masked_scratch = (
            np.zeros(int(self._masked_indices.size), dtype=np.float64)
            if self._masked and not self._full and self._masked_indices is not None
            else None
        )
        self._prev_full_touched = np.empty(0, dtype=np.int64)
        self._prev_masked_touched = np.empty(0, dtype=np.int64)

    @property
    def enabled(self) -> bool:
        return self._full or self._masked

    def add(
        self,
        local_pos: int,
        packed_edge_ids: npt.NDArray[np.int64],
        edge_values: npt.NDArray[np.float64],
    ) -> None:
        if not self.enabled:
            return

        self._chunk_indices.append(local_pos)
        if self._full:
            assert self._full_scratch is not None
            if self._prev_full_touched.size > 0:
                self._full_scratch[self._prev_full_touched] = 0.0
            if packed_edge_ids.size > 0:
                self._full_scratch[packed_edge_ids] = edge_values
            self._full_buffer.append(self._full_scratch.copy())
            self._prev_full_touched = packed_edge_ids
        else:
            assert self._masked_scratch is not None and self._masked_indices is not None
            if self._prev_masked_touched.size > 0:
                self._masked_scratch[self._prev_masked_touched] = 0.0
            self._prev_masked_touched = _update_masked_scratch_from_edges(
                self._masked_scratch,
                self._masked_indices,
                packed_edge_ids,
                edge_values,
            )
            self._masked_buffer.append(self._masked_scratch.copy())

        if len(self._chunk_indices) >= self._chunk_size:
            self._flush()

    def _flush(self) -> None:
        if not self._chunk_indices:
            return
        _flush_spearman_chunk(
            self._chunk_indices,
            full_buffer=self._full_buffer,
            masked_buffer=self._masked_buffer,
            reference_batch_spearman=self.reference_batch_spearman,
            reference_centered=self._ref_centered,
            reference_sum_squares=self._ref_ss,
            reference_strong_edge_spearman=self.reference_strong_edge_spearman,
            masked_indices=self._masked_indices,
            masked_ref_centered=self._masked_ref_centered,
            masked_ref_ss=self._masked_ref_ss,
        )
        self._chunk_indices.clear()
        self._full_buffer.clear()
        self._masked_buffer.clear()

    def finalize(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        self._flush()
        return self.reference_batch_spearman, self.reference_strong_edge_spearman
