"""Optional numba-accelerated exact Spearman helpers.

Paper context: bootstrap network stability summarizes agreement between
reference and resampled gene-embedding networks using upper-triangle Spearman
correlation and node-rank consistency.
"""

from __future__ import annotations

from typing import Any

import numpy as np


_NUMBA_KERNELS: Any = None
_NUMBA_MISSING = object()


def _centered_midranks_numpy(values: np.ndarray) -> tuple[np.ndarray, float]:
    values = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    centered = np.empty(values.size, dtype=np.float64)

    if values.size == 0 or np.isnan(values).any():
        centered.fill(np.nan)
        return centered, 0.0

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    mean_rank = 0.5 * (values.size - 1)

    ss = 0.0
    start = 0
    while start < values.size:
        end = start
        value = sorted_values[start]
        while end + 1 < values.size and sorted_values[end + 1] == value:
            end += 1

        avg_rank = 0.5 * (start + end)
        centered_value = avg_rank - mean_rank
        centered[order[start : end + 1]] = centered_value
        ss += float(end - start + 1) * centered_value * centered_value
        start = end + 1

    return centered, ss


def _spearman_against_reference_numpy_chunk(
    reference_centered: np.ndarray,
    reference_ss: float,
    batch_values: np.ndarray,
) -> np.ndarray:
    batch_values = np.ascontiguousarray(np.asarray(batch_values, dtype=np.float64))
    out = np.full(batch_values.shape[0], np.nan, dtype=np.float64)

    if reference_ss == 0.0:
        return out

    for index in range(batch_values.shape[0]):
        batch_centered, batch_ss = _centered_midranks_numpy(batch_values[index])
        if batch_ss != 0.0:
            out[index] = float(
                np.dot(batch_centered, reference_centered) / np.sqrt(batch_ss * reference_ss),
            )

    return out


def _load_numba_kernels() -> Any:
    global _NUMBA_KERNELS

    if _NUMBA_KERNELS is _NUMBA_MISSING:
        return None
    if _NUMBA_KERNELS is not None:
        return _NUMBA_KERNELS

    try:
        from numba import njit, prange
    except ImportError:
        _NUMBA_KERNELS = _NUMBA_MISSING
        return None

    @njit(cache=True)
    def _midranks_centered_inplace(values: np.ndarray, centered: np.ndarray) -> float:
        length = values.size

        for i in range(length):
            if np.isnan(values[i]):
                for j in range(length):
                    centered[j] = np.nan
                return 0.0

        order = np.argsort(values)
        mean_rank = 0.5 * (length - 1)
        ss = 0.0

        start = 0
        while start < length:
            end = start
            value = values[order[start]]
            while end + 1 < length and values[order[end + 1]] == value:
                end += 1

            avg_rank = 0.5 * (start + end)
            centered_value = avg_rank - mean_rank
            centered_value_sq = centered_value * centered_value
            ss += (end - start + 1) * centered_value_sq

            for k in range(start, end + 1):
                centered[order[k]] = centered_value

            start = end + 1

        return ss

    @njit(parallel=True, cache=True)
    def _spearman_against_reference_batch(
        reference_centered: np.ndarray,
        reference_ss: float,
        batch_values: np.ndarray,
    ) -> np.ndarray:
        n_batch = batch_values.shape[0]
        vector_length = batch_values.shape[1]
        out = np.empty(n_batch, dtype=np.float64)

        if reference_ss == 0.0:
            for index in prange(n_batch):
                out[index] = np.nan
            return out

        for index in prange(n_batch):
            centered = np.empty(vector_length, dtype=np.float64)
            batch_ss = _midranks_centered_inplace(batch_values[index], centered)
            if batch_ss == 0.0:
                out[index] = np.nan
            else:
                out[index] = np.dot(centered, reference_centered) / np.sqrt(batch_ss * reference_ss)

        return out

    _NUMBA_KERNELS = (_midranks_centered_inplace, _spearman_against_reference_batch)
    return _NUMBA_KERNELS


def has_numba_spearman_acceleration() -> bool:
    """Return whether the optional numba backend is available."""
    return _load_numba_kernels() is not None


def _maybe_get_numba_kernels(prefer_numba: bool) -> Any:
    if not prefer_numba:
        return None
    return _load_numba_kernels()


def prepare_reference_spearman(
    reference_values: np.ndarray,
    *,
    prefer_numba: bool = True,
) -> tuple[np.ndarray, float]:
    """Prepare centered midranks for repeated Spearman comparisons."""
    reference_values = np.ascontiguousarray(np.asarray(reference_values, dtype=np.float64))
    kernels = _maybe_get_numba_kernels(prefer_numba)
    if kernels is not None:
        centered = np.empty(reference_values.size, dtype=np.float64)
        ss = kernels[0](reference_values, centered)
        return centered, float(ss)

    return _centered_midranks_numpy(reference_values)


def spearman_against_reference_chunk(
    reference_centered: np.ndarray,
    reference_ss: float,
    batch_values: np.ndarray,
    *,
    prefer_numba: bool = True,
) -> np.ndarray:
    """
    Compute exact tie-aware Spearman against one prepared reference for a batch of vectors.
    """
    reference_centered = np.ascontiguousarray(np.asarray(reference_centered, dtype=np.float64))
    batch_values = np.ascontiguousarray(np.asarray(batch_values, dtype=np.float64))

    if batch_values.ndim != 2:
        raise ValueError("batch_values must be a 2D float64 array.")
    if reference_centered.ndim != 1:
        raise ValueError("reference_centered must be a 1D float64 array.")
    if batch_values.shape[1] != reference_centered.size:
        raise ValueError("reference_centered length must match batch_values.shape[1].")
    if batch_values.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    kernels = _maybe_get_numba_kernels(prefer_numba)
    if kernels is not None:
        return kernels[1](reference_centered, float(reference_ss), batch_values)

    return _spearman_against_reference_numpy_chunk(
        reference_centered,
        float(reference_ss),
        batch_values,
    )
