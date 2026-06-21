"""Pure-numpy primitives for the stability computation.

Packed upper-triangle layout (the memory optimization that lets the bootstrap
loop avoid materializing dense ``n_genes x n_genes`` matrices), plus the small
array reductions and validation helpers shared across the package. Depends only
on numpy, so it sits at the bottom of the import graph.
"""

from __future__ import annotations
from typing import Any, Optional, Sequence

import numpy as np
import numpy.typing as npt


def _to_numpy_array(x: Any) -> np.ndarray:
    """Coerce array-likes (incl. torch tensors) to numpy without a hard import.

    The cosine-similarity backend returns torch tensors, so this module has an
    implicit runtime dependency on torch (also imported lazily in
    :func:`_configure_parallel_runtime`). Duck-typing on ``detach``/``numpy``
    avoids importing torch here, where only the conversion is needed.
    """
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    elif hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def _packed_upper_size(n_genes: int) -> int:
    return int(n_genes * (n_genes - 1) // 2)


def _packed_upper_index(
    row_indices: npt.ArrayLike,
    col_indices: npt.ArrayLike,
    n_genes: int,
) -> npt.NDArray[np.int64]:
    row_arr = np.asarray(row_indices, dtype=np.int64)
    col_arr = np.asarray(col_indices, dtype=np.int64)
    low = np.minimum(row_arr, col_arr)
    high = np.maximum(row_arr, col_arr)
    return ((low * (2 * n_genes - low - 1)) // 2 + (high - low - 1)).astype(
        np.int64,
        copy=False,
    )


def _dense_to_packed_upper(matrix: np.ndarray) -> np.ndarray:
    """Pack a square matrix's strict upper triangle in row-major order."""
    matrix_np = np.asarray(matrix)
    if matrix_np.ndim != 2 or matrix_np.shape[0] != matrix_np.shape[1]:
        raise ValueError("matrix must be square.")

    rows, cols = np.triu_indices(int(matrix_np.shape[0]), k=1)
    return np.ascontiguousarray(matrix_np[rows, cols])


def _packed_upper_to_dense_symmetric(
    packed_values: np.ndarray,
    n_genes: int,
    *,
    diagonal_value: float = 0.0,
    dtype: Optional[np.dtype] = None,
) -> np.ndarray:
    """Inverse of :func:`_dense_to_packed_upper`, mirrored into a symmetric matrix."""
    packed_np = np.asarray(packed_values, dtype=dtype if dtype is not None else None)
    expected = _packed_upper_size(n_genes)
    if packed_np.size != expected:
        raise ValueError(
            f"packed_values has size {packed_np.size}, expected {expected} for {n_genes} genes.",
        )

    out = np.zeros((n_genes, n_genes), dtype=packed_np.dtype)
    rows, cols = np.triu_indices(n_genes, k=1)
    out[rows, cols] = packed_np
    out[cols, rows] = packed_np
    np.fill_diagonal(out, diagonal_value)
    return out


def _get_cached_upper_triangle_indices(
    size: int,
    cache: dict[int, tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    cached = cache.get(size)
    if cached is not None:
        return cached

    row_indices, col_indices = np.triu_indices(size, k=1)
    cached = (
        row_indices.astype(np.int32, copy=False),
        col_indices.astype(np.int32, copy=False),
    )
    cache[size] = cached
    return cached


def _map_genes_to_reference_indices(
    genes: Sequence[str] | npt.NDArray[np.str_],
    gene_to_index: dict[str, int],
) -> npt.NDArray[np.int64]:
    mapped = np.empty(len(genes), dtype=np.int64)
    for index, gene in enumerate(genes):
        mapped[index] = gene_to_index[str(gene)]
    return mapped


def _local_matrix_to_packed_edges(
    local_matrix: np.ndarray,
    global_gene_indices: npt.NDArray[np.int64],
    n_genes: int,
    triangle_cache: dict[int, tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    local_matrix_np = np.asarray(local_matrix)
    n_local_genes = int(global_gene_indices.size)
    if n_local_genes <= 1:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    local_i, local_j = _get_cached_upper_triangle_indices(n_local_genes, triangle_cache)
    global_i = global_gene_indices[local_i]
    global_j = global_gene_indices[local_j]
    packed_ids = _packed_upper_index(global_i, global_j, n_genes)
    edge_values = np.ascontiguousarray(local_matrix_np[local_i, local_j], dtype=np.float64)
    return packed_ids, edge_values


def _topk_indices_sorted(values: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= values.size:
        return np.argsort(values)[::-1].astype(np.int64, copy=False)
    index = np.argpartition(values, -k)[-k:]
    order = np.argsort(values[index])[::-1]
    return index[order]


def _validate_topk_list(topk_list: Sequence[int], n_genes: int) -> tuple[int, ...]:
    if len(topk_list) == 0:
        return tuple()

    cleaned = tuple(sorted({int(k) for k in topk_list}))
    if cleaned[0] <= 0:
        raise ValueError("Each K in topk_list must be positive.")
    if cleaned[-1] > n_genes:
        raise ValueError(f"topk_list contains K>{n_genes}.")
    return cleaned


def _as_square_float_matrix(matrix: np.ndarray, *, name: str) -> np.ndarray:
    matrix_np = np.ascontiguousarray(np.asarray(matrix, dtype=np.float64))
    if matrix_np.ndim != 2 or matrix_np.shape[0] != matrix_np.shape[1]:
        raise ValueError(f"{name} must be a square 2D matrix.")
    return matrix_np


def _as_bootstrap_matrix_stack(
    bootstrap_matrices: Sequence[np.ndarray] | np.ndarray,
    *,
    n_genes: int,
) -> np.ndarray:
    stack = np.ascontiguousarray(np.asarray(bootstrap_matrices, dtype=np.float64))
    if stack.ndim == 2:
        stack = stack[np.newaxis, :, :]
    if stack.ndim != 3:
        raise ValueError("bootstrap_matrices must be a 3D array or a sequence of square matrices.")
    if stack.shape[0] == 0:
        raise ValueError("bootstrap_matrices must contain at least one matrix.")
    if stack.shape[1:] != (n_genes, n_genes):
        raise ValueError(
            "bootstrap_matrices shape must be (n_bootstraps, n_genes, n_genes) "
            "matching reference_matrix.",
        )
    return stack


def _node_strength(matrix: np.ndarray, *, absolute: bool = True) -> np.ndarray:
    """Node strength = per-node sum over the last axis (abs-weighted by default).

    Handles a single 2D matrix (returns shape ``(n,)``) and a stacked 3D
    bootstrap array of shape ``(b, n, n)`` (returns shape ``(b, n)``) uniformly.
    """
    values = np.abs(matrix) if absolute else matrix
    return values.sum(axis=-1, dtype=np.float64)


def _mean_std_from_sums(
    value_sum: np.ndarray,
    value_sq_sum: np.ndarray,
    count: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Population mean/std from running sum and sum-of-squares.

    ``count`` may be scalar or a per-element array. The mean is 0 where
    ``count == 0`` and the std is 0 where ``count <= 1`` (a single sample has no
    spread), matching the guarded reductions used by the finalizer previously.
    """
    shape = np.shape(value_sum)
    count_arr = np.asarray(count, dtype=np.float64)
    mean = np.zeros(shape, dtype=np.float64)
    np.divide(value_sum, count_arr, out=mean, where=count_arr > 0.0)

    valid = np.broadcast_to(count_arr > 1.0, shape)
    variance = np.zeros(shape, dtype=np.float64)
    np.divide(value_sq_sum, count_arr, out=variance, where=valid)
    variance[valid] -= mean[valid] * mean[valid]
    np.maximum(variance, 0.0, out=variance)
    std = np.zeros(shape, dtype=np.float64)
    std[valid] = np.sqrt(variance[valid])
    return mean, std
