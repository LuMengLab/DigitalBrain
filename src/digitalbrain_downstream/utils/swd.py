"""Low-level sliced Wasserstein distance primitives."""

from __future__ import annotations

from numbers import Integral

import numba
import numpy as np
from scipy.stats import wasserstein_distance


def _validate_point_cloud(cloud_a: object, name: str) -> np.ndarray:
    array = np.asarray(cloud_a)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {array.shape}.")
    if array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample.")
    if array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature.")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values.")
    if np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(f"{name} must contain real-valued data.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return np.asarray(array, dtype=np.float64)


def sliced_wasserstein_distance(
    cloud_a: object,
    cloud_b: object,
    *,
    n_projections: int = 100,
    seed: int | None = 42,
    projection_reduce: str = "mean",
    eps: float = 1e-12,
) -> float:
    """Compute SWD between two point clouds using random 1D projections."""
    cloud_a_array = _validate_point_cloud(cloud_a, "cloud_a")
    cloud_b_array = _validate_point_cloud(cloud_b, "cloud_b")
    if cloud_a_array.shape[1] != cloud_b_array.shape[1]:
        raise ValueError(
            "cloud_a and cloud_b must have the same feature dimension, "
            f"got {cloud_a_array.shape[1]} and {cloud_b_array.shape[1]}.",
        )
    if isinstance(n_projections, bool) or not isinstance(n_projections, Integral):
        raise TypeError("n_projections must be a positive integer.")
    n_projections = int(n_projections)
    if n_projections <= 0:
        raise ValueError("n_projections must be > 0.")
    if projection_reduce not in {"mean", "median"}:
        raise ValueError("projection_reduce must be 'mean' or 'median'.")
    if eps <= 0:
        raise ValueError("eps must be > 0.")

    if seed is None:
        seed = np.random.SeedSequence().entropy
    projections = _build_swd_projections(
        feature_dim=cloud_a_array.shape[1],
        n_projections=n_projections,
        seed=seed,
        eps=eps,
    )
    cloud_a_projected = cloud_a_array @ projections
    cloud_b_projected = cloud_b_array @ projections
    distances = np.empty(n_projections, dtype=np.float64)
    for projection_index in range(n_projections):
        distances[projection_index] = wasserstein_distance(
            cloud_a_projected[:, projection_index],
            cloud_b_projected[:, projection_index],
        )

    if projection_reduce == "mean":
        return float(np.mean(distances))
    return float(np.median(distances))


def _build_swd_projections(
    feature_dim: int,
    n_projections: int,
    seed: int | float,
    eps: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    projections = rng.normal(size=(int(feature_dim), int(n_projections))).astype(np.float64)
    projections /= np.clip(
        np.linalg.norm(projections, axis=0, keepdims=True),
        eps,
        None,
    )
    return projections


def _project_cloud_sorted(
    cloud: np.ndarray,
    projections: np.ndarray,
) -> np.ndarray:
    projected = np.asarray(cloud, dtype=np.float64) @ projections
    projected.sort(axis=0)
    return projected


@numba.njit(cache=True)
def _wasserstein_sorted_uniform(sorted_values_a, sorted_values_b):
    n_values_a = sorted_values_a.shape[0]
    n_values_b = sorted_values_b.shape[0]
    if n_values_a == 0 or n_values_b == 0:
        return 0.0
    if n_values_a == n_values_b:
        total = 0.0
        for k in range(n_values_a):
            total += abs(sorted_values_a[k] - sorted_values_b[k])
        return total / n_values_a

    weight_a = 1.0 / n_values_a
    weight_b = 1.0 / n_values_b
    remaining_a = weight_a
    remaining_b = weight_b
    i = 0
    j = 0
    cost = 0.0
    tolerance = 1e-15

    while i < n_values_a and j < n_values_b:
        mass = remaining_a if remaining_a < remaining_b else remaining_b
        cost += mass * abs(sorted_values_a[i] - sorted_values_b[j])
        remaining_a -= mass
        remaining_b -= mass
        if remaining_a <= tolerance:
            i += 1
            remaining_a = weight_a
        if remaining_b <= tolerance:
            j += 1
            remaining_b = weight_b
    return cost


def _flatten_sorted_clouds(
    sorted_clouds: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not sorted_clouds:
        return (
            np.zeros((0, 0), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )

    n_projections = int(sorted_clouds[0].shape[1])
    sizes = np.asarray([cloud.shape[0] for cloud in sorted_clouds], dtype=np.int64)
    offsets = np.zeros(len(sorted_clouds), dtype=np.int64)
    if len(sizes) > 1:
        offsets[1:] = np.cumsum(sizes[:-1])
    flat_data = np.zeros((int(sizes.sum()), n_projections), dtype=np.float64)
    for index, cloud in enumerate(sorted_clouds):
        if sizes[index] > 0:
            start = offsets[index]
            flat_data[start : start + sizes[index], :] = cloud
    return flat_data, offsets, sizes


@numba.njit(parallel=True, cache=True)
def _swd_pairwise_kernel_mean(flat_data, offsets, sizes, n_clouds, n_projections):
    distances = np.zeros((n_clouds, n_clouds), dtype=np.float64)
    for i in numba.prange(n_clouds):
        for j in range(i + 1, n_clouds):
            total = 0.0
            for projection_index in range(n_projections):
                sorted_values_a = flat_data[
                    offsets[i] : offsets[i] + sizes[i],
                    projection_index,
                ]
                sorted_values_b = flat_data[
                    offsets[j] : offsets[j] + sizes[j],
                    projection_index,
                ]
                total += _wasserstein_sorted_uniform(sorted_values_a, sorted_values_b)
            distance = total / n_projections
            distances[i, j] = distance
            distances[j, i] = distance
    return distances


@numba.njit(parallel=True, cache=True)
def _swd_pairwise_kernel_median(flat_data, offsets, sizes, n_clouds, n_projections):
    distances = np.zeros((n_projections, n_clouds, n_clouds), dtype=np.float64)
    for projection_index in numba.prange(n_projections):
        for i in range(n_clouds):
            for j in range(i + 1, n_clouds):
                distance = _wasserstein_sorted_uniform(
                    flat_data[
                        offsets[i] : offsets[i] + sizes[i],
                        projection_index,
                    ],
                    flat_data[
                        offsets[j] : offsets[j] + sizes[j],
                        projection_index,
                    ],
                )
                distances[projection_index, i, j] = distance
                distances[projection_index, j, i] = distance
    return distances


@numba.njit(parallel=True, cache=True)
def _swd_one_to_many_kernel_mean(
    source,
    targets_flat,
    offsets,
    sizes,
    n_targets,
    n_projections,
):
    distances = np.zeros(n_targets, dtype=np.float64)
    for target_index in numba.prange(n_targets):
        total = 0.0
        for projection_index in range(n_projections):
            total += _wasserstein_sorted_uniform(
                source[:, projection_index],
                targets_flat[
                    offsets[target_index] : offsets[target_index] + sizes[target_index],
                    projection_index,
                ],
            )
        distances[target_index] = total / n_projections
    return distances


@numba.njit(parallel=True, cache=True)
def _swd_one_to_many_kernel_median(
    source,
    targets_flat,
    offsets,
    sizes,
    n_targets,
    n_projections,
):
    distances = np.zeros((n_projections, n_targets), dtype=np.float64)
    for projection_index in numba.prange(n_projections):
        source_projection = source[:, projection_index]
        for target_index in range(n_targets):
            distances[projection_index, target_index] = _wasserstein_sorted_uniform(
                source_projection,
                targets_flat[
                    offsets[target_index] : offsets[target_index] + sizes[target_index],
                    projection_index,
                ],
            )
    return distances


def _swd_pairwise_batch_from_sorted(
    sorted_clouds: list[np.ndarray],
    swd_reduce: str,
) -> np.ndarray:
    n_clouds = len(sorted_clouds)
    if n_clouds == 0:
        return np.zeros((0, 0), dtype=np.float64)
    n_projections = int(sorted_clouds[0].shape[1])
    flat_data, offsets, sizes = _flatten_sorted_clouds(sorted_clouds)
    if swd_reduce == "mean":
        return _swd_pairwise_kernel_mean(
            flat_data,
            offsets,
            sizes,
            n_clouds,
            n_projections,
        )
    return _swd_pairwise_kernel_median(
        flat_data,
        offsets,
        sizes,
        n_clouds,
        n_projections,
    )


def _swd_one_to_many_from_sorted(
    source_sorted: np.ndarray,
    other_sorted: list[np.ndarray],
    swd_reduce: str,
) -> np.ndarray:
    n_targets = len(other_sorted)
    if n_targets == 0:
        return np.zeros(0, dtype=np.float64)
    n_projections = int(source_sorted.shape[1])
    targets_flat, offsets, sizes = _flatten_sorted_clouds(other_sorted)
    source = np.ascontiguousarray(source_sorted, dtype=np.float64)
    if swd_reduce == "mean":
        return _swd_one_to_many_kernel_mean(
            source,
            targets_flat,
            offsets,
            sizes,
            n_targets,
            n_projections,
        )
    projection_distances = _swd_one_to_many_kernel_median(
        source,
        targets_flat,
        offsets,
        sizes,
        n_targets,
        n_projections,
    )
    return np.median(projection_distances, axis=0)
