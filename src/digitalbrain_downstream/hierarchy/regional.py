"""Regional point-cloud construction and pairwise SWD computation."""

from __future__ import annotations

import threading
from numbers import Integral
from typing import Any

import numba
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from digitalbrain_downstream.utils.swd import (
    _build_swd_projections,
    _project_cloud_sorted,
    _swd_pairwise_batch_from_sorted,
    _validate_point_cloud,
)

# numba.set_num_threads mutates a process-global thread count, so concurrent
# callers must serialize their set -> run -> restore window to avoid clobbering
# each other's setting. numba offers no per-call thread count for parallel
# kernels, so this lock is the safe alternative to a per-process subprocess.
_NUMBA_THREAD_LOCK = threading.Lock()


def _is_missing_label(value: object) -> bool:
    if value is None:
        return True
    try:
        # pd.isna also catches pd.NA and NaT, which np.isnan misses.
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        # Array-like or unhashable region_labels are never "missing".
        return False


def build_region_point_clouds(
    embeddings: object,
    region_labels: object,
    *,
    max_cells_per_region: int | None = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Group prepared embeddings into deterministically sampled region clouds."""
    embedding_array = _validate_point_cloud(embeddings, "embeddings")
    region_labels = np.asarray(region_labels, dtype=object)
    if region_labels.ndim != 1:
        raise ValueError("region_labels must be one-dimensional.")
    if region_labels.shape[0] != embedding_array.shape[0]:
        raise ValueError(
            "region_labels length must match the number of embeddings, "
            f"got {region_labels.shape[0]} and {embedding_array.shape[0]}.",
        )
    if any(_is_missing_label(value) for value in region_labels):
        raise ValueError("region_labels must not contain missing values.")
    if max_cells_per_region is not None:
        if isinstance(max_cells_per_region, bool) or not isinstance(
            max_cells_per_region,
            Integral,
        ):
            raise TypeError("max_cells_per_region must be a positive integer or None.")
        if int(max_cells_per_region) <= 0:
            raise ValueError("max_cells_per_region must be > 0 when provided.")

    normalized_region_labels = np.asarray([str(value) for value in region_labels], dtype=object)
    regions = np.asarray(np.unique(normalized_region_labels), dtype=object)
    if regions.size < 2:
        raise ValueError("At least two regions are required.")

    rng = np.random.default_rng(int(seed))
    point_clouds: list[np.ndarray] = []
    sample_sizes: list[int] = []
    original_sizes: list[int] = []
    for region in regions:
        positions = np.flatnonzero(normalized_region_labels == region)
        original_sizes.append(int(positions.size))
        if max_cells_per_region is not None and positions.size > max_cells_per_region:
            positions = rng.choice(
                positions,
                size=int(max_cells_per_region),
                replace=False,
            )
            positions.sort()
        cloud = np.asarray(embedding_array[positions], dtype=np.float64)
        point_clouds.append(cloud)
        sample_sizes.append(int(cloud.shape[0]))

    return {
        "regions": regions,
        "point_clouds": point_clouds,
        "sample_sizes": np.asarray(sample_sizes, dtype=np.int64),
        "original_sizes": np.asarray(original_sizes, dtype=np.int64),
        "params": {
            "max_cells_per_region": None
            if max_cells_per_region is None
            else int(max_cells_per_region),
            "seed": int(seed),
        },
    }


def _validate_regions_and_clouds(
    regions: object,
    point_clouds: object,
) -> tuple[np.ndarray, list[np.ndarray], int]:
    regions = np.asarray(regions, dtype=object)
    if regions.ndim != 1:
        raise ValueError("regions must be one-dimensional.")
    if regions.size < 2:
        raise ValueError("At least two regions are required.")
    if len(set(str(region) for region in regions)) != regions.size:
        raise ValueError("regions must contain unique region_labels.")

    clouds = list(point_clouds)
    if len(clouds) != regions.size:
        raise ValueError("point_clouds length must match regions length.")
    validated = [
        _validate_point_cloud(cloud, f"point_clouds[{index}]")
        for index, cloud in enumerate(clouds)
    ]
    feature_dimension = validated[0].shape[1]
    if any(cloud.shape[1] != feature_dimension for cloud in validated[1:]):
        raise ValueError("All region point clouds must have the same feature dimension.")
    return regions, validated, feature_dimension


def _normalize_square_distance_matrix(
    distance_matrix: np.ndarray,
    eps: float,
) -> np.ndarray:
    normalized = np.asarray(distance_matrix, dtype=np.float64)
    normalized = 0.5 * (normalized + normalized.T)
    if not np.isfinite(normalized).all():
        raise ValueError("SWD computation produced non-finite distances.")
    if np.any(normalized < -eps):
        raise ValueError("SWD computation produced negative distances.")
    normalized = np.maximum(normalized, 0.0)
    np.fill_diagonal(normalized, 0.0)
    return normalized


def compute_region_swd_matrix(
    regions: object,
    point_clouds: object,
    *,
    n_projections: int = 128,
    seed: int = 42,
    swd_reduce: str = "mean",
    projection_batch_size: int | None = None,
    numba_threads: int = 8,
    eps: float = 1e-12,
    show_progress: bool = False,
    progress_position: int = 0,
) -> dict[str, Any]:
    """Compute the initial region-level SWD matrix.

    ``numba.set_num_threads`` mutates a process-global thread count, so the
    set -> compute -> restore window is guarded by a module-level lock: thread
    callers are serialized rather than allowed to clobber one another's
    setting. As a consequence concurrent calls run their numba kernels one at
    a time (the kernels are themselves multi-threaded).
    """
    regions, clouds, feature_dimension = _validate_regions_and_clouds(
        regions,
        point_clouds,
    )
    if isinstance(n_projections, bool) or not isinstance(n_projections, Integral):
        raise TypeError("n_projections must be a positive integer.")
    n_projections = int(n_projections)
    if n_projections <= 0:
        raise ValueError("n_projections must be > 0.")
    if swd_reduce not in {"mean", "median"}:
        raise ValueError("swd_reduce must be 'mean' or 'median'.")
    if projection_batch_size is not None:
        if isinstance(projection_batch_size, bool) or not isinstance(
            projection_batch_size,
            Integral,
        ):
            raise TypeError("projection_batch_size must be a positive integer or None.")
        if int(projection_batch_size) <= 0:
            raise ValueError("projection_batch_size must be > 0 when provided.")
    max_numba_threads = int(numba.config.NUMBA_NUM_THREADS)
    if not 1 <= int(numba_threads) <= max_numba_threads:
        raise ValueError(
            f"numba_threads must be between 1 and {max_numba_threads}.",
        )
    if eps <= 0:
        raise ValueError("eps must be > 0.")

    effective_batch_size = (
        n_projections
        if projection_batch_size is None
        else min(int(projection_batch_size), n_projections)
    )
    batch_starts = list(range(0, n_projections, effective_batch_size))
    projections = _build_swd_projections(
        feature_dim=feature_dimension,
        n_projections=n_projections,
        seed=int(seed),
        eps=float(eps),
    )
    batch_iterator = batch_starts
    if show_progress:
        batch_iterator = tqdm(
            batch_starts,
            total=len(batch_starts),
            desc="[SWD] Projection batches",
            position=int(progress_position),
            leave=True,
        )

    with _NUMBA_THREAD_LOCK:
        previous_threads = numba.get_num_threads()
        numba.set_num_threads(int(numba_threads))
        try:
            if swd_reduce == "mean":
                weighted_sum = np.zeros(
                    (regions.size, regions.size),
                    dtype=np.float64,
                )
                for start in batch_iterator:
                    stop = min(start + effective_batch_size, n_projections)
                    projection_batch = projections[:, start:stop]
                    sorted_clouds = [
                        _project_cloud_sorted(cloud, projection_batch)
                        for cloud in clouds
                    ]
                    batch_distances = _swd_pairwise_batch_from_sorted(
                        sorted_clouds,
                        swd_reduce,
                    )
                    weighted_sum += batch_distances * (stop - start)
                distance_matrix = weighted_sum / n_projections
            else:
                projection_distances = []
                for start in batch_iterator:
                    stop = min(start + effective_batch_size, n_projections)
                    projection_batch = projections[:, start:stop]
                    sorted_clouds = [
                        _project_cloud_sorted(cloud, projection_batch)
                        for cloud in clouds
                    ]
                    projection_distances.append(
                        _swd_pairwise_batch_from_sorted(sorted_clouds, swd_reduce),
                    )
                distance_matrix = np.median(
                    np.concatenate(projection_distances, axis=0),
                    axis=0,
                )
        finally:
            numba.set_num_threads(previous_threads)

    distance_matrix = _normalize_square_distance_matrix(distance_matrix, eps=float(eps))
    sample_sizes = np.asarray([cloud.shape[0] for cloud in clouds], dtype=np.int64)
    return {
        "distance_matrix": pd.DataFrame(
            distance_matrix,
            index=regions,
            columns=regions,
        ),
        "regions": regions,
        "sample_sizes": sample_sizes,
        "params": {
            "n_projections": n_projections,
            "seed": int(seed),
            "swd_reduce": swd_reduce,
            "projection_batch_size": None
            if projection_batch_size is None
            else int(effective_batch_size),
            "projection_batch_count": len(batch_starts),
            "numba_threads": int(numba_threads),
            "eps": float(eps),
        },
        "diagnostics": {
            "n_regions": int(regions.size),
            "feature_dimension": int(feature_dimension),
            "point_cloud_min_size": int(sample_sizes.min()),
            "point_cloud_max_size": int(sample_sizes.max()),
        },
    }
