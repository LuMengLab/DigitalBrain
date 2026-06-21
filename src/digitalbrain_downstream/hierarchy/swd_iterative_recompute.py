"""Iterative-recompute tree construction for regional SWD point clouds."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import networkx as nx
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

from digitalbrain_downstream.utils.swd import (
    _build_swd_projections,
    _project_cloud_sorted,
    _swd_one_to_many_from_sorted,
)
from .regional import _validate_regions_and_clouds


@dataclass(frozen=True)
class BuiltTree:
    """An iterative-recompute tree represented as a weighted graph."""

    name: str
    leaves: list[str]
    graph: nx.Graph


def _validate_initial_distance_matrix(
    initial_distance_matrix: pd.DataFrame,
    regions: np.ndarray,
    eps: float,
) -> np.ndarray:
    if not isinstance(initial_distance_matrix, pd.DataFrame):
        raise TypeError("initial_distance_matrix must be a pandas DataFrame.")
    if initial_distance_matrix.shape != (regions.size, regions.size):
        raise ValueError("initial_distance_matrix shape must match regions.")
    region_labels = np.asarray([str(value) for value in regions], dtype=object)
    if not np.array_equal(initial_distance_matrix.index.astype(str), region_labels):
        raise ValueError("initial_distance_matrix index must match regions order.")
    if not np.array_equal(initial_distance_matrix.columns.astype(str), region_labels):
        raise ValueError("initial_distance_matrix columns must match regions order.")
    distance_matrix = initial_distance_matrix.to_numpy(dtype=np.float64)
    if not np.isfinite(distance_matrix).all():
        raise ValueError("initial_distance_matrix must contain only finite values.")
    if not np.allclose(distance_matrix, distance_matrix.T, rtol=0.0, atol=eps):
        raise ValueError("initial_distance_matrix must be symmetric.")
    if not np.allclose(np.diag(distance_matrix), 0.0, rtol=0.0, atol=eps):
        raise ValueError("initial_distance_matrix diagonal must be zero.")
    if np.any(distance_matrix < -eps):
        raise ValueError("initial_distance_matrix must not contain negative values.")
    return np.maximum(distance_matrix, 0.0)


def build_swd_ir_tree(
    initial_distance_matrix: pd.DataFrame,
    regions: object,
    point_clouds: object,
    *,
    name: str = "swd_iterative_recompute_tree",
    n_projections: int = 128,
    projection_seed: int = 42,
    swd_reduce: str = "mean",
    eps: float = 1e-12,
    max_cloud_size: int = 50_000,
    merge_seed: int = 42,
    show_progress: bool = False,
) -> BuiltTree:
    """Build an SWD iterative-recompute graph from an initial distance matrix.

    The public function keeps the historical ``ir`` abbreviation for
    compatibility; it denotes iterative recompute.
    """
    regions, clouds, feature_dimension = _validate_regions_and_clouds(
        regions,
        point_clouds,
    )
    region_ids = [str(region) for region in regions]
    distance_matrix = _validate_initial_distance_matrix(
        initial_distance_matrix,
        regions,
        eps=float(eps),
    )
    if isinstance(max_cloud_size, bool) or not isinstance(max_cloud_size, Integral):
        raise TypeError("max_cloud_size must be a positive integer.")
    max_cloud_size = int(max_cloud_size)
    if max_cloud_size <= 0:
        raise ValueError("max_cloud_size must be > 0.")
    if swd_reduce not in {"mean", "median"}:
        raise ValueError("swd_reduce must be 'mean' or 'median'.")

    projections = _build_swd_projections(
        feature_dim=feature_dimension,
        n_projections=int(n_projections),
        seed=int(projection_seed),
        eps=float(eps),
    )
    node_clouds = {
        region: np.asarray(cloud, dtype=np.float64).copy()
        for region, cloud in zip(region_ids, clouds)
    }
    node_sorted = {
        region: _project_cloud_sorted(node_clouds[region], projections)
        for region in region_ids
    }
    distance_work = {
        left: {
            right: float(distance_matrix[left_index, right_index])
            for right_index, right in enumerate(region_ids)
        }
        for left_index, left in enumerate(region_ids)
    }

    graph = nx.Graph()
    for region in region_ids:
        graph.add_node(region, kind="leaf")

    active = list(region_ids)
    rng = np.random.default_rng(int(merge_seed))
    steps = range(len(region_ids) - 1)
    if show_progress:
        steps = tqdm(
            steps,
            total=len(region_ids) - 1,
            desc=f"[SWD-IR] Building tree ({name})",
        )

    for step in steps:
        best_distance = np.inf
        best_left: str | None = None
        best_right: str | None = None
        for left_index in range(len(active)):
            for right_index in range(left_index + 1, len(active)):
                candidate = distance_work[active[left_index]][active[right_index]]
                if candidate < best_distance:
                    best_distance = candidate
                    best_left = active[left_index]
                    best_right = active[right_index]
        if best_left is None or best_right is None or not np.isfinite(best_distance):
            raise ValueError("Unable to select a finite pair during SWD-IR construction.")

        internal_node = f"{name}_internal_{step}"
        half_height = max(float(best_distance) / 2.0, 0.0)
        graph.add_node(internal_node, kind="internal")
        graph.add_edge(
            internal_node,
            best_left,
            weight=half_height,
            length=half_height,
        )
        graph.add_edge(
            internal_node,
            best_right,
            weight=half_height,
            length=half_height,
        )

        merged_cloud = np.concatenate(
            [node_clouds[best_left], node_clouds[best_right]],
            axis=0,
        )
        if merged_cloud.shape[0] > max_cloud_size:
            selected = rng.choice(
                merged_cloud.shape[0],
                size=max_cloud_size,
                replace=False,
            )
            merged_cloud = merged_cloud[np.sort(selected)]
        node_clouds[internal_node] = merged_cloud
        node_sorted[internal_node] = _project_cloud_sorted(
            merged_cloud,
            projections,
        )

        remaining = [
            node
            for node in active
            if node not in (best_left, best_right)
        ]
        distance_work[internal_node] = {internal_node: 0.0}
        if remaining:
            new_distances = _swd_one_to_many_from_sorted(
                node_sorted[internal_node],
                [node_sorted[node] for node in remaining],
                swd_reduce,
            )
            if not np.isfinite(new_distances).all():
                raise ValueError("SWD-IR recomputation produced non-finite distances.")
            for node, distance in zip(remaining, new_distances):
                distance_work[internal_node][node] = float(distance)
                distance_work[node][internal_node] = float(distance)

        del node_clouds[best_left]
        del node_clouds[best_right]
        del node_sorted[best_left]
        del node_sorted[best_right]
        for node in list(distance_work):
            distance_work[node].pop(best_left, None)
            distance_work[node].pop(best_right, None)
        distance_work.pop(best_left, None)
        distance_work.pop(best_right, None)
        active = remaining + [internal_node]

    return BuiltTree(name=name, leaves=region_ids, graph=graph)


def compute_leaf_distance_matrix(tree: BuiltTree) -> pd.DataFrame:
    """Return leaf-to-leaf path distances from an SWD-IR graph."""
    leaves = [str(leaf) for leaf in tree.leaves]
    distance_matrix = np.zeros((len(leaves), len(leaves)), dtype=np.float64)
    for left_index, leaf in enumerate(leaves):
        path_lengths = nx.single_source_dijkstra_path_length(
            tree.graph,
            leaf,
            weight="length",
        )
        for right_index in range(left_index + 1, len(leaves)):
            other_leaf = leaves[right_index]
            if other_leaf not in path_lengths:
                raise ValueError("SWD-IR graph is disconnected.")
            distance_matrix[left_index, right_index] = path_lengths[other_leaf]
            distance_matrix[right_index, left_index] = path_lengths[other_leaf]
    return pd.DataFrame(distance_matrix, index=leaves, columns=leaves)


def build_published_dendrogram_linkage(tree: BuiltTree) -> np.ndarray:
    """Reproduce the average-linkage conversion used by the published figure."""
    # Compatibility path for the published dendrogram.
    # SCFC analyses use the initial region-level SWD matrix, not the
    # IR-graph path distances or the resulting average linkage.
    if len(tree.leaves) < 2:
        raise ValueError("At least two leaves are required to build linkage.")
    leaf_distances = compute_leaf_distance_matrix(tree)
    return linkage(
        squareform(leaf_distances.to_numpy(), checks=False),
        method="average",
    )
