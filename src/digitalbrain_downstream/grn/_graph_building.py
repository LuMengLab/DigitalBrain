"""Network construction helpers for staged Grn analysis."""

from __future__ import annotations

from typing import Sequence

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm.auto import tqdm

from ._config import GraphConfig, LeidenConfig


MIN_GENES_FOR_CLR_STD = 3


def compute_clr_networks(networks: np.ndarray, presence: np.ndarray, show_progress: bool = True) -> np.ndarray:
    """Convert donor cosine matrices to positive symmetric CLR matrices.

    Inputs example:
        networks shape = (n_donor, n_gene, n_gene); presence[d, g] says gene g exists in donor d.
    Outputs example:
        clr shape = (n_donor, n_gene, n_gene), same gene order as input.
    """
    n_donors, n_genes = networks.shape[:2]
    clr = np.zeros_like(networks)
    for donor_index in tqdm(range(n_donors), desc="CLR per donor", leave=False, disable=not show_progress):
        matrix = networks[donor_index]
        donor_presence = presence[donor_index]
        z = np.zeros_like(matrix)
        present_indices = np.flatnonzero(donor_presence)
        if present_indices.size < MIN_GENES_FOR_CLR_STD:
            raise ValueError(
                f"CLR needs >= {MIN_GENES_FOR_CLR_STD} present genes per donor "
                f"to compute row std after excluding the diagonal; donor index {donor_index} has {present_indices.size}."
            )
        sub = matrix[np.ix_(present_indices, present_indices)].astype(np.float64, copy=False)
        diag = np.diag(sub)
        denom = float(present_indices.size - 1)
        means = (sub.sum(axis=1) - diag) / denom
        second_moments = ((sub * sub).sum(axis=1) - diag * diag) / denom
        variances = np.maximum(second_moments - means * means, 0.0)
        stds = np.sqrt(variances)
        ok = stds > 0
        if ok.any():
            row_z = np.zeros_like(sub, dtype=np.float64)
            row_z[ok] = (sub[ok] - means[ok, None]) / stds[ok, None]
            np.fill_diagonal(row_z, 0)
            z[np.ix_(present_indices, present_indices)] = row_z.astype(z.dtype, copy=False)
        z = np.maximum(z, 0)
        sym = np.sqrt(z**2 + z.T**2)
        np.fill_diagonal(sym, 0)
        clr[donor_index] = sym
    return clr


def compute_consensus_clr(clr_networks: np.ndarray, presence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average observed donor CLR values into one dense consensus matrix.

    Inputs example:
        clr_networks from compute_clr_networks(), presence from DataStage.gene_present.
    Outputs example:
        consensus_clr=(n_gene, n_gene), observed_count=(n_gene, n_gene).
    """
    n_donors, n_genes = clr_networks.shape[:2]
    consensus = np.zeros((n_genes, n_genes), dtype=np.float64)
    observed_count = np.zeros((n_genes, n_genes), dtype=np.int32)
    for donor_index in range(n_donors):
        observed = np.outer(presence[donor_index], presence[donor_index])
        np.fill_diagonal(observed, False)
        consensus[observed] += clr_networks[donor_index][observed].astype(np.float64)
        observed_count[observed] += 1
    valid = observed_count > 0
    consensus[valid] /= observed_count[valid]
    np.fill_diagonal(consensus, 0)
    return consensus.astype(np.float32), observed_count


def build_donor_support_graphs(
    clr_networks: np.ndarray,
    presence: np.ndarray,
    consensus_clr: np.ndarray,
    donor_ids: Sequence[str],
    donor_cell_count: np.ndarray,
    graph_config: GraphConfig,
    show_progress: bool = True,
) -> tuple[list[sp.csr_matrix], pd.DataFrame, np.ndarray, sp.csr_matrix]:
    """Build per-donor mKNN+ graphs and donor-support consensus graph.

    Inputs example:
        clr_networks=(n_donor, n_gene, n_gene), donor_ids=["D1", "D2"], graph_config=GraphConfig(k=20).
    Outputs example:
        donor_graphs list, donor_network_stats DataFrame, edge_donor_support matrix, consensus_graph csr_matrix.
    """
    donor_graphs: list[sp.csr_matrix] = []
    stats_rows = []
    n_genes = clr_networks.shape[1]
    edge_donor_support = np.zeros((n_genes, n_genes), dtype=np.int16)
    for donor_index in tqdm(range(clr_networks.shape[0]), desc="per-donor mKNN+", leave=False, disable=not show_progress):
        weights = np.maximum(clr_networks[donor_index], 0.0).copy()
        weights[~presence[donor_index], :] = 0
        weights[:, ~presence[donor_index]] = 0
        np.fill_diagonal(weights, 0)
        graph = build_mknn_plus_graph(
            weights,
            k=graph_config.k,
            extra_union_edges_per_node=graph_config.extra_union_edges_per_node,
            min_weight=graph_config.min_weight,
            add_min_weight=graph_config.add_min_weight,
            max_edges_per_node_after_pruning=graph_config.max_edges_per_node_after_pruning,
        )
        donor_graphs.append(graph)
        upper = sp.triu(graph, k=1).tocoo()
        edge_donor_support[upper.row, upper.col] += 1
        edge_donor_support[upper.col, upper.row] += 1
        degrees = np.array(graph.astype(bool).sum(axis=1)).ravel()
        present_degrees = degrees[presence[donor_index]]
        stats_rows.append({
            "donor": str(donor_ids[donor_index]),
            "cell_count": int(donor_cell_count[donor_index]),
            "n_present_genes": int(presence[donor_index].sum()),
            "n_edges": int(upper.nnz),
            "mean_degree": float(present_degrees.mean()) if present_degrees.size else 0.0,
            "max_degree": int(present_degrees.max()) if present_degrees.size else 0,
            "mean_weight": float(graph.data.mean()) if graph.data.size else 0.0,
            "median_weight": float(np.median(graph.data)) if graph.data.size else 0.0,
        })
    support_mask = edge_donor_support >= int(graph_config.min_support)
    np.fill_diagonal(support_mask, False)
    rows, cols = np.where(np.triu(support_mask, k=1))
    weights = np.maximum(consensus_clr[rows, cols].astype(np.float32), 1e-4)
    consensus_graph = sp.csr_matrix((weights, (rows, cols)), shape=(n_genes, n_genes))
    consensus_graph = consensus_graph.maximum(consensus_graph.T)
    consensus_graph.setdiag(0)
    consensus_graph.eliminate_zeros()
    return donor_graphs, pd.DataFrame(stats_rows), edge_donor_support, consensus_graph.tocsr()


def detect_graph_modules(consensus_graph: sp.csr_matrix, n_genes: int, leiden_config: LeidenConfig, verbose: bool = False) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Detect modules on the consensus graph with recursive Leiden.

    Inputs example:
        consensus_graph is a csr_matrix with n_genes rows/columns.
    Outputs example:
        labels array of length n_genes; module_members={0: np.array([1, 5, 9])}.
    """
    degrees = np.array(consensus_graph.astype(bool).sum(axis=1)).ravel()
    connected_node_indices = np.where(degrees > 0)[0]
    labels = np.full(n_genes, -1, dtype=np.int32)
    if connected_node_indices.size == 0:
        return labels, {}
    graph_sub = consensus_graph[connected_node_indices][:, connected_node_indices]
    if graph_sub.shape[0] < 50:
        sub_labels = np.zeros(graph_sub.shape[0], dtype=np.int32)
    else:
        sub_labels = compute_recursive_leiden_labels(
            graph_sub,
            base_res=leiden_config.base_res,
            seed=leiden_config.seed,
            max_depth=leiden_config.max_depth,
            min_size_to_split=leiden_config.min_size_to_split,
            max_module_fraction=leiden_config.max_module_fraction,
            min_submodule_size=leiden_config.min_submodule_size,
            resolution_multiplier=leiden_config.resolution_multiplier,
            min_split_modularity=leiden_config.min_split_modularity,
            min_submodules=leiden_config.min_submodules,
            verbose=verbose,
        )
    labels[connected_node_indices] = sub_labels
    module_members = {
        int(label): np.where(labels == label)[0]
        for label, size in pd.Series(labels[labels >= 0]).value_counts().items()
        if int(size) >= leiden_config.min_module_size
    }
    return labels, module_members


def extract_consensus_edges(consensus_graph: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Return upper-triangle edge endpoints from a sparse graph.

    Inputs example:
        consensus_graph has nonzero edges (0, 1), (0, 2).
    Outputs example:
        edge_rows=array([0, 0]), edge_cols=array([1, 2]).
    """
    upper = sp.triu(consensus_graph, k=1).tocoo()
    return upper.row.astype(np.int32), upper.col.astype(np.int32)


def extract_edge_values(
    clr_networks: np.ndarray,
    presence: np.ndarray,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract edge-by-donor CLR weights and donor co-presence mask.

    Inputs example:
        edge_rows/edge_cols from extract_consensus_edges().
    Outputs example:
        weights=(n_edge, n_donor), present=(n_edge, n_donor).
    """
    n_edges = len(edge_rows)
    n_donors = clr_networks.shape[0]
    weights = np.zeros((n_edges, n_donors), dtype=np.float32)
    present = np.zeros((n_edges, n_donors), dtype=bool)
    for donor_index in tqdm(range(n_donors), desc="extract edge values", leave=False, disable=not show_progress):
        weights[:, donor_index] = clr_networks[donor_index, edge_rows, edge_cols]
        present[:, donor_index] = presence[donor_index, edge_rows] & presence[donor_index, edge_cols]
    return weights, present


def _select_topk_neighbors(weights: np.ndarray, k: int) -> np.ndarray:
    """Select top-k weighted neighbors for every row of a dense matrix.

    Inputs example:
        weights=(n_gene, n_gene) with diagonal ignored; k=20.
    Outputs example:
        np.ndarray(n_gene, k) of neighbor gene indices.
    """
    diagonal = np.diag(weights).copy()
    np.fill_diagonal(weights, -np.inf)
    neighbors = np.argpartition(-weights, kth=k - 1, axis=1)[:, :k].astype(np.int32)
    np.fill_diagonal(weights, diagonal)
    return neighbors


def _build_knn_graph(weights: np.ndarray, k: int, mode: str = "union", min_weight: float = 0.0) -> sp.csr_matrix:
    """Build a union or mutual kNN graph from a dense weight matrix.

    Inputs example:
        weights=(n_gene, n_gene), k=20, mode="mutual", min_weight=0.0.
    Outputs example:
        symmetric csr_matrix with selected kNN edges and stored edge weights.
    """
    n_genes = weights.shape[0]
    neighbors = _select_topk_neighbors(weights, k=k)
    rows = np.repeat(np.arange(n_genes, dtype=np.int32), k)
    cols = neighbors.reshape(-1)
    data = weights[rows, cols].astype(np.float32)
    keep = (data > 0) & (data >= max(float(min_weight), 0.0))
    rows, cols, data = rows[keep], cols[keep], data[keep]
    directed = sp.csr_matrix((data, (rows, cols)), shape=(n_genes, n_genes))
    if mode == "union":
        graph = directed.maximum(directed.T)
    elif mode == "mutual":
        graph = directed.minimum(directed.T)
    else:
        raise ValueError(f"Unknown kNN mode: {mode}")
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph.tocsr()


def _add_union_edges_to_mutual_graph(mutual_graph: sp.csr_matrix, union_graph: sp.csr_matrix, extra_union_edges_per_node: int, add_min_weight: float) -> sp.csr_matrix:
    """Add limited high-weight union-kNN edges to a mutual-kNN backbone.

    Inputs example:
        mutual_graph and union_graph from _build_knn_graph(); extra_union_edges_per_node=1.
    Outputs example:
        csr_matrix containing mutual edges plus selected symmetric union-edge additions.
    """
    if extra_union_edges_per_node <= 0:
        return mutual_graph.tocsr()
    rows, cols, data = [], [], []
    for row in range(union_graph.shape[0]):
        start, end = union_graph.indptr[row], union_graph.indptr[row + 1]
        if start == end:
            continue
        union_cols = union_graph.indices[start:end]
        union_weights = union_graph.data[start:end]
        m_start, m_end = mutual_graph.indptr[row], mutual_graph.indptr[row + 1]
        mutual_cols = set(mutual_graph.indices[m_start:m_end].tolist())
        is_new = np.array([col not in mutual_cols for col in union_cols], dtype=bool)
        candidate_cols = union_cols[is_new]
        candidate_weights = union_weights[is_new]
        if add_min_weight > 0:
            keep = candidate_weights >= add_min_weight
            candidate_cols = candidate_cols[keep]
            candidate_weights = candidate_weights[keep]
        if candidate_cols.size == 0:
            continue
        if candidate_cols.size > extra_union_edges_per_node:
            selected = np.argpartition(-candidate_weights, kth=extra_union_edges_per_node - 1)[:extra_union_edges_per_node]
            candidate_cols = candidate_cols[selected]
            candidate_weights = candidate_weights[selected]
        rows.append(np.full(candidate_cols.size, row, dtype=np.int32))
        cols.append(candidate_cols.astype(np.int32))
        data.append(candidate_weights.astype(np.float32))
    if not rows:
        return mutual_graph.tocsr()
    row_array = np.concatenate(rows)
    col_array = np.concatenate(cols)
    data_array = np.concatenate(data)
    added = sp.csr_matrix(
        (np.concatenate([data_array, data_array]), (np.concatenate([row_array, col_array]), np.concatenate([col_array, row_array]))),
        shape=mutual_graph.shape,
    )
    out = mutual_graph.maximum(added)
    out.setdiag(0)
    out.eliminate_zeros()
    return out.tocsr()


def _prune_graph_to_topk(graph: sp.csr_matrix, topk: int) -> sp.csr_matrix:
    """Keep at most topk weighted outgoing edges per node in a sparse graph.

    Inputs example:
        graph csr_matrix with weighted gene-gene edges; topk=15.
    Outputs example:
        csr_matrix with lower-weight per-row edges removed.
    """
    if topk <= 0:
        return graph.tocsr()
    graph = graph.tocsr()
    rows, cols, data = [], [], []
    for row in range(graph.shape[0]):
        start, end = graph.indptr[row], graph.indptr[row + 1]
        if start == end:
            continue
        row_cols = graph.indices[start:end]
        row_data = graph.data[start:end]
        if row_data.size > topk:
            selected = np.argpartition(-row_data, kth=topk - 1)[:topk]
            row_cols = row_cols[selected]
            row_data = row_data[selected]
        rows.append(np.full(row_cols.size, row, dtype=np.int32))
        cols.append(row_cols.astype(np.int32))
        data.append(row_data.astype(np.float32))
    if not rows:
        return sp.csr_matrix(graph.shape, dtype=np.float32)
    pruned = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=graph.shape)
    pruned.setdiag(0)
    pruned.eliminate_zeros()
    return pruned.tocsr()


def build_mknn_plus_graph(
    weights: np.ndarray,
    k: int = 20,
    extra_union_edges_per_node: int = 1,
    min_weight: float = 0.0,
    add_min_weight: float = 0.0,
    max_edges_per_node_after_pruning: int | None = None,
) -> sp.csr_matrix:
    """Build the mKNN+ graph used by the Grn workflow.

    Inputs example:
        weights is one donor's CLR matrix; k=20, extra_union_edges_per_node=1,
        max_edges_per_node_after_pruning=15.
    Outputs example:
        csr_matrix graph with mutual-kNN backbone plus limited union-edge additions.
    """
    union_graph = _build_knn_graph(weights, k=k, mode="union", min_weight=min_weight)
    mutual_graph = _build_knn_graph(weights, k=k, mode="mutual", min_weight=min_weight)
    out = _add_union_edges_to_mutual_graph(
        mutual_graph,
        union_graph,
        extra_union_edges_per_node=extra_union_edges_per_node,
        add_min_weight=add_min_weight,
    )
    if max_edges_per_node_after_pruning is not None and max_edges_per_node_after_pruning > 0:
        out = _prune_graph_to_topk(out, max_edges_per_node_after_pruning)
        out = out.maximum(out.T)
        out.setdiag(0)
        out.eliminate_zeros()
    return out.tocsr()


def _convert_csr_to_igraph(graph: sp.csr_matrix) -> ig.Graph:
    """Convert an undirected weighted CSR graph to igraph.

    Inputs example:
        graph is a symmetric csr_matrix consensus graph.
    Outputs example:
        igraph.Graph with one vertex per row and edge weights in es["weight"].
    """
    upper = sp.triu(graph, k=1).tocoo()
    igraph_graph = ig.Graph(n=upper.shape[0], edges=list(zip(upper.row.tolist(), upper.col.tolist())), directed=False)
    igraph_graph.es["weight"] = upper.data.astype(float).tolist()
    return igraph_graph


def _compute_leiden_partition(graph: sp.csr_matrix, resolution: float, seed: int = 0) -> tuple[np.ndarray, float]:
    """Run one Leiden partition on a weighted sparse graph.

    Inputs example:
        graph csr_matrix subgraph, resolution=1.0, seed=42.
    Outputs example:
        (labels=np.ndarray(n_node), modularity=float).
    """
    igraph_graph = _convert_csr_to_igraph(graph)
    partition = leidenalg.find_partition(
        igraph_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=float(resolution),
        seed=int(seed),
    )
    return np.array(partition.membership, dtype=np.int32), float(partition.modularity)


def _compute_label_modularity(graph: sp.csr_matrix, labels: np.ndarray) -> float:
    """Compute modularity for a fixed label assignment.

    Inputs example:
        graph csr_matrix and labels=np.ndarray(n_node) from Leiden.
    Outputs example:
        modularity float using edge weights when available.
    """
    igraph_graph = _convert_csr_to_igraph(graph)
    try:
        return float(igraph_graph.modularity(labels.tolist(), weights=igraph_graph.es["weight"]))
    except (KeyError, ValueError) as exc:
        message = str(exc).lower()
        if "weight" not in message:
            raise
        return float(igraph_graph.modularity(labels.tolist()))


def compute_recursive_leiden_labels(
    graph: sp.csr_matrix,
    base_res: float = 1.0,
    seed: int = 0,
    max_depth: int = 2,
    min_size_to_split: int = 300,
    max_module_fraction: float = 0.05,
    min_submodule_size: int = 40,
    resolution_multiplier: float = 1.25,
    min_split_modularity: float = 0.20,
    min_submodules: int = 2,
    verbose: bool = True,
) -> np.ndarray:
    """Recursively split large Leiden communities.

    Inputs example:
        graph is consensus_graph; base_res=1.0, max_depth=2, min_size_to_split=300.
    Outputs example:
        labels array assigning each graph node to a final module.
    """
    n_nodes = graph.shape[0]
    stack = [(np.arange(n_nodes, dtype=np.int32), 0)]
    labels = np.full(n_nodes, -1, dtype=np.int32)
    next_label = 0
    while stack:
        node_idx, depth = stack.pop()
        size = node_idx.size
        frac = size / n_nodes
        resolution = base_res * (resolution_multiplier ** depth)
        if depth >= max_depth or size < min_size_to_split or frac <= max_module_fraction:
            labels[node_idx] = next_label
            next_label += 1
            continue
        subgraph = graph[node_idx][:, node_idx]
        sub_labels, _ = _compute_leiden_partition(subgraph, resolution, seed + 1000 * depth)
        n_sub = sub_labels.max() + 1
        if n_sub < min_submodules:
            labels[node_idx] = next_label
            next_label += 1
            continue
        counts = np.bincount(sub_labels, minlength=n_sub)
        small = np.where(counts < min_submodule_size)[0]
        if small.size > 0:
            largest = counts.argmax()
            for label in small:
                sub_labels[sub_labels == label] = largest
            sub_labels = pd.factorize(sub_labels)[0].astype(np.int32)
            n_sub = sub_labels.max() + 1
        if n_sub < min_submodules or _compute_label_modularity(subgraph, sub_labels) < min_split_modularity:
            labels[node_idx] = next_label
            next_label += 1
            continue
        for label in range(n_sub):
            child = node_idx[sub_labels == label]
            if (depth + 1) < max_depth and child.size >= min_size_to_split and child.size / n_nodes > max_module_fraction:
                stack.append((child, depth + 1))
            else:
                labels[child] = next_label
                next_label += 1
    labels = pd.factorize(labels)[0].astype(np.int32)
    if verbose:
        sizes = sorted(np.bincount(labels).tolist(), reverse=True)
        print(f"[Leiden] DONE: {len(sizes)} modules, max={sizes[0]}, median={np.median(sizes):.0f}")
    return labels


__all__ = [
    "compute_clr_networks",
    "compute_consensus_clr",
    "build_donor_support_graphs",
    "detect_graph_modules",
    "extract_consensus_edges",
    "extract_edge_values",
    "build_mknn_plus_graph",
    "compute_recursive_leiden_labels",
]
