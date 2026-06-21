"""Similarity and embedding aggregation utilities for rough migration.

Paper context: downstream analyses aggregate contextual gene embeddings within
biological contexts and compute gene-gene cosine similarity for cell-type-
specific embedding networks, marker enrichment, and related analyses.
"""
from __future__ import annotations

from collections import defaultdict
import gc
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch
from tqdm.auto import tqdm

from .config import SimilarityConfig


def flatten_batched_embeddings(embeddings: List[torch.Tensor]) -> List[np.ndarray]:
    """
    Flatten batched embeddings into a list of numpy arrays.
    
    Args:
        embeddings: List of batch embeddings (each batch contains multiple tensors)
        
    Returns:
        Flattened list of embeddings as numpy arrays
    """
    flattened_embeddings = []
    for batch_embeddings in embeddings:
        for tensor in batch_embeddings:
            flattened_embeddings.append(tensor.numpy())
    return flattened_embeddings


def aggregate_gene_embeddings(
    gene_embeddings: List[np.ndarray],
    gene_symbols: List[np.ndarray],
    gene_embedding_sums: Optional[dict[str, dict[str, int | np.ndarray]]] = None
) -> dict[str, dict[str, int | np.ndarray]]:
    """
    Accumulate gene embeddings by summing embeddings for the same gene.
    
    Args:
        gene_embeddings: List of embedding arrays
        gene_symbols: List of gene symbol arrays corresponding to embeddings
        gene_embedding_sums: Optional existing dictionary to accumulate into
        
    Returns:
        Dictionary mapping gene symbols to {'count': int, 'embedding_sum': array}
    """
    if gene_embedding_sums is None:
        gene_embedding_sums = {}

    for embeddings, symbols in zip(gene_embeddings, gene_symbols):
        for i, gene in enumerate(symbols):
            if gene not in gene_embedding_sums:
                gene_embedding_sums[gene] = {'count': 0, 'embedding_sum': np.zeros_like(embeddings[i])}
            gene_embedding_sums[gene]['count'] += 1
            gene_embedding_sums[gene]['embedding_sum'] += embeddings[i]
    return gene_embedding_sums


def _ordered_unique(values: List[Any]) -> npt.NDArray[np.object_]:
    return np.asarray(list(dict.fromkeys(values)), dtype=object)


def _gather_cell_embeddings(
    embeddings: Union[List[np.ndarray], npt.NDArray[np.floating]],
    record_indices: List[int],
) -> np.ndarray:
    """Select embeddings for one cell from either a list or a stacked matrix."""
    if isinstance(embeddings, np.ndarray):
        if embeddings.ndim != 2:
            raise ValueError(
                "When `embeddings_list` is a numpy array, it must have shape (n_records, embedding_dim)."
            )
        return embeddings[record_indices]
    return np.stack([embeddings[i] for i in record_indices], axis=0)


def compute_gene_cosine_matrix(
    meta_rows: List[dict[str, Any]], 
    embeddings_list: Union[List[np.ndarray], npt.NDArray[np.floating]],
    gene_col: str | None = None,
    cell_col: str | None = None,
    diagonal_value: float | None = None,
    tqdm_disable: bool | None = None,
    log_disable: bool | None = None,
    device: str | None = None,
    config: SimilarityConfig | None = None,
) -> Tuple[npt.NDArray[np.str_], torch.Tensor]:
    """
    Calculate cosine similarity matrix by cell batch accumulation.
    
    This function computes pairwise cosine similarities between genes by accumulating
    contributions from individual cells. Memory efficient for large datasets.
    
    Args:
        meta_rows: List of metadata dictionaries containing gene and cell information
        embeddings_list: Either a list of embedding arrays corresponding to
            meta_rows, or a stacked 2D numpy array with shape
            (len(meta_rows), embedding_dim)
        gene_col: Column name for gene symbols in metadata
        cell_col: Column name for cell identifiers in metadata
        diagonal_value: Value to set on the diagonal of similarity matrix
        device: Device to use for computation ('cuda' or 'cpu')
        
    Returns:
        Tuple of (genes, cosine_similarity_matrix)
        - genes: Array of unique gene symbols
        - cosine_similarity_matrix: Tensor of shape (n_genes, n_genes) containing similarities
    """
    config = config or SimilarityConfig()
    gene_col = gene_col or config.gene_col
    cell_col = cell_col or config.cell_col
    diagonal_value = config.diagonal_value if diagonal_value is None else diagonal_value
    tqdm_disable = config.tqdm_disable if tqdm_disable is None else tqdm_disable
    log_disable = config.log_disable if log_disable is None else log_disable
    device = device or config.device

    torch_device = torch.device(device if torch.cuda.is_available() else 'cpu')

    if not log_disable:
        print(f"Using device: {torch_device}")

    if len(embeddings_list) != len(meta_rows):
        raise ValueError(
            "`embeddings_list` and `meta_rows` must have the same number of records."
        )

    if not log_disable:
        print("Preparing metadata and indices...")
    genes = _ordered_unique([row[gene_col] for row in meta_rows])

    gene_to_index = {gene: index for index, gene in enumerate(genes)}
    n_genes = len(genes)

    record_gene_indices = np.array(
        [gene_to_index[row[gene_col]] for row in meta_rows],
        dtype=np.int64,
    )

    if not log_disable:
        print("Grouping records by Cell...")

    cell_to_record_indices: dict[Any, list[int]] = defaultdict(list)
    for record_index, row in enumerate(tqdm(meta_rows, disable=tqdm_disable, leave=False, position=3)):
        cell_to_record_indices[row[cell_col]].append(record_index)

    if not log_disable:
        print("Calculating cosine similarity matrix by Cell-Batch accumulation...")

    cosine_similarity_tensor = torch.zeros((n_genes, n_genes), device=torch_device, dtype=torch.float32)
    gene_squared_norm_sum = torch.zeros(n_genes, device=torch_device, dtype=torch.float32)

    for record_indices in tqdm(
        cell_to_record_indices.values(),
        disable=tqdm_disable,
        leave=False,
        position=4,
    ):
        gene_indices = record_gene_indices[record_indices]
        cell_embeddings = _gather_cell_embeddings(embeddings_list, record_indices)

        gene_index_tensor = torch.from_numpy(gene_indices).to(torch_device)
        cell_embedding_tensor = torch.from_numpy(cell_embeddings).to(torch_device, dtype=torch.float32)
        local_similarity = torch.mm(cell_embedding_tensor, cell_embedding_tensor.t())

        grid_rows, grid_cols = torch.meshgrid(gene_index_tensor, gene_index_tensor, indexing='ij')
        cosine_similarity_tensor.index_put_(
            (grid_rows.ravel(), grid_cols.ravel()),
            local_similarity.ravel(),
            accumulate=True,
        )
        gene_squared_norm_sum.index_put_(
            (gene_index_tensor,),
            (cell_embedding_tensor**2).sum(dim=1),
            accumulate=True,
        )

        del gene_index_tensor, cell_embedding_tensor, local_similarity, grid_rows, grid_cols

    del cell_to_record_indices, embeddings_list, meta_rows
    gc.collect()
    if torch_device.type == 'cuda':
        torch.cuda.empty_cache()

    norms = torch.sqrt(gene_squared_norm_sum)
    norms[norms == 0] = config.zero_norm_epsilon
    cosine_similarity_tensor.div_(norms.unsqueeze(1)).div_(norms.unsqueeze(0))
    cosine_similarity_tensor.clamp_(-1.0, 1.0)
    cosine_similarity_tensor.fill_diagonal_(diagonal_value)
    cosine_similarity_matrix = cosine_similarity_tensor.cpu()

    del cosine_similarity_tensor, gene_squared_norm_sum, norms
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return genes, cosine_similarity_matrix
