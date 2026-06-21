"""SWD age-drift scoring and permutation computations for gene embeddings."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Sequence
from numbers import Integral
from typing import Any

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from digitalbrain_downstream.utils.swd import sliced_wasserstein_distance


GeneBinTask = tuple[Sequence[int], int, Any, Any]
GeneBinCloud = tuple[Any, list[np.ndarray], Any]


def _derive_gene_seed(
    base_seed: int | None,
    gene: Any,
    cell_type: Any,
) -> int | None:
    if base_seed is None:
        return None
    seed_material = f"{int(base_seed)}\0{gene!s}\0{cell_type!s}".encode()
    digest = hashlib.blake2b(seed_material, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def iter_gene_bin_clouds(
    task_args: Sequence[GeneBinTask],
    embedding_array: object,
) -> Iterator[GeneBinCloud]:
    """Yield per-gene bin matrices from one concatenated embedding array."""
    embeddings = np.asarray(embedding_array)
    if embeddings.ndim != 2:
        raise ValueError(f"embedding_array must be 2D, got shape {embeddings.shape}.")
    global_cursor = 0
    embedding_count = len(embeddings)

    for bin_lengths, total_length, gene, cell_type in task_args:
        if isinstance(total_length, bool) or not isinstance(total_length, Integral):
            raise TypeError(
                f"total_length for gene {gene!r} must be a non-negative integer.",
            )
        total_length = int(total_length)
        if total_length < 0:
            raise ValueError(
                f"total_length for gene {gene!r} must be non-negative.",
            )

        normalized_lengths: list[int] = []
        for bin_index, bin_length in enumerate(bin_lengths):
            if isinstance(bin_length, bool) or not isinstance(bin_length, Integral):
                raise TypeError(
                    f"Bin length {bin_index} for gene {gene!r} must be "
                    "a non-negative integer.",
                )
            bin_length = int(bin_length)
            if bin_length < 0:
                raise ValueError(
                    f"Bin length {bin_index} for gene {gene!r} must be "
                    "non-negative.",
                )
            normalized_lengths.append(bin_length)

        bin_total = sum(normalized_lengths)
        if bin_total != total_length:
            raise ValueError(
                f"Inconsistent lengths for gene {gene!r}: "
                f"sum(bin_lengths)={bin_total}, total_length={total_length}.",
            )
        if global_cursor + total_length > embedding_count:
            raise ValueError(
                f"Embedding data ends inside gene {gene!r}: need "
                f"{total_length} rows from offset {global_cursor}, but only "
                f"{embedding_count - global_cursor} remain.",
            )

        bin_matrices = []
        for bin_length in normalized_lengths:
            end_index = global_cursor + bin_length
            bin_matrices.append(embeddings[global_cursor:end_index])
            global_cursor = end_index
        yield gene, bin_matrices, cell_type


def compute_gene_cloud_swd_score(
    gene: Any,
    bin_matrices: Sequence[np.ndarray],
    cell_type: Any,
    *,
    n_permutations: int = 100,
    seed: int | None = None,
    base_seed: int | None = 42,
    n_projections: int = 100,
    projection_reduce: str = "mean",
    eps: float = 1e-12,
) -> tuple[Any, float, float, Any]:
    """Compute one gene's mean bin-pair SWD and empirical p-value."""
    if projection_reduce not in {"mean", "median"}:
        raise ValueError("projection_reduce must be 'mean' or 'median'.")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, Integral):
        raise TypeError("n_permutations must be a non-negative integer.")
    n_permutations = int(n_permutations)
    resolved_seed = (
        seed
        if seed is not None
        else _derive_gene_seed(base_seed, gene, cell_type)
    )

    def mean_pairwise_distance(bin_matrices: Sequence[np.ndarray]) -> float:
        clouds = [matrix for matrix in bin_matrices if matrix.shape[0] > 0]
        distances = [
            sliced_wasserstein_distance(
                clouds[i],
                clouds[j],
                n_projections=n_projections,
                seed=resolved_seed,
                projection_reduce=projection_reduce,
                eps=eps,
            )
            for i in range(len(clouds))
            for j in range(i + 1, len(clouds))
        ]
        return float(np.mean(distances)) if distances else 0.0

    observed_swd = mean_pairwise_distance(bin_matrices)
    if n_permutations <= 0:
        return gene, observed_swd, np.nan, cell_type

    bin_sizes = [matrix.shape[0] for matrix in bin_matrices]
    valid_bin_matrices = [matrix for matrix in bin_matrices if matrix.shape[0] > 0]
    if not valid_bin_matrices:
        return gene, 0.0, 1.0, cell_type
    pooled_embeddings = np.vstack(valid_bin_matrices)
    rng = np.random.default_rng(resolved_seed)
    null_ge_observed_count = 0

    for _ in range(n_permutations):
        permutation = rng.permutation(pooled_embeddings.shape[0])
        permuted_matrices = []
        cursor = 0
        for bin_size in bin_sizes:
            indices = permutation[cursor : cursor + bin_size]
            permuted_matrices.append(pooled_embeddings[indices])
            cursor += bin_size
        if mean_pairwise_distance(permuted_matrices) >= observed_swd:
            null_ge_observed_count += 1

    p_value = (null_ge_observed_count + 1) / (n_permutations + 1)
    return gene, observed_swd, p_value, cell_type


def compute_gene_swd_variability_table(
    gene_data_iterator: Iterable[GeneBinCloud],
    *,
    n_jobs: int = -1,
    verbose: int = 5,
    total_genes: int | None = None,
    n_permutations: int = 100,
    base_seed: int | None = 42,
    n_projections: int = 100,
    projection_reduce: str = "mean",
    eps: float = 1e-12,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Compute gene SWD scores in parallel and return a sorted table."""
    tasks = (
        delayed(compute_gene_cloud_swd_score)(
            name,
            bin_matrices,
            cell_type,
            n_permutations=n_permutations,
            base_seed=base_seed,
            n_projections=n_projections,
            projection_reduce=projection_reduce,
            eps=eps,
        )
        for name, bin_matrices, cell_type in gene_data_iterator
    )
    # return_as="generator" yields each score_table as its task finishes, so the
    # progress bar tracks completion instead of joblib's up-front dispatch.
    results_iterator = Parallel(
        n_jobs=n_jobs,
        verbose=verbose,
        return_as="generator",
    )(tasks)
    if show_progress:
        results_iterator = tqdm(results_iterator, total=total_genes, desc="Computing")
    results = list(results_iterator)
    score_table = pd.DataFrame(
        results,
        columns=["gene", "variability_score", "p_value", "cell_type"],
    )
    return score_table.sort_values(
        ["p_value", "variability_score"],
        ascending=[True, False],
    ).reset_index(drop=True)


def compute_gene_swd_by_bins(
    task_args: Sequence[GeneBinTask],
    embedding_array: object,
    *,
    n_jobs: int = 80,
    verbose: int = 0,
    total_genes: int | None = None,
    n_permutations: int = 1000,
    base_seed: int | None = 42,
    n_projections: int = 100,
    projection_reduce: str = "mean",
    eps: float = 1e-12,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Compute per-gene SWD variability scores without writing output files."""
    return compute_gene_swd_variability_table(
        iter_gene_bin_clouds(task_args, embedding_array),
        n_jobs=n_jobs,
        verbose=verbose,
        total_genes=len(task_args) if total_genes is None else total_genes,
        n_permutations=n_permutations,
        base_seed=base_seed,
        n_projections=n_projections,
        projection_reduce=projection_reduce,
        eps=eps,
        show_progress=show_progress,
    )


def compute_gene_swd_permutation_score(
    gene: Any,
    bin_matrices: Sequence[np.ndarray],
    cell_type: Any,
    **kwargs: Any,
) -> tuple[Any, float, float, Any]:
    """Convenience entry point for one gene's SWD permutation test."""
    return compute_gene_cloud_swd_score(
        gene,
        bin_matrices,
        cell_type,
        **kwargs,
    )
