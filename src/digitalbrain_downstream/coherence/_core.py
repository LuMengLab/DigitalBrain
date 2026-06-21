"""Deterministic NumPy computations for gene-set coherence."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from ._models import GeneSetScore, NamedGeneSet


_SYMMETRY_RTOL = 1e-7
_SYMMETRY_ATOL = 1e-8


def _normalize_gene_symbol(value: object) -> str:
    return str(value).upper()


def _build_gene_index(gene_symbols: Sequence[object]) -> tuple[tuple[str, ...], dict[str, int]]:
    normalized = tuple(_normalize_gene_symbol(gene) for gene in gene_symbols)
    if any(not gene for gene in normalized):
        raise ValueError("gene_symbols must not contain empty symbols")

    seen: set[str] = set()
    duplicates: set[str] = set()
    for gene in normalized:
        if gene in seen:
            duplicates.add(gene)
        seen.add(gene)
    if duplicates:
        preview = ", ".join(sorted(duplicates)[:5])
        raise ValueError(f"gene_symbols contain duplicates after normalization: {preview}")
    return normalized, {gene: index for index, gene in enumerate(normalized)}


def _validate_similarity_matrix(
    similarity_matrix: npt.ArrayLike,
    *,
    expected_size: int | None = None,
) -> npt.NDArray[np.float64]:
    matrix = np.asarray(similarity_matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("similarity_matrix must be a square two-dimensional array")
    if expected_size is not None and matrix.shape[0] != expected_size:
        raise ValueError(
            "similarity_matrix size must match the number of gene_symbols",
        )
    if not np.issubdtype(matrix.dtype, np.number) or np.issubdtype(
        matrix.dtype,
        np.complexfloating,
    ):
        raise TypeError("similarity_matrix must contain real numeric values")

    matrix = matrix.astype(float, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("similarity_matrix must contain only finite values")
    if not np.allclose(
        matrix,
        matrix.T,
        rtol=_SYMMETRY_RTOL,
        atol=_SYMMETRY_ATOL,
    ):
        raise ValueError("similarity_matrix must be symmetric within floating tolerance")
    return matrix


def _prepare_similarity_inputs(
    gene_symbols: Sequence[object],
    similarity_matrix: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], dict[str, int]]:
    _, gene_index = _build_gene_index(gene_symbols)
    matrix = _validate_similarity_matrix(
        similarity_matrix,
        expected_size=len(gene_index),
    )
    return matrix, gene_index


def _deduplicate_normalized_genes(genes: Iterable[object]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_normalize_gene_symbol(gene) for gene in genes))


def _match_gene_set(
    gene_set: NamedGeneSet,
    gene_index: dict[str, int],
) -> tuple[tuple[str, ...], npt.NDArray[np.intp]]:
    query_genes = _deduplicate_normalized_genes(gene_set.genes)
    matched_genes = tuple(gene for gene in query_genes if gene in gene_index)
    indices = np.fromiter(
        (gene_index[gene] for gene in matched_genes),
        dtype=np.intp,
        count=len(matched_genes),
    )
    return matched_genes, indices


def _mean_internal_similarity(
    matrix: npt.NDArray[np.float64],
    indices: npt.NDArray[np.intp],
) -> float:
    submatrix = matrix[np.ix_(indices, indices)]
    upper = submatrix[np.triu_indices(indices.size, k=1)]
    return float(np.mean(upper))


def _mean_external_similarity(
    matrix: npt.NDArray[np.float64],
    indices: npt.NDArray[np.intp],
) -> float | None:
    if indices.size == matrix.shape[0]:
        return None
    mask = np.ones(matrix.shape[0], dtype=bool)
    mask[indices] = False
    return float(np.mean(matrix[np.ix_(indices, np.flatnonzero(mask))]))


def _validate_min_genes(min_genes: int) -> None:
    if isinstance(min_genes, bool) or not isinstance(min_genes, int):
        raise TypeError("min_genes must be an integer")
    if min_genes < 2:
        raise ValueError("min_genes must be at least 2")


def _score_gene_set_prepared(
    matrix: npt.NDArray[np.float64],
    gene_index: dict[str, int],
    gene_set: NamedGeneSet,
    *,
    min_genes: int,
    include_external: bool,
) -> GeneSetScore:
    if not isinstance(gene_set, NamedGeneSet):
        raise TypeError("gene_set must be a NamedGeneSet")

    matched_genes, indices = _match_gene_set(gene_set, gene_index)
    if indices.size < min_genes:
        return GeneSetScore(
            gene_set=gene_set,
            matched_genes=matched_genes,
            n_input=len(gene_set.genes),
            n_matched=indices.size,
            internal_mean=None,
            external_mean=None,
            status="insufficient_genes",
        )

    return GeneSetScore(
        gene_set=gene_set,
        matched_genes=matched_genes,
        n_input=len(gene_set.genes),
        n_matched=indices.size,
        internal_mean=_mean_internal_similarity(matrix, indices),
        external_mean=(
            _mean_external_similarity(matrix, indices) if include_external else None
        ),
        status="ok",
    )


def score_gene_set(
    gene_symbols: Sequence[object],
    similarity_matrix: npt.ArrayLike,
    gene_set: NamedGeneSet,
    *,
    min_genes: int = 2,
    include_external: bool = False,
) -> GeneSetScore:
    """Compute deterministic coherence statistics for one named gene set."""
    _validate_min_genes(min_genes)
    matrix, gene_index = _prepare_similarity_inputs(gene_symbols, similarity_matrix)
    return _score_gene_set_prepared(
        matrix,
        gene_index,
        gene_set,
        min_genes=min_genes,
        include_external=include_external,
    )


__all__ = ["score_gene_set"]
