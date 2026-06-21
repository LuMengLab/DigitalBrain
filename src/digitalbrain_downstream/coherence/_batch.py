"""Batch orchestration for named gene-set coherence scores."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from joblib import Parallel, delayed
import numpy.typing as npt

from ._core import (
    _prepare_similarity_inputs,
    _score_gene_set_prepared,
    _validate_min_genes,
)
from ._models import GeneSetScore, NamedGeneSet
from ._permutation import _validate_n_jobs


def score_gene_sets(
    gene_symbols: Sequence[object],
    similarity_matrix: npt.ArrayLike,
    gene_sets: Iterable[NamedGeneSet],
    *,
    min_genes: int = 2,
    include_external: bool = False,
    n_jobs: int = 1,
) -> list[GeneSetScore]:
    """Compute coherence statistics for named gene sets in input order."""
    _validate_min_genes(min_genes)
    _validate_n_jobs(n_jobs)
    items = list(gene_sets)
    if any(not isinstance(gene_set, NamedGeneSet) for gene_set in items):
        raise TypeError("gene_sets must contain only NamedGeneSet instances")

    matrix, gene_index = _prepare_similarity_inputs(gene_symbols, similarity_matrix)
    if n_jobs == 1:
        return [
            _score_gene_set_prepared(
                matrix,
                gene_index,
                gene_set,
                min_genes=min_genes,
                include_external=include_external,
            )
            for gene_set in items
        ]
    return Parallel(n_jobs=n_jobs)(
        delayed(_score_gene_set_prepared)(
            matrix,
            gene_index,
            gene_set,
            min_genes=min_genes,
            include_external=include_external,
        )
        for gene_set in items
    )


__all__ = ["score_gene_sets"]
