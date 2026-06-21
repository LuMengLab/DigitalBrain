"""Public API for gene-set coherence calculations."""

from ._batch import score_gene_sets
from ._core import score_gene_set
from ._models import GeneSetScore, NamedGeneSet, NullDistribution
from ._permutation import (
    compute_aggregate_permutation_p_value,
    empirical_p_value,
    build_size_matched_null_distributions,
)

__all__ = [
    "GeneSetScore",
    "NamedGeneSet",
    "NullDistribution",
    "compute_aggregate_permutation_p_value",
    "empirical_p_value",
    "build_size_matched_null_distributions",
    "score_gene_set",
    "score_gene_sets",
]
