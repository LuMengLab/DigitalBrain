"""Size-matched null distributions and empirical permutation inference."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Literal

from joblib import Parallel, delayed
import numpy as np
import numpy.typing as npt

from ._core import (
    _mean_external_similarity,
    _mean_internal_similarity,
    _validate_similarity_matrix,
)
from ._models import NullDistribution


Alternative = Literal["greater", "less", "two-sided"]
RandomState = int | np.random.Generator | None


def _validate_positive_int(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_n_jobs(n_jobs: int) -> None:
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TypeError("n_jobs must be an integer")
    if n_jobs == 0:
        raise ValueError("n_jobs must not be zero")


def _coerce_rng(seed: RandomState) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def _normalize_set_sizes(set_sizes: int | Iterable[int], n_genes: int) -> tuple[int, ...]:
    if isinstance(set_sizes, bool):
        raise TypeError("set_sizes must contain integers")
    if isinstance(set_sizes, int):
        values = (set_sizes,)
    else:
        values = tuple(set_sizes)
    if not values:
        raise ValueError("set_sizes must not be empty")

    for size in values:
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError("set_sizes must contain integers")
        if size < 2 or size > n_genes:
            raise ValueError(f"set size must be between 2 and {n_genes}, got {size}")
    return tuple(sorted(set(values)))


def _score_sample(
    matrix: npt.NDArray[np.float64],
    indices: npt.NDArray[np.intp],
    include_external: bool,
) -> tuple[float, float | None]:
    return (
        _mean_internal_similarity(matrix, indices),
        _mean_external_similarity(matrix, indices) if include_external else None,
    )


def build_size_matched_null_distributions(
    similarity_matrix: npt.ArrayLike,
    set_sizes: int | Iterable[int],
    *,
    n_permutations: int = 1000,
    include_external: bool = False,
    seed: RandomState = None,
    n_jobs: int = 1,
) -> dict[int, NullDistribution]:
    """Generate one reusable null distribution for each unique gene-set size."""
    _validate_positive_int(n_permutations, name="n_permutations")
    _validate_n_jobs(n_jobs)
    matrix = _validate_similarity_matrix(similarity_matrix)
    normalized_set_sizes = _normalize_set_sizes(set_sizes, matrix.shape[0])
    rng = _coerce_rng(seed)

    null_sample_indices = {
        size: tuple(
            np.asarray(
                rng.choice(matrix.shape[0], size=size, replace=False),
                dtype=np.intp,
            )
            for _ in range(n_permutations)
        )
        for size in normalized_set_sizes
    }

    null_distributions: dict[int, NullDistribution] = {}
    for size in normalized_set_sizes:
        sample_indices = null_sample_indices[size]
        if n_jobs == 1:
            scores = [
                _score_sample(matrix, indices, include_external)
                for indices in sample_indices
            ]
        else:
            scores = Parallel(n_jobs=n_jobs)(
                delayed(_score_sample)(matrix, indices, include_external)
                for indices in sample_indices
            )

        internal = np.asarray([score[0] for score in scores], dtype=float)
        external_values = [score[1] for score in scores]
        external = None
        if include_external and size < matrix.shape[0]:
            external = np.asarray(external_values, dtype=float)
        null_distributions[size] = NullDistribution(
            set_size=size,
            internal_scores=internal,
            external_scores=external,
            n_permutations=n_permutations,
        )
    return null_distributions


def _validate_alternative(alternative: str) -> Alternative:
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError(
            "alternative must be 'greater', 'less', or 'two-sided'",
        )
    return alternative  # type: ignore[return-value]


def _validate_observed_and_null(
    observed: float,
    null_scores: npt.ArrayLike,
) -> tuple[float, npt.NDArray[np.float64]]:
    observed_value = float(observed)
    null_scores = np.asarray(null_scores, dtype=float)
    if null_scores.ndim != 1 or null_scores.size == 0:
        raise ValueError("null_scores must be a non-empty one-dimensional array")
    if not np.isfinite(observed_value) or not np.all(np.isfinite(null_scores)):
        raise ValueError("observed and null_scores must contain only finite values")
    return observed_value, null_scores


def empirical_p_value(
    observed: float,
    null_scores: npt.ArrayLike,
    *,
    alternative: Alternative = "greater",
) -> float:
    """Compare one observed statistic with an empirical null distribution."""
    alternative = _validate_alternative(alternative)
    observed_value, null_scores = _validate_observed_and_null(observed, null_scores)

    if alternative == "greater":
        count = np.count_nonzero(null_scores >= observed_value)
    elif alternative == "less":
        count = np.count_nonzero(null_scores <= observed_value)
    else:
        center = float(np.mean(null_scores))
        count = np.count_nonzero(
            np.abs(null_scores - center) >= abs(observed_value - center),
        )
    return float((count + 1) / (null_scores.size + 1))


def compute_aggregate_permutation_p_value(
    observed_scores: npt.ArrayLike,
    null_scores_by_gene_set: npt.ArrayLike | Sequence[npt.ArrayLike],
    *,
    metric: Callable[..., npt.ArrayLike] = np.mean,
    alternative: Alternative = "two-sided",
    seed: RandomState = None,
) -> float:
    """Test an aggregate of gene-set scores against row-wise null_scores samples."""
    alternative = _validate_alternative(alternative)
    observed = np.asarray(observed_scores, dtype=float)
    null_scores = np.asarray(null_scores_by_gene_set, dtype=float)
    if observed.ndim != 1 or observed.size == 0:
        raise ValueError("observed_scores must be a non-empty one-dimensional array")
    if null_scores.ndim != 2 or null_scores.shape[0] != observed.size or null_scores.shape[1] == 0:
        raise ValueError(
            "null_scores_by_gene_set must have shape "
            "(len(observed_scores), n_permutations)",
        )
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(null_scores)):
        raise ValueError("observed and null scores must contain only finite values")

    rng = _coerce_rng(seed)
    permutation_indices = np.argsort(rng.random(null_scores.shape), axis=1)
    shuffled = np.take_along_axis(null_scores, permutation_indices, axis=1)

    observed_stat = float(metric(observed))
    null_stats = np.asarray(metric(shuffled.T, axis=1), dtype=float)
    if null_stats.shape != (null_scores.shape[1],):
        raise ValueError("metric must return one aggregate value per permutation")
    return empirical_p_value(
        observed_stat,
        null_stats,
        alternative=alternative,
    )


__all__ = [
    "compute_aggregate_permutation_p_value",
    "empirical_p_value",
    "build_size_matched_null_distributions",
]
