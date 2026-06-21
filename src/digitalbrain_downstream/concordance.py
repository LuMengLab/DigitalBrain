"""Core embedding-expression concordance utilities.

Paper context: gene proximity in DigitalBrain embedding space is compared with
single-cell and donor-pseudobulk Spearman expression correlations to evaluate
transcriptional coordination.

This module intentionally contains only reusable numerical helpers. Dataset
loading, pseudobulk preprocessing, plotting, and file output live in example
notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ConcordanceConfig",
    "compute_batch_spearmanr_with_p",
    "bin_similarity_correlation_pairs",
    "compare_similarity_with_expression_correlation",
    "compute_expression_correlation_matrix",
]


@dataclass
class ConcordanceConfig:
    default_mode: str = "cell_resolution"
    pseudobulk_cosine_threshold: float = 0.05
    positive_epsilon: float = 1e-8
    denominator_epsilon: float = 1e-8
    default_bins: int = 25


def _as_2d_numeric_array(value, *, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array.")
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values.")
    return arr


def _as_square_numeric_matrix(value, *, name: str) -> np.ndarray:
    matrix = _as_2d_numeric_array(value, name=name)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square matrix.")
    return matrix


def _as_1d_numeric_array(value, *, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array.")
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values.")
    return arr


_VALID_MODES = ("cell_resolution", "pseudobulk")


def compute_expression_correlation_matrix(expression_matrix) -> np.ndarray:
    """Compute a gene-gene Spearman expression-correlation matrix.

    `expression_matrix` is expected to have shape `n_observations x n_genes`, where
    observations are cells for cell-resolution analysis or donors for
    pseudobulk analysis.
    """
    expression_matrix = _as_2d_numeric_array(expression_matrix, name="expression_matrix")
    ranked_expression_matrix = stats.rankdata(expression_matrix, axis=0)
    spearman_correlation_matrix = np.corrcoef(ranked_expression_matrix, rowvar=False)
    return spearman_correlation_matrix


def compare_similarity_with_expression_correlation(
    cosine_similarity_matrix,
    spearman_correlation_matrix,
    mode: str | None = None,
    config: ConcordanceConfig | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compare embedding similarity with expression correlation.

    The filtering rules intentionally match the original notebook-migration
    script:

    - `cell_resolution`: retain pairs with positive cosine and positive
      expression correlation.
    - `pseudobulk`: clip negative values to zero, then retain pairs with
      cosine similarity above `config.pseudobulk_cosine_threshold`.

    Returns `(concordance_r, concordance_p_value, cosine_values, spearman_values)`. When fewer than
    two pairs survive filtering, the meta correlation and p-value are `nan`.
    """
    config = config or ConcordanceConfig()
    mode = mode or config.default_mode
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}.")

    cosine_similarity_matrix = _as_square_numeric_matrix(
        cosine_similarity_matrix,
        name="cosine_similarity_matrix",
    )
    spearman_correlation_matrix = _as_square_numeric_matrix(
        spearman_correlation_matrix,
        name="spearman_correlation_matrix",
    )
    if cosine_similarity_matrix.shape != spearman_correlation_matrix.shape:
        raise ValueError(
            "Shape mismatch between cosine similarity and Spearman correlation matrices.",
        )

    upper_triangle_indices = np.triu_indices_from(cosine_similarity_matrix, k=1)
    cosine_values = cosine_similarity_matrix[upper_triangle_indices]
    spearman_values = spearman_correlation_matrix[upper_triangle_indices]

    if mode == "pseudobulk":
        filtered_cosine_values = np.maximum(cosine_values, 0)
        filtered_spearman_values = np.maximum(spearman_values, 0)
        mask = filtered_cosine_values > config.pseudobulk_cosine_threshold
        filtered_cosine_values = filtered_cosine_values[mask]
        filtered_spearman_values = filtered_spearman_values[mask]
    else:
        mask = (
            (cosine_values > config.positive_epsilon)
            & (spearman_values > config.positive_epsilon)
        )
        filtered_cosine_values = cosine_values[mask]
        filtered_spearman_values = spearman_values[mask]

    if filtered_cosine_values.size < 2:
        return np.nan, np.nan, filtered_cosine_values, filtered_spearman_values

    concordance_r, concordance_p_value = stats.spearmanr(filtered_cosine_values, filtered_spearman_values)
    return concordance_r, concordance_p_value, filtered_cosine_values, filtered_spearman_values


def bin_similarity_correlation_pairs(
    similarity_values,
    correlation_values,
    n_bins: int | None = None,
    config: ConcordanceConfig | None = None,
) -> pd.DataFrame:
    """Summarize gene-pair similarity and correlation values by equal-width bins."""
    config = config or ConcordanceConfig()
    n_bins = config.default_bins if n_bins is None else n_bins

    similarity_values = _as_1d_numeric_array(similarity_values, name="similarity_values")
    correlation_values = _as_1d_numeric_array(correlation_values, name="correlation_values")
    if similarity_values.shape != correlation_values.shape:
        raise ValueError("similarity_values and correlation_values must have the same shape.")

    pair_table = pd.DataFrame(
        {"similarity": similarity_values, "correlation": correlation_values},
    )
    pair_table = pair_table.dropna()
    pair_table["bin"] = pd.cut(pair_table["similarity"], bins=n_bins)

    def quantile_75(values):
        return values.quantile(0.75)

    def quantile_25(values):
        return values.quantile(0.25)

    bin_summary_table = pair_table.groupby("bin", observed=True).agg(
        {
            "similarity": "mean",
            "correlation": [
                "mean",
                "sem",
                "min",
                "max",
                quantile_75,
                quantile_25,
                "count",
            ],
        },
    )
    bin_summary_table.columns = [
        "similarity_mean",
        "correlation_mean",
        "correlation_sem",
        "correlation_min",
        "correlation_max",
        "correlation_p75",
        "correlation_p25",
        "correlation_count",
    ]
    bin_summary_table = bin_summary_table.dropna()

    bin_left = bin_summary_table.index.map(lambda i: i.left)
    bin_right = bin_summary_table.index.map(lambda i: i.right)

    return pd.DataFrame(
        {
            "cosine_bin_left": np.asarray(bin_left, dtype=float),
            "cosine_bin_right": np.asarray(bin_right, dtype=float),
            "n_pairs": bin_summary_table["correlation_count"].astype(int).to_numpy(),
            "cosine_mean": bin_summary_table["similarity_mean"].to_numpy(),
            "spearman_mean": bin_summary_table["correlation_mean"].to_numpy(),
            "spearman_sem": bin_summary_table["correlation_sem"].to_numpy(),
            "spearman_min": bin_summary_table["correlation_min"].to_numpy(),
            "spearman_q25": bin_summary_table["correlation_p25"].to_numpy(),
            "spearman_q75": bin_summary_table["correlation_p75"].to_numpy(),
            "spearman_max": bin_summary_table["correlation_max"].to_numpy(),
        },
    )


def compute_batch_spearmanr_with_p(
    x_matrix,
    y_matrix,
    config: ConcordanceConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute row-wise Spearman correlations and p-values.

    `x_matrix` and `y_matrix` must have shape `n_rows x n_features`. This preserves the
    original denominator epsilon behavior, including constant-row handling.
    """
    config = config or ConcordanceConfig()
    x_matrix = _as_2d_numeric_array(x_matrix, name="x_matrix")
    y_matrix = _as_2d_numeric_array(y_matrix, name="y_matrix")
    if x_matrix.shape != y_matrix.shape:
        raise ValueError("x_matrix and y_matrix must have the same shape.")

    x_ranked = stats.rankdata(x_matrix, axis=1)
    y_ranked = stats.rankdata(y_matrix, axis=1)

    x_rank_centered = x_ranked - x_ranked.mean(axis=1, keepdims=True)
    y_rank_centered = y_ranked - y_ranked.mean(axis=1, keepdims=True)

    numerator = np.sum(x_rank_centered * y_rank_centered, axis=1)
    denominator = np.sqrt(np.sum(x_rank_centered**2, axis=1)) * np.sqrt(
        np.sum(y_rank_centered**2, axis=1),
    )
    denominator = denominator + config.denominator_epsilon
    # The epsilon only enlarges the denominator, so the returned `r` can never
    # exceed [-1, 1] and is left unclipped. `r_clipped` is used solely to keep
    # the t-statistic finite when |r| reaches 1.
    r = numerator / denominator

    n_features = x_matrix.shape[1]
    degrees_of_freedom = n_features - 2
    r_clipped = np.clip(r, -1.0 + 1e-15, 1.0 - 1e-15)
    t_score = r_clipped * np.sqrt(degrees_of_freedom / (1 - r_clipped**2))
    p_values = 2 * stats.t.sf(np.abs(t_score), degrees_of_freedom)
    return r, p_values
