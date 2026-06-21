"""Score functions for donor-level Grn edge scoring.

Two top-level scoring functions match the signature expected by
`GrnBuilder.score_edges` once partial-applied (e.g. via `functools.partial`):

    score_fn(edge_weights, edge_present, edge_donor_info, show_progress)
        -> {score_name: np.ndarray}

- continuous_condition_score: partial Spearman of edge weight against a
  continuous donor condition (e.g. age), with optional covariate
  residualization.
- ols_condition_score: grouped OLS-HC3 t-statistics, supporting a primary
  group-vs-other contrast and optional pairwise ContrastSpec list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr
from tqdm.auto import tqdm


@dataclass(frozen=True)
class ContrastSpec:
    """One OLS contrast definition.

    Example: ContrastSpec("sa_vs_ha", {"SA": 1.0, "HA": -1.0}).
    """
    name: str
    weights: Mapping[str, float]
    score_name: str | None = None

    @property
    def resolved_score_name(self) -> str:
        if self.score_name is not None:
            return str(self.score_name)
        name = self.name.strip().lower().replace(" ", "_")
        return f"ols_hc3_{name}"


def _compute_partial_spearman(x, y, z):
    """Spearman correlation between rank residuals after covariate z.

    Inputs example:
        x=edge weights for one edge, y=donor condition, z=cell-count covariate.
    Outputs example:
        scipy Spearman result for covariate-adjusted rank residuals.
    """
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    cx = np.polyfit(rz, rx, 1)
    cy = np.polyfit(rz, ry, 1)
    return spearmanr(rx - np.polyval(cx, rz), ry - np.polyval(cy, rz))


def _require_column(edge_donor_info, column: str | None, arg_name: str, function_name: str):
    if column is None:
        raise ValueError(
            f"{function_name} requires {arg_name} to be set. "
            f"Use functools.partial({function_name}, {arg_name}=...)."
        )
    if column not in edge_donor_info.columns:
        raise ValueError(f"{function_name} {arg_name} {column!r} is not present in edge_donor_info.")
    return edge_donor_info[column]


def _numeric_column(edge_donor_info, column: str | None, arg_name: str, function_name: str) -> np.ndarray:
    values = _require_column(edge_donor_info, column, arg_name, function_name)
    try:
        return values.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{function_name} {arg_name} {column!r} must be numeric.") from exc


def continuous_condition_score(
    edge_weights,
    edge_present,
    edge_donor_info,
    show_progress=True,
    *,
    builder=None,
    score_name: str = "edge_condition_rho",
    condition_col: str | None = None,
    covariate_col: str | None = "cell_count",
    min_edge_donors: int | None = None,
):
    """Partial Spearman between per-donor edge weight and a continuous condition.

    Inputs example:
        edge_weights=(n_edge, n_donor), edge_present=(n_edge, n_donor),
        edge_donor_info has condition_col and optional covariate_col.
    Outputs example:
        {"edge_condition_rho": np.ndarray(n_edge)} with NaN for under-observed edges.

    `builder` (kw-only, optional) gives the fn access to the full GrnBuilder
    instance for advanced use (e.g. reading graph_stage.module_members). The
    default implementation does not use it.
    """
    condition = _numeric_column(edge_donor_info, condition_col, "condition_col", "continuous_condition_score")
    covariate = (
        None
        if covariate_col is None
        else _numeric_column(edge_donor_info, covariate_col, "covariate_col", "continuous_condition_score")
    )
    min_donors = edge_present.shape[1] // 2 if min_edge_donors is None else int(min_edge_donors)
    scores = np.full(edge_weights.shape[0], np.nan, dtype=np.float32)
    for edge_index in tqdm(range(edge_weights.shape[0]), desc=score_name, leave=False, disable=not show_progress):
        valid = edge_present[edge_index]
        if int(valid.sum()) < min_donors:
            continue
        x = edge_weights[edge_index, valid]
        y = condition[valid]
        if covariate is None:
            scores[edge_index], _ = spearmanr(x, y)
        else:
            scores[edge_index], _ = _compute_partial_spearman(x, y, covariate[valid])
    return {score_name: scores}


def compute_presence_codes(present):
    """Encode each edge's donor-presence mask as a uint64 grouping code.

    Inputs example:
        present=(n_edge, n_donor) boolean donor co-presence matrix.
    Outputs example:
        np.ndarray(n_edge) where equal values share the same donor mask.
    """
    if present.shape[1] > 64:
        raise ValueError("compute_presence_codes supports at most 64 donors with a uint64 bit mask.")
    shifts = np.left_shift(np.uint64(1), np.arange(present.shape[1], dtype=np.uint64))
    return (present.astype(np.uint64) * shifts).sum(axis=1)


def _scale_covariate(values):
    """Center and optionally standardize one donor-level covariate.

    Inputs example:
        values=array-like donor covariate values such as log1p(cell_count).
    Outputs example:
        centered/scaled np.ndarray with mean approximately 0.
    """
    values = np.asarray(values, dtype=np.float64)
    sd = float(values.std())
    return values - values.mean() if sd <= 1e-12 else (values - values.mean()) / sd


def compute_ols_hc3_grouped(
    weights,
    present,
    group_flag,
    covariates,
    min_edge_donors=None,
    min_positive_donors=2,
    min_negative_donors=4,
    chunk_size=100_000,
    show_progress=True,
    label="OLS-HC3",
):
    """One binary OLS-HC3 t-statistic per edge.

    Inputs example:
        weights=(n_edge, n_donor), present=(n_edge, n_donor),
        group_flag marks the positive donor group, covariates are donor arrays.
    Outputs example:
        np.ndarray(n_edge) of HC3 t-statistics with NaN for non-testable edges.
    """
    flag = np.asarray(group_flag, dtype=np.float64)
    covariates = [np.asarray(cov, dtype=np.float64) for cov in covariates]
    n_donors = present.shape[1]
    min_donors = n_donors // 2 if min_edge_donors is None else int(min_edge_donors)
    codes = compute_presence_codes(present)
    order = np.argsort(codes)
    unique_codes, starts, counts = np.unique(codes[order], return_index=True, return_counts=True)
    donor_bits = np.arange(n_donors, dtype=np.uint64)
    scores = np.full(weights.shape[0], np.nan, dtype=np.float32)
    jobs = []

    for code, start, count in zip(unique_codes, starts, counts):
        donor_mask = (((code >> donor_bits) & np.uint64(1)) == 1)
        if int(donor_mask.sum()) < min_donors:
            continue
        flag_sub = flag[donor_mask]
        if int((flag_sub == 1).sum()) < min_positive_donors or int((flag_sub == 0).sum()) < min_negative_donors:
            continue
        design_cols = [np.ones(int(donor_mask.sum()), dtype=np.float64), flag_sub]
        design_cols.extend(_scale_covariate(cov[donor_mask]) for cov in covariates)
        design = np.column_stack(design_cols)
        if np.linalg.matrix_rank(design) < design.shape[1]:
            continue
        xtx_inv = np.linalg.pinv(design.T @ design)
        pinv = xtx_inv @ design.T
        hat = np.einsum("ij,jk,ik->i", design, xtx_inv, design)
        jobs.append((donor_mask, design, pinv, hat, order[start:start + count]))

    for donor_mask, design, pinv, hat, edge_index in tqdm(jobs, desc=label, leave=False, disable=not show_progress):
        denom = np.maximum((1.0 - hat) ** 2, 1e-12)
        beta_weight = pinv[1] ** 2
        for start in range(0, len(edge_index), chunk_size):
            index = edge_index[start:start + chunk_size]
            y = weights[np.ix_(index, donor_mask)].T.astype(np.float64, copy=False)
            beta = pinv @ y
            resid = y - design @ beta
            resid_hc3 = (resid * resid) / denom[:, None]
            se = np.sqrt(np.sum(beta_weight[:, None] * resid_hc3, axis=0))
            ok = se > 1e-12
            values = np.full(len(index), np.nan, dtype=np.float32)
            values[ok] = (beta[1, ok] / se[ok]).astype(np.float32)
            scores[index] = values
    return scores


def compute_ols_hc3_contrasts_grouped(
    weights,
    present,
    group,
    covariates,
    contrasts: Sequence[ContrastSpec],
    group_order=(),
    min_edge_donors=None,
    chunk_size=100_000,
    show_progress=True,
    label="OLS-HC3 contrasts",
):
    """Multiple group-contrast OLS-HC3 t-statistics per edge.

    Inputs example:
        weights=(n_edge, n_donor), group=["SA", "HA", ...],
        contrasts=[ContrastSpec("sa_vs_ha", {"SA": 1, "HA": -1})].
    Outputs example:
        {"ols_hc3_sa_vs_ha": np.ndarray(n_edge), ...}.
    """
    group = np.asarray(group).astype(str)
    covariates = [np.asarray(cov, dtype=np.float64) for cov in covariates]
    n_edges, n_donors = weights.shape
    min_donors = n_donors // 2 if min_edge_donors is None else int(min_edge_donors)
    scores = {contrast.resolved_score_name: np.full(n_edges, np.nan, dtype=np.float32) for contrast in contrasts}
    codes = compute_presence_codes(present)
    order = np.argsort(codes)
    unique_codes, starts, counts = np.unique(codes[order], return_index=True, return_counts=True)
    donor_bits = np.arange(n_donors, dtype=np.uint64)
    jobs = []

    for code, start, count in zip(unique_codes, starts, counts):
        donor_mask = (((code >> donor_bits) & np.uint64(1)) == 1)
        if int(donor_mask.sum()) < min_donors:
            continue
        group_sub = group[donor_mask]
        active_groups = [name for name in group_order if np.any(group_sub == name)]
        usable = [
            contrast for contrast in contrasts
            if all(name in active_groups for name, weight in contrast.weights.items() if abs(float(weight)) > 1e-12)
        ]
        if not usable:
            continue
        design_cols = [(group_sub == name).astype(np.float64) for name in active_groups]
        design_cols.extend(_scale_covariate(cov[donor_mask]) for cov in covariates)
        design = np.column_stack(design_cols)
        if np.linalg.matrix_rank(design) < design.shape[1]:
            continue
        xtx_inv = np.linalg.pinv(design.T @ design)
        pinv = xtx_inv @ design.T
        hat = np.einsum("ij,jk,ik->i", design, xtx_inv, design)
        contrast_vectors = []
        for contrast in usable:
            vector = np.zeros(design.shape[1], dtype=np.float64)
            for index, name in enumerate(active_groups):
                vector[index] = float(contrast.weights.get(name, 0.0))
            contrast_vectors.append((contrast.resolved_score_name, vector, (vector @ pinv) ** 2))
        jobs.append((donor_mask, design, pinv, hat, order[start:start + count], contrast_vectors))

    for donor_mask, design, pinv, hat, edge_index, contrast_vectors in tqdm(jobs, desc=label, leave=False, disable=not show_progress):
        denom = np.maximum((1.0 - hat) ** 2, 1e-12)
        for start in range(0, len(edge_index), chunk_size):
            index = edge_index[start:start + chunk_size]
            y = weights[np.ix_(index, donor_mask)].T.astype(np.float64, copy=False)
            beta = pinv @ y
            resid = y - design @ beta
            resid_hc3 = (resid * resid) / denom[:, None]
            for score_name, vector, contrast_weight in contrast_vectors:
                estimate = vector @ beta
                se = np.sqrt(np.sum(contrast_weight[:, None] * resid_hc3, axis=0))
                ok = se > 1e-12
                values = np.full(len(index), np.nan, dtype=np.float32)
                values[ok] = (estimate[ok] / se[ok]).astype(np.float32)
                scores[score_name][index] = values
    return scores


def ols_condition_score(
    edge_weights,
    edge_present,
    edge_donor_info,
    show_progress=True,
    *,
    builder=None,
    primary_group: str = "SA",
    primary_score_name: str = "ols_hc3_sa_vs_other",
    contrasts: Sequence[ContrastSpec] = (),
    group_col: str | None = None,
    covariate_cols: Sequence[str] = ("cell_count",),
    log_covariate_cols: Sequence[str] = ("cell_count",),
    group_order: Sequence[str] = (),
    min_edge_donors: int | None = None,
    min_primary_donors: int = 2,
    min_other_donors: int = 4,
    chunk_size: int = 100_000,
):
    """Grouped OLS-HC3 edge scoring with primary contrast + optional pairwise contrasts.

    Inputs example:
        edge_weights=(n_edge, n_donor), edge_present=(n_edge, n_donor),
        edge_donor_info has group_col and covariate_cols.
    Outputs example:
        {"ols_hc3_sa_vs_other": np.ndarray(n_edge), contrast_score: np.ndarray(n_edge)}.

    `builder` (kw-only, optional) gives the fn access to the full GrnBuilder
    instance for advanced use. The default implementation does not use it.

    Covariates listed in `log_covariate_cols` are passed through `np.log1p`
    before standardization; this is opt-in rather than implicit by column name.
    """
    group = _require_column(edge_donor_info, group_col, "group_col", "ols_condition_score").astype(str).to_numpy()
    log_set = set(log_covariate_cols)
    covariates = []
    for col in covariate_cols:
        values = _numeric_column(edge_donor_info, col, "covariate_cols", "ols_condition_score")
        if col in log_set:
            values = np.log1p(values)
        covariates.append(values)
    primary_flag = (group == primary_group).astype(float)
    scores = {
        primary_score_name: compute_ols_hc3_grouped(
            edge_weights,
            edge_present,
            primary_flag,
            covariates,
            min_edge_donors=min_edge_donors,
            min_positive_donors=min_primary_donors,
            min_negative_donors=min_other_donors,
            chunk_size=chunk_size,
            show_progress=show_progress,
            label=primary_score_name,
        )
    }
    scores.update(
        compute_ols_hc3_contrasts_grouped(
            edge_weights,
            edge_present,
            group,
            covariates,
            contrasts,
            group_order=group_order,
            min_edge_donors=min_edge_donors,
            chunk_size=chunk_size,
            show_progress=show_progress,
        )
    )
    return scores


__all__ = [
    "ContrastSpec",
    "continuous_condition_score",
    "ols_condition_score",
    "compute_ols_hc3_grouped",
    "compute_ols_hc3_contrasts_grouped",
    "compute_presence_codes",
    "partial_spearman_perm_score",
    "ols_hc3_perm_score",
]


# ---------------------------------------------------------------------------
# Permutation-native score functions
# ---------------------------------------------------------------------------
# These match the analyzer-side PermutationScoreFn contract:
#     fn(edge_weights, edge_present, condition) -> per-edge scores
# Covariate arrays, group labels, etc. are bound by the caller via
# functools.partial. Built to be called inside a permutation worker loop, so
# they accept condition as a plain ndarray (already shuffled by the framework)
# rather than reading it out of a DataFrame.


def partial_spearman_perm_score(
    edge_weights,
    edge_present,
    condition,
    *,
    covariate: np.ndarray | None = None,
    min_donors: int | None = None,
):
    """Per-edge partial Spearman of edge weight vs condition (covariate residualized).

    Inputs example:
        edge_weights=(n_edge, n_donor), edge_present=(n_edge, n_donor),
        condition=(n_donor,) numeric, covariate=(n_donor,) or None.
    Outputs example:
        np.ndarray(n_edge) float32 partial-Spearman rho; NaN for under-observed edges.

    `covariate=None` falls back to plain Spearman. Underlies the legacy
    cell-count-residualized statistic when called with covariate=donor_cell_count.
    """
    n_edge, n_donor = edge_weights.shape
    min_n = n_donor // 2 if min_donors is None else int(min_donors)
    scores = np.full(n_edge, np.nan, dtype=np.float32)
    cov_arr = None if covariate is None else np.asarray(covariate, dtype=np.float64)
    cond_arr = np.asarray(condition, dtype=np.float64)
    for edge_index in range(n_edge):
        valid = edge_present[edge_index]
        if int(valid.sum()) < min_n:
            continue
        x = edge_weights[edge_index, valid]
        y = cond_arr[valid]
        if cov_arr is None:
            rho, _ = spearmanr(x, y)
        else:
            rho, _ = _compute_partial_spearman(x, y, cov_arr[valid])
        scores[edge_index] = rho
    return scores


def ols_hc3_perm_score(
    edge_weights,
    edge_present,
    condition,
    *,
    group_labels: np.ndarray,
    primary_group,
    covariates: Sequence[np.ndarray] = (),
    min_donors: int | None = None,
    min_primary_donors: int = 2,
    min_other_donors: int = 4,
    chunk_size: int = 100_000,
):
    """Per-edge OLS-HC3 t-statistic for primary_group vs other.

    Inputs example:
        edge_weights=(n_edge, n_donor), edge_present=(n_edge, n_donor),
        condition=(n_donor,) shuffled permutation index used to reorder
        group_labels, group_labels=(n_donor,) string array, primary_group="SA".
    Outputs example:
        np.ndarray(n_edge) float32 HC3 t-statistic; NaN for non-testable edges.

    Convention: in a donor-shuffle permutation, `condition` carries the
    permuted donor ordering (the framework shuffles it). This function uses
    `condition` as a permutation index to reorder `group_labels`, so the null
    distribution corresponds to shuffling group assignments across donors.
    Negative t = primary_group has lower edge weight than other.
    """
    labels = np.asarray(group_labels)
    cond_arr = np.asarray(condition)
    if cond_arr.shape[0] != labels.shape[0]:
        raise ValueError(
            f"ols_hc3_perm_score: condition length {cond_arr.shape[0]} does not match "
            f"group_labels length {labels.shape[0]}."
        )
    order = np.argsort(cond_arr, kind="stable")
    permuted_labels = labels[order]
    flag = (permuted_labels == primary_group).astype(np.float64)
    return compute_ols_hc3_grouped(
        edge_weights,
        edge_present,
        flag,
        list(covariates),
        min_edge_donors=min_donors,
        min_positive_donors=min_primary_donors,
        min_negative_donors=min_other_donors,
        chunk_size=chunk_size,
        show_progress=False,
        label="ols_hc3_perm",
    )
