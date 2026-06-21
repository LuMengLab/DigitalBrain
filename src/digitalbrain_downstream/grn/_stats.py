"""Statistical analyses paired with Grn pipeline results.

`GrnAnalyzer` owns result-bound analysis logic and stores DataFrame outputs
under `analyzer.analysis.<domain>.<name>`. Private helpers remain only where
they support shared statistical mechanics such as permutation precomputation
or worker process state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Pool
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from ._config import AnalysisConfig, DriverTierConfig
from ._results import GrnResult
from ._summaries import build_edge_stats_table_from_result


# ---------------------------------------------------------------------------
# 1. GrnAnalyzer
# ---------------------------------------------------------------------------

PermutationScoreFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""Analyzer-side score contract for donor-shuffle permutation.

    fn(edge_weights, edge_present, condition) -> per-edge scores

- edge_weights: (n_edge, n_donor) float
- edge_present: (n_edge, n_donor) bool
- condition:    (n_donor,) numeric values or discrete labels
- returns:      (n_edge,) per-edge score; NaN for non-testable edges

Distinct from `BuildConfig.edge_score_fn`'s build-time contract: the analyzer
always passes condition as a plain ndarray, never a DataFrame, so the score
function does not need to know condition column names. Caller binds covariates
and other parameters via `functools.partial` before passing the fn.
"""


@dataclass
class _NetworkAnalysisResult:
    network_directionality: pd.DataFrame | None = None


@dataclass
class _ModuleAnalysisResult:
    module_edge_score_deviation: pd.DataFrame | None = None
    module_connectivity_score: pd.DataFrame | None = None


@dataclass
class _EdgeAnalysisResult:
    pathway_edge_score: pd.DataFrame | None = None


@dataclass
class _GeneAnalysisResult:
    neighbor_edge_score: pd.DataFrame | None = None
    driver_tier: pd.DataFrame | None = None


@dataclass
class GrnAnalysisResult:
    """Grouped post-build analysis outputs mirroring GrnResult domains."""

    network: _NetworkAnalysisResult = field(default_factory=_NetworkAnalysisResult)
    modules: _ModuleAnalysisResult = field(default_factory=_ModuleAnalysisResult)
    edges: _EdgeAnalysisResult = field(default_factory=_EdgeAnalysisResult)
    genes: _GeneAnalysisResult = field(default_factory=_GeneAnalysisResult)


def _require_positive_int(value: int | None, name: str) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


class GrnAnalyzer:
    """Stateful post-build analysis orchestrator for a built GrnResult.

    Each `analyze_*` method runs one analysis and stores its DataFrame output
    under `self.analysis`. `run_all_analyses()` chains the core analyses;
    individual methods remain callable on their own.
    """

    def __init__(
        self,
        result: GrnResult,
        config: AnalysisConfig | None = None,
    ):
        self.result = result
        self.config = config or AnalysisConfig()
        self.analysis = GrnAnalysisResult()

    def _default_min_copresent(self) -> int:
        min_copresent = len(self.result.data.donor_ids) // 2
        if min_copresent <= 0:
            raise ValueError("At least two donors are required for analysis.")
        return min_copresent

    def _require_analysis(self, group: str, field_name: str, run_hint: str) -> pd.DataFrame:
        group_obj = getattr(self.analysis, group)
        value = getattr(group_obj, field_name)
        if value is None:
            raise RuntimeError(f"Run {run_hint} first.")
        return value

    def _resolve_condition(self, condition_col: str | None) -> tuple[str, np.ndarray]:
        column = self.config.condition_col if condition_col is None else condition_col
        if column is None:
            raise ValueError(
                "condition_col must be set via AnalysisConfig(condition_col=...) "
                "or passed explicitly."
            )
        if column not in self.result.data.donor_info.columns:
            raise ValueError(f"condition_col {column!r} is not present in result.data.donor_info.")
        try:
            values = self.result.data.donor_info[column].to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"condition_col {column!r} must be numeric.") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"condition_col {column!r} must contain only finite values.")
        if float(np.var(values)) <= 1e-12:
            raise ValueError(f"condition_col {column!r} must have non-zero variance.")
        return column, values

    def _resolve_group(self, group_col: str | None) -> tuple[str, np.ndarray]:
        column = self.config.group_col if group_col is None else group_col
        if column is None:
            raise ValueError(
                "group_col must be set via AnalysisConfig(group_col=...) "
                "or passed explicitly."
            )
        if column not in self.result.data.donor_info.columns:
            raise ValueError(f"group_col {column!r} is not present in result.data.donor_info.")
        series = self.result.data.donor_info[column]
        if series.isna().any():
            raise ValueError(f"group_col {column!r} must not contain missing values.")
        labels = series.to_numpy()
        if np.unique(labels).size <= 1:
            raise ValueError(f"group_col {column!r} must contain at least two distinct labels.")
        return column, labels

    def _resolve_network_shuffle_target(
        self,
        condition_col: str | None,
        group_col: str | None,
    ) -> tuple[str, str, np.ndarray]:
        if condition_col is not None and group_col is not None:
            raise ValueError("Specify only one of condition_col or group_col for network permutation.")
        if condition_col is not None:
            column, values = self._resolve_condition(condition_col)
            return "continuous", column, values
        if group_col is not None:
            column, labels = self._resolve_group(group_col)
            return "categorical", column, labels
        if self.config.condition_col is not None and self.config.group_col is not None:
            raise ValueError(
                "Set only one of AnalysisConfig.condition_col or AnalysisConfig.group_col "
                "for network permutation."
            )
        if self.config.group_col is not None:
            column, labels = self._resolve_group(None)
            return "categorical", column, labels
        if self.config.condition_col is not None:
            column, values = self._resolve_condition(None)
            return "continuous", column, values
        raise ValueError(
            "condition_col must be set via AnalysisConfig(condition_col=...) "
            "or group_col must be set via AnalysisConfig(group_col=...) "
            "or passed explicitly."
        )

    def analyze_network_directionality(
        self,
        *,
        permutation_score_fn: PermutationScoreFn | None = None,
        condition_col: str | None = None,
        group_col: str | None = None,
        n_permutations: int | None = None,
        n_workers: int | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Donor-shuffle null for network-level score directionality.

        Inputs (from self):
            result.edges.weights/present/rows/cols, and either
            result.data.donor_info[condition_col] or result.data.donor_info[group_col].
        Arguments:
            permutation_score_fn (or self.config.permutation_score_fn) is a
            PermutationScoreFn — (edge_weights, edge_present, condition) -> per-edge
            scores. condition_col selects the donor_info numeric column to shuffle;
            group_col selects a donor label column to shuffle directly.
            n_permutations/n_workers/seed override AnalysisConfig defaults.
        Outputs:
            DataFrame with edge and node rows; columns include observed,
            z_score, two-sided p_value, null_mean, null_std, n_permutations, n_testable,
            and node_frac_positive/node_frac_negative/node_balance on the node row.
        Stores:
            self.analysis.network.network_directionality.
        """
        score_fn = self.config.permutation_score_fn if permutation_score_fn is None else permutation_score_fn
        if score_fn is None:
            raise ValueError(
                "permutation_score_fn must be set via AnalysisConfig(permutation_score_fn=...) "
                "or passed explicitly."
            )
        n_permutations = (
            self.config.network_directionality_n_permutations
            if n_permutations is None
            else int(n_permutations)
        )
        n_workers = self.config.network_directionality_n_workers if n_workers is None else n_workers
        n_workers = min(16, os.cpu_count() or 1) if n_workers is None else int(n_workers)
        seed = self.config.network_directionality_seed if seed is None else int(seed)
        if n_permutations <= 0:
            raise ValueError("n_permutations must be a positive integer.")
        if n_workers <= 0:
            raise ValueError("n_workers must be a positive integer.")

        _target_kind, _target_col, condition = self._resolve_network_shuffle_target(condition_col, group_col)
        min_copresent = self._default_min_copresent()
        tested_mask = self.result.edges.present.sum(axis=1) >= min_copresent
        n_testable = int(tested_mask.sum())
        if n_testable <= 0:
            raise ValueError("No testable edges are available for network directionality analysis.")

        edge_weights = self.result.edges.weights[tested_mask].astype(np.float64, copy=False)
        edge_present = self.result.edges.present[tested_mask]
        edge_rows = self.result.edges.rows[tested_mask]
        edge_cols = self.result.edges.cols[tested_mask]
        n_genes = len(self.result.data.genes)

        observed_edge_scores = score_fn(edge_weights, edge_present, condition)
        observed_edge_scores = np.asarray(observed_edge_scores, dtype=np.float64)
        if observed_edge_scores.shape[0] != n_testable:
            raise ValueError(
                f"permutation_score_fn returned {observed_edge_scores.shape[0]} scores, "
                f"expected {n_testable} (one per testable edge)."
            )
        
        (observed_edge_mean,observed_node_frac_positive,
        observed_node_frac_negative,observed_node_balance,) = _aggregate_network_directionality_stats(
            observed_edge_scores, edge_rows, edge_cols, n_genes
        )
        
        if (
            not np.isfinite(observed_edge_mean)
            or not np.isfinite(observed_node_frac_positive)
            or not np.isfinite(observed_node_frac_negative)
            or not np.isfinite(observed_node_balance)
        ):
            raise ValueError("permutation_score_fn produced non-finite observed aggregate statistics.")

        state = _NetworkDirectionalityPermState(
            edge_weights=edge_weights,
            edge_present=edge_present,
            condition=condition.copy(),
            score_fn=score_fn,
            edge_rows=edge_rows,
            edge_cols=edge_cols,
            n_genes=n_genes,
        )
        permutation_seeds = range(seed, seed + n_permutations)
        if n_workers > 1:
            with Pool(n_workers, initializer=_network_directionality_pool_initializer, initargs=(state,)) as pool:
                null_stats = pool.map(_network_directionality_perm_worker, permutation_seeds)
        else:
            _network_directionality_pool_initializer(state)
            null_stats = [_network_directionality_perm_worker(s) for s in permutation_seeds]

        null_edge_means = np.array([r[0] for r in null_stats])
        null_node_balances = np.array([r[1] for r in null_stats])
        if not np.isfinite(null_edge_means).all() or not np.isfinite(null_node_balances).all():
            raise ValueError("Permutation null distribution contains non-finite aggregate statistics.")
        edge_null_std = float(np.nanstd(null_edge_means))
        node_null_std = float(np.nanstd(null_node_balances))
        if (
            not np.isfinite(edge_null_std)
            or not np.isfinite(node_null_std)
            or edge_null_std <= 1e-12
            or node_null_std <= 1e-12
        ):
            raise ValueError("Permutation null distribution has zero or non-finite variance.")

        p_edge = _two_sided_permutation_p_value(null_edge_means, observed_edge_mean, n_permutations)
        p_node = _two_sided_permutation_p_value(null_node_balances, observed_node_balance, n_permutations)
        edge_null_mean = float(np.nanmean(null_edge_means))
        node_null_mean = float(np.nanmean(null_node_balances))
        z_edge = (observed_edge_mean - edge_null_mean) / edge_null_std
        z_node = (observed_node_balance - node_null_mean) / node_null_std

        metric_name = self.config.permutation_metric_name
        rows = [
            {
                "level": "edge",
                "metric": f"mean_{metric_name}",
                "observed": observed_edge_mean,
                "z_score": z_edge,
                "p_value": p_edge,
                "null_mean": edge_null_mean,
                "null_std": edge_null_std,
            },
            {
                "level": "node",
                "metric": f"signed_balance_{metric_name}",
                "observed": observed_node_balance,
                "z_score": z_node,
                "p_value": p_node,
                "null_mean": node_null_mean,
                "null_std": node_null_std,
                "node_frac_positive": observed_node_frac_positive,
                "node_frac_negative": observed_node_frac_negative,
                "node_balance": observed_node_balance,
            },
        ]
        shared = {"n_permutations": n_permutations, "n_testable": n_testable}
        df = pd.DataFrame([{**row, **shared} for row in rows])
        self.analysis.network.network_directionality = df
        return df

    def analyze_module_edge_score_deviation(
        self,
        *,
        edge_score_name: str | None = None,
        score_name: str | None = None,
        n_permutations: int | None = None,
        seed: int | None = None,
        min_tested_intra_edges: int | None = None,
        min_intra_edges: int | None = None,
    ) -> pd.DataFrame:
        """Compute per-module intra-edge mean score against edge-label null.

        Inputs (from self):
            result.modules.members, result.edges rows/cols/present, and
            result.edges.scores[edge_score_name].
        Arguments:
            n_permutations/seed/min_tested_intra_edges override AnalysisConfig module
            permutation defaults.
        Outputs:
            DataFrame with one row per tested module; columns include module,
            size, n_tested_intra_edges, observed_mean_edge_score,
            null_mean_edge_score, null_std_edge_score, mean_edge_score_z and
            directional p-values/FDRs.
        Stores:
            self.analysis.modules.module_edge_score_deviation.
        """
        if edge_score_name is None:
            if score_name is None:
                raise ValueError("edge_score_name must be provided.")
            edge_score_name = score_name
        elif score_name is not None and score_name != edge_score_name:
            raise ValueError("Specify only one of edge_score_name or score_name.")
        if min_tested_intra_edges is None:
            min_tested_intra_edges = min_intra_edges
        elif min_intra_edges is not None and min_intra_edges != min_tested_intra_edges:
            raise ValueError("Specify only one of min_tested_intra_edges or min_intra_edges.")

        n_permutations = _require_positive_int(
            self.config.module_score_n_permutations if n_permutations is None else n_permutations,
            "n_permutations",
        )
        seed = self.config.module_score_seed if seed is None else int(seed)
        min_tested_intra_edges = _require_positive_int(
            self.config.module_score_min_intra_edges
            if min_tested_intra_edges is None
            else min_tested_intra_edges,
            "min_tested_intra_edges",
        )

        edge_scores = self.result.edges.scores[edge_score_name]
        tested_mask = self.result.edges.present.sum(axis=1) >= self._default_min_copresent()
        tested_edge_indices = np.where(tested_mask)[0]
        if len(tested_edge_indices) == 0:
            raise ValueError("No testable edges are available for module permutation score.")
        tested_edge_scores = edge_scores.astype(float)[tested_edge_indices]

        rng = np.random.default_rng(seed=seed)
        rows = []
        for module_id in sorted(self.result.modules.members):
            members = self.result.modules.members[module_id]
            module_id = int(module_id)
            member_set = set(int(m) for m in members)
            tested_intra_edge_pos = [
                pos
                for pos, e in enumerate(tested_edge_indices)
                if int(self.result.edges.rows[e]) in member_set and int(self.result.edges.cols[e]) in member_set
            ]
            tested_intra_edge_pos = np.array(tested_intra_edge_pos, dtype=int)
            if len(tested_intra_edge_pos) < min_tested_intra_edges:
                continue

            observed_mean_edge_score = float(tested_edge_scores[tested_intra_edge_pos].mean())
            permuted_mean_edge_scores = np.empty(n_permutations, dtype=float)
            for k in range(n_permutations):
                shuffled_edge_scores = rng.permutation(tested_edge_scores)
                permuted_mean_edge_scores[k] = shuffled_edge_scores[tested_intra_edge_pos].mean()

            null_mean_edge_score = float(permuted_mean_edge_scores.mean())
            null_std_edge_score = float(permuted_mean_edge_scores.std())
            mean_edge_score_z = (
                (observed_mean_edge_score - null_mean_edge_score) / null_std_edge_score
                if null_std_edge_score > 1e-10
                else 0.0
            )
            p_lower_tail = (np.sum(permuted_mean_edge_scores <= observed_mean_edge_score) + 1) / (
                n_permutations + 1
            )
            p_upper_tail = (np.sum(permuted_mean_edge_scores >= observed_mean_edge_score) + 1) / (
                n_permutations + 1
            )
            p_two_sided = min(1.0, 2.0 * min(float(p_lower_tail), float(p_upper_tail)))

            rows.append(
                {
                    "module": module_id,
                    "size": len(member_set),
                    "n_tested_intra_edges": int(len(tested_intra_edge_pos)),
                    "observed_mean_edge_score": observed_mean_edge_score,
                    "null_mean_edge_score": null_mean_edge_score,
                    "null_std_edge_score": null_std_edge_score,
                    "mean_edge_score_z": float(mean_edge_score_z),
                    "p_lower_tail": float(p_lower_tail),
                    "p_upper_tail": float(p_upper_tail),
                    "p_two_sided": float(p_two_sided),
                }
            )

        df = pd.DataFrame(
            rows,
            columns=[
                "module",
                "size",
                "n_tested_intra_edges",
                "observed_mean_edge_score",
                "null_mean_edge_score",
                "null_std_edge_score",
                "mean_edge_score_z",
                "p_lower_tail",
                "p_upper_tail",
                "p_two_sided",
            ],
        ).sort_values("mean_edge_score_z")

        if len(df) > 0:
            for p_col, fdr_col in [
                ("p_lower_tail", "fdr_lower_tail"),
                ("p_upper_tail", "fdr_upper_tail"),
                ("p_two_sided", "fdr_two_sided"),
            ]:
                _, fdr, _, _ = multipletests(df[p_col], method="fdr_bh")
                df[fdr_col] = fdr
        else:
            df["fdr_lower_tail"] = pd.Series(dtype=float)
            df["fdr_upper_tail"] = pd.Series(dtype=float)
            df["fdr_two_sided"] = pd.Series(dtype=float)
        df = df.reset_index(drop=True)
        self.analysis.modules.module_edge_score_deviation = df
        return df

    def analyze_module_connectivity_score(
        self,
        *,
        connectivity_score_fn: Callable,
        min_present_module_genes: int | None = None,
        min_valid_connectivity_donors: int | None = None,
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """Score donor-level module connectivity with a row-wise score function.

        Inputs (from self):
            result.modules.members, result.network.clr_networks,
            result.data.gene_present, and result.data.donor_info.
        Arguments:
            connectivity_score_fn must accept (weights, present, donor_info, show_progress)
            and return {score_name: ndarray}; optional p-values may be returned
            as "<score_name>_p". Threshold args override AnalysisConfig.
        Outputs:
            DataFrame with module, size, n_valid_donors,
            mean_module_connectivity, score_type, module_connectivity_score, and
            optional module_connectivity_p/module_connectivity_fdr.
        Stores:
            self.analysis.modules.module_connectivity_score.
        """
        min_present_module_genes = _require_positive_int(
            self.config.module_connectivity_min_present_genes
            if min_present_module_genes is None
            else min_present_module_genes,
            "min_present_module_genes",
        )
        min_valid_connectivity_donors = (
            self.config.module_connectivity_min_valid_donors
            if min_valid_connectivity_donors is None
            else min_valid_connectivity_donors
        )

        module_ids = [int(module_id) for module_id in sorted(self.result.modules.members)]
        n_modules = len(module_ids)
        n_donors = int(self.result.network.clr_networks.shape[0])
        min_valid_connectivity_donors = (
            n_donors // 2 if min_valid_connectivity_donors is None else min_valid_connectivity_donors
        )
        if min_valid_connectivity_donors <= 0:
            raise ValueError("min_valid_connectivity_donors must be a positive integer.")

        module_connectivity = np.zeros((n_modules, n_donors), dtype=np.float32)
        module_connectivity_present = np.zeros((n_modules, n_donors), dtype=bool)
        module_sizes = np.zeros(n_modules, dtype=np.int32)

        for row_indices, module_id in enumerate(module_ids):
            module_members = np.asarray(list(self.result.modules.members[module_id]), dtype=np.int32)
            module_sizes[row_indices] = int(len(module_members))
            if len(module_members) < min_present_module_genes:
                continue
            for donor_index in range(n_donors):
                present_module_members = module_members[
                    self.result.data.gene_present[donor_index, module_members]
                ]
                n_present_module_members = int(len(present_module_members))
                if n_present_module_members < min_present_module_genes:
                    continue
                intra_module_weights = self.result.network.clr_networks[donor_index][
                    np.ix_(present_module_members, present_module_members)
                ]
                n_ordered_intra_pairs = n_present_module_members * (n_present_module_members - 1)
                if n_ordered_intra_pairs <= 0:
                    continue
                module_connectivity[row_indices, donor_index] = float(
                    intra_module_weights.sum() / n_ordered_intra_pairs
                )
                module_connectivity_present[row_indices, donor_index] = True

        connectivity_score_outputs = connectivity_score_fn(
            module_connectivity,
            module_connectivity_present,
            self.result.data.donor_info,
            show_progress,
        )
        connectivity_score_outputs = {
            str(name): np.asarray(values, dtype=np.float32)
            for name, values in connectivity_score_outputs.items()
        }
        connectivity_score_names = [
            name for name in connectivity_score_outputs if not name.endswith("_p")
        ]

        score_rows = []
        n_valid_connectivity_donors = module_connectivity_present.sum(axis=1).astype(np.int32)
        with np.errstate(invalid="ignore"):
            mean_module_connectivity = np.where(
                n_valid_connectivity_donors > 0,
                module_connectivity.sum(axis=1) / np.maximum(n_valid_connectivity_donors, 1),
                np.nan,
            )

        for connectivity_score_name in connectivity_score_names:
            connectivity_scores = connectivity_score_outputs[connectivity_score_name]
            if len(connectivity_scores) != n_modules:
                raise ValueError(
                    f"Module score {connectivity_score_name!r} has length {len(connectivity_scores)}, "
                    f"expected {n_modules}."
                )
            connectivity_p_key = f"{connectivity_score_name}_p"
            connectivity_p_values = connectivity_score_outputs.get(connectivity_p_key)
            if connectivity_p_values is not None and len(connectivity_p_values) != n_modules:
                raise ValueError(
                    f"Module p-value score {connectivity_p_key!r} has length "
                    f"{len(connectivity_p_values)}, expected {n_modules}."
                )
            connectivity_fdr_values = None
            if connectivity_p_values is not None:
                connectivity_fdr_values = np.full(n_modules, np.nan, dtype=np.float32)
                fdr_testable = (
                    np.isfinite(connectivity_p_values)
                    & (n_valid_connectivity_donors >= min_valid_connectivity_donors)
                )
                if fdr_testable.any():
                    _, fdr, _, _ = multipletests(connectivity_p_values[fdr_testable], method="fdr_bh")
                    connectivity_fdr_values[fdr_testable] = fdr.astype(np.float32)

            for row_indices, module_id in enumerate(module_ids):
                row = {
                    "module": int(module_id),
                    "size": int(module_sizes[row_indices]),
                    "n_valid_donors": int(n_valid_connectivity_donors[row_indices]),
                    "mean_module_connectivity": float(mean_module_connectivity[row_indices]),
                    "score_type": connectivity_score_name,
                    "module_connectivity_score": float(connectivity_scores[row_indices]),
                }
                if connectivity_p_values is not None:
                    row["module_connectivity_p"] = float(connectivity_p_values[row_indices])
                    row["module_connectivity_fdr"] = float(connectivity_fdr_values[row_indices])
                score_rows.append(row)

        columns = [
            "module",
            "size",
            "n_valid_donors",
            "mean_module_connectivity",
            "score_type",
            "module_connectivity_score",
        ]
        if any(f"{name}_p" in connectivity_score_outputs for name in connectivity_score_names):
            columns.extend(["module_connectivity_p", "module_connectivity_fdr"])
        df = pd.DataFrame(score_rows, columns=columns)
        if len(df) > 0:
            underpowered = df["n_valid_donors"] < min_valid_connectivity_donors
            df.loc[underpowered, "module_connectivity_score"] = np.nan
            if "module_connectivity_p" in df.columns:
                df.loc[underpowered, ["module_connectivity_p", "module_connectivity_fdr"]] = np.nan
        self.analysis.modules.module_connectivity_score = df
        return df

    def analyze_gene_neighbor_edge_score(
        self,
        *,
        edge_score_name: str,
        min_neighbors: int | None = None,
        min_tested_neighbor_edges: int | None = None,
    ) -> pd.DataFrame:
        """Summarize edge scores among each gene's consensus neighbors.

        Inputs (from self):
            result.network.consensus_graph, result.edges rows/cols/present,
            result.edges.scores[edge_score_name], and result.genes.zdc_ranking.
        Arguments:
            edge_score_name selects the edge score in result.edges.scores.
            min_neighbors/min_tested_neighbor_edges override AnalysisConfig
            neighbor score defaults.
        Outputs:
            DataFrame with score_type, gene_index, gene, mean_neighbor_edge_score,
            n_tested_neighbor_edges, z_dc, module, and consensus_degree.
        Stores:
            self.analysis.genes.neighbor_edge_score.
        """
        min_neighbors = _require_positive_int(
            self.config.gene_neighbor_min_neighbors if min_neighbors is None else min_neighbors,
            "min_neighbors",
        )
        min_tested_neighbor_edges = _require_positive_int(
            self.config.gene_neighbor_min_tested_edges
            if min_tested_neighbor_edges is None
            else min_tested_neighbor_edges,
            "min_tested_neighbor_edges",
        )

        cons_adj = self.result.network.consensus_graph.tocsr()
        consensus_degree_by_gene = np.array(cons_adj.astype(bool).sum(axis=1)).flatten()
        tested_edge_mask = self.result.edges.present.sum(axis=1) >= self._default_min_copresent()

        edge_scores = self.result.edges.scores[edge_score_name].astype(float)
        tested_edge_score_by_pair: dict[tuple[int, int], float] = {}
        for e in range(len(self.result.edges.rows)):
            if tested_edge_mask[e] and np.isfinite(edge_scores[e]):
                i, j = int(self.result.edges.rows[e]), int(self.result.edges.cols[e])
                tested_edge_score_by_pair[(i, j)] = float(edge_scores[e])
                tested_edge_score_by_pair[(j, i)] = float(edge_scores[e])

        rows = []
        gene_zdc_ranking = self.result.genes.zdc_ranking
        if "score_type" in gene_zdc_ranking.columns:
            gene_zdc_ranking = gene_zdc_ranking[gene_zdc_ranking["score_type"] == edge_score_name]
        for _, gene_row in gene_zdc_ranking.iterrows():
            gene_index = int(gene_row["gene_index"])
            nbrs = set(cons_adj.indices[cons_adj.indptr[gene_index] : cons_adj.indptr[gene_index + 1]])
            if len(nbrs) < min_neighbors:
                continue
            neighbor_edge_scores: list[float] = []
            nbrs_list = sorted(nbrs)
            for idx_a, a in enumerate(nbrs_list):
                for b in nbrs_list[idx_a + 1 :]:
                    if (a, b) in tested_edge_score_by_pair:
                        neighbor_edge_scores.append(tested_edge_score_by_pair[(a, b)])
            if len(neighbor_edge_scores) < min_tested_neighbor_edges:
                continue
            rows.append(
                {
                    "score_type": edge_score_name,
                    "gene_index": gene_index,
                    "gene": gene_row["gene"],
                    "mean_neighbor_edge_score": float(np.mean(neighbor_edge_scores)),
                    "n_tested_neighbor_edges": int(len(neighbor_edge_scores)),
                    "z_dc": float(gene_row["z_dc"]),
                    "module": int(gene_row["module"]),
                    "consensus_degree": int(consensus_degree_by_gene[gene_index]),
                }
            )

        df = pd.DataFrame(
            rows,
            columns=[
                "score_type",
                "gene_index",
                "gene",
                "mean_neighbor_edge_score",
                "n_tested_neighbor_edges",
                "z_dc",
                "module",
                "consensus_degree",
            ],
        )
        self.analysis.genes.neighbor_edge_score = df
        return df

    def analyze_gene_driver_tier(
        self,
        gene_zdc_stats: pd.DataFrame | None = None,
        module_edge_score_deviation: pd.DataFrame | None = None,
        *,
        driver_tier_config: DriverTierConfig | None = None,
    ) -> pd.DataFrame:
        """Assign gene driver tiers by merging gene z_DC stats with module deviation.

        Inputs (from self):
            result.genes.zdc_ranking is used when gene_zdc_stats is omitted;
            self.analysis.modules.module_edge_score_deviation is required when module_edge_score_deviation is
            omitted.
        Arguments:
            driver_tier_config overrides self.config.gene_driver_tier for
            tier thresholds and optional context query.
        Outputs:
            DataFrame with tier context flags, strict global flag,
            and gene_driver_tier labels.
        Stores:
            self.analysis.genes.driver_tier.
        """
        gene_zdc_stats = self.result.genes.zdc_ranking if gene_zdc_stats is None else gene_zdc_stats
        if module_edge_score_deviation is None:
            module_edge_score_deviation = self._require_analysis(
                "modules",
                "module_edge_score_deviation",
                "analyze_module_edge_score_deviation",
            )
        driver_tier_config = driver_tier_config or self.config.gene_driver_tier
        if "module" not in gene_zdc_stats.columns or "module" not in module_edge_score_deviation.columns:
            raise ValueError("gene_zdc_stats and module_edge_score_deviation must both contain a 'module' column.")

        driver_tier_merge_keys = ["module"]
        if "score_type" in gene_zdc_stats.columns and "score_type" in module_edge_score_deviation.columns:
            driver_tier_merge_keys.append("score_type")
        driver_tier_df = gene_zdc_stats.merge(
            module_edge_score_deviation,
            on=driver_tier_merge_keys,
            how="left",
            suffixes=("", "_module"),
        )

        if driver_tier_config.driver_tier_context_query is None:
            required_context_cols = {"fdr_lower_tail", "observed_mean_edge_score"}
            missing_context_cols = sorted(required_context_cols - set(driver_tier_df.columns))
            if missing_context_cols:
                raise ValueError(
                    f"Default gene driver-tier context requires columns: {', '.join(missing_context_cols)}."
                )
            tier1_context_mask = (
                (driver_tier_df["fdr_lower_tail"] < driver_tier_config.module_edge_score_fdr_threshold)
                & (driver_tier_df["observed_mean_edge_score"] < 0)
            )
        else:
            try:
                tier1_context_mask = driver_tier_df.eval(
                    driver_tier_config.driver_tier_context_query,
                    engine="python",
                )
            except Exception as exc:
                raise ValueError(
                    "Could not evaluate driver_tier_context_query="
                    f"{driver_tier_config.driver_tier_context_query!r}: {exc}"
                ) from exc
            tier1_context_mask = pd.Series(tier1_context_mask, index=driver_tier_df.index)
            if tier1_context_mask.dtype != bool:
                tier1_context_mask = tier1_context_mask.astype(bool)
            tier1_context_mask = tier1_context_mask.fillna(False)

        tier1_context_genes = driver_tier_df[tier1_context_mask]
        tier1_z_dc_quantile = float(
            driver_tier_config.tier1_z_dc_quantile
            if driver_tier_config.tier1_z_dc_quantile is not None
            else (
                driver_tier_config.default_tier1_z_dc_quantile
                if driver_tier_config.default_tier1_z_dc_quantile is not None
                else 0.10
            )
        )
        tier1_z_dc_threshold = (
            tier1_context_genes["z_dc"].quantile(tier1_z_dc_quantile)
            if len(tier1_context_genes)
            else float("nan")
        )
        global_z_dc_threshold = (
            driver_tier_df["z_dc"].quantile(driver_tier_config.global_z_dc_quantile)
            if len(driver_tier_df)
            else float("nan")
        )

        tier1_candidate_mask = tier1_context_mask & (driver_tier_df["z_dc"] <= tier1_z_dc_threshold)
        global_strict_mask = driver_tier_df["z_dc"] <= global_z_dc_threshold

        driver_tier_df["is_driver_tier_context"] = tier1_context_mask
        driver_tier_df["is_driver_tier1_candidate"] = tier1_candidate_mask
        driver_tier_df["is_driver_global_candidate"] = global_strict_mask
        driver_tier_df["gene_driver_tier"] = np.select(
            [tier1_candidate_mask, global_strict_mask], ["tier1", "tier2"], default="other"
        )
        driver_tier_df.attrs["tier1_z_dc_threshold"] = float(tier1_z_dc_threshold)
        driver_tier_df.attrs["global_z_dc_threshold"] = float(global_z_dc_threshold)
        self.analysis.genes.driver_tier = driver_tier_df
        return driver_tier_df

    def analyze_pathway_edge_score(
        self,
        pathway_gene_sets: Mapping[str, Iterable[str]],
        *,
        edge_score_name: str | Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Summarize intra-pathway consensus edges and selected edge scores.

        Inputs (from self):
            build_edge_stats_table_from_result(result), including gene names,
            module scope, and available edge score columns.
        Arguments:
            pathway_gene_sets maps pathway name to gene symbols; edge_score_name
            selects one or more score columns, or all scores when omitted.
        Outputs:
            DataFrame with pathway_name, n_pathway_genes,
            n_pathway_intra_edges, and finite-count/mean columns per selected
            edge score.
        Stores:
            self.analysis.edges.pathway_edge_score.
        """
        if edge_score_name is None:
            edge_score_names = list(self.result.edges.scores)
        elif isinstance(edge_score_name, str):
            edge_score_names = [edge_score_name]
        else:
            edge_score_names = [str(item) for item in edge_score_name]
        missing_edge_score_names = sorted(set(edge_score_names) - set(self.result.edges.scores))
        if missing_edge_score_names:
            raise ValueError(
                "edge_score_name values are not present in result.edges.scores: "
                f"{', '.join(missing_edge_score_names)}."
            )

        edge_stats_table = build_edge_stats_table_from_result(self.result)
        selected_edge_score_cols = [col for col in edge_stats_table.columns if col in edge_score_names]
        columns = ["pathway_name", "n_pathway_genes", "n_pathway_intra_edges"]
        for edge_score_col in selected_edge_score_cols:
            columns.extend([f"n_finite_{edge_score_col}", f"mean_{edge_score_col}"])
        if not pathway_gene_sets:
            pathway_edge_score_df = pd.DataFrame(columns=columns)
            self.analysis.edges.pathway_edge_score = pathway_edge_score_df
            return pathway_edge_score_df

        edge_gene_a_upper = edge_stats_table["gene_a"].astype(str).str.upper()
        edge_gene_b_upper = edge_stats_table["gene_b"].astype(str).str.upper()
        intra_edge_mask = edge_stats_table["edge_scope"].eq("intra")

        pathway_score_rows = []
        for pathway_name, pathway_genes in pathway_gene_sets.items():
            pathway_gene_set_upper = {str(gene).upper() for gene in pathway_genes}
            pathway_intra_edge_mask = (
                intra_edge_mask
                & edge_gene_a_upper.isin(pathway_gene_set_upper)
                & edge_gene_b_upper.isin(pathway_gene_set_upper)
            )
            pathway_score_row = {
                "pathway_name": str(pathway_name),
                "n_pathway_genes": int(len(pathway_gene_set_upper)),
                "n_pathway_intra_edges": int(pathway_intra_edge_mask.sum()),
            }
            for edge_score_col in selected_edge_score_cols:
                pathway_edge_score_values = edge_stats_table.loc[
                    pathway_intra_edge_mask,
                    edge_score_col,
                ].to_numpy(dtype=float)
                pathway_edge_score_values = pathway_edge_score_values[np.isfinite(pathway_edge_score_values)]
                pathway_score_row[f"n_finite_{edge_score_col}"] = int(len(pathway_edge_score_values))
                pathway_score_row[f"mean_{edge_score_col}"] = (
                    float(pathway_edge_score_values.mean())
                    if len(pathway_edge_score_values)
                    else np.nan
                )
            pathway_score_rows.append(pathway_score_row)
        pathway_edge_score_df = pd.DataFrame(pathway_score_rows, columns=columns)
        self.analysis.edges.pathway_edge_score = pathway_edge_score_df
        return pathway_edge_score_df

    def run_all_analyses(
        self,
        *,
        score_name: str,
        permutation_score_fn: PermutationScoreFn | None = None,
        condition_col: str | None = None,
        group_col: str | None = None,
        module_connectivity_score_fn: Callable | None = None,
        show_progress: bool = True,
    ) -> "GrnAnalyzer":
        """Run the standard post-build analysis chain.

        Inputs (from self):
            A completed GrnResult with data, network, modules, edges, and genes.
        Arguments:
            score_name selects the edge score for module deviation and
            neighbor score. permutation_score_fn (or self.config.permutation_score_fn)
            drives the network-level directionality analysis; condition_col selects the
            continuous donor signal, group_col selects the categorical labels.
            module_connectivity_score_fn optionally enables module connectivity scoring.
        Outputs:
            self, with populated analysis.network.network_directionality,
            analysis.modules.module_edge_score_deviation, optional
            analysis.modules.module_connectivity_score, and
            analysis.genes.neighbor_edge_score.
        """
        self.analyze_network_directionality(
            permutation_score_fn=permutation_score_fn,
            condition_col=condition_col,
            group_col=group_col,
        )
        self.analyze_module_edge_score_deviation(edge_score_name=score_name)
        if module_connectivity_score_fn is not None:
            self.analyze_module_connectivity_score(
                connectivity_score_fn=module_connectivity_score_fn,
                show_progress=show_progress,
            )
        self.analyze_gene_neighbor_edge_score(edge_score_name=score_name)
        return self


# ---------------------------------------------------------------------------
# 2. Donor-shuffle permutation framework
# ---------------------------------------------------------------------------

class _NetworkDirectionalityPermState(NamedTuple):
    """State broadcast to worker processes once at pool initialization."""
    edge_weights: np.ndarray
    edge_present: np.ndarray
    condition: np.ndarray
    score_fn: PermutationScoreFn
    edge_rows: np.ndarray
    edge_cols: np.ndarray
    n_genes: int


_NETWORK_DIRECTIONALITY_PERM_STATE: _NetworkDirectionalityPermState | None = None


def _network_directionality_pool_initializer(state: _NetworkDirectionalityPermState) -> None:
    global _NETWORK_DIRECTIONALITY_PERM_STATE
    _NETWORK_DIRECTIONALITY_PERM_STATE = state


def _aggregate_network_directionality_stats(
    edge_scores: np.ndarray,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    n_genes: int,
) -> tuple[float, float, float, float]:
    """Aggregate per-edge scores into edge-mean and node balance stats.

    Inputs example:
        edge_scores=(n_testable,) float, edge_rows/edge_cols=(n_testable,) int.
    Outputs example:
        (mean_edge_score, frac_positive, frac_negative, balance).
    """
    finite = np.isfinite(edge_scores)
    if not finite.any():
        raise ValueError("permutation_score_fn produced no finite per-edge scores.")
    edge_mean = float(edge_scores[finite].mean())
    node_score_sum = np.zeros(n_genes, dtype=np.float64)
    node_score_count = np.zeros(n_genes, dtype=np.float64)
    np.add.at(node_score_sum, edge_rows[finite], edge_scores[finite])
    np.add.at(node_score_sum, edge_cols[finite], edge_scores[finite])
    np.add.at(node_score_count, edge_rows[finite], 1)
    np.add.at(node_score_count, edge_cols[finite], 1)
    nodes_with_scores = node_score_count > 0
    if not nodes_with_scores.any():
        raise ValueError("No genes are represented by finite edge scores.")
    node_mean_score = node_score_sum[nodes_with_scores] / node_score_count[nodes_with_scores]
    frac_positive = float((node_mean_score > 0).sum() / nodes_with_scores.sum())
    frac_negative = float((node_mean_score < 0).sum() / nodes_with_scores.sum())
    balance = float(np.sign(node_mean_score).mean())
    return edge_mean, frac_positive, frac_negative, balance


def _network_directionality_perm_worker(seed: int) -> tuple[float, float]:
    """Shuffle donor condition once and compute permutation statistics.

    Inputs example:
        seed=42; shared state has been installed by _network_directionality_pool_initializer().
    Outputs example:
        (permuted_mean_edge_score, permuted_node_balance).
    """
    state = _NETWORK_DIRECTIONALITY_PERM_STATE
    rng = np.random.RandomState(seed)
    shuffled = state.condition.copy()
    rng.shuffle(shuffled)
    edge_scores = state.score_fn(state.edge_weights, state.edge_present, shuffled)
    edge_scores = np.asarray(edge_scores, dtype=np.float64)
    edge_mean, _, _, balance = _aggregate_network_directionality_stats(
        edge_scores,
        state.edge_rows,
        state.edge_cols,
        state.n_genes,
    )
    return edge_mean, balance


def _two_sided_permutation_p_value(null_dist: np.ndarray, observed: float, n_permutations: int) -> float:
    """Two-sided permutation p-value with +1/+1 smoothing.

    Inputs example:
        null_dist=ndarray(n_permutations), observed=0.05.
    Outputs example:
        smoothed two-sided p-value in (0, 1].
    """
    p_less = (np.sum(null_dist <= observed) + 1) / (n_permutations + 1)
    p_greater = (np.sum(null_dist >= observed) + 1) / (n_permutations + 1)
    return float(min(1.0, 2.0 * min(float(p_less), float(p_greater))))


def _call_builder_as_permutation_score(
    edge_weights: np.ndarray,
    edge_present: np.ndarray,
    condition: np.ndarray,
    *,
    builder_score_fn: Callable,
    value_col: str,
    score_column_kwarg: str,
    return_key: str | None,
    donor_info_extras: Mapping[str, np.ndarray],
    score_fn_kwargs: Mapping[str, object],
) -> np.ndarray:
    """Top-level adapter target so functools.partial remains pickleable."""
    cond_arr = np.asarray(condition)
    info = {value_col: cond_arr}
    for col, values in donor_info_extras.items():
        info[col] = values
    mini_info = pd.DataFrame(info)
    result = builder_score_fn(
        edge_weights,
        edge_present,
        mini_info,
        False,
        **score_fn_kwargs,
    )
    if isinstance(result, Mapping):
        if return_key is not None:
            if return_key not in result:
                available = ", ".join(sorted(str(key) for key in result))
                raise ValueError(
                    f"builder_score_fn did not return score {return_key!r}. Available: {available}"
                )
            return np.asarray(result[return_key])
        if len(result) == 1:
            return np.asarray(next(iter(result.values())))
        available = ", ".join(sorted(str(key) for key in result))
        raise ValueError(
            "builder_score_fn returned multiple scores; set return_key to select one. "
            f"Available: {available}"
        )
    return np.asarray(result)


def adapt_builder_to_permutation_score_fn(
    builder_score_fn: Callable,
    *,
    value_col: str,
    score_column_kwarg: str = "condition_col",
    return_key: str | None = None,
    donor_info_extras: Mapping[str, np.ndarray] | None = None,
    **score_fn_kwargs,
) -> PermutationScoreFn:
    """Adapt a builder-style score function to the analyzer permutation contract.

    Inputs example:
        builder_score_fn=continuous_condition_score,
        value_col="donor_age",
        score_column_kwarg="condition_col",
        donor_info_extras={"cell_count": np.ndarray(n_donor)},
        covariate_col="cell_count".
    Outputs example:
        PermutationScoreFn that, when called with (edge_weights, edge_present,
        condition), builds a mini donor_info DataFrame and delegates to
        builder_score_fn.

    `value_col` is the mini-DataFrame column name receiving the permuted
    values. `score_column_kwarg` is the kwarg name used by the builder fn to read
    that column (for example `condition_col` or `group_col`).
    `donor_info_extras` provides any non-condition columns the builder fn
    needs (e.g. covariate or group columns) — pre-extracted ndarrays of
    length n_donor. Additional `score_fn_kwargs` are forwarded verbatim.
    If the builder fn returns multiple score arrays, `return_key` selects which
    one to expose to the analyzer. When omitted, a single returned score is
    required.
    """
    extras = dict(donor_info_extras or {})
    forwarded = dict(score_fn_kwargs)
    forwarded[score_column_kwarg] = value_col
    return partial(
        _call_builder_as_permutation_score,
        builder_score_fn=builder_score_fn,
        value_col=value_col,
        score_column_kwarg=score_column_kwarg,
        return_key=return_key,
        donor_info_extras=extras,
        score_fn_kwargs=forwarded,
    )


__all__ = [
    "adapt_builder_to_permutation_score_fn",
    "GrnAnalyzer",
    "GrnAnalysisResult",
    "PermutationScoreFn",
]
