"""Shared donor-level Grn builder.

donor cosine -> donor CLR -> per-donor mKNN+ -> donor-support consensus graph
-> Leiden modules -> external edge score function -> z_DC.

`GrnBuilder` only owns the build pipeline (prepare_data -> build_network ->
build_graph -> score_edges -> score_genes). Statistical analyses on the
finished `GrnResult` live on `GrnAnalyzer` in `_stats.py`.

Stages are pure data containers (see `_results.py`); the orchestrator below
holds them as `self.<stage>_stage` attributes and reaches across stages
through `self`, not through stage back-references.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ._config import BuildConfig
from ._graph_building import (
    compute_consensus_clr,
    build_donor_support_graphs,
    compute_clr_networks,
    extract_consensus_edges,
    detect_graph_modules,
    extract_edge_values,
)
from ._results import (
    DataResult,
    DataStage,
    EdgeResult,
    EdgeScoreStage,
    GeneResult,
    GeneScoreStage,
    GraphBuildStage,
    GrnResult,
    ModuleResult,
    NetworkBuildStage,
    NetworkResult,
)
from ._utils import build_gene_module_lookup


class GrnBuilder:
    """Stateful donor-level Grn build pipeline.

    The class does not read project-specific files. Notebooks should load donor
    networks and donor information, then pass them to `run`. Post-build
    statistical analyses live in `_stats.py` as top-level functions.
    """

    def __init__(self, config: BuildConfig | None = None):
        self.config = config or BuildConfig()
        self.data_stage: DataStage | None = None
        self.network_stage: NetworkBuildStage | None = None
        self.graph_stage: GraphBuildStage | None = None
        self.edge_score_stage: EdgeScoreStage | None = None
        self.gene_score_stage: GeneScoreStage | None = None
        self.result: GrnResult | None = None

    @property
    def _has_qc_group(self) -> bool:
        return self.config.qc_group_col is not None

    @property
    def data(self) -> DataStage:
        if self.data_stage is None:
            raise RuntimeError("Run prepare_data first.")
        return self.data_stage

    @property
    def network(self) -> NetworkBuildStage:
        if self.network_stage is None:
            raise RuntimeError("Run build_network first.")
        return self.network_stage

    @property
    def graph(self) -> GraphBuildStage:
        if self.graph_stage is None:
            raise RuntimeError("Run build_graph first.")
        return self.graph_stage

    @property
    def edge_scores(self) -> EdgeScoreStage:
        if self.edge_score_stage is None:
            raise RuntimeError("Run score_edges first.")
        return self.edge_score_stage

    def run(
        self,
        donor_networks: Mapping[str, Mapping],
        donor_info: pd.DataFrame,
    ) -> GrnResult:
        """Run the core Grn build pipeline.

        Inputs example:
            donor_networks["D1"] = {"genes": genes, "reference": {"cosine_similarity_matrix": W}}
            donor_info = pd.DataFrame({"donor_ID": ["D1"], "donor_age": [72], "diagnosis": ["old"], "cell_count": [80]})
        Outputs example:
            GrnResult with data, network, modules, edges, and genes populated.
        """
        self.prepare_data(donor_networks, donor_info)
        self.build_network()
        self.build_graph()
        self.score_edges()
        self.score_genes()
        return self.result # type: ignore

    def prepare_data(
        self,
        donor_networks: Mapping[str, Mapping],
        donor_info: pd.DataFrame,
    ) -> DataStage:
        """Filter donors, build the shared gene universe, and align donor matrices.

        Inputs example:
            donor_networks["D1"] contains genes and reference["cosine_similarity_matrix"].
            donor_info has donor/cell-count columns configured in BuildConfig plus any score metadata.
        Outputs example:
            DataStage(donor_info=DataFrame with all donor columns,
            aligned_networks=(n_donor, n_gene, n_gene), gene_present=(n_donor, n_gene)).
        """
        donor_qc, filtered_donor_networks = self.filter_donor_networks(donor_networks, donor_info)
        genes, gene_to_index = self.build_gene_universe(filtered_donor_networks)
        aligned = self.align_donor_networks(filtered_donor_networks, genes, gene_to_index)
        donor_info_table = self._build_donor_info_table(filtered_donor_networks, aligned["donor_ids"])
        self.data_stage = DataStage(
            donor_qc=donor_qc,
            filtered_donor_networks=filtered_donor_networks,
            genes=genes,
            gene_to_index=dict(gene_to_index),
            donor_info=donor_info_table,
            aligned_networks=aligned["networks"],
            gene_present=aligned["presence"],
        )
        return self.data_stage

    def build_network(self) -> NetworkBuildStage:
        """Compute donor-level CLR matrices and donor-averaged consensus CLR.

        Inputs (from self):
            data_stage.aligned_networks   # (n_donor, n_gene, n_gene)
            data_stage.gene_present       # (n_donor, n_gene)
            config.show_progress
        Outputs example:
            NetworkBuildStage(clr_networks=(n_donor, n_gene, n_gene), consensus_clr=(n_gene, n_gene),
            donor_count_by_edge=(n_gene, n_gene)).
        """
        data = self.data
        clr_networks = compute_clr_networks(data.aligned_networks, data.gene_present, show_progress=self.config.show_progress)
        consensus_clr, donor_count_by_edge = compute_consensus_clr(clr_networks, data.gene_present)
        self.network_stage = NetworkBuildStage(
            clr_networks=clr_networks,
            consensus_clr=consensus_clr,
            donor_count_by_edge=donor_count_by_edge,
        )
        return self.network_stage

    def build_graph(self) -> GraphBuildStage:
        """Build per-donor mKNN+ graphs, consensus graph, modules, and edge table.

        Inputs (from self):
            data_stage.donor_ids, donor_cell_count, gene_present, genes
            network_stage.clr_networks, consensus_clr
            config.graph, config.leiden, config.verbose, config.show_progress
        Outputs example:
            GraphBuildStage(consensus_graph=csr_matrix, module_members={0: gene_index_array},
            edge_rows/edge_cols=(n_edge,), edge_weights=(n_edge, n_donor), edge_present=(n_edge, n_donor)).
        """
        data, network = self.data, self.network
        donor_graphs, donor_network_stats, edge_donor_support, consensus_graph = build_donor_support_graphs(
            network.clr_networks,
            data.gene_present,
            network.consensus_clr,
            data.donor_ids,
            data.donor_cell_count,
            self.config.graph,
            show_progress=self.config.show_progress,
        )
        module_labels, module_members = detect_graph_modules(consensus_graph, len(data.genes), self.config.leiden, verbose=self.config.verbose)
        edge_rows, edge_cols = extract_consensus_edges(consensus_graph)
        edge_weights, edge_present = extract_edge_values(
            network.clr_networks,
            data.gene_present,
            edge_rows,
            edge_cols,
            show_progress=self.config.show_progress,
        )
        self.graph_stage = GraphBuildStage(
            donor_graphs=donor_graphs,
            donor_network_stats=donor_network_stats,
            edge_donor_support=edge_donor_support,
            consensus_graph=consensus_graph,
            module_labels=module_labels,
            module_members=module_members,
            edge_rows=edge_rows,
            edge_cols=edge_cols,
            edge_weights=edge_weights,
            edge_present=edge_present,
        )
        return self.graph_stage

    def score_edges(self) -> EdgeScoreStage:
        """Score each consensus edge with the configured donor-level statistic.

        Inputs (from self):
            data_stage.donor_info         # donor metadata DataFrame (donor/cell_count/qc_group + extras)
            graph_stage.edge_weights      # (n_edge, n_donor)
            graph_stage.edge_present      # (n_edge, n_donor)
            config.edge_score_fn          # user-supplied callable, receives (weights, present, donor_info, show_progress, *, builder)
            config.show_progress
        Outputs example:
            EdgeScoreStage(edge_scores={"edge_condition_rho": np.ndarray(n_edge)}).
        """
        if self.config.edge_score_fn is None:
            raise ValueError("BuildConfig.edge_score_fn must be set before running GrnBuilder.")
        data, graph = self.data, self.graph
        raw_scores = self.config.edge_score_fn(
            graph.edge_weights,
            graph.edge_present,
            data.donor_info,
            self.config.show_progress,
            builder=self,
        )
        edge_scores = {name: np.asarray(values, dtype=np.float32) for name, values in raw_scores.items()}
        self.edge_score_stage = EdgeScoreStage(edge_scores=edge_scores)
        return self.edge_score_stage

    def score_genes(self, *, zdc_ascending: bool = False) -> GeneScoreStage:
        """Project edge scores to genes with within-module degree-corrected z_DC.

        Inputs (from self):
            data_stage.genes
            graph_stage.edge_rows, edge_cols, module_members
            edge_score_stage.edge_scores
            config.zdc, config.show_progress

        `zdc_ascending=True` ranks most negative z_DC genes first.

        Outputs example:
            GeneScoreStage(zdc_ranking columns: score_type, gene_index, gene, module,
            dc_raw, z_dc, degree_intra).
        """
        data, network, graph = self.data, self.network, self.graph
        edge_stage = self.edge_scores
        gene_zdc_ranking = self.compute_gene_zdc(
            edge_stage.edge_scores,
            graph.edge_rows,
            graph.edge_cols,
            graph.module_members,
            data.genes,
            zdc_ascending=zdc_ascending,
        )
        self.gene_score_stage = GeneScoreStage(zdc_ranking=gene_zdc_ranking)
        self.result = self._build_result(data, network, graph, edge_stage, self.gene_score_stage)
        return self.gene_score_stage

    def _build_result(
        self,
        data: DataStage,
        network: NetworkBuildStage,
        graph: GraphBuildStage,
        edge_stage: EdgeScoreStage,
        gene_stage: GeneScoreStage,
    ) -> GrnResult:
        return GrnResult(
            data=DataResult(
                donor_qc=data.donor_qc,
                filtered_donor_networks=data.filtered_donor_networks,
                genes=data.genes,
                gene_to_index=data.gene_to_index,
                donor_info=data.donor_info,
                aligned_networks=data.aligned_networks,
                gene_present=data.gene_present,
            ),
            network=NetworkResult(
                clr_networks=network.clr_networks,
                consensus_clr=network.consensus_clr,
                donor_count_by_edge=network.donor_count_by_edge,
                donor_graphs=graph.donor_graphs,
                donor_network_stats=graph.donor_network_stats,
                consensus_graph=graph.consensus_graph,
            ),
            modules=ModuleResult(
                labels=graph.module_labels,
                members=graph.module_members,
            ),
            edges=EdgeResult(
                rows=graph.edge_rows,
                cols=graph.edge_cols,
                weights=graph.edge_weights,
                present=graph.edge_present,
                donor_support=graph.edge_donor_support,
                scores=edge_stage.edge_scores,
            ),
            genes=GeneResult(zdc_ranking=gene_stage.zdc_ranking),
        )

    def filter_donor_networks(
        self,
        donor_networks: Mapping[str, Mapping],
        donor_info: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, dict]]:
        """Attach donor_info fields to donor networks and apply cell-count QC.

        Inputs example:
            donor_networks["D1"] = {"genes": genes, "reference": {"cosine_similarity_matrix": W}}
            donor_info has columns configured by donor_col, cell_count_col, and optional qc_group_col.
        Outputs example:
            donor_qc DataFrame plus filtered["D1"] = {"network": donor_network, "donor_row": donor_row,
            "cell_count": 80, "qc_group": "old"}.
        """
        required_cols = [self.config.donor_col, self.config.cell_count_col]
        missing = [col for col in required_cols if col not in donor_info.columns]
        if missing:
            raise ValueError(f"donor_info is missing required build column(s): {missing}.")
        if self.config.min_cells_by_group and self.config.qc_group_col is None:
            raise ValueError("BuildConfig.qc_group_col must be set when min_cells_by_group is not empty.")
        if self.config.qc_group_col is not None and self.config.qc_group_col not in donor_info.columns:
            raise ValueError(f"donor_info is missing configured qc_group_col: {self.config.qc_group_col!r}.")

        donor_info_indexed = donor_info.set_index(self.config.donor_col, drop=False)
        rows = []
        filtered_donor_networks: dict[str, dict] = {}
        for donor_id, donor_network in donor_networks.items():
            donor_row = donor_info_indexed.loc[donor_id]
            cell_count = int(donor_row[self.config.cell_count_col])
            qc_group = str(donor_row[self.config.qc_group_col]) if self._has_qc_group else None
            min_cells = int(self.config.min_cells_by_group.get(qc_group, self.config.min_cells))
            n_genes = len(donor_network["genes"])
            passes_qc = cell_count >= min_cells
            qc_row = {
                "donor": donor_id,
                "cell_count": cell_count,
                "n_genes": n_genes,
                "min_cells": min_cells,
                "included": bool(passes_qc),
                "exclude_reason": "" if passes_qc else "low_cell_count",
            }
            if self._has_qc_group:
                qc_row["qc_group"] = qc_group
            rows.append(qc_row)
            if passes_qc:
                filtered = {
                    "network": donor_network,
                    "donor_row": donor_row,
                    "cell_count": cell_count,
                }
                if self._has_qc_group:
                    filtered["qc_group"] = qc_group
                filtered_donor_networks[donor_id] = filtered
        donor_qc = pd.DataFrame(rows)
        if not filtered_donor_networks:
            raise ValueError("No donors passed filtering.")
        return donor_qc, filtered_donor_networks

    def build_gene_universe(self, filtered_donor_networks: Mapping[str, dict]) -> tuple[np.ndarray, dict[str, int]]:
        """Keep genes observed in at least config.gene_min_donors donors.

        Inputs example:
            filtered_donor_networks = filtered donor networks returned by filter_donor_networks().
        Outputs example:
            genes=array(["A", "B", ...]), gene_to_index={"A": 0, "B": 1}.
        """
        counts: dict[str, int] = {}
        for item in filtered_donor_networks.values():
            for gene in item["network"]["genes"]:
                gene = str(gene)
                counts[gene] = counts.get(gene, 0) + 1
        genes = np.array(sorted(g for g, n in counts.items() if n >= self.config.gene_min_donors), dtype=object)
        if len(genes) == 0:
            raise ValueError("No genes passed gene_min_donors.")
        return genes, {str(gene): index for index, gene in enumerate(genes.tolist())}

    def align_donor_networks(
        self,
        filtered_donor_networks: Mapping[str, dict],
        genes: np.ndarray,
        gene_to_index: Mapping[str, int],
    ) -> dict:
        """Align donor-specific matrices to the shared gene order.

        Inputs example:
            genes=array(["A", "B", "C"]) and each donor network has its own genes order.
        Outputs example:
            {"donor_ids": [...], "networks": (n_donor, n_gene, n_gene), "presence": (n_donor, n_gene)}.
        """
        donor_ids = sorted(filtered_donor_networks)
        n_donors = len(donor_ids)
        n_genes = len(genes)
        networks = np.zeros((n_donors, n_genes, n_genes), dtype=np.float32)
        presence = np.zeros((n_donors, n_genes), dtype=bool)
        for donor_index, donor_id in enumerate(tqdm(donor_ids, desc="align donor networks", leave=False, disable=not self.config.show_progress)):
            donor_network = filtered_donor_networks[donor_id]["network"]
            donor_genes = np.asarray([str(gene) for gene in donor_network["genes"]], dtype=object)
            source_index_list = []
            dst_idx_list = []
            for donor_gene_index, gene in enumerate(donor_genes.tolist()):
                dst = gene_to_index.get(gene)
                if dst is not None:
                    source_index_list.append(donor_gene_index)
                    dst_idx_list.append(dst)
            if dst_idx_list:
                source_indices = np.asarray(source_index_list, dtype=np.int32)
                destination_indices = np.asarray(dst_idx_list, dtype=np.int32)
                presence[donor_index, destination_indices] = True
                donor_cosine_sim = np.asarray(donor_network["reference"]["cosine_similarity_matrix"], dtype=np.float32)
                networks[donor_index][np.ix_(destination_indices, destination_indices)] = donor_cosine_sim[np.ix_(source_indices, source_indices)]
        return {
            "donor_ids": donor_ids,
            "networks": networks,
            "presence": presence,
        }

    def _build_donor_info_table(
        self,
        filtered_donor_networks: Mapping[str, dict],
        donor_ids: list[str],
    ) -> pd.DataFrame:
        """Merge per-donor base columns with the original donor_info extras.

        Outputs example:
            DataFrame columns donor, cell_count, optional qc_group, plus any
            extra columns from the original donor_info (e.g. age, batch).
        """
        base = {
            "donor": donor_ids,
            "cell_count": [filtered_donor_networks[d]["cell_count"] for d in donor_ids],
        }
        if self._has_qc_group:
            base["qc_group"] = [filtered_donor_networks[d]["qc_group"] for d in donor_ids]
        table = pd.DataFrame(base)

        extra_frame = pd.DataFrame(
            [filtered_donor_networks[d]["donor_row"] for d in donor_ids]
        ).reset_index(drop=True)
        extra_cols = [c for c in extra_frame.columns if c not in table.columns]
        if extra_cols:
            table = pd.concat([table, extra_frame[extra_cols]], axis=1)
        return table

    def compute_gene_zdc(
        self,
        edge_scores: Mapping[str, np.ndarray],
        edge_rows: np.ndarray,
        edge_cols: np.ndarray,
        module_members: Mapping[int, np.ndarray],
        genes: np.ndarray,
        *,
        zdc_ascending: bool = False,
    ) -> pd.DataFrame:
        """Compute within-module degree-corrected gene scores.

        Inputs example:
            edge_scores={"edge_condition_rho": values}, edge_rows/edge_cols from GraphBuildStage.
            zdc_ascending=True ranks most negative z_DC genes first.
        Outputs example:
            DataFrame columns score_type, gene_index, gene, module, dc_raw, z_dc, degree_intra.
        """
        gene_to_module = build_gene_module_lookup(module_members, len(genes))
        edge_modules = gene_to_module[edge_rows]
        same_module = (edge_modules >= 0) & (edge_modules == gene_to_module[edge_cols])

        records = []
        for score_name, score_values in edge_scores.items():
            for module_id in tqdm(sorted(module_members), desc=f"z_DC {score_name}", leave=False, disable=not self.config.show_progress):
                edge_mask = same_module & (edge_modules == int(module_id)) & np.isfinite(score_values)
                edge_index = np.where(edge_mask)[0]
                if len(edge_index) < self.config.zdc.min_module_tested_intra_edges:
                    continue
                records.extend(self._compute_gene_zdc_for_module(score_name, int(module_id), edge_index, score_values, edge_rows, edge_cols, genes))
        zdc = pd.DataFrame(records)
        if zdc.empty:
            return pd.DataFrame(columns=["score_type", "gene_index", "gene", "module", "dc_raw", "z_dc", "degree_intra"])
        if len(zdc):
            zdc = zdc.sort_values(["score_type", "z_dc"], ascending=[True, bool(zdc_ascending)]).reset_index(drop=True)
        return zdc

    def _compute_gene_zdc_for_module(
        self,
        score_name: str,
        module_id: int,
        edge_index: np.ndarray,
        score_values: np.ndarray,
        edge_rows: np.ndarray,
        edge_cols: np.ndarray,
        genes: np.ndarray,
    ) -> list[dict]:
        rows = edge_rows[edge_index]
        cols = edge_cols[edge_index]
        values = score_values[edge_index].astype(np.float32)
        degree = (
            np.bincount(rows, minlength=len(genes)) +
            np.bincount(cols, minlength=len(genes))
        ).astype(np.float32)
        valid_genes = np.where(degree >= self.config.zdc.min_gene_intra_edges)[0]
        if len(valid_genes) == 0:
            return []
        observed_sum = (
            np.bincount(rows, weights=values, minlength=len(genes)) +
            np.bincount(cols, weights=values, minlength=len(genes))
        )
        observed_dc = observed_sum[valid_genes] / degree[valid_genes]

        rng = np.random.default_rng(self.config.zdc.seed + int(module_id))
        null = np.empty((self.config.zdc.n_permutations, len(valid_genes)), dtype=np.float32)
        for perm_idx in tqdm(range(self.config.zdc.n_permutations), desc=f"perm {score_name} M{module_id}", leave=False, disable=not self.config.show_progress):
            shuffled = rng.permutation(values)
            shuffled_sum = (
                np.bincount(rows, weights=shuffled, minlength=len(genes)) +
                np.bincount(cols, weights=shuffled, minlength=len(genes))
            )
            null[perm_idx] = shuffled_sum[valid_genes] / degree[valid_genes]

        null_mean = null.mean(axis=0)
        null_std = null.std(axis=0)
        z_dc = np.full(len(valid_genes), np.nan, dtype=np.float32)
        ok = null_std > 1e-10
        z_dc[ok] = (observed_dc[ok] - null_mean[ok]) / null_std[ok]
        return [
            {
                "score_type": score_name,
                "gene_index": int(gene_index),
                "gene": str(genes[gene_index]),
                "module": int(module_id),
                "dc_raw": float(raw),
                "z_dc": float(z),
                "degree_intra": int(deg),
            }
            for gene_index, raw, z, deg in zip(valid_genes, observed_dc, z_dc, degree[valid_genes])
        ]


__all__ = ["GrnBuilder"]
