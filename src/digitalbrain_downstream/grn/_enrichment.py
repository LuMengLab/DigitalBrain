"""Enrichment and TF-universe helpers for Grn analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ._results import GrnResult


ENRICHR_COLUMNS = [
    "term", "overlap", "p_value", "adjusted_p_value",
    "old_p_value", "old_adjusted_p_value", "odds_ratio", "combined_score",
    "genes", "is_significant",
]


def _standardize_enrichr_results(table: pd.DataFrame) -> pd.DataFrame:
    """Normalize Enrichr result column names to a fixed schema.

    Inputs example:
        table is gseapy.enrichr(...).results with Enrichr-style column names.
    Outputs example:
        DataFrame with ENRICHR_COLUMNS and numeric p-value / score columns.
    """
    rename = {
        "Term": "term",
        "Overlap": "overlap",
        "P-value": "p_value",
        "Adjusted P-value": "adjusted_p_value",
        "Old P-value": "old_p_value",
        "Old Adjusted P-value": "old_adjusted_p_value",
        "Odds Ratio": "odds_ratio",
        "Combined Score": "combined_score",
        "Genes": "genes",
    }
    out = table.rename(columns=rename).copy()
    for col in ["p_value", "adjusted_p_value", "old_p_value", "old_adjusted_p_value", "odds_ratio", "combined_score"]:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ["term", "overlap", "genes"]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)
    out["is_significant"] = out["adjusted_p_value"] < 0.05
    return out[ENRICHR_COLUMNS]


def load_tf_universes(paths: Mapping[str, str | Path]) -> dict[str, list[str]]:
    """Read TF universe files into uppercase gene-name lists.

    Inputs example:
        paths={"lambert": "/path/to/humantfs_lambert.tsv"}.
    Outputs example:
        {"lambert": ["AR", "SOX2", ...]}.
    """
    universes = {}
    for name, path in paths.items():
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Missing TF universe '{name}': {path}")
        universes[name] = sorted({token.strip().upper() for token in path.read_text().split() if token.strip()})
    return universes


def run_pathway_enrichment(
    result: GrnResult,
    gmt_mapping: Mapping[str, str | Path],
    *,
    score_type: str | None = None,
    top_n: int = 200,
    organism: str = "human",
    zdc_ascending: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Enrichr ORA on top z_DC genes and store outputs on result.

    Inputs example:
        result.genes.zdc_ranking has score_type/gene/z_dc; gmt_mapping maps
        GMT names to local gene-set files.
    Outputs example:
        (pathway_enrichment, enrichment_failures) DataFrames also attached to result.genes.
    """
    import gseapy as gp

    ranking = result.genes.zdc_ranking
    if score_type is None:
        score_type = str(next(iter(result.edges.scores)))
    top_genes = (
        ranking[ranking["score_type"] == score_type]
        .sort_values("z_dc", ascending=bool(zdc_ascending))
        .head(top_n)["gene"]
        .astype(str)
        .tolist()
    )
    zdc_scope = "zdc_bottom" if zdc_ascending else "zdc_top"
    zdc_scope_id = f"{'bottom' if zdc_ascending else 'top'}{top_n}"
    background = sorted(set(str(gene) for gene in result.data.genes))
    rows = []
    failures = []
    for gmt_name, gmt_path in gmt_mapping.items():
        try:
            enrichment = gp.enrichr(
                gene_list=top_genes,
                gene_sets=str(gmt_path),
                background=background,
                organism=organism,
                outdir=None,
                no_plot=True,
            )
            table = _standardize_enrichr_results(enrichment.results.copy())
            table.insert(0, "gmt", str(gmt_name))
            table.insert(0, "scope_id", zdc_scope_id)
            table.insert(0, "scope", zdc_scope)
            table.insert(0, "score_type", score_type)
            rows.append(table)
        except Exception as exc:
            failures.append({"score_type": score_type, "gmt": str(gmt_name), "error": str(exc)[:200]})
    result.genes.pathway_enrichment = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    result.genes.enrichment_failures = pd.DataFrame(failures)
    return result.genes.pathway_enrichment, result.genes.enrichment_failures


def build_tf_panel(
    result: GrnResult,
    tf_universes: Mapping[str, Iterable[str]],
    *,
    score_type: str | Sequence[str] | None = None,
    max_top_n: int = 100,
    min_universe_overlap: int = 100,
    zdc_ascending: bool = False,
) -> pd.DataFrame:
    """Select top-ranked TFs from TF universes and store the panel on result.

    Inputs example:
        tf_universes={"lambert": ["SOX2", "AR", ...]},
        result.genes.zdc_ranking has gene/z_dc/module/degree_intra columns.
    Outputs example:
        DataFrame columns score_type, tf_universe, tf, tf_rank, z_dc,
        dc_raw, module, degree_intra, also attached to result.genes.tf_panel.
    """
    ranking = result.genes.zdc_ranking
    if score_type is None:
        score_types = sorted(ranking["score_type"].dropna().unique().tolist())
    elif isinstance(score_type, str):
        score_types = [score_type]
    else:
        score_types = [str(item) for item in score_type]

    rows = []
    for one_score_type in score_types:
        score_ranking = ranking[ranking["score_type"] == one_score_type].dropna(subset=["z_dc"]).copy()
        score_ranking = score_ranking.sort_values("z_dc", ascending=bool(zdc_ascending)).drop_duplicates("gene", keep="first").reset_index(drop=True)
        score_ranking["gene_upper"] = score_ranking["gene"].astype(str).str.upper()
        for universe_name, universe_genes in tf_universes.items():
            universe = {str(gene).upper() for gene in universe_genes}
            tf_ranking = score_ranking[score_ranking["gene_upper"].isin(universe)].copy().reset_index(drop=True)
            if len(tf_ranking) < min_universe_overlap:
                raise ValueError(f"Only {len(tf_ranking)} ranked TFs for {one_score_type} / {universe_name}")
            tf_ranking["tf_rank"] = np.arange(1, len(tf_ranking) + 1)
            for _, row in tf_ranking.head(max_top_n).iterrows():
                rows.append({
                    "score_type": one_score_type,
                    "tf_universe": universe_name,
                    "tf": str(row["gene_upper"]),
                    "tf_rank": int(row["tf_rank"]),
                    "z_dc": float(row["z_dc"]),
                    "dc_raw": float(row["dc_raw"]),
                    "module": int(row["module"]),
                    "degree_intra": int(row["degree_intra"]),
                })
    result.genes.tf_panel = pd.DataFrame(rows)
    return result.genes.tf_panel


__all__ = [
    "load_tf_universes",
    "run_pathway_enrichment",
    "build_tf_panel",
]
