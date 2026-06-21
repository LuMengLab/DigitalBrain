"""Quality control utilities for single-cell data.

Paper context: harmonized human brain datasets were curated before downstream
analysis, and hippocampal ageing analyses used embedding-space quality control
to retain the cells used for DGC and donor-resolved network analyses.
"""
import numpy as np
from scipy.stats import median_abs_deviation
import scanpy as sc
import anndata as ad

from .config import QCConfig


def compute_outlier_mask(adata, metric: str, n_mads: int):
    """
    Identify outliers based on median absolute deviation.
    
    Args:
        adata: AnnData object
        metric: Column name in adata.obs to check for outliers
        n_mads: Number of median absolute deviations for outlier threshold

    Returns:
        Boolean array indicating outlier cells
    """
    metric_values = adata.obs[metric]
    outlier_mask = (metric_values < np.median(metric_values) - n_mads * median_abs_deviation(metric_values)) | (
        np.median(metric_values) + n_mads * median_abs_deviation(metric_values) < metric_values
    )
    return outlier_mask


def filter_cells_by_qc(adata: ad.AnnData, config: QCConfig | None = None) -> ad.AnnData:
    """
    Perform quality control on single-cell data.
    
    Filters cells based on:
    - Total counts outliers (5 MADs)
    - Number of genes outliers (5 MADs)
    - Percentage of counts in top 20 genes outliers (5 MADs)
    - Mitochondrial content outliers (3 MADs or >8%)
    
    Args:
        adata: AnnData object with raw counts
        
    Returns:
        Filtered AnnData object
    """
    config = config or QCConfig()
    adata.var["mt"] = adata.var_names.str.startswith(config.mt_prefix)
    adata.var["ribo"] = adata.var_names.str.startswith(config.ribo_prefixes)
    adata.var["hb"] = adata.var_names.str.contains(config.hb_pattern)

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=list(config.qc_vars),
        inplace=True,
        percent_top=list(config.percent_top),
        log1p=config.log1p,
    )

    adata.obs["outlier_mask"] = (
        compute_outlier_mask(adata, "log1p_total_counts", config.outlier_nmads)
        | compute_outlier_mask(adata, "log1p_n_genes_by_counts", config.outlier_nmads)
        | compute_outlier_mask(
            adata,
            f"pct_counts_in_top_{config.percent_top[0]}_genes",
            config.outlier_nmads,
        )
    )

    adata.obs["mt_outlier"] = compute_outlier_mask(adata, "pct_counts_mt", config.mt_outlier_nmads) | (
        adata.obs["pct_counts_mt"] > config.max_pct_counts_mt
    )
    
    return adata[(~adata.obs.outlier_mask) & (~adata.obs.mt_outlier)].copy()
