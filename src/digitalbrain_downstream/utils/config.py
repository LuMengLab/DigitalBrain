"""Config objects for DigitalBrain downstream utility functions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QCConfig:
    mt_prefix: str = "MT-"
    ribo_prefixes: tuple[str, ...] = ("RPS", "RPL")
    hb_pattern: str = "^HB[^(P)]"
    qc_vars: tuple[str, ...] = ("mt", "ribo", "hb")
    percent_top: tuple[int, ...] = (20,)
    log1p: bool = True
    outlier_nmads: int = 5
    mt_outlier_nmads: int = 3
    max_pct_counts_mt: float = 8.0


@dataclass
class SimilarityConfig:
    gene_col: str = "gene_symbol"
    cell_col: str = "cell_obs_name"
    diagonal_value: float = 0.0
    tqdm_disable: bool = False
    log_disable: bool = False
    device: str = "cuda"
    zero_norm_epsilon: float = 1e-8


@dataclass
class TokenizerConfig:
    tokenizer_path: str = (
        "/data/DigitalBrain/output/pretrain_scneuron_gene_only/"
        "pretrain_scneuron_gene_only_gene_only_aux-False_ep5_bs16_lr0.0002_"
        "hs768_hl6_ah4_dp0.1/saved_tokenizer/gene_s2i_dict.json"
    )


__all__ = [
    "QCConfig",
    "SimilarityConfig",
    "TokenizerConfig",
]
