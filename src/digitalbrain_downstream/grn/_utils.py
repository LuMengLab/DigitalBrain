"""Small shared helpers for Grn modules."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


def build_gene_module_lookup(module_members: Mapping[int, np.ndarray], n_genes: int) -> np.ndarray:
    """Return a dense gene-index to module-id array; genes without a module map to -1.

    Inputs example:
        module_members={0: np.array([1, 5])}, n_genes=10.
    Outputs example:
        np.ndarray(10) with lookup[1] == 0 and unassigned genes set to -1.
    """
    gene_modules = np.full(int(n_genes), -1, dtype=np.int32)
    for module_id, members in module_members.items():
        gene_modules[np.asarray(members, dtype=np.int32)] = int(module_id)
    return gene_modules


def summarize_finite_values(values) -> dict[str, float | int]:
    """Summarize finite numeric values with common descriptive statistics.

    Inputs example:
        values=np.array([1.0, np.nan, 3.0]).
    Outputs example:
        {"n_finite": 2, "mean": 2.0, "median": 2.0, "q05": ..., "q95": ...}.
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    summary: dict[str, float | int] = {"n_finite": int(finite.size)}
    if finite.size:
        summary.update({
            "mean": float(finite.mean()),
            "median": float(np.median(finite)),
            "q05": float(np.quantile(finite, 0.05)),
            "q95": float(np.quantile(finite, 0.95)),
        })
    return summary


def _write_csv_table(path: Path, table: pd.DataFrame) -> str:
    """Write one DataFrame to CSV, creating parent directories.

    Inputs example:
        path=Path("stats/edge/edge_stats.csv"), table=pd.DataFrame(...).
    Outputs example:
        string path to the written CSV file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return str(path)


def write_csv_tables(root: str | Path, table_specs: Mapping[str, tuple[str | Path, pd.DataFrame]]) -> dict[str, str]:
    """Write named DataFrame specs below a root directory.

    Inputs example:
        root="/tmp/out"; table_specs={"edge_stats": ("edge/edge_stats.csv", table)}.
    Outputs example:
        {"edge_stats": "/tmp/out/edge/edge_stats.csv"}.
    """
    root = Path(root)
    return {
        name: _write_csv_table(root / relative_path, table)
        for name, (relative_path, table) in table_specs.items()
    }


__all__ = [
    "build_gene_module_lookup",
    "summarize_finite_values",
    "write_csv_tables",
]
