"""Input adapters for donor-level GRN network payloads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from digitalbrain_downstream.utils.similarity import compute_gene_cosine_matrix


def _is_null_like(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = np.isnan(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    return False


def _validate_key_value(row_index: int, row: Mapping[str, Any], key: str, label: str) -> None:
    if key not in row:
        raise ValueError(f"meta_rows[{row_index}] is missing required {label} column {key!r}.")
    value = row[key]
    if _is_null_like(value):
        raise ValueError(f"meta_rows[{row_index}][{key!r}] is null.")
    if isinstance(value, str) and value.strip() == "":
        raise ValueError(f"meta_rows[{row_index}][{key!r}] is empty.")
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError(f"meta_rows[{row_index}][{key!r}] must be hashable.") from exc


def _as_float32_numpy(matrix: Any) -> npt.NDArray[np.float32]:
    if hasattr(matrix, "detach"):
        matrix = matrix.detach().cpu().numpy()
    return np.asarray(matrix, dtype=np.float32)


def compute_grn_donor_network(
    meta_rows,
    embeddings_list,
    *,
    gene_col: str = "gene_symbol",
    cell_col: str = "obs_name",
    diagonal_value: float = 0.0,
    device: str = "cuda",
    tqdm_disable: bool = False,
    log_disable: bool = False,
) -> dict:
    """Build the per-donor network payload consumed by `GrnBuilder`.

    `meta_rows` and `embeddings_list` must already contain the final filtered
    records for one donor and one cell type. Upstream code owns cell-type/QC
    filtering, gene decoding, `<pad>` removal, and any donor loops.
    """
    rows = list(meta_rows)
    if not rows:
        raise ValueError("meta_rows must contain at least one record.")

    try:
        n_embeddings = len(embeddings_list)
    except TypeError as exc:
        raise ValueError("embeddings_list must be a sized list or 2D numpy array.") from exc

    if n_embeddings == 0:
        raise ValueError("embeddings_list must contain at least one record.")
    if n_embeddings != len(rows):
        raise ValueError("embeddings_list and meta_rows must have the same number of records.")

    for row_index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(
                "meta_rows must be an iterable of mapping rows; "
                "convert DataFrames with to_dict(orient='records')."
            )
        _validate_key_value(row_index, row, gene_col, "gene")
        _validate_key_value(row_index, row, cell_col, "cell")

    cell_count = len({row[cell_col] for row in rows})
    if cell_count == 0:
        raise ValueError(f"meta_rows must contain at least one unique {cell_col!r} value.")

    genes, cosine_similarity_matrix = compute_gene_cosine_matrix(
        rows,
        embeddings_list,
        gene_col=gene_col,
        cell_col=cell_col,
        diagonal_value=diagonal_value,
        tqdm_disable=tqdm_disable,
        log_disable=log_disable,
        device=device,
    )

    genes = np.asarray(genes, dtype=object)
    matrix = _as_float32_numpy(cosine_similarity_matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cosine_similarity_matrix must be a square 2D matrix.")
    if matrix.shape[0] != len(genes):
        raise ValueError(
            "cosine_similarity_matrix shape does not match the number of unique genes: "
            f"{matrix.shape[0]} != {len(genes)}."
        )

    return {
        "genes": genes,
        "reference": {"cosine_similarity_matrix": matrix},
        "cell_count": int(cell_count),
    }

