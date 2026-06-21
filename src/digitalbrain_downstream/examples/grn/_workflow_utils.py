"""Shared helpers for GRN example workflows.

These helpers intentionally live in the examples layer.  They validate the
current donor-level similarity payload contract before handing data to the GRN
package APIs.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


CURRENT_DONOR_PAYLOAD_KEYS = {"genes", "reference", "cell_count"}
CURRENT_DONOR_REFERENCE_KEYS = {"cosine_similarity_matrix"}
LEGACY_DONOR_PAYLOAD_KEYS = {"unique_genes", "cosine_sim_matrix", "cell_num"}


def similarity_payload_path(output_root: Path, dataset: str, cell_type: str, donor_id: str) -> Path:
    """Return the donor-level similarity payload path written by the workflow."""

    return output_root / "similarity" / dataset / cell_type / f"{donor_id}.pkl"


def load_current_schema_donor_payload(path: Path) -> dict[str, Any]:
    """Load one current-schema donor-level similarity payload.

    The GRN examples fail fast on missing or legacy payloads so migration
    mistakes are visible before any numerical build step starts.
    """

    with path.open("rb") as handle:
        payload = pickle.load(handle)

    if not isinstance(payload, Mapping):
        raise TypeError(f"Donor payload must be a dict-like mapping, got {type(payload)!r}: {path}")

    payload_keys = set(payload)
    if payload_keys & LEGACY_DONOR_PAYLOAD_KEYS:
        raise ValueError(
            "Legacy donor payload schema is not accepted. Expected exactly "
            f"{sorted(CURRENT_DONOR_PAYLOAD_KEYS)} with reference.cosine_similarity_matrix: {path}"
        )
    if payload_keys != CURRENT_DONOR_PAYLOAD_KEYS:
        raise ValueError(
            "Unexpected donor payload keys. Expected exactly "
            f"{sorted(CURRENT_DONOR_PAYLOAD_KEYS)}, got {sorted(payload_keys)}: {path}"
        )

    reference = payload["reference"]
    if not isinstance(reference, Mapping):
        raise TypeError(f"Donor payload reference must be a dict-like mapping: {path}")
    reference_keys = set(reference)
    if reference_keys != CURRENT_DONOR_REFERENCE_KEYS:
        raise ValueError(
            "Unexpected donor payload reference keys. Expected exactly "
            f"{sorted(CURRENT_DONOR_REFERENCE_KEYS)}, got {sorted(reference_keys)}: {path}"
        )

    genes = np.asarray(payload["genes"], dtype=object)
    if genes.ndim != 1 or len(genes) == 0:
        raise ValueError(f"Donor payload genes must be a non-empty 1D array: {path}")

    matrix = np.asarray(reference["cosine_similarity_matrix"], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"cosine_similarity_matrix must be a square 2D matrix: {path}")
    if matrix.shape != (len(genes), len(genes)):
        raise ValueError(
            "cosine_similarity_matrix shape does not match donor payload genes: "
            f"{matrix.shape} vs {len(genes)} genes: {path}"
        )

    cell_count = int(payload["cell_count"])
    if cell_count <= 0:
        raise ValueError(f"Donor payload cell_count must be positive: {path}")

    return {
        "genes": genes,
        "reference": {"cosine_similarity_matrix": matrix},
        "cell_count": cell_count,
    }


def load_donor_payloads_or_error(donor_payload_paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """Load donor payloads and hard-error if any expected donor file is missing."""

    missing = [
        (str(donor_id), Path(path))
        for donor_id, path in donor_payload_paths.items()
        if not Path(path).exists()
    ]
    if missing:
        missing_lines = "\n".join(f"- {donor_id}: {path}" for donor_id, path in missing[:20])
        extra = "" if len(missing) <= 20 else f"\n... and {len(missing) - 20} more"
        raise FileNotFoundError(
            "Missing current-schema donor similarity payload(s). Run the donor-level "
            "similarity workflow for every selected donor before GRN.\n"
            f"{missing_lines}{extra}"
        )

    return {
        str(donor_id): load_current_schema_donor_payload(Path(path))
        for donor_id, path in donor_payload_paths.items()
    }


def donor_info_with_payload_cell_counts(
    donor_metadata: pd.DataFrame,
    donor_payloads: Mapping[str, Mapping[str, Any]],
    *,
    donor_col: str = "donor_ID",
) -> pd.DataFrame:
    """Attach current-schema payload cell_count values to donor metadata."""

    if donor_col not in donor_metadata.columns:
        raise ValueError(f"donor metadata is missing required donor column: {donor_col}")

    donor_info = donor_metadata.copy()
    donor_info[donor_col] = donor_info[donor_col].astype(str)
    cell_count_by_donor = {
        str(donor_id): int(payload["cell_count"])
        for donor_id, payload in donor_payloads.items()
    }
    donor_info["cell_count"] = donor_info[donor_col].map(cell_count_by_donor)
    if donor_info["cell_count"].isna().any():
        missing = donor_info.loc[donor_info["cell_count"].isna(), donor_col].astype(str).tolist()
        raise ValueError(f"Payload cell_count missing for donor(s): {missing}")
    donor_info["cell_count"] = donor_info["cell_count"].astype(int)
    return donor_info


def write_path_manifest(paths: Mapping[str, Path], output_csv: Path) -> pd.DataFrame:
    """Write a small manifest for expected workflow inputs or outputs."""

    manifest = pd.DataFrame(
        [
            {"key": str(key), "path": str(Path(path)), "exists": Path(path).exists()}
            for key, path in paths.items()
        ]
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_csv, index=False)
    return manifest


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a deterministic JSON metadata file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
