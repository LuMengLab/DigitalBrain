"""Data models for gene-set coherence calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt


GeneSetStatus = Literal["ok", "insufficient_genes"]


@dataclass(frozen=True)
class NamedGeneSet:
    """A named gene set with optional source provenance."""

    name: str
    genes: tuple[str, ...]
    database: str | None = None
    category: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("gene-set name must be a non-empty string")
        object.__setattr__(self, "genes", tuple(self.genes))


@dataclass(frozen=True)
class GeneSetScore:
    """Observed coherence statistics for one named gene set."""

    gene_set: NamedGeneSet
    matched_genes: tuple[str, ...]
    n_input: int
    n_matched: int
    internal_mean: float | None
    external_mean: float | None
    status: GeneSetStatus


@dataclass(frozen=True)
class NullDistribution:
    """Size-matched random coherence scores for one gene-set size."""

    set_size: int
    internal_scores: npt.NDArray[np.float64]
    external_scores: npt.NDArray[np.float64] | None
    n_permutations: int

    def __post_init__(self) -> None:
        if isinstance(self.set_size, bool) or not isinstance(self.set_size, int):
            raise TypeError("set_size must be an integer")
        if self.set_size < 2:
            raise ValueError("set_size must be at least 2")
        if isinstance(self.n_permutations, bool) or not isinstance(
            self.n_permutations,
            int,
        ):
            raise TypeError("n_permutations must be an integer")
        if self.n_permutations <= 0:
            raise ValueError("n_permutations must be positive")

        internal = np.array(self.internal_scores, dtype=float, copy=True)
        if internal.shape != (self.n_permutations,):
            raise ValueError(
                "internal_scores must have shape (n_permutations,)",
            )
        if not np.all(np.isfinite(internal)):
            raise ValueError("internal_scores must contain only finite values")
        internal.setflags(write=False)
        object.__setattr__(self, "internal_scores", internal)

        if self.external_scores is None:
            return
        external = np.array(self.external_scores, dtype=float, copy=True)
        if external.shape != (self.n_permutations,):
            raise ValueError(
                "external_scores must have shape (n_permutations,)",
            )
        if not np.all(np.isfinite(external)):
            raise ValueError("external_scores must contain only finite values")
        external.setflags(write=False)
        object.__setattr__(self, "external_scores", external)


__all__ = [
    "GeneSetScore",
    "GeneSetStatus",
    "NamedGeneSet",
    "NullDistribution",
]
