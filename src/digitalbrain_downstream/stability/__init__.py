"""Bootstrap network stability utilities.

Paper context: gene-network bootstrap stability is assessed by resampling
cells within each donor-cell-type group, rebuilding gene-embedding networks,
and summarizing global edge similarity, node-strength stability, and top-K hub
overlap against the reference network.

Split out of a single ``stability.py`` module; the public surface is unchanged.
The implementation lives in private sibling modules:

* ``_core``     — orchestrator, standalone matrix functions, finalization
* ``_results``  — result/config dataclasses
* ``_packed``   — packed upper-triangle and small array primitives
* ``_spearman_stream`` — streaming bootstrap-vs-reference Spearman
* ``_bootstrap_parallel`` — the bootstrap loop and multiprocessing driver

This module only re-exports the public API.
"""

from .config import StabilityConfig
from ._core import (
    compute_bootstrap_network_stability,
    compute_global_network_stability,
    compute_hub_overlap_stability,
    compute_node_strength_stability,
)
from ._results import BootstrapResult

__all__ = [
    "compute_bootstrap_network_stability",
    "compute_global_network_stability",
    "compute_node_strength_stability",
    "compute_hub_overlap_stability",
    "BootstrapResult",
    "StabilityConfig",
]
