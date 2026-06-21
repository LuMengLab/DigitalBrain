"""DigitalBrain downstream analysis utilities.

Paper context: downstream analyses use cell- and gene-level embeddings
extracted from the trained DigitalBrain model to study gene programs,
network stability, SWD geometry, and related source tables.
"""

from importlib import import_module

__all__ = [
    "coherence",
    "concordance",
    "grn",
    "hierarchy",
    "stability",
    "swd_age_drift",
    "utils",
]

_LAZY_SUBMODULES = frozenset(__all__)


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LAZY_SUBMODULES)
