from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar


T = TypeVar("T")


LEGACY_KEY_REPLACEMENTS = (
    ("embeddings.concat_embeddings.", "embeddings.value_projection."),
    ("embeddings.LayerNorm.", "embeddings.layer_norm."),
    ("embeddings.position_embeddins.", "embeddings.position_embeddings."),
)


def rewrite_legacy_checkpoint_keys(state_dict: Mapping[str, T]) -> dict[str, T]:
    """Return a copy of a checkpoint state dict with legacy module names rewritten."""

    rewritten: dict[str, T] = {}
    for key, value in state_dict.items():
        rewritten[_rewrite_legacy_key(key)] = value
    return rewritten


def _rewrite_legacy_key(key: str) -> str:
    for old, new in LEGACY_KEY_REPLACEMENTS:
        key = key.replace(old, new)
    return key
