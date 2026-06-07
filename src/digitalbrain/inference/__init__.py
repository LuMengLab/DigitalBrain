from .checkpoint_compat import rewrite_legacy_checkpoint_keys

__all__ = [
    "rewrite_legacy_checkpoint_keys",
]

try:
    from .model_loading import InferenceModelLoadResult, load_model_for_inference
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
else:
    __all__ += [
        "InferenceModelLoadResult",
        "load_model_for_inference",
    ]
