from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Optional, Type

import torch
from torch import nn
from transformers import BertConfig, PretrainedConfig

from digitalbrain.configuration_digitalbrain import DigitalBrainConfig
from digitalbrain.inference.checkpoint_compat import rewrite_legacy_checkpoint_keys
from digitalbrain.models import DigitalBrainForPostTraining


@dataclass(frozen=True)
class InferenceModelLoadResult:
    model: nn.Module
    config: PretrainedConfig
    region_config: Optional[PretrainedConfig]
    checkpoint_path: Path
    missing_keys: list[str]
    unexpected_keys: list[str]


def load_model_for_inference(
    model_path: str | PathLike[str],
    *,
    region_config_path: str | PathLike[str] | None = None,
    checkpoint_path: str | PathLike[str] | None = None,
    checkpoint_filename: str = "pytorch_model.bin",
    model_class: Type[nn.Module] = DigitalBrainForPostTraining,
    strict: bool = False,
    map_location: str | torch.device = "cpu",
    device: str | torch.device | None = None,
    eval_mode: bool = True,
    **model_kwargs: Any,
) -> InferenceModelLoadResult:
    """Create the post-training inference model and load its checkpoint."""

    model_dir = Path(model_path)
    config = DigitalBrainConfig.from_pretrained(str(model_dir))
    ablation_type = getattr(config, "ablation_type", "full")
    region_config = _load_region_config(ablation_type, region_config_path)

    model = model_class(
        config=config,
        region_config=region_config,
        ablation_type=ablation_type,
        **model_kwargs,
    )
    resolved_checkpoint_path = _resolve_checkpoint_path(
        model_dir=model_dir,
        checkpoint_path=checkpoint_path,
        checkpoint_filename=checkpoint_filename,
    )
    state_dict = rewrite_legacy_checkpoint_keys(
        _load_state_dict(resolved_checkpoint_path, map_location=map_location)
    )
    incompatible_keys = model.load_state_dict(state_dict, strict=strict)

    if device is not None:
        model.to(device)
    if eval_mode:
        model.eval()

    return InferenceModelLoadResult(
        model=model,
        config=config,
        region_config=region_config,
        checkpoint_path=resolved_checkpoint_path,
        missing_keys=list(incompatible_keys.missing_keys),
        unexpected_keys=list(incompatible_keys.unexpected_keys),
    )


def _load_region_config(
    ablation_type: str,
    region_config_path: str | PathLike[str] | None,
) -> Optional[PretrainedConfig]:
    if ablation_type == "gene_only":
        return None
    if region_config_path is None:
        raise ValueError(
            "region_config_path is required when config.ablation_type is not 'gene_only'."
        )
    return BertConfig.from_pretrained(str(region_config_path))


def _resolve_checkpoint_path(
    *,
    model_dir: Path,
    checkpoint_path: str | PathLike[str] | None,
    checkpoint_filename: str,
) -> Path:
    path = Path(checkpoint_path) if checkpoint_path is not None else model_dir / checkpoint_filename
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    return path


def _load_state_dict(
    checkpoint_path: Path,
    *,
    map_location: str | torch.device,
) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict"):
            nested_state_dict = checkpoint.get(key)
            if isinstance(nested_state_dict, dict):
                return nested_state_dict
        return checkpoint
    raise TypeError(f"Expected checkpoint at {checkpoint_path} to contain a state dict.")
