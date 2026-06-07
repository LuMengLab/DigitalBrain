from __future__ import annotations

from transformers import BertConfig


class DigitalBrainConfig(BertConfig):
    """Configuration for DigitalBrain models."""

    model_type = "digitalbrain"

    def __init__(
        self,
        *,
        use_values: bool = False,
        use_cls_token: bool = True,
        cls_token_id: int = 0,
        mask_token_id: int | None = None,
        enable_region_module: bool = False,
        enable_cross_attention: bool = False,
        num_cross_hidden_layers: int = 0,
        ablation_type: str = "gene_only",
        cell_type_num: int = 1,
        checkpoint_compat_version: int = 1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_values = use_values
        self.use_cls_token = use_cls_token
        self.cls_token_id = cls_token_id
        self.mask_token_id = mask_token_id
        self.enable_region_module = enable_region_module
        self.enable_cross_attention = enable_cross_attention
        self.num_cross_hidden_layers = num_cross_hidden_layers
        self.ablation_type = ablation_type
        self.cell_type_num = cell_type_num
        self.checkpoint_compat_version = checkpoint_compat_version
