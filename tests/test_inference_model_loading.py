import sys
from pathlib import Path

import pytest


SRC_PATH = Path(__file__).resolve().parents[1] / "src"
CONFIG_PATH = SRC_PATH / "digitalbrain" / "configuration_digitalbrain.py"
LOADER_PATH = SRC_PATH / "digitalbrain" / "inference" / "model_loading.py"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


def _small_config(transformers, ablation_type="gene_only"):
    config = transformers.BertConfig(
        vocab_size=17,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=16,
        pad_token_id=0,
    )
    config.use_values = True
    config.use_cls_token = True
    config.cls_token_id = 1
    config.cell_type_num = 3
    config.ablation_type = ablation_type
    return config


def test_inference_loader_public_contract_is_present():
    assert LOADER_PATH.exists()
    source = LOADER_PATH.read_text()
    assert "class InferenceModelLoadResult" in source
    assert "def load_model_for_inference" in source

    package_source = (SRC_PATH / "digitalbrain" / "__init__.py").read_text()
    assert "InferenceModelLoadResult" in package_source
    assert "load_model_for_inference" in package_source


def test_digitalbrain_config_source_and_package_export_are_present():
    assert CONFIG_PATH.exists()
    source = CONFIG_PATH.read_text()
    package_source = (SRC_PATH / "digitalbrain" / "__init__.py").read_text()

    assert "class DigitalBrainConfig" in source
    assert 'model_type = "digitalbrain"' in source
    assert "DigitalBrainConfig" in package_source


def test_inference_loader_uses_digitalbrain_config_for_main_config():
    source = LOADER_PATH.read_text()

    assert "from digitalbrain.configuration_digitalbrain import DigitalBrainConfig" in source
    assert "config = DigitalBrainConfig.from_pretrained(str(model_dir))" in source


def test_digitalbrain_config_roundtrips_when_transformers_available(tmp_path):
    pytest.importorskip("transformers")
    from digitalbrain import DigitalBrainConfig

    config = DigitalBrainConfig(
        vocab_size=17,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
        use_values=True,
        use_cls_token=True,
        cls_token_id=1,
        mask_token_id=2,
        enable_region_module=False,
        enable_cross_attention=False,
        ablation_type="gene_only",
        cell_type_num=3,
    )
    config.save_pretrained(tmp_path)

    loaded = DigitalBrainConfig.from_pretrained(tmp_path)

    assert loaded.model_type == "digitalbrain"
    assert loaded.use_values is True
    assert loaded.use_cls_token is True
    assert loaded.cls_token_id == 1
    assert loaded.mask_token_id == 2
    assert loaded.enable_region_module is False
    assert loaded.enable_cross_attention is False
    assert loaded.ablation_type == "gene_only"
    assert loaded.cell_type_num == 3


def test_legacy_checkpoint_gene_embedding_keys_are_rewritten():
    from digitalbrain.inference.checkpoint_compat import rewrite_legacy_checkpoint_keys

    marker = object()
    state_dict = {
        "gene_encoder.embeddings.concat_embeddings.0.weight": marker,
        "gene_encoder.embeddings.concat_embeddings.0.bias": marker,
        "gene_encoder.embeddings.concat_embeddings.1.weight": marker,
        "gene_encoder.embeddings.concat_embeddings.1.bias": marker,
        "gene_encoder.embeddings.concat_embeddings.3.weight": marker,
        "gene_encoder.embeddings.concat_embeddings.3.bias": marker,
        "gene_encoder.embeddings.LayerNorm.weight": marker,
        "gene_encoder.embeddings.LayerNorm.bias": marker,
        "gene_encoder.embeddings.position_embeddins.weight": marker,
        "gene_encoder.embeddings.word_embeddings.weight": marker,
    }

    rewritten = rewrite_legacy_checkpoint_keys(state_dict)

    assert "gene_encoder.embeddings.value_projection.0.weight" in rewritten
    assert "gene_encoder.embeddings.value_projection.0.bias" in rewritten
    assert "gene_encoder.embeddings.value_projection.1.weight" in rewritten
    assert "gene_encoder.embeddings.value_projection.1.bias" in rewritten
    assert "gene_encoder.embeddings.value_projection.3.weight" in rewritten
    assert "gene_encoder.embeddings.value_projection.3.bias" in rewritten
    assert "gene_encoder.embeddings.layer_norm.weight" in rewritten
    assert "gene_encoder.embeddings.layer_norm.bias" in rewritten
    assert "gene_encoder.embeddings.position_embeddings.weight" in rewritten
    assert "gene_encoder.embeddings.word_embeddings.weight" in rewritten
    assert "gene_encoder.embeddings.concat_embeddings.0.weight" not in rewritten
    assert "gene_encoder.embeddings.LayerNorm.weight" not in rewritten
    assert "gene_encoder.embeddings.position_embeddins.weight" not in rewritten


def test_load_model_for_inference_creates_gene_only_model_and_loads_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from digitalbrain import DigitalBrainForPostTraining, load_model_for_inference

    config = _small_config(transformers)
    config.save_pretrained(tmp_path)
    source_model = DigitalBrainForPostTraining(
        config=config,
        region_config=None,
        ablation_type=config.ablation_type,
    )
    torch.save(source_model.state_dict(), tmp_path / "pytorch_model.bin")

    result = load_model_for_inference(tmp_path)

    assert isinstance(result.model, DigitalBrainForPostTraining)
    assert result.config.ablation_type == "gene_only"
    assert result.region_config is None
    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert result.checkpoint_path == tmp_path / "pytorch_model.bin"
    assert result.model.training is False

    batch = {
        "input_gene_ids": torch.tensor([[2, 3, 4]], dtype=torch.long),
        "input_gene_values": torch.tensor([[0.1, 0.2, 0.3]]),
        "gene_attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
    }
    outputs = result.model(**batch)

    assert outputs.cls_hidden_state.shape == (1, config.hidden_size)
    assert outputs.gene_hidden_state.shape == (1, 3, config.hidden_size)


def test_load_model_for_inference_requires_region_config_for_region_ablation(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from digitalbrain import load_model_for_inference

    config = _small_config(transformers, ablation_type="full")
    config.save_pretrained(tmp_path)
    torch.save({}, tmp_path / "pytorch_model.bin")

    with pytest.raises(ValueError, match="region_config_path"):
        load_model_for_inference(tmp_path)
