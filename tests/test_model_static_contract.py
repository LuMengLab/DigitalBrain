import ast
import sys
from pathlib import Path

import pytest


MODEL_PATH = Path(__file__).resolve().parents[1] / "src" / "digitalbrain" / "models" / "modeling.py"
SRC_PATH = Path(__file__).resolve().parents[1] / "src"
MODELS_INIT_PATH = SRC_PATH / "digitalbrain" / "models" / "__init__.py"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


def _module_tree():
    return ast.parse(MODEL_PATH.read_text())


def _class(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Missing class {name}")


def _method(class_node, name):
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Missing method {class_node.name}.{name}")


def test_model_module_compiles():
    compile(MODEL_PATH.read_text(), str(MODEL_PATH), "exec")


def test_public_models_declare_digitalbrain_config_class():
    source = MODEL_PATH.read_text()
    models_init_source = MODELS_INIT_PATH.read_text()

    assert "from digitalbrain.configuration_digitalbrain import DigitalBrainConfig" in source
    assert "DigitalBrainConfig" in models_init_source

    for class_name in [
        "DigitalBrainGeneModel",
        "DigitalBrainForMaskedGeneModeling",
        "DigitalBrainForRegionModeling",
        "DigitalBrainForPreTraining",
    ]:
        class_node = _class(_module_tree(), class_name)
        class_source = ast.get_source_segment(source, class_node)
        assert "config_class = DigitalBrainConfig" in class_source


def test_public_model_classes_are_present_without_aux_classes():
    tree = _module_tree()
    classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}

    expected = {
        "DigitalBrainGeneModel",
        "DigitalBrainRegionModel",
        "DigitalBrainForMaskedGeneModeling",
        "DigitalBrainForRegionModeling",
        "DigitalBrainForPreTraining",
        "DigitalBrainForPostTraining",
        "CrossModalEncoder",
        "CrossModalLayer",
        "DigitalBrainPreTrainingOutput",
        "DigitalBrainPostTrainingOutput",
    }
    assert expected.issubset(classes)
    assert not any("Aux" in name or "Ablation" in name for name in classes)


def test_pretraining_forward_keeps_region_interface_and_drops_aux_interface():
    tree = _module_tree()
    model_class = _class(tree, "DigitalBrainForPreTraining")
    forward = _method(model_class, "forward")
    args = {arg.arg for arg in forward.args.args}

    assert {
        "input_gene_ids",
        "input_gene_values",
        "gene_attention_mask",
        "input_region_ids",
        "region_attention_mask",
        "region_labels",
    }.issubset(args)
    assert not any(name.startswith("aux") for name in args)


def test_pretraining_output_has_no_aux_fields():
    tree = _module_tree()
    output = _class(tree, "DigitalBrainPreTrainingOutput")
    fields = {
        stmt.target.id
        for stmt in output.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }

    assert "gene_id_predictions" in fields
    assert "region_predictions" in fields
    assert "cross_attentions" in fields
    assert not any(name.startswith("aux") for name in fields)


def test_post_training_compatibility_symbols_are_exported():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from digitalbrain import DigitalBrainForPostTraining as package_model
    from digitalbrain import MultiModalGenomicBertForPostTraining as legacy_package_model
    from digitalbrain.models import DigitalBrainForPostTraining as models_model
    from digitalbrain.models import MultiModalGenomicBertForPostTraining as legacy_models_model

    assert package_model is models_model
    assert legacy_package_model is package_model
    assert legacy_models_model is package_model


def test_post_training_gene_only_accepts_export_batch_keys():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from digitalbrain import DigitalBrainForPostTraining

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
    config.ablation_type = "gene_only"

    model = DigitalBrainForPostTraining(
        config=config,
        region_config=None,
        ablation_type=config.ablation_type,
    )
    batch = {
        "input_gene_ids": torch.tensor([[2, 3, 4], [5, 6, 0]], dtype=torch.long),
        "input_gene_values": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.0]]),
        "gene_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long),
        "cell_type_labels": torch.tensor([0, 2], dtype=torch.long),
        "is_multi_node": torch.tensor([False, False]),
    }

    outputs = model(**batch)

    assert outputs.cls_hidden_state.shape == (2, config.hidden_size)
    assert outputs.gene_hidden_state.shape == (2, 3, config.hidden_size)
    assert outputs.cell_type_predictions.shape == (2, config.cell_type_num)
    assert outputs.cell_type_loss.ndim == 0


def test_post_training_rejects_unimplemented_ablation_modes():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from digitalbrain import DigitalBrainForPostTraining

    config = transformers.BertConfig(
        vocab_size=17,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=16,
        pad_token_id=0,
    )

    with pytest.raises(NotImplementedError, match="region_to_gene"):
        DigitalBrainForPostTraining(
            config=config,
            region_config=None,
            ablation_type="region_to_gene",
        )


def test_post_training_declares_intentionally_unsupported_ablation_modes():
    tree = _module_tree()
    model_class = _class(tree, "DigitalBrainForPostTraining")
    source = ast.get_source_segment(MODEL_PATH.read_text(), model_class)

    assert '_SUPPORTED_ABLATIONS = {"gene_only", "full"}' in source
    assert "region_to_gene" not in source
    assert "shallow_fusion" not in source
