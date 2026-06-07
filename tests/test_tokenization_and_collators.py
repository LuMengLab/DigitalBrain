import json
import sys
from pathlib import Path

import pytest


SRC_PATH = Path(__file__).resolve().parents[1] / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


GENE_VOCAB = {
    "<pad>": 0,
    "<cls>": 1,
    "<mask>": 2,
    "GAPDH": 3,
    "ACTB": 4,
    "NEUROD1": 5,
}

REGION_VOCAB = {
    "<pad>": 0,
    "<cls>": 1,
    "<mask>": 2,
    "root": 3,
    "CTX": 4,
    "HIP": 5,
}

REGION_PATHS = {
    "CTX": ["root", "CTX"],
    "HIP": ["root", "HIP"],
}

ACRONYM_TO_NAME = {
    "CTX": "Cortex",
    "HIP": "Hippocampus",
}


def test_gene_tokenizer_roundtrips_legacy_saved_format(tmp_path):
    from digitalbrain import GeneTokenizer

    tokenizer = GeneTokenizer(GENE_VOCAB)

    assert tokenizer("GAPDH") == 3
    assert tokenizer(["GAPDH", "UNKNOWN", "ACTB"], padding=True, max_length=4) == [3, -1, 4, 0]
    assert tokenizer.decode([3, 99]) == ["GAPDH", ""]

    tokenizer.save_pretrained(str(tmp_path))
    saved_file = tmp_path / "saved_tokenizer" / "gene_s2i_dict.json"
    assert json.loads(saved_file.read_text()) == GENE_VOCAB

    loaded = GeneTokenizer.from_pretrained(str(tmp_path))
    assert loaded("NEUROD1") == 5
    assert loaded.pad_token_id == 0
    assert loaded.cls_token_id == 1
    assert loaded.mask_token_id == 2


def test_gene_tokenizer_loads_default_resource_vocab():
    from digitalbrain import GeneTokenizer
    from digitalbrain.resources import DEFAULT_RESOURCES_DIR

    tokenizer = GeneTokenizer()

    assert DEFAULT_RESOURCES_DIR.name == "resources"
    assert tokenizer.pad_token_id == tokenizer.s2i_dict["<pad>"]
    assert tokenizer.cls_token_id == tokenizer.s2i_dict["<cls>"]
    assert tokenizer.mask_token_id == tokenizer.s2i_dict["<mask>"]
    assert len(tokenizer.s2i_dict) > 1000


def test_region_tokenizer_paths_names_and_legacy_saved_format(tmp_path):
    from digitalbrain import RegionTokenizer

    tokenizer = RegionTokenizer(
        s2i_dict=REGION_VOCAB,
        n2p_dict=REGION_PATHS,
        acronym2name_dict=ACRONYM_TO_NAME,
    )

    assert tokenizer("CTX", padding=True) == [3, 4]
    assert tokenizer(["CTX", "HIP"], padding=True) == [[3, 4], [3, 5]]
    assert tokenizer.decode([3, 4]) == ["root", "CTX"]
    assert tokenizer.acronym_to_name("CTX") == "Cortex"
    assert tokenizer.name_to_acronym("Hippocampus") == "HIP"

    tokenizer.save_pretrained(str(tmp_path))
    assert (tmp_path / "saved_tokenizer" / "region_s2i_dict.json").exists()
    assert (tmp_path / "saved_tokenizer" / "region_n2p_dict.json").exists()
    assert (tmp_path / "saved_tokenizer" / "region_acronym2name.json").exists()

    loaded = RegionTokenizer.from_pretrained(str(tmp_path))
    assert loaded(["HIP"], padding=True) == [[3, 5]]


def test_region_tokenizer_loads_default_resources():
    from digitalbrain import RegionTokenizer

    tokenizer = RegionTokenizer()

    assert tokenizer.pad_token_id == tokenizer.s2i_dict["<pad>"]
    assert tokenizer.cls_token_id == tokenizer.s2i_dict["<cls>"]
    assert tokenizer.mask_token_id == tokenizer.s2i_dict["<mask>"]
    assert tokenizer.s2i_dict["Br"] in tokenizer("Br", padding=True)
    assert tokenizer.acronym_to_name("Br") == "brain"


def test_post_training_collator_builds_export_batch_without_masking():
    torch = pytest.importorskip("torch")
    from digitalbrain import DataCollatorForPostTraining, GeneTokenizer, RegionTokenizer

    collator = DataCollatorForPostTraining(
        gene_tokenizer=GeneTokenizer(GENE_VOCAB),
        region_tokenizer=RegionTokenizer(REGION_VOCAB, REGION_PATHS, ACRONYM_TO_NAME),
        do_mask=False,
        max_gene_seq_len=3,
    )
    batch = collator(
        [
            {
                "input_gene_ids": [3, 4, 5, 3],
                "input_gene_values": [0.1, 0.2, 0.3, 0.4],
                "input_region_ids": [3, 4],
                "cell_type_labels": 2,
            },
            {
                "input_gene_ids": [4],
                "input_gene_values": [1.0],
                "input_region_ids": [3, 5],
                "cell_type_labels": 1,
            },
        ]
    )

    assert torch.equal(batch["input_gene_ids"], torch.tensor([[3, 4, 5], [4, 0, 0]]))
    assert batch["input_gene_values"].shape == (2, 3)
    assert torch.equal(batch["gene_attention_mask"], torch.tensor([[True, True, True], [True, False, False]]))
    assert torch.equal(batch["input_region_ids"], torch.tensor([[3, 4], [3, 5]]))
    assert torch.equal(batch["region_attention_mask"], torch.tensor([[True, True], [True, True]]))
    assert torch.equal(batch["cell_type_labels"], torch.tensor([2, 1]))
    assert "gene_id_labels" not in batch
    assert "gene_value_labels" not in batch


def test_multi_node_collator_selects_first_region_when_random_disabled():
    torch = pytest.importorskip("torch")
    from digitalbrain import DataCollatorForRNASeqWithMultiNode, GeneTokenizer, RegionTokenizer

    collator = DataCollatorForRNASeqWithMultiNode(
        gene_tokenizer=GeneTokenizer(GENE_VOCAB),
        region_tokenizer=RegionTokenizer(REGION_VOCAB, REGION_PATHS, ACRONYM_TO_NAME),
        do_mask=False,
        disable_multi_node_random=True,
    )
    batch = collator(
        [
            {
                "input_gene_ids": [3],
                "input_gene_values": [0.1],
                "input_region_ids": "CTX HIP",
                "cell_type_labels": 0,
            }
        ]
    )

    assert torch.equal(batch["input_region_ids"], torch.tensor([[3, 4]]))
    assert torch.equal(batch["region_attention_mask"], torch.tensor([[True, True]]))
    assert torch.equal(batch["is_multi_node"], torch.tensor([True]))


def test_post_training_collator_masking_outputs_label_shapes():
    torch = pytest.importorskip("torch")
    from digitalbrain import DataCollatorForPostTraining, GeneTokenizer, RegionTokenizer

    torch.manual_seed(0)
    collator = DataCollatorForPostTraining(
        gene_tokenizer=GeneTokenizer(GENE_VOCAB),
        region_tokenizer=RegionTokenizer(REGION_VOCAB, REGION_PATHS, ACRONYM_TO_NAME),
        do_mask=True,
        gene_mask_prob=1.0,
        max_gene_seq_len=2,
    )
    batch = collator(
        [
            {
                "input_gene_ids": [3, 4, 5],
                "input_gene_values": [0.1, 0.2, 0.3],
                "cell_type_labels": 0,
            }
        ]
    )

    assert batch["input_gene_ids"].shape == (1, 2)
    assert batch["gene_id_labels"].shape == (1, 2)
    assert batch["gene_value_labels"].shape == (1, 2)
    assert torch.equal(batch["gene_id_labels"], torch.tensor([[3, 4]]))
