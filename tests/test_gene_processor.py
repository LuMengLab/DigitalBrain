import sys
from pathlib import Path

import pytest


SRC_PATH = Path(__file__).resolve().parents[1] / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


def test_gene_processor_processes_small_dense_anndata():
    anndata = pytest.importorskip("anndata")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")

    from digitalbrain import GeneProcessor

    adata = anndata.AnnData(
        X=np.asarray(
            [
                [5.0, 0.0, 2.0, 7.0],
                [0.0, 3.0, 1.0, 0.0],
                [4.0, 6.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        obs=pd.DataFrame(index=["cell-a", "cell-b", "cell-c"]),
        var=pd.DataFrame(
            {"gene_symbols": ["G1", "G2", "G3", "UNKNOWN"]},
            index=["g1", "g2", "g3", "g4"],
        ),
    )

    processor = GeneProcessor(
        gene_symbol_list=["G1", "G2", "G3"],
        max_gene_seq_len=2,
        include_region=False,
    )
    result = processor.process(adata, copy=True, verbose=False)

    assert set(result) == {"input_gene_ids", "input_gene_values", "sequence_lengths", "obs_names"}
    assert result["obs_names"] == ["cell-a", "cell-b", "cell-c"]
    assert result["sequence_lengths"] == [2, 2, 2]
    assert all(len(ids) <= 2 for ids in result["input_gene_ids"])
    assert all(len(values) <= 2 for values in result["input_gene_values"])
    assert all(token_id in {3, 4, 5} for ids in result["input_gene_ids"] for token_id in ids)


def test_gene_processor_data2dataset_uses_gene_id_features():
    pytest.importorskip("datasets")

    from digitalbrain import GeneProcessor

    processor = GeneProcessor(gene_symbol_list=["G1"], include_region=False)
    dataset = processor.data2dataset(
        {
            "input_gene_ids": [[3]],
            "input_gene_values": [[1.0]],
            "sequence_lengths": [1],
            "obs_names": ["cell-a"],
        }
    )

    assert len(dataset) == 1
    assert dataset[0]["input_gene_ids"] == [3]
    assert dataset[0]["input_gene_values"] == [1.0]
    assert dataset[0]["sequence_lengths"] == 1
    assert dataset[0]["obs_names"] == "cell-a"
