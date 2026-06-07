# DigitalBrain

DigitalBrain is a Python library for preparing single-cell gene expression data
and loading DigitalBrain model checkpoints with a Hugging Face-style API.

The package provides:

- default gene and brain-region vocabularies;
- gene and region tokenizers;
- AnnData preprocessing for gene-expression sequences;
- data collators for masked gene modeling and post-training batches;
- DigitalBrain model classes built on `transformers`;
- a unified inference loader with legacy checkpoint key compatibility.

## Repository Layout

```text
src/digitalbrain/
  configuration_digitalbrain.py
  tokenization/
  data/
  models/
  inference/
  resources/
```

## Installation

This repository currently uses a `src/` layout. Until package metadata is added,
run examples from the repository root with `PYTHONPATH=src`:

```bash
PYTHONPATH=src python your_script.py
```

The tested development environment is the `scbrain` conda environment used by
this project:

```bash
conda run -n scbrain pytest -q -rs
```

## Quick Start

### Tokenizers

`GeneTokenizer` and `RegionTokenizer` can be constructed without explicit
vocabulary paths. They load the packaged default resources from
`digitalbrain.resources`.

```python
from digitalbrain import GeneTokenizer, RegionTokenizer

gene_tokenizer = GeneTokenizer()
region_tokenizer = RegionTokenizer()

gene_ids = gene_tokenizer(["GAPDH", "ACTB"])
region_path_ids = region_tokenizer("Br", padding=True)
```

Custom dictionaries or JSON paths are still supported:

```python
from digitalbrain import GeneTokenizer

tokenizer = GeneTokenizer({"<cls>": 0, "<pad>": 1, "<mask>": 2, "GENE1": 3})
```

### AnnData Preprocessing

`GeneProcessor` converts AnnData expression matrices into model-ready gene ID
and value sequences.

```python
from digitalbrain import GeneProcessor

processor = GeneProcessor(max_gene_seq_len=2048, include_region=False)
features = processor.process(adata)

print(features["input_gene_ids"][0])
print(features["input_gene_values"][0])
```

The processor supports cell filtering, gene filtering, median normalization,
total-count log1p normalization, expression sorting, and conversion to Hugging
Face `Dataset` objects.

### Configuration And Model Loading

DigitalBrain model configuration follows the Hugging Face configuration pattern.

```python
from digitalbrain import DigitalBrainConfig

config = DigitalBrainConfig.from_pretrained("path/to/model")
```

For post-training inference, use the unified loader:

```python
from digitalbrain import load_model_for_inference

result = load_model_for_inference(
    "path/to/model",
    region_config_path="path/to/region_config",
    device="cuda",
)

model = result.model
outputs = model(**batch)
```

The loader returns an `InferenceModelLoadResult` with the loaded model, configs,
checkpoint path, and `missing_keys` / `unexpected_keys` from checkpoint loading.

## Supported Model Entrypoints

Public model classes and aliases include:

- `DigitalBrainGeneModel`
- `DigitalBrainRegionModel`
- `DigitalBrainForMaskedGeneModeling`
- `DigitalBrainForRegionModeling`
- `DigitalBrainForPreTraining`
- `DigitalBrainForPostTraining`
- `MultiModalGenomicBertForPostTraining`

`MultiModalGenomicBertForPostTraining` is a legacy alias for
`DigitalBrainForPostTraining`.

## Checkpoint Compatibility

The inference loader applies legacy checkpoint key rewriting before loading
weights. Current rewrites include the migrated gene embedding module names:

- `embeddings.concat_embeddings.*` to `embeddings.value_projection.*`
- `embeddings.LayerNorm.*` to `embeddings.layer_norm.*`
- `embeddings.position_embeddins.*` to `embeddings.position_embeddings.*`

## Supported Ablation Modes

The post-training compatibility path supports:

- `gene_only`
- `full`

The older `region_to_gene` and `shallow_fusion` branches are intentionally not
migrated. They should fail explicitly rather than silently falling back to a
different mode.

## Tests

Run the full test suite with:

```bash
conda run -n scbrain pytest -q -rs
```

The current suite covers tokenizers, default resources, data collators,
GeneProcessor preprocessing, model static contracts, config loading, inference
loading, and checkpoint key compatibility.
