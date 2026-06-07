from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any, Optional, Union

import torch

from digitalbrain.tokenization import GeneTokenizer, RegionTokenizer


def _collate_batch(
    examples: list[list[Union[int, float]]],
    pad_value: Union[int, float],
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    if not examples:
        raise ValueError("examples must not be empty.")

    max_length = max(len(example) for example in examples)
    batch = torch.full((len(examples), max_length), pad_value, dtype=dtype)
    for index, example in enumerate(examples):
        if example:
            batch[index, : len(example)] = torch.tensor(example, dtype=dtype)
    return batch


def _truncate_pair(
    ids: list[int],
    values: list[float],
    max_length: int,
) -> tuple[list[int], list[float]]:
    return ids[:max_length], values[:max_length]


@dataclass
class DataCollatorForPostTraining:
    gene_tokenizer: GeneTokenizer
    region_tokenizer: Optional[RegionTokenizer] = None
    do_mask: bool = True
    gene_mask_prob: float = 0.15
    region_mask_prob: float = 0.0
    return_tensor: str = "pt"
    preserve_node: bool = True
    max_gene_seq_len: int = 2048

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        gene_ids, gene_values = self._collect_gene_features(features)
        gene_id_batch = _collate_batch(gene_ids, self.gene_tokenizer.pad_token_id)
        gene_value_batch = _collate_batch(gene_values, 0.0, torch.float)
        gene_attention_mask = gene_id_batch.ne(self.gene_tokenizer.pad_token_id)

        batch = {
            "input_gene_ids": gene_id_batch,
            "input_gene_values": gene_value_batch,
            "gene_attention_mask": gene_attention_mask,
        }

        region_ids = self._collect_region_features(features)
        if region_ids is not None:
            if self.region_tokenizer is None:
                raise ValueError("region_tokenizer is required when input_region_ids are present.")
            region_batch = _collate_batch(region_ids, self.region_tokenizer.pad_token_id)
            batch["input_region_ids"] = region_batch
            batch["region_attention_mask"] = region_batch.ne(self.region_tokenizer.pad_token_id)

        cell_type_labels = self._collect_labels(features, "cell_type_labels")
        if cell_type_labels is not None:
            batch["cell_type_labels"] = torch.tensor(cell_type_labels, dtype=torch.long)

        is_multi_node = self._collect_labels(features, "is_multi_node")
        if is_multi_node is not None:
            batch["is_multi_node"] = torch.tensor(is_multi_node, dtype=torch.bool)

        if self.do_mask:
            input_ids, input_values, id_labels, value_labels = self.mask_gene_tokens(
                gene_id_batch.clone(),
                gene_value_batch.clone(),
                gene_attention_mask,
            )
            batch["input_gene_ids"] = input_ids
            batch["input_gene_values"] = input_values
            batch["gene_id_labels"] = id_labels
            batch["gene_value_labels"] = value_labels

        return batch

    def _collect_gene_features(
        self,
        features: list[dict[str, Any]],
    ) -> tuple[list[list[int]], list[list[float]]]:
        gene_ids = []
        gene_values = []
        for feature in features:
            ids, values = _truncate_pair(
                list(feature["input_gene_ids"]),
                list(feature["input_gene_values"]),
                self.max_gene_seq_len,
            )
            gene_ids.append(ids)
            gene_values.append(values)
        return gene_ids, gene_values

    @staticmethod
    def _collect_region_features(features: list[dict[str, Any]]) -> Optional[list[list[int]]]:
        if not features or "input_region_ids" not in features[0]:
            return None
        region_ids = []
        for feature in features:
            value = feature.get("input_region_ids")
            if value is None:
                region_ids.append([])
            else:
                region_ids.append(list(value))
        return region_ids

    @staticmethod
    def _collect_labels(features: list[dict[str, Any]], key: str) -> Optional[list[Any]]:
        if not features or key not in features[0]:
            return None
        return [feature[key] for feature in features]

    def mask_gene_tokens(
        self,
        input_ids: torch.Tensor,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        id_labels = input_ids.clone()
        value_labels = input_values.clone()

        probability_matrix = torch.full(id_labels.shape, self.gene_mask_prob)
        probability_matrix.masked_fill_(~attention_mask, value=0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()

        replace_probability = torch.full(id_labels.shape, 0.8)
        indices_replaced = torch.bernoulli(replace_probability).bool() & masked_indices
        input_ids[indices_replaced] = self.gene_tokenizer.mask_token_id
        input_values[indices_replaced] = -1

        random_probability = torch.full(id_labels.shape, 0.5)
        indices_random = torch.bernoulli(random_probability).bool() & masked_indices & ~indices_replaced
        random_tokens = torch.randint(len(self.gene_tokenizer.s2i_dict), id_labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_tokens[indices_random]
        input_values[indices_random] = -1

        id_labels[~masked_indices] = -100
        return input_ids, input_values, id_labels, value_labels


@dataclass
class DataCollatorForRNASeqWithMultiNode:
    gene_tokenizer: GeneTokenizer
    region_tokenizer: RegionTokenizer
    do_mask: bool = True
    max_gene_seq_len: int = 2048
    disable_multi_node_random: bool = False
    seed: int = 42
    base_collator: DataCollatorForPostTraining = field(init=False)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self.base_collator = DataCollatorForPostTraining(
            gene_tokenizer=self.gene_tokenizer,
            region_tokenizer=self.region_tokenizer,
            do_mask=self.do_mask,
            max_gene_seq_len=self.max_gene_seq_len,
        )

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        processed = [dict(feature) for feature in features]
        for feature in processed:
            feature["input_region_ids"], feature["is_multi_node"] = self._tokenize_region_feature(
                feature.get("input_region_ids")
            )
        return self.base_collator(processed)

    def _tokenize_region_feature(self, value) -> tuple[list[int], bool]:
        if value is None:
            return [], False
        if isinstance(value, str):
            nodes = value.split()
            if not nodes:
                return [], False
            is_multi_node = len(nodes) > 1
            selected_node = nodes[0] if self.disable_multi_node_random else self._rng.choice(nodes)
            return self.region_tokenizer(selected_node, padding=False, truncation=True), is_multi_node
        return list(value), False
