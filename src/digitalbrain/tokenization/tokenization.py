from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

from digitalbrain.resources import (
    DEFAULT_GENE_VOCAB_FILE,
    DEFAULT_REGION_ACRONYM_TO_NAME_FILE,
    DEFAULT_REGION_NODE_TO_PATH_FILE,
    DEFAULT_REGION_VOCAB_FILE,
)


class DigitalBrainTokenizerBase:
    cls_token = "<cls>"
    pad_token = "<pad>"
    mask_token = "<mask>"

    @staticmethod
    def _load_dict(dict_or_path, param_name: str) -> dict:
        if isinstance(dict_or_path, dict):
            return dict(dict_or_path)
        if isinstance(dict_or_path, (str, Path)):
            path = Path(dict_or_path)
            try:
                return json.loads(path.read_text())
            except Exception as exc:
                raise ValueError(f"Failed to load {param_name} from {path}: {exc}") from exc
        raise ValueError(f"{param_name} must be a dictionary or a JSON file path.")

    @staticmethod
    def _require_token(token: str, vocab: dict[str, int]) -> int:
        if token not in vocab:
            raise ValueError(f"No {token} found in tokenizer vocabulary.")
        return int(vocab[token])


class GeneTokenizer(DigitalBrainTokenizerBase):
    def __init__(self, s2i_dict: Optional[Union[dict[str, int], str, Path]] = None):
        if s2i_dict is None:
            s2i_dict = DEFAULT_GENE_VOCAB_FILE
        self.s2i_dict = self._load_dict(s2i_dict, "s2i_dict")
        self.i2s_dict = {int(value): key for key, value in self.s2i_dict.items()}
        self.cls_token_id = self._require_token(self.cls_token, self.s2i_dict)
        self.pad_token_id = self._require_token(self.pad_token, self.s2i_dict)
        self.mask_token_id = self._require_token(self.mask_token, self.s2i_dict)

    def __call__(
        self,
        genes: Union[str, list[str]],
        padding: bool = False,
        max_length: Optional[int] = None,
    ) -> Union[int, list[int]]:
        if isinstance(genes, str):
            return int(self.s2i_dict.get(genes, -1))
        ids = [int(self.s2i_dict.get(gene, -1)) for gene in genes]
        if max_length is not None:
            ids = ids[:max_length]
        if padding and max_length is not None and len(ids) < max_length:
            ids = ids + [self.pad_token_id] * (max_length - len(ids))
        return ids

    def decode(self, ids: Union[int, list[int]]) -> Union[str, list[str]]:
        if isinstance(ids, int):
            return self.i2s_dict.get(ids, "")
        return [self.i2s_dict.get(int(token_id), "") for token_id in ids]

    def save_pretrained(self, save_directory: str) -> None:
        tokenizer_dir = Path(save_directory) / "saved_tokenizer"
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        (tokenizer_dir / "gene_s2i_dict.json").write_text(json.dumps(self.s2i_dict))

    @classmethod
    def from_pretrained(cls, directory: str):
        tokenizer_dir = Path(directory) / "saved_tokenizer"
        return cls(tokenizer_dir / "gene_s2i_dict.json")


class RegionTokenizer(DigitalBrainTokenizerBase):
    def __init__(
        self,
        s2i_dict: Optional[Union[dict[str, int], str, Path]] = None,
        n2p_dict: Optional[Union[dict[str, list[str]], str, Path]] = None,
        acronym2name_dict: Optional[Union[dict[str, str], str, Path]] = None,
    ):
        if s2i_dict is None:
            s2i_dict = DEFAULT_REGION_VOCAB_FILE
        if n2p_dict is None:
            n2p_dict = DEFAULT_REGION_NODE_TO_PATH_FILE
        if acronym2name_dict is None:
            acronym2name_dict = DEFAULT_REGION_ACRONYM_TO_NAME_FILE
        self.s2i_dict = self._load_dict(s2i_dict, "s2i_dict")
        self.n2p_dict = self._load_dict(n2p_dict, "n2p_dict")
        self.acronym2name_dict = self._load_dict(acronym2name_dict, "acronym2name_dict")
        self.name2acronym_dict = {name: acronym for acronym, name in self.acronym2name_dict.items()}
        self.i2s_dict = {int(value): key for key, value in self.s2i_dict.items()}
        self.max_path_length = max(len(path) for path in self.n2p_dict.values())
        self.cls_token_id = self._require_token(self.cls_token, self.s2i_dict)
        self.pad_token_id = self._require_token(self.pad_token, self.s2i_dict)
        self.mask_token_id = self._require_token(self.mask_token, self.s2i_dict)

    def node2path(self, nodes: Union[str, list[str]]) -> Union[list[str], list[list[str]]]:
        if isinstance(nodes, str):
            if nodes not in self.n2p_dict:
                raise ValueError(f"Node {nodes!r} not found in node-to-path dictionary.")
            return self.n2p_dict[nodes]
        return [self.node2path(node) for node in nodes]

    def tokenize_path(
        self,
        paths: Union[list[str], list[list[str]]],
        padding: bool = False,
        truncation: bool = False,
    ) -> Union[list[int], list[list[int]]]:
        if not isinstance(paths, list) or not paths:
            raise ValueError("paths must be a non-empty list.")
        if all(isinstance(item, str) for item in paths):
            return self._path_to_ids(paths, padding=padding, truncation=truncation)
        return [
            self._path_to_ids(path, padding=padding, truncation=truncation)
            for path in paths
        ]

    def _path_to_ids(self, path: list[str], padding: bool, truncation: bool) -> list[int]:
        ids = [int(self.s2i_dict[token]) for token in path]
        if truncation:
            ids = ids[: self.max_path_length]
        if padding and len(ids) < self.max_path_length:
            ids = ids + [self.pad_token_id] * (self.max_path_length - len(ids))
        return ids

    def tokenize(self, values):
        if isinstance(values, str):
            return int(self.s2i_dict[values])
        return [self.tokenize(value) for value in values]

    def decode(self, ids):
        if isinstance(ids, int):
            return self.i2s_dict[int(ids)]
        return [self.decode(token_id) for token_id in ids]

    def __call__(
        self,
        nodes: Union[str, list[str]],
        padding: bool = False,
        truncation: bool = False,
    ) -> Union[list[int], list[list[int]]]:
        paths = self.node2path(nodes)
        return self.tokenize_path(paths, padding=padding, truncation=truncation)

    def acronym_to_name(self, acronyms: Union[str, list[str]]) -> Union[str, list[str]]:
        if isinstance(acronyms, str):
            if acronyms not in self.acronym2name_dict:
                raise ValueError(f"Acronym {acronyms!r} not found.")
            return self.acronym2name_dict[acronyms]
        return [self.acronym_to_name(acronym) for acronym in acronyms]

    def name_to_acronym(self, names: Union[str, list[str]]) -> Union[str, list[str]]:
        if isinstance(names, str):
            if names not in self.name2acronym_dict:
                raise ValueError(f"Name {names!r} not found.")
            return self.name2acronym_dict[names]
        return [self.name_to_acronym(name) for name in names]

    def save_pretrained(self, save_directory: str) -> None:
        tokenizer_dir = Path(save_directory) / "saved_tokenizer"
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        (tokenizer_dir / "region_s2i_dict.json").write_text(json.dumps(self.s2i_dict))
        (tokenizer_dir / "region_n2p_dict.json").write_text(json.dumps(self.n2p_dict))
        (tokenizer_dir / "region_acronym2name.json").write_text(json.dumps(self.acronym2name_dict))

    @classmethod
    def from_pretrained(cls, directory: str):
        tokenizer_dir = Path(directory) / "saved_tokenizer"
        return cls(
            s2i_dict=tokenizer_dir / "region_s2i_dict.json",
            n2p_dict=tokenizer_dir / "region_n2p_dict.json",
            acronym2name_dict=tokenizer_dir / "region_acronym2name.json",
        )
