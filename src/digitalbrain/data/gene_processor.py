from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import pickle
import shutil
from typing import Any, Optional
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from digitalbrain.tokenization import GeneTokenizer


def _ensure_float_matrix(adata, dtype=np.float32):
    if sparse.issparse(adata.X):
        if not np.issubdtype(adata.X.dtype, np.floating):
            adata.X = adata.X.astype(dtype)
    elif not np.issubdtype(np.asarray(adata.X).dtype, np.floating):
        adata.X = np.asarray(adata.X, dtype=dtype)
    return adata


def _gene_symbols_from_var(adata) -> pd.Series:
    if "gene_symbols" not in adata.var.columns:
        adata.var["gene_symbols"] = adata.var_names.astype(str)
    return adata.var["gene_symbols"].astype(str)


def _calculate_column_medians_sparse(x_chunk):
    if not sparse.isspmatrix_csc(x_chunk):
        x_chunk = x_chunk.tocsc()

    medians = np.ones(x_chunk.shape[1], dtype=np.float32)
    for column_index in range(x_chunk.shape[1]):
        start, end = x_chunk.indptr[column_index], x_chunk.indptr[column_index + 1]
        if start == end:
            continue
        values = x_chunk.data[start:end]
        values = values[values > 0]
        if len(values) > 0:
            medians[column_index] = np.median(values)
    return medians


class GeneProcessor:
    def __init__(
        self,
        gene_symbol_list: Optional[list[str] | dict[str, int]] = None,
        max_gene_seq_len: Optional[int] = None,
        include_region: bool = True,
        meta_info_dict: Optional[dict[str, str]] = None,
        n_jobs: Optional[int] = None,
        memory_limit: Optional[float] = None,
        verbose: bool = False,
        tokenizer: Optional[GeneTokenizer] = None,
    ):
        self.max_gene_seq_len = max_gene_seq_len
        self.include_region = include_region
        self.meta_info_dict = meta_info_dict
        self.verbose = verbose
        self.n_jobs = 1
        self.memory_limit = memory_limit if memory_limit is not None else _default_memory_limit()

        if tokenizer is not None:
            self.tokenizer = tokenizer
            if gene_symbol_list is None:
                self.gene_symbol_list = _tokenizer_gene_symbols(tokenizer)
            else:
                self.gene_symbol_list = gene_symbol_list
        elif gene_symbol_list is None:
            self.tokenizer = GeneTokenizer()
            self.gene_symbol_list = _tokenizer_gene_symbols(self.tokenizer)
        else:
            if isinstance(gene_symbol_list, dict):
                s2i_dict = gene_symbol_list
                self.gene_symbol_list = _tokenizer_gene_symbols(GeneTokenizer(s2i_dict))
            else:
                self.gene_symbol_list = list(gene_symbol_list)
                s2i_dict = {"<cls>": 0, "<pad>": 1, "<mask>": 2}
                for index, gene in enumerate(self.gene_symbol_list, start=3):
                    s2i_dict[gene] = index
            self.tokenizer = GeneTokenizer(s2i_dict)

    @classmethod
    def from_default(
        cls,
        n_jobs=None,
        max_gene_seq_len=None,
        include_region=True,
        meta_info_dict=None,
        memory_limit=None,
        verbose=False,
    ):
        return cls(
            gene_symbol_list=None,
            max_gene_seq_len=max_gene_seq_len,
            include_region=include_region,
            meta_info_dict=meta_info_dict,
            n_jobs=n_jobs,
            memory_limit=memory_limit,
            verbose=verbose,
        )

    def _get_gene_symbol_list(self):
        if not hasattr(self, "gene_symbol_list") or self.gene_symbol_list is None:
            self.gene_symbol_list = _tokenizer_gene_symbols(self.tokenizer)
        return self.gene_symbol_list

    def set_gene_symbol_list(self, gene_symbol_list: list[str]):
        self.gene_symbol_list = list(gene_symbol_list)
        s2i_dict = {"<cls>": 0, "<pad>": 1, "<mask>": 2}
        for index, gene in enumerate(self.gene_symbol_list, start=3):
            s2i_dict[gene] = index
        self.tokenizer = GeneTokenizer(s2i_dict)
        return self

    def set_tokenization_flag(self, do_tokenization: bool):
        self.do_tokenization = do_tokenization
        return self

    def process(
        self,
        adata,
        filter_gene_symbol: bool = True,
        copy: bool = True,
        subset_first: bool = False,
        n_jobs=None,
        memory_limit: Optional[float] = None,
        verbose: Optional[bool] = None,
    ):
        memory_limit = self.memory_limit if memory_limit is None else memory_limit
        verbose = self.verbose if verbose is None else verbose

        if copy:
            adata = adata.copy()
        if adata.n_obs == 0 or adata.n_vars == 0:
            return {"input_gene_ids": [], "input_gene_values": [], "sequence_lengths": []}

        adata = filter_cell_by_3sigma(adata)
        if filter_gene_symbol:
            adata = self.filter_gene_symbol(adata, inplace=True)
        adata = self.norm_by_medians(adata, inplace=True, memory_limit=memory_limit, verbose=verbose)
        adata = norm_by_log1p(adata)

        obs_names = adata.obs.index.astype(str).tolist()
        input_gene_ids, input_gene_values, sequence_lengths = self.sort_gene_expression(adata)
        result = {
            "input_gene_ids": input_gene_ids,
            "input_gene_values": input_gene_values,
            "sequence_lengths": sequence_lengths,
            "obs_names": obs_names,
        }

        if self.include_region:
            brodmann_key = "atlas_ontology_term_Mod-Brodmann"
            gyral_key = "atlas_ontology_term_Gyral"
            if brodmann_key not in adata.obs.columns:
                raise ValueError(f"{brodmann_key} not found in adata.obs")
            if gyral_key not in adata.obs.columns:
                raise ValueError(f"{gyral_key} not found in adata.obs")
            result["region_nodes_brodmann"] = adata.obs[brodmann_key].astype(str).tolist()
            result["region_nodes_gyral"] = adata.obs[gyral_key].astype(str).tolist()

        if self.meta_info_dict is not None:
            for source_key, output_key in self.meta_info_dict.items():
                result[output_key] = adata.obs[source_key].tolist()

        return result

    def data2dataset(self, data_dict, features_dict=None):
        from datasets import Dataset, Features, Sequence, Value

        if features_dict is None:
            features_dict = {
                "input_gene_ids": Sequence(Value("uint16")),
                "input_gene_values": Sequence(Value("float32")),
                "sequence_lengths": Value("uint16"),
                "obs_names": Value("string"),
            }
            if self.include_region:
                features_dict["region_nodes_brodmann"] = Value("string")
                features_dict["region_nodes_gyral"] = Value("string")
            if self.meta_info_dict is not None:
                for output_key in self.meta_info_dict.values():
                    if output_key in data_dict and data_dict[output_key]:
                        features_dict[output_key] = _feature_for_value(data_dict[output_key][0])

        return Dataset.from_dict(data_dict, features=Features(features_dict))

    def data_save_as_dataset(self, data_dict, save_dir, region_field="atlas_ontology", return_dataset=False):
        os.makedirs(save_dir, exist_ok=True)
        dataset = self.data2dataset(data_dict)
        try:
            save_dataset(dataset, data_dict["sequence_lengths"], save_dir)
            if return_dataset:
                return dataset
            del dataset
            gc.collect()
            return None
        except Exception:
            if return_dataset:
                return dataset
            raise

    def norm_by_medians(self, adata, inplace=True, n_jobs=None, memory_limit=None, verbose=None):
        return _norm_by_medians_serial(
            adata,
            inplace=inplace,
            verbose=self.verbose if verbose is None else verbose,
            memory_limit=self.memory_limit if memory_limit is None else memory_limit,
        )

    def sort_gene_expression(self, adata):
        if adata.n_vars == 0 or adata.n_obs == 0:
            return [], [], []
        max_seq_len = self.max_gene_seq_len if self.max_gene_seq_len is not None else adata.shape[1]
        return _sort_gene_expression_serial(
            adata.X,
            _gene_symbols_from_var(adata).tolist(),
            self.tokenizer,
            max_seq_len,
        )

    def filter_gene_symbol(self, adata, inplace=False):
        if not inplace:
            adata = adata.copy()
        gene_symbols = _gene_symbols_from_var(adata)
        valid_genes = [self.tokenizer(gene) != -1 for gene in gene_symbols]
        filtered = adata[:, valid_genes]
        if filtered.is_view:
            filtered = filtered.copy()
        if adata.n_vars > 0 and filtered.n_vars / adata.n_vars < 0.5:
            warnings.warn(
                f"Filtered genes: after={filtered.n_vars}, before={adata.n_vars}, "
                f"ratio={filtered.n_vars / adata.n_vars}"
            )
        return filtered


def filter_cell_by_3sigma(adata):
    if adata.n_obs == 0 or adata.n_vars == 0:
        return adata.copy() if adata.is_view else adata
    if sparse.issparse(adata.X):
        total_counts = np.asarray(adata.X.sum(axis=1)).ravel()
    else:
        total_counts = np.asarray(adata.X).sum(axis=1).ravel()

    positive_mask = total_counts > 0
    adata = adata[positive_mask, :]
    total_counts = total_counts[positive_mask]
    if total_counts.size == 0:
        return adata.copy() if adata.is_view else adata

    mean = float(np.mean(total_counts))
    std = float(np.std(total_counts))
    if not np.isfinite(std) or std == 0:
        return adata.copy() if adata.is_view else adata

    zscores = (total_counts - mean) / std
    return adata[(zscores > -3) & (zscores < 3), :].copy()


def norm_by_log1p(adata, target_sum=1e4):
    if adata.is_view:
        adata = adata.copy()
    adata = _ensure_float_matrix(adata)

    if sparse.issparse(adata.X):
        row_sums = np.asarray(adata.X.sum(axis=1)).ravel()
        factors = np.divide(target_sum, row_sums, out=np.zeros_like(row_sums, dtype=np.float32), where=row_sums != 0)
        adata.X = sparse.diags(factors).dot(adata.X).tocsr()
        adata.X.data = np.log1p(adata.X.data)
    else:
        x = np.asarray(adata.X, dtype=np.float32)
        row_sums = x.sum(axis=1)
        factors = np.divide(target_sum, row_sums, out=np.zeros_like(row_sums, dtype=np.float32), where=row_sums != 0)
        adata.X = np.log1p(x * factors[:, None])
    return adata


def _norm_by_medians_serial(adata, inplace=True, verbose=False, memory_limit=None):
    if not inplace or adata.is_view:
        adata = adata.copy()
    adata = _ensure_float_matrix(adata)

    n_cells, n_genes = adata.X.shape
    if n_cells == 0 or n_genes == 0:
        return adata
    is_sparse = sparse.issparse(adata.X)
    medians = np.ones(n_genes, dtype=np.float32)

    if is_sparse:
        x_csc = adata.X.tocsc()
        medians = _calculate_column_medians_sparse(x_csc)
        medians[~np.isfinite(medians) | (medians <= 0)] = 1.0
        adata.X = x_csc.tocsr()
        adata.X.data = adata.X.data / medians[adata.X.indices]
    else:
        x = np.asarray(adata.X, dtype=np.float32)
        for column_index in range(n_genes):
            values = x[:, column_index]
            positive = values[values > 0]
            if len(positive) > 0:
                medians[column_index] = np.median(positive)
        medians[~np.isfinite(medians) | (medians <= 0)] = 1.0
        adata.X = x / medians
    return adata


def _sort_gene_expression_serial(adata_x, gene_symbols_in_adata, tokenizer, max_seq_len=None):
    gene_ids_array = np.asarray(tokenizer(gene_symbols_in_adata), dtype=np.int64)
    effective_max_seq_len = max_seq_len if max_seq_len is not None else adata_x.shape[1]
    is_sparse = sparse.issparse(adata_x)
    if is_sparse and not sparse.isspmatrix_csr(adata_x):
        adata_x = adata_x.tocsr()

    input_gene_ids = []
    input_gene_values = []
    sequence_lengths = []

    for row_index in range(adata_x.shape[0]):
        if is_sparse:
            row = adata_x[row_index, :]
            values = row.data
            indices = row.indices
            positive_mask = values > 0
            values = values[positive_mask]
            indices = indices[positive_mask]
        else:
            row = np.asarray(adata_x[row_index, :]).ravel()
            indices = np.where(row > 0)[0]
            values = row[indices]

        known_mask = gene_ids_array[indices] != -1
        indices = indices[known_mask]
        values = values[known_mask]
        order = np.argsort(-values)
        current_length = min(len(order), effective_max_seq_len)
        selected = indices[order[:current_length]]

        input_gene_ids.append(gene_ids_array[selected].tolist())
        input_gene_values.append(values[order[:current_length]].astype(float).tolist())
        sequence_lengths.append(current_length)

    return input_gene_ids, input_gene_values, sequence_lengths


def save_dataset(dataset, length, save_dir, tokenizer_info=None):
    from datasets import concatenate_datasets, load_from_disk

    save_dir = str(save_dir).rstrip("/")
    temp_dir = f"{save_dir}_temp"
    try:
        existing_dataset = load_from_disk(save_dir)
        combined_dataset = concatenate_datasets([existing_dataset, dataset])
        with open(os.path.join(save_dir, "sorted_length.pkl"), "rb") as handle:
            existing_length = pickle.load(handle)
        combined_length = sorted(existing_length + length)
        combined_dataset.save_to_disk(temp_dir)
        _write_lengths_and_tokenizer(temp_dir, combined_length, tokenizer_info)
        shutil.rmtree(save_dir)
        os.rename(temp_dir, save_dir)
    except FileNotFoundError:
        os.makedirs(save_dir, exist_ok=True)
        dataset.save_to_disk(save_dir)
        _write_lengths_and_tokenizer(save_dir, sorted(length), tokenizer_info)
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)


def _write_lengths_and_tokenizer(save_dir, length, tokenizer_info):
    with open(os.path.join(save_dir, "sorted_length.pkl"), "wb") as handle:
        pickle.dump(length, handle)
    if tokenizer_info is not None:
        with open(os.path.join(save_dir, "tokenizer_info.json"), "w") as handle:
            json.dump(tokenizer_info, handle, indent=2)


def _feature_for_value(value):
    from datasets import Value

    if isinstance(value, str):
        return Value("string")
    if isinstance(value, int):
        return Value("int16")
    if isinstance(value, float):
        return Value("float32")
    raise ValueError(f"Unsupported data type for meta information: {type(value)}")


def _tokenizer_gene_symbols(tokenizer: GeneTokenizer):
    special_tokens = {tokenizer.cls_token, tokenizer.pad_token, tokenizer.mask_token}
    return [gene for gene in tokenizer.s2i_dict if gene not in special_tokens]


def _default_memory_limit():
    try:
        import psutil

        return 0.75 * psutil.virtual_memory().available / (1024**3)
    except Exception:
        return 12.0
