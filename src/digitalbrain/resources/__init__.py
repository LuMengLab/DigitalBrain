from __future__ import annotations

from pathlib import Path


DEFAULT_RESOURCES_DIR = Path(__file__).resolve().parent

DEFAULT_GENE_VOCAB_FILE = DEFAULT_RESOURCES_DIR / "gene_string2id.json"
DEFAULT_REGION_VOCAB_FILE = DEFAULT_RESOURCES_DIR / "region_string2id.json"
DEFAULT_REGION_NODE_TO_PATH_FILE = DEFAULT_RESOURCES_DIR / "region_node2path.json"
DEFAULT_REGION_ACRONYM_TO_NAME_FILE = DEFAULT_RESOURCES_DIR / "region_acronym2name.json"
