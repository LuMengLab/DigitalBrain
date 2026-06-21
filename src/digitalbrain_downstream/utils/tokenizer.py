"""Tokenizer for gene symbols.

Paper context: DigitalBrain encodes each cell as ranked gene tokens, using the
top 2,048 non-zero genes and gene identifiers to recover contextualized cell
and gene representations.
"""
import json
import numpy as np
import numpy.typing as npt

from .config import TokenizerConfig


tokenizer_path: str = TokenizerConfig().tokenizer_path
# TODO: Remove this project-specific absolute default path before public API release.


class Tokenizer:
    """
    Tokenizer for converting between gene symbols and token IDs.
    
    Attributes:
        gene_to_token_id: Dictionary mapping gene symbols to IDs
        token_id_to_gene: Dictionary mapping IDs to gene symbols
    """
    
    def __init__(
        self,
        tokenizer_path: str | None = None,
        *,
        config: TokenizerConfig | None = None,
    ):
        """
        Initialize Tokenizer from a JSON dictionary file.
        
        Args:
            tokenizer_path: Path to the gene symbol to ID dictionary JSON file
        """
        config = config or TokenizerConfig()
        tokenizer_path = tokenizer_path or config.tokenizer_path

        with open(tokenizer_path, 'r') as f:
            self.gene_to_token_id = json.load(f)
        self.token_id_to_gene = {i: s for s, i in self.gene_to_token_id.items()}
        self._decode_vectorized = np.vectorize(lambda i: self.token_id_to_gene[i])

    def decode(self, token_ids: npt.NDArray[np.int64]) -> npt.NDArray[np.str_]:
        """
        Decode token IDs to gene symbols.
        
        Args:
            token_ids: Array of token IDs
            
        Returns:
            Array of gene symbols
        """
        return self._decode_vectorized(token_ids)
