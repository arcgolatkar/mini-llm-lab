"""
tokenizer.py — Tokenizer options

Provides:
  1. CharTokenizer — simple character-level tokenizer (included in dataset.py too)
  2. BPETokenizer  — wraps tiktoken (OpenAI's BPE tokenizer, GPT-4/GPT-2 vocab)

For the baseline experiments, CharTokenizer is sufficient and has no dependencies.
BPETokenizer is useful when you want to work with a standard subword vocabulary.

Usage:
    # Character-level (default for small experiments)
    from src.data.tokenizer import CharTokenizer
    tok = CharTokenizer(text)
    ids = tok.encode("Hello world")
    text = tok.decode(ids)

    # BPE (GPT-2 vocabulary, 50257 tokens)
    from src.data.tokenizer import BPETokenizer
    tok = BPETokenizer("gpt2")
    ids = tok.encode("Hello world")
    text = tok.decode(ids)
"""

from typing import List, Union


class CharTokenizer:
    """
    Character-level tokenizer.

    Builds vocabulary from the training corpus.
    Each unique character → unique integer index.

    Pros: No dependencies, transparent, easy to debug.
    Cons: Vocabulary size = number of unique chars (~65 for Shakespeare),
          poor generalization to unseen characters.

    Args:
        text (str): Training corpus to build vocabulary from.
    """

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}  # char → index
        self.itos = {i: c for i, c in enumerate(chars)}  # index → char

    def encode(self, text: str) -> List[int]:
        """Convert string to list of token ids."""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: List[int]) -> str:
        """Convert list of token ids back to string."""
        return "".join(self.itos.get(i, "?") for i in ids)

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"


class BPETokenizer:
    """
    BPE tokenizer backed by tiktoken (OpenAI).

    Uses a pre-trained subword vocabulary (GPT-2 or GPT-4).
    Vocab sizes: gpt2 → 50257, cl100k_base (GPT-4) → 100277

    Requires: pip install tiktoken

    Args:
        encoding (str): tiktoken encoding name.
                        "gpt2" | "cl100k_base" | "p50k_base"
    """

    def __init__(self, encoding: str = "gpt2"):
        try:
            import tiktoken
        except ImportError:
            raise ImportError("tiktoken not installed. Run: pip install tiktoken")

        self._enc = tiktoken.get_encoding(encoding)
        self.vocab_size = self._enc.n_vocab

    def encode(self, text: str) -> List[int]:
        """Encode text to token ids (no special tokens added)."""
        return self._enc.encode(text, disallowed_special=())

    def decode(self, ids: List[int]) -> str:
        """Decode token ids back to string."""
        return self._enc.decode(ids)

    def __repr__(self) -> str:
        return f"BPETokenizer(encoding={self._enc.name}, vocab_size={self.vocab_size})"


def get_tokenizer(tokenizer_type: str, text: str = None) -> Union[CharTokenizer, BPETokenizer]:
    """
    Factory function to get the requested tokenizer.

    Args:
        tokenizer_type: "char" | "bpe_gpt2" | "bpe_gpt4"
        text: Required for "char" tokenizer — the training corpus.

    Returns:
        Instantiated tokenizer.
    """
    if tokenizer_type == "char":
        if text is None:
            raise ValueError("text is required for CharTokenizer")
        return CharTokenizer(text)
    elif tokenizer_type == "bpe_gpt2":
        return BPETokenizer("gpt2")
    elif tokenizer_type == "bpe_gpt4":
        return BPETokenizer("cl100k_base")
    else:
        raise ValueError(
            f"Unknown tokenizer_type='{tokenizer_type}'. "
            "Choose 'char', 'bpe_gpt2', or 'bpe_gpt4'."
        )
