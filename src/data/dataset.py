"""
dataset.py — Dataset loading and batching

Supports:
  - Tiny Shakespeare (downloaded automatically)
  - WikiText-2 (via HuggingFace datasets)
  - Custom text files

All datasets are character-level tokenized by default.
For BPE tokenization, see tokenizer.py.

Returns batches of (input_ids, targets) where targets = input_ids shifted by 1.
This is the standard "next-token prediction" setup for causal language models.
"""

import os
import urllib.request
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────────────────────
# Character-level tokenizer (inline, simple version)
# ─────────────────────────────────────────────────────────────────────────────

class CharTokenizer:
    """
    Simple character-level tokenizer.
    Maps each unique character to an integer index.
    Vocab size = number of unique characters in the training corpus.
    """

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}

    def encode(self, text: str) -> list:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list) -> str:
        return "".join(self.itos[i] for i in ids)


# ─────────────────────────────────────────────────────────────────────────────
# Text Sequence Dataset
# ─────────────────────────────────────────────────────────────────────────────

class TextDataset(Dataset):
    """
    Fixed-length sliding window dataset over a tokenized corpus.

    Each sample is a window of `seq_len` tokens.
    Input:  tokens[i : i + seq_len]
    Target: tokens[i+1 : i + seq_len + 1]  (next-token shifted)

    Args:
        data (np.ndarray): 1D array of token ids.
        seq_len (int): Context window length.
    """

    def __init__(self, data: np.ndarray, seq_len: int):
        self.data = data
        self.seq_len = seq_len
        # Each valid starting index has seq_len + 1 tokens available
        self.n_samples = len(data) - seq_len

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        chunk = self.data[idx : idx + self.seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)  # input
        y = torch.tensor(chunk[1:],  dtype=torch.long)  # target (shifted by 1)
        return x, y


# ─────────────────────────────────────────────────────────────────────────────
# Dataset downloaders
# ─────────────────────────────────────────────────────────────────────────────

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_shakespeare(data_dir: str = "data/shakespeare") -> str:
    """Download and return Tiny Shakespeare text."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "input.txt")
    if not os.path.exists(path):
        print(f"Downloading Tiny Shakespeare to {path}...")
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
        print("Done.")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_wikitext2(split: str = "train") -> str:
    """
    Load WikiText-2 via HuggingFace datasets.
    Returns a single string with all text joined.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "HuggingFace 'datasets' not installed. Run: pip install datasets"
        )
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    return "\n".join(ds["text"])


# ─────────────────────────────────────────────────────────────────────────────
# Main factory function
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(
    dataset: str,
    seq_len: int,
    batch_size: int,
    data_dir: str = "data/",
    train_split: float = 0.9,
    num_workers: int = 0,
):
    """
    Build train and validation DataLoaders for the specified dataset.

    Args:
        dataset: "shakespeare" | "wikitext2" | path to a .txt file
        seq_len: Context window (sequence length per sample).
        batch_size: Batch size for DataLoader.
        data_dir: Directory to store downloaded data.
        train_split: Fraction of data used for training.
        num_workers: DataLoader worker processes.

    Returns:
        train_loader, val_loader, tokenizer
        tokenizer.vocab_size gives you the vocab_size for ModelConfig.
    """
    # Load raw text
    if dataset == "shakespeare":
        text = load_shakespeare(os.path.join(data_dir, "shakespeare"))
    elif dataset == "wikitext2":
        train_text = load_wikitext2("train")
        val_text   = load_wikitext2("validation")
        # Handle wikitext2 split separately below
        tokenizer = CharTokenizer(train_text)
        train_ids = np.array(tokenizer.encode(train_text), dtype=np.uint16)
        val_ids   = np.array(tokenizer.encode(val_text),   dtype=np.uint16)
        train_ds = TextDataset(train_ids, seq_len)
        val_ds   = TextDataset(val_ids,   seq_len)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True
        )
        return train_loader, val_loader, tokenizer
    else:
        # Assume it's a path to a text file
        with open(dataset, "r", encoding="utf-8") as f:
            text = f.read()

    # Build tokenizer from full text
    tokenizer = CharTokenizer(text)
    data = np.array(tokenizer.encode(text), dtype=np.uint16)

    # Train/val split
    split_idx = int(len(data) * train_split)
    train_ids = data[:split_idx]
    val_ids   = data[split_idx:]

    train_ds = TextDataset(train_ids, seq_len)
    val_ds   = TextDataset(val_ids,   seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, tokenizer
