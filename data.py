"""
Character-level dataset loader.

Tries to download the Tiny Shakespeare corpus; if there's no network it falls
back to a small bundled sample so the repo always runs. Char-level keeps the
tokenizer trivial so the focus stays on the model and training dynamics.
"""

import os
import urllib.request

import numpy as np
import torch

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_PATH = os.path.join(DATA_DIR, "input.txt")

_FALLBACK = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles\n"
    "And by opposing end them.\n"
) * 400


def _ensure_raw():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(RAW_PATH):
        return
    try:
        print("Downloading Tiny Shakespeare ...")
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    except Exception as e:  # noqa: BLE001
        print(f"Download failed ({e}); using bundled fallback text.")
        with open(RAW_PATH, "w") as f:
            f.write(_FALLBACK)


class CharDataset:
    """Holds the encoded corpus and serves random contiguous batches."""

    def __init__(self, block_size: int, val_frac: float = 0.1):
        _ensure_raw()
        with open(RAW_PATH, "r") as f:
            text = f.read()

        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
        self.block_size = block_size

        data = np.array([self.stoi[c] for c in text], dtype=np.int64)
        n_val = int(len(data) * val_frac)
        self.train_data = torch.from_numpy(data[:-n_val])
        self.val_data = torch.from_numpy(data[-n_val:])

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def get_batch(self, split, batch_size, device):
        data = self.train_data if split == "train" else self.val_data
        ix = torch.randint(len(data) - self.block_size - 1, (batch_size,))
        x = torch.stack([data[i : i + self.block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + 1 + self.block_size] for i in ix])
        if device.type == "cuda":
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y
