"""Standard long-term forecasting benchmarks with chronological splits.

ETT datasets use 12/4/4 months for train/validation/test; the other datasets
use 70/10/20%. Validation and test windows start L steps before their split
border, so the first target falls exactly on the border. Channels are
standardized with training statistics.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity", "traffic"]
HORIZONS = [96, 192, 336, 720]
ETT_HOURLY = {"ETTh1", "ETTh2"}
ETT_MINUTE = {"ETTm1", "ETTm2"}


def split_borders(name, n, L):
    """Start (b1) and end (b2) indices of the train/validation/test splits."""
    if name in ETT_HOURLY or name in ETT_MINUTE:
        unit = 30 * 24 * (4 if name in ETT_MINUTE else 1)
        b1 = [0, 12 * unit - L, 16 * unit - L]
        b2 = [12 * unit, 16 * unit, 20 * unit]
    else:
        n_train = int(n * 0.7)
        n_test = int(n * 0.2)
        n_val = n - n_train - n_test
        b1 = [0, n_train - L, n - n_test - L]
        b2 = [n_train, n_train + n_val, n]
    return b1, b2


@dataclass
class Windows:
    name: str
    L: int
    H: int
    series: torch.Tensor
    starts: dict
    n_channels: int

    def batch(self, idx):
        """Window starts (B,) to inputs (B, C, L) and targets (B, C, H)."""
        ar = torch.arange(self.L + self.H, device=self.series.device)
        win = self.series[idx[:, None] + ar[None, :]].permute(0, 2, 1)
        return win[:, :, :self.L].contiguous(), win[:, :, self.L:].contiguous()


def load_dataset(name, L, H, device="cpu", data_dir="datasets"):
    path = Path(data_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see README.md for the dataset files")
    df = pd.read_csv(path)
    arr = df[[c for c in df.columns if c != "date"]].to_numpy(dtype=np.float32)
    b1, b2 = split_borders(name, arr.shape[0], L)
    train = arr[b1[0]:b2[0]]
    mu = train.mean(0, keepdims=True)
    sd = train.std(0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    series = torch.from_numpy((arr - mu) / sd).to(device)
    starts = {}
    for s, split in enumerate(["train", "val", "test"]):
        n_win = b2[s] - b1[s] - L - H + 1
        if n_win <= 0:
            raise ValueError(f"{name}: no {split} windows for L={L}, H={H}")
        starts[split] = torch.arange(b1[s], b1[s] + n_win, device=device)
    return Windows(name, L, H, series, starts, series.shape[1])


def from_array(x, L, H, n_train, n_val, device="cpu", name="synthetic"):
    """Windows over a (T,) or (T, C) array split as [train | val | test]."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    series = torch.from_numpy(x).to(device)
    T = x.shape[0]
    bounds = [(0, n_train), (n_train, n_train + n_val), (n_train + n_val, T)]
    starts = {k: torch.arange(lo, hi - L - H + 1, device=device)
              for k, (lo, hi) in zip(["train", "val", "test"], bounds)}
    return Windows(name, L, H, series, starts, x.shape[1])
