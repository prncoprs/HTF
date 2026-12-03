"""TimeBase (Huang et al., ICML 2025): segment-level basis extraction.

TimeBase is the version used in the main tables: segment length equal to the
dataset period, 6 bases shared across channels, per-window normalization, no
orthogonality loss, left padding with the first value.

TimeBaseOfficial follows the official repository (hqh0728/TimeBase @ 369b330f):
per-phase period normalization, optional per-channel layers, orthogonality
penalty on the basis coefficients, end padding. Per-setting hyperparameters
from the official scripts are in timebase_official.json.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

from .base import BaselineBase

PERIOD = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 96, "ETTm2": 96,
          "weather": 144, "electricity": 24, "traffic": 24}
BASIS = 6


def official_hparams(dataset, H):
    table = json.loads((Path(__file__).with_name("timebase_official.json")).read_text())
    return table[f"{dataset}_{H}"]


class TimeBase(BaselineBase):
    def __init__(self, L, H, period, basis_num=BASIS):
        super().__init__(L, H)
        self.w = period
        self.basis_num = basis_num
        self.L_pad = math.ceil(L / period) * period
        self.H_pad = math.ceil(H / period) * period
        self.seg_x = self.L_pad // period
        self.seg_y = self.H_pad // period
        self.ts2basis = nn.Linear(self.seg_x, basis_num)
        self.basis2ts = nn.Linear(basis_num, self.seg_y)

    def core(self, xn):
        B, C, L = xn.shape
        x = xn
        if self.L_pad > L:
            x = torch.cat([x[..., :1].repeat(1, 1, self.L_pad - L), x], dim=-1)
        x = x.reshape(B, C, self.seg_x, self.w).permute(0, 1, 3, 2).reshape(-1, self.w, self.seg_x)
        y = self.basis2ts(self.ts2basis(x))
        y = y.reshape(B, C, self.w, self.seg_y).permute(0, 1, 3, 2).reshape(B, C, -1)
        return y[..., :self.H]


class TimeBaseOfficial(BaselineBase):
    def __init__(self, L, H, C, period, basis_num, individual=False):
        super().__init__(L, H, normalize=False)
        self.C, self.p, self.basis_num = C, period, basis_num
        self.individual = individual
        self.seg_x = L // period
        self.seg_y = H // period
        self.pad = 0
        if L > self.seg_x * period:
            self.pad = (self.seg_x + 1) * period - L
            self.seg_x += 1
        if H > self.seg_y * period:
            self.seg_y += 1
        n = C if individual else 1
        bx, bb = 1.0 / math.sqrt(self.seg_x), 1.0 / math.sqrt(basis_num)
        self.W1 = nn.Parameter(torch.empty(n, basis_num, self.seg_x).uniform_(-bx, bx))
        self.b1 = nn.Parameter(torch.empty(n, basis_num).uniform_(-bx, bx))
        self.W2 = nn.Parameter(torch.empty(n, self.seg_y, basis_num).uniform_(-bb, bb))
        self.b2 = nn.Parameter(torch.empty(n, self.seg_y).uniform_(-bb, bb))
        self.last_ortho = None

    def core(self, x):
        B, C, L = x.shape
        if self.pad > 0:
            ps = (self.seg_x - 1) * self.p
            x = torch.cat([x, x[..., ps - self.pad:ps]], dim=-1)
        x = x.reshape(B, C, self.seg_x, self.p).permute(0, 1, 3, 2)
        mean = x.mean(dim=-1, keepdim=True)
        x = x - mean
        if self.individual:
            basis = torch.einsum("bcpn,ckn->bcpk", x, self.W1) + self.b1[None, :, None, :]
            y = torch.einsum("bcpk,csk->bcps", basis, self.W2) + self.b2[None, :, None, :]
        else:
            basis = x @ self.W1[0].T + self.b1[0]
            y = basis @ self.W2[0].T + self.b2[0]
        g = basis.reshape(-1, self.p, self.basis_num)
        gram = g.transpose(-2, -1) @ g
        off = gram - torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
        self.last_ortho = torch.norm(off, dim=(-2, -1)).mean()
        y = (y + mean).permute(0, 1, 3, 2).reshape(B, C, -1)
        return y[..., :self.H]

    def n_weights(self):
        return self.W1.numel() + self.W2.numel()
