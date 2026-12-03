"""SparseTSF (Lin et al., ICML 2024): period-wise aggregation and one linear
map shared across phases. When L or H is not a multiple of the period, the
input is left-padded with its first value and the output is cropped."""
import math

import torch
import torch.nn as nn

from .base import BaselineBase

PERIOD = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 96, "ETTm2": 96,
          "weather": 144, "electricity": 24, "traffic": 24}


class SparseTSF(BaselineBase):
    def __init__(self, L, H, period):
        super().__init__(L, H)
        self.w = period
        self.L_pad = math.ceil(L / period) * period
        self.H_pad = math.ceil(H / period) * period
        self.seg_x = self.L_pad // period
        self.seg_y = self.H_pad // period
        self.conv1d = nn.Conv1d(1, 1, kernel_size=1 + 2 * (period // 2), stride=1,
                                padding=period // 2, padding_mode="zeros", bias=False)
        self.linear = nn.Linear(self.seg_x, self.seg_y, bias=False)

    def core(self, xn):
        B, C, L = xn.shape
        x = xn
        if self.L_pad > L:
            x = torch.cat([x[..., :1].repeat(1, 1, self.L_pad - L), x], dim=-1)
        x = self.conv1d(x.reshape(-1, 1, self.L_pad)).reshape(B, C, self.L_pad) + x
        x = x.reshape(-1, self.seg_x, self.w).permute(0, 2, 1)
        y = self.linear(x).permute(0, 2, 1).reshape(B, C, self.H_pad)
        return y[..., :self.H]
