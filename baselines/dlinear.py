"""DLinear (Zeng et al., AAAI 2023): moving-average decomposition and one
linear layer per component, shared across channels."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaselineBase


class DLinear(BaselineBase):
    def __init__(self, L, H, kernel_size=25):
        super().__init__(L, H)
        self.k = kernel_size
        self.lin_seasonal = nn.Linear(L, H)
        self.lin_trend = nn.Linear(L, H)
        with torch.no_grad():
            self.lin_seasonal.weight.fill_(1.0 / L)
            self.lin_trend.weight.fill_(1.0 / L)
            self.lin_seasonal.bias.zero_()
            self.lin_trend.bias.zero_()

    def moving_avg(self, x):
        pad = (self.k - 1) // 2
        xp = torch.cat([x[..., :1].repeat(1, 1, pad), x,
                        x[..., -1:].repeat(1, 1, self.k - 1 - pad)], dim=-1)
        return F.avg_pool1d(xp.reshape(-1, 1, xp.shape[-1]), self.k, stride=1).reshape(x.shape)

    def core(self, xn):
        trend = self.moving_avg(xn)
        return self.lin_seasonal(xn - trend) + self.lin_trend(trend)
