"""DiPE-Linear (Zhao et al., arXiv:2411.17257): static frequential attention,
static temporal attention and independent frequential mapping, with weights
shared through a softmax router over experts. Architecture follows the
official repository (wintertee/dipe-linear @ b26e2501).

normalization:
  "window"   per-window normalization used for every model in the main tables
  "official" the official RevIN (unbiased std, clamp 1e-7, detached stats)
  "none"     raw standardized input (official setting on Weather, Electricity)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaselineBase

EXPERTS = {"ETTh1": 1, "ETTh2": 3, "ETTm1": 1, "ETTm2": 1,
           "weather": 4, "electricity": 4, "traffic": 4}

# Official per-dataset settings (scripts/DiPE.sh, L = 720 there). The official
# repository has no Traffic setting; Traffic uses the Electricity setting.
OFFICIAL = {
    "ETTh1": dict(num_experts=1, alpha=1.0, normalization="official"),
    "ETTh2": dict(num_experts=3, alpha=0.9, normalization="official"),
    "ETTm1": dict(num_experts=1, alpha=1.0, normalization="official"),
    "ETTm2": dict(num_experts=1, alpha=0.9, normalization="official"),
    "weather": dict(num_experts=4, alpha=0.9, normalization="none"),
    "electricity": dict(num_experts=4, alpha=0.3, normalization="none"),
    "traffic": dict(num_experts=4, alpha=0.3, normalization="none"),
}
OFFICIAL_BATCH = {"weather": 128}


class DiPELinear(BaselineBase):
    def __init__(self, L, H, C, num_experts=1, dropout=0.1, alpha=0.0,
                 normalization="window"):
        super().__init__(L, H, normalize=(normalization == "window"))
        E = num_experts
        self.E, self.C = E, C
        self.alpha = float(alpha)
        self.normalization = normalization
        self.temperature = 30.0
        self.freq_w = nn.Parameter(torch.ones(E, L // 2 + 1))
        self.time_w = nn.Parameter(torch.ones(E, L))
        self.pad_len = max(math.floor((L + H - 1) / 100), 1)
        self.time_len = L + H - 1 + 2 * self.pad_len
        self.freq_len = self.time_len // 2 + 1
        w = torch.zeros(E, self.freq_len, dtype=torch.cfloat)
        w[:, 0] = 1
        self.exp_w = nn.Parameter(w)
        self.exp_bias = nn.Parameter(torch.zeros(E, self.freq_len, dtype=torch.cfloat))
        if E > 1:
            self.route = nn.Parameter(torch.randn(E, C))
        self.drop = nn.Dropout(dropout)

    def _mix(self, W):
        if self.E == 1:
            return W[0:1]
        R = torch.softmax(self.route / self.temperature, dim=0)
        return torch.einsum("ec,e...->c...", R.to(W.dtype), W)

    def core(self, xn):
        L = xn.shape[-1]
        x = torch.fft.irfft(torch.fft.rfft(xn, dim=-1) * self._mix(self.freq_w), n=L, dim=-1)
        x = self.drop(x) * self._mix(self.time_w)
        spec = torch.fft.rfft(F.pad(x, [self.pad_len, self.H - 1 + self.pad_len]), dim=-1)
        spec = spec * self._mix(self.exp_w) + self._mix(self.exp_bias)
        y = torch.fft.irfft(spec, n=self.time_len, dim=-1)
        return y[..., -self.H - self.pad_len:-self.pad_len]

    def forward(self, x):
        if self.normalization != "official":
            return super().forward(x)
        mu = x.mean(dim=-1, keepdim=True).detach()
        sd = x.std(dim=-1, keepdim=True).detach().clamp(min=1e-7)
        return self.core((x - mu) / sd) * sd + mu

    def set_epoch(self, epoch):
        """Router temperature annealed linearly from 30 to 1 over 10 epochs."""
        self.temperature = 1.0 if epoch > 10 else 30.0 - 29.0 * epoch / 10

    def official_loss(self, y_hat, y):
        """(1 - alpha) MSE + alpha L1 between orthonormal spectra weighted by
        the detached, mean-normalized static frequency weights."""
        mse = F.mse_loss(y_hat, y)
        if self.alpha == 0.0:
            return mse
        w = self._mix(self.freq_w).detach()
        w = w / w.mean(dim=-1, keepdim=True)
        if w.shape[-1] != self.H // 2 + 1:
            with torch.no_grad():
                w = torch.fft.rfft(torch.fft.irfft(w, n=self.H), dim=-1)
        l1 = F.l1_loss(torch.fft.rfft(y, norm="ortho") * w,
                       torch.fft.rfft(y_hat, norm="ortho") * w)
        return (1 - self.alpha) * mse + self.alpha * l1

    def n_params(self):
        n = self.freq_w.numel() + self.time_w.numel() + 2 * self.exp_w.numel() \
            + 2 * self.exp_bias.numel()
        return n + (self.route.numel() if self.E > 1 else 0)

    def n_weights(self):
        return self.n_params() - 2 * self.exp_bias.numel()
