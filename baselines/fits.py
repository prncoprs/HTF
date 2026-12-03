"""FITS (Xu et al., ICLR 2024): low-pass rFFT, complex linear frequency
interpolation, inverse FFT; the last H samples form the forecast."""
import torch
import torch.nn as nn

from .base import BaselineBase

# cut_freq = int(L // base_T + 1) * H_order + 10, with H_order selected on validation
BASE_T = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 96, "ETTm2": 96,
          "weather": 144, "electricity": 24, "traffic": 24}
H_ORDERS = {"ETTh1": [2, 3, 4, 5, 6], "ETTh2": [2, 3, 4, 5, 6],
            "ETTm1": [6, 8, 10, 12, 14], "ETTm2": [6, 8, 10, 12, 14],
            "weather": [5, 8, 10, 12], "electricity": [4, 6, 8, 10],
            "traffic": [5, 8, 10]}


def cut_freq(dataset, L, h_order):
    return int(L // BASE_T[dataset] + 1) * h_order + 10


class FITS(BaselineBase):
    def __init__(self, L, H, cut):
        super().__init__(L, H)
        self.cut = min(int(cut), L // 2 + 1)
        self.ratio = (L + H) / L
        self.out_freq = int(self.cut * self.ratio)
        self.up = nn.Linear(self.cut, self.out_freq).to(torch.cfloat)

    def core(self, xn):
        B, C, L = xn.shape
        up = self.up(torch.fft.rfft(xn, dim=-1)[..., :self.cut])
        full = torch.zeros(B, C, (L + self.H) // 2 + 1, dtype=up.dtype, device=up.device)
        n = min(up.shape[-1], full.shape[-1])
        full[..., :n] = up[..., :n]
        y = torch.fft.irfft(full, n=L + self.H, dim=-1) * self.ratio
        return y[..., -self.H:]

    def n_weights(self):
        return 2 * self.cut * self.out_freq

    def n_params(self):
        return 2 * self.cut * self.out_freq + 2 * self.out_freq
