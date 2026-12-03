"""Hankel-Toeplitz Forecaster (HTF) and its structured inference path.

Inputs are windows of shape (B, C, L) in chronological order (x[..., -1] is
the most recent value); outputs have shape (B, C, H). The impulse response is
stored as psi = (psi_1, ..., psi_{H+L-1}), with psi_0 = pi_0 = 1.
"""
import numpy as np
import torch
import torch.nn as nn

EPS = 1e-5


def window_norm(x):
    """Symmetric per-window normalization without affine parameters."""
    mu = x.mean(dim=-1, keepdim=True)
    sd = x.std(dim=-1, keepdim=True, unbiased=False) + EPS
    return (x - mu) / sd, mu, sd


def window_denorm(y, mu, sd):
    return y * sd + mu


class WindowLinear(nn.Module):
    """y = W x on normalized windows, mapped back to the data scale.

    With zero bias the window scale cancels, so y = W (x - mu 1_L) + mu 1_H,
    Eq. (9). Subclasses implement weight(), returning (H, L) or (C, H, L).
    """

    def __init__(self, L, H, bias=False, normalize=True):
        super().__init__()
        self.L, self.H = L, H
        self.normalize = normalize
        self.b = nn.Parameter(torch.zeros(H)) if bias else None

    def weight(self):
        raise NotImplementedError

    def forward(self, x):
        if self.normalize:
            x, mu, sd = window_norm(x)
        W = self.weight()
        if W.dim() == 2:
            y = torch.einsum("bcl,hl->bch", x, W)
        else:
            y = torch.einsum("bcl,chl->bch", x, W)
        if self.b is not None:
            y = y + self.b
        return window_denorm(y, mu, sd) if self.normalize else y

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def psi_to_pi(psi, n_pi):
    """Eq. (7): pi_n = -sum_{m=1}^{n} psi_m pi_{n-m} for n = 1..n_pi.

    Solved as the unit lower-triangular Toeplitz system A(psi) p = e_1, so the
    map is differentiable in psi.
    """
    dev, dt = psi.device, psi.dtype
    m = min(n_pi, psi.numel())
    col = torch.cat([torch.ones(1, device=dev, dtype=dt), psi[:m]])
    if col.numel() < n_pi + 1:
        col = torch.cat([col, torch.zeros(n_pi + 1 - col.numel(), device=dev, dtype=dt)])
    i = torch.arange(n_pi + 1, device=dev)
    A = col[(i[:, None] - i[None, :]).clamp(min=0)] * (i[:, None] >= i[None, :]).to(dt)
    e1 = torch.zeros(n_pi + 1, 1, device=dev, dtype=dt)
    e1[0, 0] = 1.0
    return torch.linalg.solve_triangular(A, e1, upper=False)[1:, 0]


class HTF(WindowLinear):
    """W = Psi_L Pi_L, Eq. (8), with H+L-1 trainable coefficients.

    Pi_L is derived from the prefix psi_1..psi_{L-1} through Eq. (7). Columns
    of Psi are reversed because inputs are chronological rather than
    most-recent-first.
    """

    def __init__(self, L, H, psi_init=None, bias=False, normalize=True):
        super().__init__(L, H, bias, normalize)
        i = torch.arange(L)
        self.register_buffer("t_idx", (i[:, None] - i[None, :]).clamp(min=0))
        self.register_buffer("t_mask", (i[:, None] >= i[None, :]).float())
        self.register_buffer("h_idx", torch.arange(H)[:, None] + i[None, :])
        if psi_init is None:
            psi_init = torch.randn(H + L - 1) * 1e-2
        self.psi = nn.Parameter(psi_init.clone().float())

    def pi(self):
        return psi_to_pi(self.psi, self.L - 1)

    def weight(self):
        pi_full = torch.cat([torch.ones(1, device=self.psi.device, dtype=self.psi.dtype),
                             self.pi()])
        Pi = pi_full[self.t_idx] * self.t_mask
        Psi = self.psi[self.h_idx]
        return Psi.flip(-1) @ Pi


class HankelOnly(WindowLinear):
    """Ablation with Pi_L = I: W = Psi_L, same H+L-1 coefficients as HTF."""

    def __init__(self, L, H, psi_init, bias=False, normalize=True):
        super().__init__(L, H, bias, normalize)
        i = torch.arange(L)
        self.register_buffer("h_idx", torch.arange(H)[:, None] + i[None, :])
        self.psi = nn.Parameter(psi_init.clone().float())

    def weight(self):
        return self.psi[self.h_idx].flip(-1)


# Yule-Walker initialization

def window_autocorr(ds, p, max_windows=4000):
    """Biased autocorrelation (lags 0..p) of normalized training windows.

    The biased estimator divides every lag by L and is positive semidefinite,
    as required by the Levinson-Durbin recursion.
    """
    idx = ds.starts["train"]
    idx = idx[::max(1, idx.numel() // max_windows)]
    L = ds.L
    if p > L - 1:
        raise ValueError(f"p={p} exceeds the window length {L}")
    acc = torch.zeros(p + 1, dtype=torch.float64, device=ds.series.device)
    n = 0
    with torch.no_grad():
        for s in range(0, idx.numel(), 64):
            x, _ = ds.batch(idx[s:s + 64])
            z = window_norm(x)[0].reshape(-1, L).double()
            F = torch.fft.rfft(z, n=2 * L, dim=-1)
            r = torch.fft.irfft(F * F.conj(), n=2 * L, dim=-1)[:, :p + 1]
            acc += (r / float(L)).sum(0)
            n += z.shape[0]
    r = (acc / n).cpu().numpy()
    return r / r[0]


def levinson(r, p):
    """AR(p) coefficients a with x_t = sum_k a_k x_{t-k} + e_t."""
    a = np.zeros(p + 1)
    e = r[0]
    for k in range(1, p + 1):
        acc = r[k] - sum(a[j] * r[k - j] for j in range(1, k))
        kappa = acc / e if e > 1e-12 else 0.0
        a_new = a.copy()
        a_new[k] = kappa
        for j in range(1, k):
            a_new[j] = a[j] - kappa * a[k - j]
        a = a_new
        e *= 1 - kappa ** 2
        if e <= 1e-12:
            break
    return a[1:]


def series_inverse(c, n):
    """Coefficients 1..n of 1 / (1 + sum_k c_k z^k)."""
    c = np.concatenate([[1.0], np.asarray(c, dtype=float)])
    out = np.zeros(n + 1)
    out[0] = 1.0
    for k in range(1, n + 1):
        out[k] = -sum(c[m] * out[k - m] for m in range(1, min(k, c.size - 1) + 1))
    return out[1:]


def ar_to_impulse(a, n_psi):
    """Impulse response psi_1..psi_n of the AR model with coefficients a."""
    return series_inverse(-np.asarray(a, dtype=float), n_psi)


def yule_walker_psi(ds, L, H, p=None):
    """Impulse response of the Yule-Walker AR(L-1) fit, used to initialize psi."""
    p = p or (L - 1)
    a = levinson(window_autocorr(ds, p), p)
    return ar_to_impulse(a, H + L - 1)


# Structured inference

def next_fast_len(n):
    """Smallest 2^a 3^b 5^c >= n."""
    best = 1 << (n - 1).bit_length()
    a = 1
    while a < 2 * n:
        b = a
        while b < 2 * n:
            c = b
            while c < n:
                c *= 5
            best = min(best, c)
            b *= 3
        a *= 2
    return best


def inverse_filter(psi, L):
    """(pi_0, ..., pi_{L-1}) in float64 for psi of shape (m,) or (C, m)."""
    single = psi.dim() == 1
    p = (psi.unsqueeze(0) if single else psi).double()
    C = p.shape[0]
    if C <= 64:
        pis = torch.stack([psi_to_pi(row, L - 1) for row in p]) if L > 1 \
            else p.new_zeros(C, 0)
    else:
        pi = p.new_zeros(C, L)
        pi[:, 0] = 1.0
        for n in range(1, L):
            pi[:, n] = -(p[:, :n] * pi[:, :n].flip(-1)).sum(-1)
        pis = pi[:, 1:]
    full = torch.cat([p.new_ones(C, 1), pis], dim=1)
    return full[0] if single else full


def htf_weight(psi, L, H):
    """Dense W = Psi_L Pi_L in chronological coordinates (float64)."""
    pi = inverse_filter(psi, L)
    i = torch.arange(L, device=psi.device)
    h = torch.arange(H, device=psi.device)
    Pi = pi[..., (i[:, None] - i[None, :]).clamp(min=0)] * (i[:, None] >= i[None, :]).double()
    Psi = psi.double()[..., h[:, None] + i[None, :]].flip(-1)
    return Psi @ Pi


class HTFFFT(nn.Module):
    """Zero-bias HTF forward without forming the H x L matrix.

    With u = x - mean(x) in chronological order:
      z = (u * pi)[0:L]                      inverse-filtered window, Pi_L u in time order
      y_h = (z * a)[L-1+h], h = 1..H,  a = (0, psi_1, ..., psi_{H+L-1}).
    One FFT length N >= max(2L-1, L+H) avoids circular aliasing in both
    products. The two spectra are computed once; each forward costs two rfft
    and two irfft of length N.
    psi: (H+L-1,) shared across channels or (C, H+L-1) per channel.
    """

    def __init__(self, psi, L, H, dtype=torch.float32):
        super().__init__()
        self.L, self.H = L, H
        self.N = next_fast_len(max(2 * L - 1, L + H))
        psi = psi.detach()
        pi = inverse_filter(psi, L)
        a = torch.cat([torch.zeros_like(psi[..., :1]), psi], dim=-1).double()
        cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.register_buffer("PI_FFT", torch.fft.rfft(pi, n=self.N).to(cdt))
        self.register_buffer("PSI_FFT", torch.fft.rfft(a, n=self.N).to(cdt))

    def forward(self, x):
        mu = x.mean(dim=-1, keepdim=True)
        U = torch.fft.rfft(x - mu, n=self.N)
        z = torch.fft.irfft(U * self.PI_FFT, n=self.N)[..., :self.L]
        Z = torch.fft.rfft(z, n=self.N)
        y = torch.fft.irfft(Z * self.PSI_FFT, n=self.N)[..., self.L:self.L + self.H]
        return y + mu


class CachedLinear(nn.Module):
    """Frozen y = W (x - mu) + mu with W of shape (H, L) or (C, H, L)."""

    def __init__(self, W):
        super().__init__()
        self.register_buffer("W", W.detach().contiguous())

    def forward(self, x):
        mu = x.mean(dim=-1, keepdim=True)
        xc = x - mu
        if self.W.dim() == 2:
            y = xc @ self.W.T
        else:
            y = torch.bmm(self.W, xc.permute(1, 2, 0)).permute(2, 0, 1)
        return y + mu
