"""Internal controls: Dense Linear, closed-form Ridge fits and COV-PACF.

All controls use zero forecast bias and the same per-window normalization as
HTF, so y - mu = W (x - mu) and every least-squares problem below is posed in
centered window coordinates.
"""
import numpy as np
import torch
import torch.nn as nn

from .model import WindowLinear, window_autocorr


class DenseLinear(WindowLinear):
    """Unconstrained H x L map with HL trainable weights."""

    def __init__(self, L, H, W_init=None, bias=False, normalize=True):
        super().__init__(L, H, bias, normalize)
        if W_init is None:
            W_init = (torch.rand(H, L) * 2 - 1) * L ** -0.5
        self.W = nn.Parameter(W_init.clone())

    def weight(self):
        return self.W


class FixedLinear(WindowLinear):
    """Frozen H x L map, used to evaluate closed-form solutions."""

    def __init__(self, W, normalize=True):
        H, L = W.shape
        super().__init__(L, H, bias=False, normalize=normalize)
        self.register_buffer("W", W.float())

    def weight(self):
        return self.W


@torch.no_grad()
def normal_equations(ds, split="train", batch=None):
    """Sxx = sum xc xc^T (L x L) and Sxy = sum xc yc^T (L x H), float64,
    with xc = x - mu and yc = y - mu for the window mean mu."""
    L, H = ds.L, ds.H
    C = ds.n_channels
    batch = batch or (512 if C <= 32 else (128 if C <= 128 else 32))
    dev = ds.series.device
    Sxx = torch.zeros(L, L, dtype=torch.float64, device=dev)
    Sxy = torch.zeros(L, H, dtype=torch.float64, device=dev)
    idx = ds.starts[split]
    for s in range(0, idx.numel(), batch):
        x, y = ds.batch(idx[s:s + batch])
        mu = x.mean(dim=-1, keepdim=True)
        xc = (x - mu).reshape(-1, L).double()
        yc = (y - mu).reshape(-1, H).double()
        Sxx += xc.T @ xc
        Sxy += xc.T @ yc
    return Sxx, Sxy


def ridge(Sxx, Sxy, ridge_scale=1e-4):
    """Zero-bias Ridge solution W (H x L), lambda = ridge_scale * tr(Sxx) / L."""
    L = Sxx.shape[0]
    lam = ridge_scale * torch.trace(Sxx).item() / L
    eye = torch.eye(L, dtype=Sxx.dtype, device=Sxx.device)
    return torch.linalg.solve(Sxx + lam * eye, Sxy).T.contiguous(), lam


def ridge_projected(W, Sxx, r):
    """Best rank-r approximation of the fitted values W X (reduced-rank
    regression with identity weight): W_r = U_r U_r^T W, where U_r holds the
    top-r eigenvectors of W Sxx W^T."""
    _, U = torch.linalg.eigh(W @ Sxx @ W.T)
    Ur = U[:, -r:]
    return Ur @ (Ur.T @ W)


def hankel_closed_form(Sxx, Sxy, L, H, ridge_scale=1e-4):
    """Least-squares optimum of the Hankel-only map W = Psi_L (Pi_L = I).

    W is linear in psi, so the training objective is convex. Row h of W is
    J psi[h:h+L] with J the reversal, which gives normal equations G psi = c
    assembled from shifted copies of J Sxx J and J Sxy.
    """
    m = H + L - 1
    JSJ = Sxx.flip(0).flip(1)
    JSy = Sxy.flip(0)
    G = torch.zeros(m, m, dtype=Sxx.dtype, device=Sxx.device)
    c = torch.zeros(m, dtype=Sxx.dtype, device=Sxx.device)
    for h in range(H):
        G[h:h + L, h:h + L] += JSJ
        c[h:h + L] += JSy[:, h]
    lam = ridge_scale * torch.trace(G).item() / m
    eye = torch.eye(m, dtype=G.dtype, device=G.device)
    return torch.linalg.solve(G + lam * eye, c).float(), lam


# COV-PACF: the covariance predictor W = R_yx R_xx^{-1} of Eq. (2), with the
# autocorrelation sequence parameterized by partial autocorrelations.

def kappa_to_rho(kappa):
    """Inverse Durbin-Levinson recursion: reflection coefficients in (-1, 1)
    to a positive-definite autocorrelation sequence rho_1..rho_m."""
    single = kappa.dim() == 1
    k = kappa.unsqueeze(0) if single else kappa
    C, m = k.shape
    rho = torch.zeros(C, m, device=k.device, dtype=k.dtype)
    phi = torch.zeros(C, m, device=k.device, dtype=k.dtype)
    for j in range(1, m + 1):
        kj = k[:, j - 1]
        if j == 1:
            r = kj
        else:
            pr, rp = phi[:, :j - 1], rho[:, :j - 1]
            r = kj * (1 - (pr * rp).sum(1)) + (pr * rp.flip(1)).sum(1)
        rho = torch.cat([rho[:, :j - 1], r.unsqueeze(1), rho[:, j:]], dim=1)
        if j == 1:
            phi = torch.cat([kj.unsqueeze(1), phi[:, 1:]], dim=1)
        else:
            old = phi[:, :j - 1]
            phi = torch.cat([old - kj.unsqueeze(1) * old.flip(1), kj.unsqueeze(1),
                             phi[:, j:]], dim=1)
    return rho[0] if single else rho


def rho_to_kappa(rho):
    """Forward Durbin-Levinson recursion (numpy), used for initialization."""
    r = np.asarray(rho, dtype=float)
    m = r.size
    kappa = np.zeros(m)
    phi = np.zeros(m)
    for j in range(1, m + 1):
        if j == 1:
            kj = r[0]
        else:
            num = r[j - 1] - float(phi[:j - 1] @ r[j - 2::-1][:j - 1])
            den = 1.0 - float(phi[:j - 1] @ r[:j - 1])
            kj = num / den if abs(den) > 1e-12 else 0.0
        kappa[j - 1] = kj
        if j > 1:
            old = phi[:j - 1].copy()
            phi[:j - 1] = old - kj * old[::-1]
        phi[j - 1] = kj
    return kappa


class COVPACF(WindowLinear):
    """W = R_yx R_xx^{-1} from rho = DL^{-1}(kappa_max tanh(theta)).

    theta has H+L-1 entries; R_xx = Toeplitz(1, rho_1..rho_{L-1}) and
    (R_yx)_{hk} = rho_{h+k-1} as in Eq. (2).
    """

    KAPPA_MAX = 0.999

    def __init__(self, L, H, theta_init=None, jitter=1e-8, bias=False, normalize=True):
        super().__init__(L, H, bias, normalize)
        self.jitter = jitter
        i = torch.arange(L)
        self.register_buffer("xx_idx", (i[:, None] - i[None, :]).abs())
        self.register_buffer("yx_idx", (L + torch.arange(H)[:, None] - i[None, :]).abs())
        if theta_init is None:
            theta_init = torch.zeros(H + L - 1)
        self.theta = nn.Parameter(theta_init.clone().float())

    def rho_full(self):
        th = self.theta.double()
        # The recursion is O(m) sequential steps on small tensors; it is faster on CPU.
        if th.is_cuda:
            rho = kappa_to_rho(self.KAPPA_MAX * torch.tanh(th.cpu())).to(th.device)
        else:
            rho = kappa_to_rho(self.KAPPA_MAX * torch.tanh(th))
        return torch.cat([rho.new_ones(1), rho])

    def weight(self):
        r = self.rho_full().unsqueeze(0)
        eye = torch.eye(self.L, device=r.device, dtype=r.dtype)
        R_xx = r[:, self.xx_idx] + self.jitter * eye
        R_yx = r[:, self.yx_idx].transpose(-1, -2)
        try:
            W = torch.linalg.solve(R_xx, R_yx)
        except RuntimeError:
            W = torch.linalg.solve(R_xx + 1e-4 * eye, R_yx)
        return W.transpose(-1, -2)[0].to(self.theta.dtype)


def covpacf_init(ds, L, H):
    """theta from the sample autocorrelation of normalized windows.

    Lags beyond L-1 cannot be estimated from a length-L window and start at
    zero partial autocorrelation.
    """
    m = H + L - 1
    r = window_autocorr(ds, min(m, L - 1))
    rho = np.zeros(m)
    rho[:r.size - 1] = r[1:]
    kappa = np.clip(rho_to_kappa(rho), -0.999, 0.999)
    k = np.clip(kappa / COVPACF.KAPPA_MAX, -0.999999, 0.999999)
    return torch.tensor(np.arctanh(k), dtype=torch.float32)
