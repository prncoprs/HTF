"""Stationary AR(1) and AR(4) check against the Wiener-Hopf optimum W* = R_yx R_xx^{-1}.

Zero-mean data, no window normalization and zero bias for every model (window
de-meaning would constrain W 1 = 1 and exclude W*). Population rows use exact
autocovariances: the best Hankel-only map (least squares over psi) and HTF with
the true impulse response, which equals W* for an AR(p) with p < L. Test rows
train Dense Linear, HTF and Hankel-only on a simulated series with the main
protocol and report the excess test MSE over W*.

  python scripts/run_synthetic_ar.py
  python scripts/run_synthetic_ar.py --n-train 4000 --n-val 1000 --n-test 1000 --epochs 2
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from utils import append_row, get_device, get_logger

from data import from_array
from htf import HTF, DenseLinear, FixedLinear, HankelOnly, evaluate, hankel_closed_form, \
    htf_weight, set_seed, train, yule_walker_psi
from htf.model import ar_to_impulse

COLS = ["process", "kind", "model", "mse", "excess_pct", "off_support", "params", "note"]


def ar_from_poles(poles):
    return -np.real(np.poly(poles))[1:]


PROCESSES = {
    "AR(1)": np.array([0.9]),
    "AR(4)": ar_from_poles([0.95 * np.exp(2j * np.pi / 24), 0.95 * np.exp(-2j * np.pi / 24),
                            0.8 * np.exp(2j * np.pi / 7), 0.8 * np.exp(-2j * np.pi / 7)]),
}


def autocov(a, nlag, n_psi=20000):
    psi = np.concatenate([[1.0], ar_to_impulse(a, n_psi)])
    return np.array([psi[:n_psi + 1 - k] @ psi[k:] for k in range(nlag + 1)])


def moments(g, L, H):
    """R_xx (L x L) and R_xy (L x H) for chronological windows."""
    n = np.arange(L)
    return g[np.abs(n[:, None] - n[None, :])], g[L + np.arange(H)[None, :] - n[:, None]]


def risk(W, Rxx, Rxy, g):
    """Mean per-step population MSE of y = W x."""
    H = W.shape[0]
    return (g[0] * H - 2 * np.trace(W @ Rxy) + np.trace(W @ Rxx @ W.T)) / H


def off_support(W, p):
    """Share of ||W||_F^2 on lags older than p; zero for W* of an AR(p)."""
    return float((W[:, :W.shape[1] - p] ** 2).sum() / (W ** 2).sum())


def simulate(a, n, seed, burn=5000):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for t in range(n + burn):
        x[t] = e[t] + sum(a[k] * x[t - 1 - k] for k in range(a.size) if t - 1 - k >= 0)
    return x[burn:]


@torch.no_grad()
def raw_moments(ds):
    L, H = ds.L, ds.H
    dev = ds.series.device
    Sxx = torch.zeros(L, L, dtype=torch.float64, device=dev)
    Sxy = torch.zeros(L, H, dtype=torch.float64, device=dev)
    idx = ds.starts["train"]
    for s in range(0, idx.numel(), 2048):
        x, y = ds.batch(idx[s:s + 2048])
        x, y = x.reshape(-1, L).double(), y.reshape(-1, H).double()
        Sxx += x.T @ x
        Sxy += x.T @ y
    return Sxx, Sxy


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--L", type=int, default=336)
    ap.add_argument("--H", type=int, default=96)
    ap.add_argument("--n-train", type=int, default=40000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--n-test", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--processes", nargs="+", default=list(PROCESSES), choices=list(PROCESSES))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    L, H = args.L, args.H
    out_csv = Path(args.out_dir) / "synthetic_ar.csv"
    log = get_logger("synthetic_ar", args.out_dir)
    dev = get_device(args.device)
    hidx = np.arange(H)[:, None] + np.arange(L)[None, :]
    for pname in args.processes:
        a = PROCESSES[pname]
        p = a.size
        g = autocov(a, L + H)
        Rxx, Rxy = moments(g, L, H)
        W_star = np.linalg.solve(Rxx, Rxy).T
        r_star = risk(W_star, Rxx, Rxy, g)
        psi_h, _ = hankel_closed_form(torch.tensor(Rxx), torch.tensor(Rxy), L, H, ridge_scale=0.0)
        W_hank = psi_h.double().numpy()[hidx][:, ::-1]
        W_true = htf_weight(torch.tensor(ar_to_impulse(a, H + L - 1)), L, H).numpy()
        for model, W, k in [("W* (Wiener-Hopf)", W_star, H * L),
                            ("HTF, true psi", W_true, H + L - 1),
                            ("Hankel-only, optimal psi", W_hank, H + L - 1)]:
            r = risk(W, Rxx, Rxy, g)
            append_row(out_csv, dict(process=pname, kind="population", model=model,
                                     mse=round(r, 8), excess_pct=round(100 * (r / r_star - 1), 4),
                                     off_support=round(off_support(W, p), 4), params=k,
                                     note=(f"max abs(W - W*) = {np.abs(W - W_star).max():.1e}"
                                           if model.startswith("HTF") else "")), COLS)
            log.info(f"{pname} population {model:<26} excess {100 * (r / r_star - 1):+.3f}%")

        n = args.n_train + args.n_val + args.n_test
        ds = from_array(simulate(a, n, seed=0), L, H, args.n_train, args.n_val, dev)
        Sxx, Sxy = raw_moments(ds)
        W_ls = torch.linalg.solve(Sxx, Sxy).T
        psi_cf, _ = hankel_closed_form(Sxx, Sxy, L, H, ridge_scale=0.0)
        psi_yw = torch.tensor(yule_walker_psi(ds, L, H), dtype=torch.float32)
        psi_rand = (torch.rand(H + L - 1, generator=torch.Generator().manual_seed(0)) * 2 - 1) \
            * L ** -0.5
        results = [("W* (Wiener-Hopf)", FixedLinear(torch.tensor(W_star), normalize=False), "",
                    H * L),
                   ("Dense Linear, least squares", FixedLinear(W_ls, normalize=False), "", H * L),
                   ("Hankel-only, least squares", HankelOnly(L, H, psi_cf, normalize=False), "",
                    H + L - 1)]
        trained = [("Dense Linear", lambda: DenseLinear(L, H, normalize=False), 5e-4),
                   ("HTF", lambda: HTF(L, H, psi_init=psi_yw, normalize=False), 1e-3)]
        trained += [(f"Hankel-only [{ini}, lr={lr:g}]",
                     lambda ini=ini: HankelOnly(L, H, psi_yw if ini == "yw" else psi_rand,
                                                normalize=False), lr)
                    for ini in ["yw", "rand"] for lr in [1e-3, 5e-4]]
        hankel_runs = []
        for model_name, make, lr in trained:
            set_seed(0)
            m = make().to(dev)
            train(m, ds, lr=lr, batch=256, epochs=args.epochs, patience=10, seed=0)
            if model_name.startswith("Hankel-only ["):
                hankel_runs.append((evaluate(m, ds, "val")[0], model_name, m))
            else:
                results.append((model_name, m, "", m.n_params()))
        val, chosen, m = min(hankel_runs, key=lambda t: t[0])
        results.append(("Hankel-only, trained", m, f"validation-selected: {chosen}", m.n_params()))
        ref = evaluate(results[0][1].to(dev), ds, "test")[0]
        for model_name, m, note, k in results:
            m.to(dev)
            mse = evaluate(m, ds, "test")[0]
            W = m.weight().detach().cpu().double().numpy()
            append_row(out_csv, dict(process=pname, kind="test", model=model_name,
                                     mse=round(mse, 8), excess_pct=round(100 * (mse / ref - 1), 4),
                                     off_support=round(off_support(W, p), 4),
                                     params=k, note=note), COLS)
            log.info(f"{pname} test {model_name:<28} excess {100 * (mse / ref - 1):+.3f}%")


if __name__ == "__main__":
    main()
