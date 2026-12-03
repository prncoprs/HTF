"""Check that HTFFFT reproduces the HTF forward pass.

Compares HTF (dense W = Psi_L Pi_L inside the per-window normalization) with
HTFFFT on random inputs, for synthetic stable impulse responses and, if
available, for trained coefficients (results/htf_psi.npz or --psi-file).
A case passes if the float64 outputs agree to 1e-10 and the float32 outputs
satisfy torch.allclose(atol=1e-5, rtol=1e-4).

  python scripts/check_fft.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from utils import ROOT, get_device

from htf import HTF, HTFFFT
from htf.model import ar_to_impulse

SIZES = [(4, 3), (5, 1), (16, 64), (96, 24), (100, 500), (336, 96), (336, 336),
         (720, 720), (2048, 2048)]


def stable_psi(n, seed):
    """Impulse response of a random stable AR(4), so that (1, psi) is minimum phase."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(0.5, 0.95, 2)
    w = rng.uniform(0.05, np.pi - 0.05, 2)
    poles = np.concatenate([r * np.exp(1j * w), r * np.exp(-1j * w)])
    a = -np.real(np.poly(poles))[1:]
    return torch.tensor(ar_to_impulse(a, n), dtype=torch.float64)


@torch.no_grad()
def compare(psi, L, H, dev, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(8, 7, L, generator=g, dtype=torch.float64) * 3 + 5).to(dev, dtype)
    ref = HTF(L, H, psi_init=psi).to(dev, dtype)
    ref.psi.data = psi.to(dev, dtype)
    y_ref = ref(x)
    y_fft = HTFFFT(psi.to(dev), L, H, dtype=dtype).to(dev)(x)
    err = (y_ref - y_fft).abs().max().item()
    return err, torch.allclose(y_fft, y_ref, atol=1e-5, rtol=1e-4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--psi-file", default=str(ROOT / "results" / "htf_psi.npz"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-csv", default=None, help="optionally write per-case errors")
    args = ap.parse_args()
    dev = get_device(args.device)

    cases = [(f"synthetic L={L} H={H}", stable_psi(H + L - 1, i), L, H)
             for i, (L, H) in enumerate(SIZES)]
    if Path(args.psi_file).exists():
        for key, psi in np.load(args.psi_file).items():
            L, H = (int(t[1:]) for t in key.split("_")[1:3])
            cases.append((f"trained {key}", torch.tensor(psi, dtype=torch.float64), L, H))

    worst32 = worst64 = worst_trained = 0.0
    ok = True
    rows = []
    for name, psi, L, H in cases:
        e32, ok32 = compare(psi.float(), L, H, dev, torch.float32)
        e64, ok64 = compare(psi, L, H, dev, torch.float64)
        worst32, worst64 = max(worst32, e32), max(worst64, e64)
        if name.startswith("trained"):
            worst_trained = max(worst_trained, e32)
        rows.append(dict(case=name, L=L, H=H, max_abs_diff_float32=f"{e32:.3e}",
                         max_abs_diff_float64=f"{e64:.3e}", passed=ok32 and e64 < 1e-10))
        passed = ok32 and e64 < 1e-10
        ok &= passed
        print(f"{name:<32} max|diff| float32 {e32:.2e}  float64 {e64:.2e}"
              f"  {'ok' if passed else 'FAILED'}")
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(cases)} cases: worst float64 {worst64:.2e}, worst float32 {worst32:.2e}"
          + (f", worst float32 on trained coefficients {worst_trained:.2e}"
             if worst_trained else ""))
    if not ok:
        raise SystemExit("HTFFFT does not match HTF")
    print("HTFFFT matches HTF in all cases")


if __name__ == "__main__":
    main()
