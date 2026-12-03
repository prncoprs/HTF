"""Closed-form controls (Table 2 and the Hankel-only ablation).

From the centered normal equations of the training windows:
  Ridge          zero-bias Ridge solution of the unconstrained H x L map
  Ridge-rank-r   its best rank-r projection (reduced-rank regression), r = 1, 2, 8
  HankelOnly-LS  least-squares optimum of the Hankel-only map W = Psi_L

  python scripts/run_closed_form.py --L 336
  python scripts/run_closed_form.py --L 720 --datasets ETTh1 ETTh2 ETTm1 ETTm2
"""
import argparse
from pathlib import Path

import torch

from utils import append_row, done_keys, get_device, get_logger

from data import DATASETS, HORIZONS, load_dataset
from htf import FixedLinear, HankelOnly, evaluate, hankel_closed_form, normal_equations, \
    ridge, ridge_projected
from htf.train import eval_batch

COLS = ["dataset", "L", "H", "model", "mse", "mae", "val_mse", "params"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--L", type=int, default=336)
    ap.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 8])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out_csv = Path(args.out_dir) / "closed_form.csv"
    log = get_logger("closed_form", args.out_dir)
    dev = get_device(args.device)
    done = done_keys(out_csv, ["dataset", "L", "H"])
    for name in args.datasets:
        for H in args.horizons:
            if (name, str(args.L), str(H)) in done:
                continue
            ds = load_dataset(name, args.L, H, dev, args.data_dir)
            L = ds.L
            Sxx, Sxy = normal_equations(ds)
            W, _ = ridge(Sxx, Sxy)
            fits = [("Ridge", FixedLinear(W), H * L)]
            fits += [(f"Ridge-rank{r}", FixedLinear(ridge_projected(W, Sxx, r)), r * (H + L))
                     for r in args.ranks]
            psi, _ = hankel_closed_form(Sxx, Sxy, L, H)
            fits.append(("HankelOnly-LS", HankelOnly(L, H, psi), H + L - 1))
            bs = eval_batch(ds)
            for model_name, m, k in fits:
                m.to(dev)
                mse, mae = evaluate(m, ds, "test", batch=bs)
                val = evaluate(m, ds, "val", batch=bs)[0]
                append_row(out_csv, dict(dataset=name, L=L, H=H, model=model_name,
                                         mse=round(mse, 6), mae=round(mae, 6),
                                         val_mse=round(val, 6), params=k), COLS)
                log.info(f"{name:<11} L={L} H={H:<3} {model_name:<14} test MSE {mse:.6f}")
            del ds
            if dev.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
