"""Main benchmark (Tables 1 and 2, Fig. 2).

Trains HTF, Dense Linear, COV-PACF and the compact baselines under the common
protocol: per-window normalization, de-normalized MSE loss, Adam, batch 256,
at most 100 epochs, patience 10, best validation-MSE checkpoint. HTF, Dense
Linear and COV-PACF use zero forecast bias; the baselines keep their biases.

  python scripts/run_benchmark.py --L 336
  python scripts/run_benchmark.py --L 336 --models COV-PACF --horizons 96 336
  python scripts/run_benchmark.py --L 720 --datasets ETTh1 ETTh2 ETTm1 ETTm2
  python scripts/run_benchmark.py --models HTF Dense --seeds 0 1 2
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from utils import append_row, done_keys, get_device, get_logger

from baselines import FITS_H_ORDERS, build_baseline
from data import DATASETS, HORIZONS, load_dataset
from htf import COVPACF, HTF, DenseLinear, covpacf_init, evaluate, set_seed, train, \
    yule_walker_psi
from htf.train import eval_batch

MODELS = ["HTF", "Dense", "DLinear", "FITS", "SparseTSF", "DiPE-Linear", "TimeBase",
          "COV-PACF"]
LR = {"Dense": 5e-4, "COV-PACF": 1e-2}
COLS = ["dataset", "L", "H", "model", "seed", "mse", "mae", "val_mse", "params", "epochs",
        "train_time_s", "note"]


def fit_one(name, ds, seed, psi_yw, args, log, h_order=None):
    L, H, C = ds.L, ds.H, ds.n_channels
    set_seed(seed)
    if name == "HTF":
        model = HTF(L, H, psi_init=torch.tensor(psi_yw, dtype=torch.float32))
    elif name == "Dense":
        model = DenseLinear(L, H)
    elif name == "COV-PACF":
        model = COVPACF(L, H, theta_init=covpacf_init(ds, L, H))
    else:
        model = build_baseline(name, L, H, ds.name, C, h_order=h_order)
    model.to(ds.series.device)
    tag = f"{ds.name} L{L} H{H} {name} s{seed}" + (f" H_order={h_order}" if h_order else "")
    ep, _, tt = train(model, ds, lr=LR.get(name, 1e-3), batch=256, epochs=args.epochs,
                      patience=args.patience, seed=seed,
                      on_epoch=getattr(model, "set_epoch", None), log=log.info, tag=tag)
    bs = eval_batch(ds)
    val = evaluate(model, ds, "val", batch=bs)[0]
    mse, mae = evaluate(model, ds, "test", batch=bs)
    return model, dict(val_mse=val, mse=mse, mae=mae, epochs=ep, train_time_s=tt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--L", type=int, default=336)
    ap.add_argument("--models", nargs="+", default=MODELS[:-1], choices=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-psi", action="store_true",
                    help="store trained HTF coefficients in <out-dir>/psi/")
    args = ap.parse_args()

    out_csv = Path(args.out_dir) / "benchmark.csv"
    log = get_logger("benchmark", args.out_dir)
    dev = get_device(args.device)
    done = done_keys(out_csv, ["dataset", "L", "H", "model", "seed"])
    for name in args.datasets:
        for H in args.horizons:
            todo = [(m, s) for m in args.models for s in args.seeds
                    if (name, str(args.L), str(H), m, str(s)) not in done]
            if not todo:
                continue
            ds = load_dataset(name, args.L, H, dev, args.data_dir)
            psi_yw = yule_walker_psi(ds, args.L, H) if any(m == "HTF" for m, _ in todo) else None
            for m, seed in todo:
                note = ""
                if m == "FITS":
                    best = None
                    for ho in FITS_H_ORDERS[name]:
                        model, r = fit_one(m, ds, seed, psi_yw, args, log, h_order=ho)
                        if best is None or r["val_mse"] < best[1]["val_mse"]:
                            best = (model, r, ho)
                    model, r, ho = best
                    note = f"H_order={ho}"
                else:
                    model, r = fit_one(m, ds, seed, psi_yw, args, log)
                row = dict(dataset=name, L=args.L, H=H, model=m, seed=seed,
                           mse=round(r["mse"], 6), mae=round(r["mae"], 6),
                           val_mse=round(r["val_mse"], 6), params=model.n_params(),
                           epochs=r["epochs"], train_time_s=round(r["train_time_s"], 1),
                           note=note)
                append_row(out_csv, row, COLS)
                log.info(f"[{name} L{args.L} H{H} {m} s{seed}] test MSE {r['mse']:.6f} "
                         f"MAE {r['mae']:.6f} params {model.n_params()}")
                if m == "HTF" and args.save_psi:
                    pdir = Path(args.out_dir) / "psi"
                    pdir.mkdir(parents=True, exist_ok=True)
                    np.save(pdir / f"{name}_L{args.L}_H{H}_s{seed}.npy",
                            model.psi.detach().cpu().numpy())
            del ds
            if dev.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
