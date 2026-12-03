"""Hankel-only ablation: W = Psi_L (Pi_L = I) with the same H+L-1 coefficients,
zero bias, normalization and training protocol as HTF.

Grid per setting: initialization {yw, rand} x learning rate {1e-3, 5e-4}.
  yw    impulse response of the Yule-Walker fit (the HTF initialization)
  rand  i.i.d. U(-1/sqrt(L), 1/sqrt(L)), the entry-wise Dense Linear initialization
make_tables.py reports the HTF protocol (yw, 1e-3) and validation-selected runs.

  python scripts/run_hankel_only.py --L 336
  python scripts/run_hankel_only.py --L 720 --datasets ETTh1 ETTh2 ETTm1 ETTm2
"""
import argparse
from pathlib import Path

import torch

from utils import append_row, done_keys, get_device, get_logger

from data import DATASETS, HORIZONS, load_dataset
from htf import HankelOnly, evaluate, set_seed, train, yule_walker_psi
from htf.train import eval_batch

COLS = ["dataset", "L", "H", "init", "lr", "seed", "val_mse", "mse", "mae", "params",
        "epochs", "train_time_s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--L", type=int, default=336)
    ap.add_argument("--inits", nargs="+", default=["yw", "rand"], choices=["yw", "rand"])
    ap.add_argument("--lrs", nargs="+", type=float, default=[1e-3, 5e-4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out_csv = Path(args.out_dir) / "hankel_only.csv"
    log = get_logger("hankel_only", args.out_dir)
    dev = get_device(args.device)
    done = done_keys(out_csv, ["dataset", "L", "H", "init", "lr", "seed"])
    for name in args.datasets:
        for H in args.horizons:
            todo = [(i, lr) for i in args.inits for lr in args.lrs
                    if (name, str(args.L), str(H), i, str(lr), str(args.seed)) not in done]
            if not todo:
                continue
            ds = load_dataset(name, args.L, H, dev, args.data_dir)
            L = ds.L
            g = torch.Generator().manual_seed(args.seed)
            inits = {"yw": torch.tensor(yule_walker_psi(ds, L, H), dtype=torch.float32),
                     "rand": (torch.rand(H + L - 1, generator=g) * 2 - 1) * L ** -0.5}
            bs = eval_batch(ds)
            for init, lr in todo:
                set_seed(args.seed)
                m = HankelOnly(L, H, inits[init]).to(dev)
                tag = f"{name} L{L} H{H} HankelOnly {init} lr={lr:g}"
                ep, _, tt = train(m, ds, lr=lr, batch=256, epochs=args.epochs, patience=10,
                                  seed=args.seed, log=log.info, tag=tag)
                val = evaluate(m, ds, "val", batch=bs)[0]
                mse, mae = evaluate(m, ds, "test", batch=bs)
                append_row(out_csv, dict(dataset=name, L=L, H=H, init=init, lr=lr,
                                         seed=args.seed, val_mse=round(val, 7),
                                         mse=round(mse, 6), mae=round(mae, 6),
                                         params=m.n_params(), epochs=ep,
                                         train_time_s=round(tt, 1)), COLS)
                log.info(f"[{tag}] val {val:.5f} test {mse:.5f}")
            del ds
            if dev.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
