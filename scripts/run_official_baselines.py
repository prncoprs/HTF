"""DiPE-Linear and TimeBase with their official training components.

All variants use the same data splits, scaling, test windows and test MSE as
the main benchmark.
  DiPE-Linear+SFA         main protocol (Adam 1e-3, batch 256, <= 100 epochs,
                          patience 10, validation-MSE checkpoint) with the
                          official SFA loss, normalization and expert counts
  DiPE-Linear-official    official recipe: batch 64 (Weather 128), cosine
                          schedule with T_max = 50, 50 epochs, no early
                          stopping, checkpoint on validation SFA loss,
                          router temperature 1 at test time
  TimeBase-official-arch  official per-setting segment length, bases and
                          per-channel option, period normalization and
                          orthogonality penalty; main-protocol optimizer
  TimeBase-official       official recipe: per-setting learning rate, batch,
                          orthogonality weight, 30 epochs, patience 5, step
                          decay (type3)
The official settings were tuned at L = 720 and are used here without change.

  python scripts/run_official_baselines.py --datasets ETTh1 weather
"""
import argparse
import json
import math
from pathlib import Path

import torch

from utils import append_row, done_keys, get_device, get_logger

from baselines.dipe_linear import OFFICIAL as DIPE_OFFICIAL, OFFICIAL_BATCH, DiPELinear
from baselines.timebase import TimeBaseOfficial, official_hparams
from data import DATASETS, HORIZONS, load_dataset
from htf import evaluate, set_seed, train
from htf.train import eval_batch, evaluate_metric, mse_loss

VARIANTS = ["DiPE-Linear+SFA", "DiPE-Linear-official", "TimeBase-official-arch",
            "TimeBase-official"]
COLS = ["dataset", "L", "H", "model", "seed", "val_mse", "mse", "mae", "params", "epochs",
        "best_epoch", "train_time_s", "config"]


def build(variant, ds):
    name, L, H, C = ds.name, ds.L, ds.H, ds.n_channels
    bs = eval_batch(ds)
    select_mse = lambda m, d: evaluate_metric(m, d, "val", mse_loss, bs)  # noqa: E731
    if variant.startswith("DiPE"):
        o = DIPE_OFFICIAL[name]
        model = DiPELinear(L, H, C, **o)
        sfa = lambda m, p, y: m.official_loss(p, y)  # noqa: E731
        if variant == "DiPE-Linear+SFA":
            hp = dict(lr=1e-3, batch=256, epochs=100, patience=10, select_fn=select_mse)
        else:
            hp = dict(lr=1e-3, batch=OFFICIAL_BATCH.get(name, 64), epochs=50, patience=None,
                      lr_at_epoch=lambda e: 0.5 * 1e-3 * (1 + math.cos(math.pi * e / 50)),
                      select_fn=lambda m, d: evaluate_metric(m, d, "val", sfa, bs))
        hp.update(loss_fn=sfa, on_epoch=model.set_epoch)
        cfg = dict(o, lr=hp["lr"], batch=hp["batch"], epochs=hp["epochs"],
                   patience=hp["patience"])
        return model, hp, cfg
    t = official_hparams(name, H)
    model = TimeBaseOfficial(L, H, C, period=t["period_len"], basis_num=t["basis_num"],
                             individual=bool(t["individual"]))
    if variant == "TimeBase-official-arch":
        hp = dict(lr=1e-3, batch=256, epochs=100, patience=10)
    else:
        b = t["learning_rate"]
        hp = dict(lr=b, batch=t["batch_size"], epochs=t["train_epochs"], patience=t["patience"],
                  lr_at_epoch=lambda e: b if e < 3 else b * 0.8 ** (e - 3))
    w = t["orthogonal_weight"]
    hp.update(loss_fn=lambda m, p, y: mse_loss(m, p, y) + w * m.last_ortho,
              select_fn=select_mse)
    cfg = dict(period=model.p, basis=model.basis_num, individual=model.individual,
               ortho_weight=w, lr=hp["lr"], batch=hp["batch"], epochs=hp["epochs"],
               patience=hp["patience"])
    return model, hp, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--L", type=int, default=336)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out_csv = Path(args.out_dir) / "official_baselines.csv"
    log = get_logger("official_baselines", args.out_dir)
    dev = get_device(args.device)
    done = done_keys(out_csv, ["dataset", "L", "H", "model", "seed"])
    for name in args.datasets:
        for H in args.horizons:
            todo = [v for v in args.variants
                    if (name, str(args.L), str(H), v, str(args.seed)) not in done]
            if not todo:
                continue
            ds = load_dataset(name, args.L, H, dev, args.data_dir)
            for v in todo:
                set_seed(args.seed)
                model, hp, cfg = build(v, ds)
                model.to(dev)
                tag = f"{name} L{args.L} H{H} {v}"
                ep, best_ep, tt = train(model, ds, seed=args.seed, log=log.info, tag=tag, **hp)
                if v.startswith("DiPE"):
                    model.temperature = 1.0
                bs = eval_batch(ds)
                val = evaluate(model, ds, "val", batch=bs)[0]
                mse, mae = evaluate(model, ds, "test", batch=bs)
                append_row(out_csv, dict(dataset=name, L=args.L, H=H, model=v, seed=args.seed,
                                         val_mse=round(val, 7), mse=round(mse, 6),
                                         mae=round(mae, 6), params=model.n_params(), epochs=ep,
                                         best_epoch=best_ep, train_time_s=round(tt, 1),
                                         config=json.dumps(cfg)), COLS)
                log.info(f"[{tag}] test MSE {mse:.6f} params {model.n_params()} epochs {ep}")
            del ds
            if dev.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
