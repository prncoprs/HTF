"""Seeding, training and evaluation shared by all models."""
import math
import os
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if deterministic:
        torch.use_deterministic_algorithms(True)


def eval_batch(ds):
    return 256 if ds.n_channels <= 128 else 64


@torch.no_grad()
def evaluate(model, ds, split, batch=256):
    """MSE and MAE over all windows and channels of a split."""
    model.eval()
    idx = ds.starts[split]
    se = ae = 0.0
    cnt = 0
    for s in range(0, idx.numel(), batch):
        x, y = ds.batch(idx[s:s + batch])
        p = model(x)
        se += torch.sum((p - y) ** 2).item()
        ae += torch.sum((p - y).abs()).item()
        cnt += y.numel()
    return se / cnt, ae / cnt


@torch.no_grad()
def evaluate_metric(model, ds, split, fn, batch=256):
    """Window-weighted mean of fn(model, prediction, target) over a split."""
    model.eval()
    idx = ds.starts[split]
    tot, n = 0.0, 0
    for s in range(0, idx.numel(), batch):
        x, y = ds.batch(idx[s:s + batch])
        tot += float(fn(model, model(x), y)) * x.shape[0]
        n += x.shape[0]
    return tot / n


def mse_loss(model, pred, target):
    return F.mse_loss(pred, target)


def train(model, ds, lr=1e-3, batch=256, epochs=100, patience=10, seed=0,
          loss_fn=mse_loss, select_fn=None, lr_at_epoch=None, on_epoch=None, log=None,
          tag=""):
    """Adam on the de-normalized MSE; keeps the checkpoint with the lowest
    validation score (validation MSE unless select_fn is given).

    patience=None disables early stopping. lr_at_epoch maps a 0-based epoch
    to a learning rate. Returns (epochs run, best epoch, training seconds).
    """
    dev = ds.series.device
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return 0, 0, 0.0
    opt = torch.optim.Adam(params, lr=lr)
    idx = ds.starts["train"]
    n = idx.numel()
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_ep, bad = float("inf"), 0, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    t0 = time.time()
    ep = 0
    for ep in range(1, epochs + 1):
        if lr_at_epoch is not None:
            for group in opt.param_groups:
                group["lr"] = lr_at_epoch(ep - 1)
        model.train()
        if on_epoch is not None:
            on_epoch(ep - 1)
        perm = torch.randperm(n, generator=g).to(dev)
        for s in range(0, n, batch):
            x, y = ds.batch(idx[perm[s:s + batch]])
            loss = loss_fn(model, model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if select_fn is None:
            v = evaluate(model, ds, "val", batch=batch)[0]
        else:
            v = select_fn(model, ds)
        if not math.isfinite(v):
            break
        if v < best - 1e-7:
            best, best_ep, bad = v, ep, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if log is not None and (ep == 1 or ep % 10 == 0):
            log(f"  {tag} epoch {ep:3d} val {v:.5f} best {best:.5f}")
        if patience is not None and bad >= patience:
            break
    model.load_state_dict(best_state)
    return ep, best_ep, time.time() - t0
