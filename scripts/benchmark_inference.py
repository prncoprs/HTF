"""Inference latency and peak memory: Dense Linear, HTF with its cached dense
matrix, and HTF with the structured two-FFT forward (HTFFFT).

Scenarios
  shared    one map for all channels, L = H in {336, 720, 2048, 4096},
            (B, C) in {(1, 7), (32, 7), (1, 321), (32, 321)}
  perchan   one map per channel (multi-sensor deployment), B = 1,
            C in {321, 862, 10000}, L = H in {336, 720}
Weights and spectra are frozen and precomputed outside the timed region.
GPU: warm-up, CUDA-event timing (median of 7 blocks), max_memory_allocated.
CPU: each configuration runs in a fresh process pinned to one core with one
thread; peak memory is the growth of VmHWM during inference (Linux only).

  python scripts/benchmark_inference.py --device cuda
  python scripts/benchmark_inference.py --device cpu --scenario perchan
"""
import argparse
import ctypes
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from utils import ROOT, get_logger

from htf import HTFFFT, CachedLinear, htf_weight, next_fast_len

METHODS = ["Dense Linear", "HTF (cached dense)", "HTF (FFT)"]
SHARED_LH = [336, 720, 2048, 4096]
SHARED_BC = [(1, 7), (32, 7), (1, 321), (32, 321)]
PERCHAN = [(c, l) for l in (336, 720) for c in (321, 862, 10000)]
COLS = ["device", "scenario", "method", "L", "H", "B", "C", "N_fft", "latency_ms",
        "latency_min_ms", "peak_MB", "peak_increment_MB", "buffer_MB", "trainable_params",
        "precompute_s"]


def stable_psi(n, C=None, seed=0):
    """Stable impulse response (damped daily cycle plus AR decay)."""
    k = torch.arange(1, n + 1, dtype=torch.float64)
    base = 0.6 * 0.97 ** k * torch.cos(2 * torch.pi * k / 24) + 0.3 * 0.9 ** k
    if C is None:
        return base
    scale = 0.5 + torch.rand(C, 1, generator=torch.Generator().manual_seed(seed),
                             dtype=torch.float64)
    return base[None, :] * scale


def build(method, L, H, C, perchan, dev):
    t0 = time.perf_counter()
    if method == "Dense Linear":
        g = torch.Generator(device=dev).manual_seed(0)
        W = (torch.rand((C, H, L) if perchan else (H, L), generator=g, device=dev) * 2 - 1) \
            * L ** -0.5
        m, trainable = CachedLinear(W), W.numel()
    else:
        psi = stable_psi(H + L - 1, C if perchan else None).to(dev)
        trainable = psi.numel()
        if method == "HTF (FFT)":
            m = HTFFFT(psi, L, H).to(dev)
        elif perchan:
            W = torch.empty(C, H, L, dtype=torch.float32, device=dev)
            for s in range(0, C, 64):
                W[s:s + 64] = htf_weight(psi[s:s + 64], L, H).float()
            m = CachedLinear(W)
        else:
            m = CachedLinear(htf_weight(psi, L, H).float())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    buf = sum(b.numel() * b.element_size() for b in m.buffers())
    return m.eval(), dict(precompute_s=time.perf_counter() - t0, trainable_params=int(trainable),
                          buffer_MB=buf / 2 ** 20)


@torch.no_grad()
def time_gpu(m, x, min_ms=60.0):
    for _ in range(30):
        m(x)
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    m(x)
    en.record()
    torch.cuda.synchronize()
    iters = int(min(2000, max(20, min_ms / max(st.elapsed_time(en), 1e-3))))
    reps = []
    for _ in range(7):
        st.record()
        for _ in range(iters):
            m(x)
        en.record()
        torch.cuda.synchronize()
        reps.append(st.elapsed_time(en) / iters)
    return statistics.median(reps), min(reps)


@torch.no_grad()
def gpu_peak(m, x):
    gc.collect()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = m(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del y
    return peak / 2 ** 20, (peak - base) / 2 ** 20


def status_kb(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field):
                return int(line.split()[1])
    return -1


def cpu_worker(cfg):
    torch.set_flush_denormal(True)
    L, H, B, C, perchan, method = (cfg[k] for k in ["L", "H", "B", "C", "perchan", "method"])
    torch.set_num_threads(16)
    m, info = build(method, L, H, C, perchan, torch.device("cpu"))
    os.sched_setaffinity(0, {cfg["core"]})
    torch.set_num_threads(1)
    x = torch.randn(B, C, L) * 3 + 5
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    rss0 = status_kb("VmRSS")
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    times = []
    with torch.no_grad():
        for _ in range(2):
            m(x)
        t_end = time.perf_counter() + 1.5
        while (len(times) < 5 or time.perf_counter() < t_end) and len(times) < 300:
            t0 = time.perf_counter()
            m(x)
            times.append((time.perf_counter() - t0) * 1e3)
    hwm = status_kb("VmHWM")
    info.update(latency_ms=statistics.median(times), latency_min_ms=min(times),
                peak_MB=hwm / 1024, peak_increment_MB=(hwm - rss0) / 1024)
    print("RESULT " + json.dumps(info))


def pick_core(seconds=5.0):
    """Physical core whose SMT siblings were least busy over a short window."""
    def snap():
        d = {}
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu") and line[3].isdigit():
                    v = list(map(int, line.split()[1:]))
                    d[int(line.split()[0][3:])] = (sum(v), v[3] + v[4])
        return d
    a = snap()
    time.sleep(seconds)
    b = snap()
    busy = {c: 1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]) for c in a}
    best, score = 0, float("inf")
    for c in busy:
        path = f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
        ids = [int(i) for i in open(path).read().strip().replace("-", ",").split(",")]
        sc = sum(busy.get(i, 1.0) for i in ids)
        if c == min(ids) and sc < score:
            best, score = c, sc
    return best


def configs(scenario):
    out = []
    if scenario in ("shared", "all"):
        out += [dict(scenario="shared", L=n, H=n, B=B, C=C, perchan=False, method=m,
                     N_fft=next_fast_len(2 * n))
                for n in SHARED_LH for B, C in SHARED_BC for m in METHODS]
    if scenario in ("perchan", "all"):
        out += [dict(scenario="perchan", L=n, H=n, B=1, C=C, perchan=True, method=m,
                     N_fft=next_fast_len(2 * n))
                for C, n in PERCHAN for m in METHODS]
    return out


def write(out_csv, rec):
    new = not out_csv.exists()
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--scenario", choices=["shared", "perchan", "all"], default="all")
    ap.add_argument("--lengths", nargs="+", type=int, default=None,
                    help="restrict to these L = H values")
    ap.add_argument("--core", type=int, default=None, help="CPU core (default: least busy)")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return cpu_worker(json.loads(args.worker))

    out_csv = Path(args.out_dir) / "inference_benchmark.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    log = get_logger("inference_benchmark", args.out_dir)
    cfgs = [c for c in configs(args.scenario) if args.lengths is None or c["L"] in args.lengths]
    if args.device == "cuda":
        dev = torch.device("cuda")
        for cfg in cfgs:
            torch.cuda.empty_cache()
            m, info = build(cfg["method"], cfg["L"], cfg["H"], cfg["C"], cfg["perchan"], dev)
            x = (torch.randn(cfg["B"], cfg["C"], cfg["L"]) * 3 + 5).to(dev)
            med, mn = time_gpu(m, x)
            peak, inc = gpu_peak(m, x)
            rec = dict(cfg, device="gpu", latency_ms=med, latency_min_ms=mn, peak_MB=peak,
                       peak_increment_MB=inc, **info)
            write(out_csv, rec)
            log.info(f"GPU {cfg['method']:<18} L=H={cfg['L']} B={cfg['B']} C={cfg['C']} "
                     f"{cfg['scenario']}: {med:.4f} ms, peak {peak:.1f} MB")
            del m, x
    else:
        core = args.core if args.core is not None else pick_core()
        log.info(f"CPU benchmark on core {core}, one thread")
        for cfg in cfgs:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   json.dumps(dict(cfg, core=core))]
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT),
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            line = [s for s in p.stdout.splitlines() if s.startswith("RESULT ")]
            if not line:
                log.info(f"CPU worker failed for {cfg}: {p.stderr[-1000:]}")
                continue
            info = json.loads(line[0][7:])
            write(out_csv, dict(cfg, device="cpu-1thread", **info))
            log.info(f"CPU {cfg['method']:<18} L=H={cfg['L']} B={cfg['B']} C={cfg['C']} "
                     f"{cfg['scenario']}: {info['latency_ms']:.3f} ms")


if __name__ == "__main__":
    main()
