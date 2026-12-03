"""Markdown summaries from the result CSVs.

Reads benchmark.csv, closed_form.csv, hankel_only.csv, synthetic_ar.csv,
official_baselines.csv, inference_benchmark.csv and fft_check.csv from
--results-dir (any subset) and writes one .md file per topic to --out-dir.
Relative MSE of a model is 100 (MSE_model / MSE_Dense - 1), averaged over
settings; differences within 0.1% count as ties.

  python scripts/make_tables.py --results-dir results
  python scripts/make_tables.py --results-dir runs --out-dir runs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity", "traffic"]
LABEL = {"weather": "Weather", "electricity": "Electricity", "traffic": "Traffic",
         "Dense": "Dense Linear"}
TIE = 0.1
PAIRED_20 = ["ETTh2", "ETTm2", "weather", "electricity", "traffic"]


def label(x):
    return LABEL.get(x, x)


def md_table(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for i in range(len(df)):
        cells = []
        for c in cols:
            v = df[c].iloc[i]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else fmt.get(c, "{:.4f}").format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def count(n):
    for div, unit in [(1e9, "G"), (1e6, "M"), (1e3, "K")]:
        if n >= div:
            return f"{n / div:.3g}{unit}"
    return f"{n:.0f}"


def rel(a, b):
    return 100.0 * (a / b - 1.0)


def wtl(d):
    d = np.asarray(d)
    return f"{(d < -TIE).sum()}/{(np.abs(d) <= TIE).sum()}/{(d > TIE).sum()}"


def sort_ds(df, col="dataset"):
    return df.assign(_o=df[col].map({d: i for i, d in enumerate(ORDER)})).sort_values(
        ["_o"] + [c for c in ["H"] if c in df.columns]).drop(columns="_o")


def summary_rows(piv, models, dense="Dense", htf="HTF"):
    rows = []
    for m in models:
        if m not in piv:
            continue
        s = piv[list(dict.fromkeys([dense, htf, m]))].dropna()
        g = rel(s[m], s[dense])
        h = rel(s[htf], s[m])
        rows.append({"model": label(m), "settings": len(s),
                     "mean rel. MSE vs Dense (%)": g.mean(), "median (%)": g.median(),
                     "W/T/L vs Dense": wtl(g),
                     "HTF vs model (%)": h.mean() if m != htf else np.nan,
                     "HTF W/T/L": wtl(h) if m != htf else ""})
    return pd.DataFrame(rows)


PCT = {c: "{:+.2f}" for c in ["mean rel. MSE vs Dense (%)", "median (%)", "HTF vs model (%)"]}


def main_tables(R, out):
    b = pd.read_csv(R / "benchmark.csv")
    b0 = b[b.seed == 0]
    text = ["# Main benchmark\n\n",
            "Test MSE of HTF, Dense Linear and the compact baselines (seed 0). HTF and Dense "
            "Linear use zero forecast bias; the baselines keep their biases.\n"]
    models = ["Dense", "DLinear", "FITS", "SparseTSF", "DiPE-Linear", "TimeBase", "HTF"]
    d = b0[(b0.L == 336) & b0.model.isin(models)]
    mse = d.pivot_table(index="dataset", columns="model", values="mse").reindex(ORDER)
    k = d.pivot_table(index="dataset", columns="model", values="params").reindex(ORDER) / 1e3
    t = pd.DataFrame({"Dataset": [label(x) for x in mse.index]})
    fmt = {}
    for m in models:
        if m in mse:
            t[f"{label(m)} MSE"] = mse[m].values
            t[f"{label(m)} K"] = k[m].values
            fmt[f"{label(m)} K"] = "{:.2f}"
    text += ["\n## Table 1: L = 336, averaged over H in {96, 192, 336, 720}\n\n",
             "K = thousands of trainable parameters.\n\n", md_table(t, fmt)]
    for L in sorted(b0.L.unique()):
        piv = b0[b0.L == L].pivot_table(index=["dataset", "H"], columns="model", values="mse")
        if "Dense" not in piv or "HTF" not in piv:
            continue
        s = summary_rows(piv, ["HTF"] + [m for m in models if m not in ("HTF", "Dense")])
        text += [f"\n## Mean relative MSE vs Dense Linear, L = {L}\n\n", md_table(s, PCT)]
        p = b0[(b0.L == L) & b0.model.isin(["HTF", "Dense"])].pivot_table(
            index=["dataset", "H"], columns="model", values="params")
        ratio = p["Dense"] / p["HTF"]
        text.append(f"\nHTF uses {ratio.min():.0f} to {ratio.max():.0f} times fewer trainable "
                    f"parameters than Dense Linear at L = {L}.\n")
    (out / "main_results.md").write_text("".join(text))


def control_tables(R, out):
    b = pd.read_csv(R / "benchmark.csv")
    cf = pd.read_csv(R / "closed_form.csv")
    b0 = b[(b.seed == 0) & (b.L == 336)]
    piv = b0.pivot_table(index=["dataset", "H"], columns="model", values="mse")
    piv = piv.join(cf[cf.L == 336].pivot_table(index=["dataset", "H"], columns="model",
                                               values="mse"))
    coef = {"HTF": "H+L-1", "Ridge": "HL", "Ridge-rank1": "H+L", "Ridge-rank2": "2(H+L)",
            "Ridge-rank8": "8(H+L)", "HankelOnly-LS": "H+L-1", "COV-PACF": "H+L-1"}
    rows = []
    for m in ["HTF", "Ridge", "Ridge-rank1", "Ridge-rank2", "Ridge-rank8", "HankelOnly-LS"]:
        if m in piv:
            s = piv[["Dense", m]].dropna()
            rows.append({"model": m, "coefficients": coef[m], "settings": len(s),
                         "mean rel. MSE vs Dense (%)": rel(s[m], s["Dense"]).mean()})
    text = ["# Zero-bias internal controls, L = 336\n\n",
            "Ridge is the closed-form zero-bias least-squares map; Ridge-rank-r is its best "
            "rank-r projection; HankelOnly-LS is the least-squares Hankel map (Pi_L = I).\n\n",
            md_table(pd.DataFrame(rows), PCT)]
    if "COV-PACF" in piv:
        s = piv[["Dense", "HTF", "COV-PACF"]].dropna()
        t = pd.DataFrame([{"model": m, "coefficients": coef[m], "settings": len(s),
                           "mean rel. MSE vs Dense (%)": rel(s[m], s["Dense"]).mean()}
                          for m in ["HTF", "COV-PACF"]])
        text += ["\n## Settings with COV-PACF runs\n\n", md_table(t, PCT)]
    (out / "controls.md").write_text("".join(text))


def paired_tables(R, out):
    b = pd.read_csv(R / "benchmark.csv")
    d = b[(b.L == 336) & b.model.isin(["HTF", "Dense"])]
    p = d.pivot_table(index=["dataset", "H", "seed"], columns="model", values="mse").dropna()
    p["diff"] = rel(p["HTF"], p["Dense"])
    p = p.reset_index()
    n_seeds = p.groupby(["dataset", "H"]).seed.nunique()
    full = n_seeds[n_seeds >= 3].index
    p = p.set_index(["dataset", "H"]).loc[full].reset_index()
    text = ["# Paired seeds: HTF vs Dense Linear, L = 336\n\n",
            "Paired difference per run: 100 (MSE_HTF / MSE_Dense - 1) with the same seed. "
            "Per-seed means average over the settings in a row.\n"]
    for title, sel in [("ETTh2, ETTm2, Weather, Electricity, Traffic (20 settings)",
                        p.dataset.isin(PAIRED_20)), ("All datasets", p.dataset.notna())]:
        q = p[sel]
        if q.empty:
            continue
        rows = []
        for H in sorted(q.H.unique()) + ["all"]:
            g = q if H == "all" else q[q.H == H]
            seed_means = g.groupby("seed")["diff"].mean()
            rows.append({"H": H, "runs": len(g), "mean diff (%)": g["diff"].mean(),
                         "SD of seed means": seed_means.std(),
                         "seed means": f"{seed_means.min():+.2f} to {seed_means.max():+.2f}",
                         "runs min to max": f"{g['diff'].min():+.2f} to {g['diff'].max():+.2f}",
                         "HTF W/T/L (runs)": wtl(g["diff"])})
        text += [f"\n## {title}\n\n", md_table(pd.DataFrame(rows),
                                                {"mean diff (%)": "{:+.2f}",
                                                 "SD of seed means": "{:.2f}"})]
    s = p.groupby(["dataset", "H"]).agg(mean_diff=("diff", "mean"), sd=("diff", "std"),
                                        Dense_sd=("Dense", "std"),
                                        HTF_sd=("HTF", "std")).reset_index()
    s = sort_ds(s)
    s["dataset"] = s.dataset.map(label)
    s.columns = ["dataset", "H", "mean diff (%)", "SD diff", "SD Dense MSE", "SD HTF MSE"]
    text += ["\n## Per setting\n\n", md_table(s, {"mean diff (%)": "{:+.2f}", "SD diff": "{:.2f}"})]
    (out / "paired_seeds.md").write_text("".join(text))


def hankel_tables(R, out):
    h = pd.read_csv(R / "hankel_only.csv")
    b = pd.read_csv(R / "benchmark.csv")
    cf = pd.read_csv(R / "closed_form.csv") if (R / "closed_form.csv").exists() else None
    text = ["# Hankel-only ablation\n\n",
            "Hankel-only uses W = Psi_L (Pi_L = I) with the same H+L-1 coefficients, zero bias, "
            "normalization and training protocol as HTF. Validation-selected rows pick the "
            "learning rate (and initialization) with the lowest validation MSE per setting.\n"]
    for L in sorted(h.L.unique()):
        hl = h[h.L == L]
        key = ["dataset", "H"]
        variants = {
            "Hankel-only, HTF protocol (yw, lr 1e-3)": hl[(hl.init == "yw") & (hl.lr == 1e-3)],
            "Hankel-only, yw, val-selected lr": hl[hl.init == "yw"].sort_values("val_mse")
            .groupby(key).head(1),
            "Hankel-only, rand, val-selected lr": hl[hl.init == "rand"].sort_values("val_mse")
            .groupby(key).head(1),
            "Hankel-only, val-selected init and lr": hl.sort_values("val_mse").groupby(key).head(1),
        }
        piv = b[(b.seed == 0) & (b.L == L)].pivot_table(index=key, columns="model", values="mse")
        piv = piv[["Dense", "HTF"]]
        for name, v in variants.items():
            piv = piv.join(v.set_index(key)["mse"].rename(name))
        if cf is not None:
            c = cf[(cf.L == L) & (cf.model == "HankelOnly-LS")].set_index(key)["mse"]
            piv = piv.join(c.rename("Hankel-only, least squares"))
        piv = piv.dropna()
        names = ["HTF"] + [c for c in piv.columns if c not in ("Dense", "HTF")]
        s = summary_rows(piv, names)
        text += [f"\n## L = {L}, {len(piv)} settings\n\n", md_table(s, PCT)]
        g = piv.reset_index()
        for by in ["dataset", "H"]:
            rows = []
            for k_, grp in g.groupby(by):
                r = {by: label(k_)}
                for c in names:
                    r[c] = rel(grp[c], grp["Dense"]).mean()
                rows.append(r)
            t = pd.DataFrame(rows)
            if by == "dataset":
                t = t.assign(_o=t.dataset.map({label(d): i for i, d in enumerate(ORDER)})
                             ).sort_values("_o").drop(columns="_o")
            text += [f"\n### Mean relative MSE vs Dense (%) by {by}, L = {L}\n\n",
                     md_table(t, {c: "{:+.2f}" for c in names})]
    (out / "hankel_only.md").write_text("".join(text))


def synthetic_table(R, out):
    s = pd.read_csv(R / "synthetic_ar.csv")
    t = s[["process", "kind", "model", "excess_pct", "off_support", "params", "note"]].fillna("")
    t.columns = ["process", "evaluation", "model", "excess MSE over W* (%)", "off-support energy",
                 "coefficients", "note"]
    text = ["# Stationary AR check, L = 336, H = 96\n\n",
            "AR(1) with phi = 0.9 and AR(4) with poles 0.95 exp(+-i 2 pi/24), 0.8 exp(+-i 2 pi/7). "
            "Population rows use exact autocovariances; test rows use a simulated series "
            "(40k/8k/8k samples by default). Off-support energy is the share of ||W||_F^2 on lags older than "
            "the AR order.\n\n",
            md_table(t, {"excess MSE over W* (%)": "{:+.2f}", "off-support energy": "{:.3f}"})]
    (out / "synthetic_ar.md").write_text("".join(text))


def official_tables(R, out):
    o = pd.read_csv(R / "official_baselines.csv")
    b = pd.read_csv(R / "benchmark.csv")
    b0 = b[(b.seed == 0) & (b.L == 336)]
    names = ["DiPE-Linear", "DiPE-Linear+SFA", "DiPE-Linear-official", "TimeBase",
             "TimeBase-official-arch", "TimeBase-official"]
    allr = pd.concat([b0[b0.model.isin(["Dense", "HTF", "DiPE-Linear", "TimeBase"])],
                      o[o.seed == 0]])
    piv = allr.pivot_table(index=["dataset", "H"], columns="model", values="mse")
    par = allr.pivot_table(index=["dataset", "H"], columns="model", values="params")
    text = ["# DiPE-Linear and TimeBase with official components, L = 336\n\n",
            "DiPE-Linear and TimeBase are the main-benchmark versions. +SFA adds the official "
            "loss and normalization to the main protocol; -official uses the full official "
            "recipe; TimeBase-official-arch uses the official architecture settings with the "
            "main-protocol optimizer.\n"]
    for title, keep in [("All 28 settings", piv.index.get_level_values(0) != ""),
                        ("Without Weather (24 settings)",
                         piv.index.get_level_values(0) != "weather")]:
        p = piv[keep]
        s = summary_rows(p, ["HTF"] + names)
        s["mean params (K)"] = [par[keep][m].mean() / 1e3 if m in par else np.nan
                                for m in ["HTF"] + [n for n in names if n in p]]
        text += [f"\n## {title}\n\n", md_table(s, dict(PCT, **{"mean params (K)": "{:.2f}"}))]
    t = allr.groupby(["dataset", "model"]).mse.mean().unstack()
    t = t.reindex(ORDER)[["Dense", "HTF"] + names]
    t.insert(0, "Dataset", [label(x) for x in t.index])
    t.columns = ["Dataset"] + [label(c) for c in t.columns[1:]]
    text += ["\n## Test MSE averaged over H\n\n", md_table(t.reset_index(drop=True))]
    (out / "official_baselines.md").write_text("".join(text))


def inference_tables(R, out):
    ib = pd.read_csv(R / "inference_benchmark.csv")
    text = ["# Inference latency and memory\n\n",
            "Latency is the median ms per forward pass (float32). GPU peak is "
            "max_memory_allocated (includes the 32 MB workspace of deterministic cuBLAS). CPU "
            "rows use one pinned core and one thread; CPU memory is resident buffers plus peak "
            "growth during inference. Speed-up is Dense ms / HTF (FFT) ms.\n"]

    def get(g, meth, dev, col):
        x = g[(g.method == meth) & (g.device == dev)]
        return float(x[col].iloc[0]) if len(x) else np.nan

    D, HC, F = "Dense Linear", "HTF (cached dense)", "HTF (FFT)"
    for scen, title in [("shared", "One map shared by all channels"),
                        ("perchan", "One map per channel, B = 1")]:
        s = ib[ib.scenario == scen]
        if s.empty:
            continue
        rows = []
        for (L, B, C), g in s.groupby(["L", "B", "C"]):
            r = {"L=H": L, "B": B, "C": C,
                 "W MB (Dense)": get(g, D, "gpu", "buffer_MB"),
                 "spectra MB (FFT)": get(g, F, "gpu", "buffer_MB")}
            if scen == "perchan":
                r["params Dense / HTF"] = (f"{count(get(g, D, 'gpu', 'trainable_params'))} / "
                                           f"{count(get(g, F, 'gpu', 'trainable_params'))}")
            for dev, tag in [("gpu", "GPU"), ("cpu-1thread", "CPU")]:
                for m, short in [(D, "Dense"), (HC, "HTF cached"), (F, "HTF FFT")]:
                    r[f"{tag} ms {short}"] = get(g, m, dev, "latency_ms")
                if dev == "gpu":
                    r["GPU peak MB Dense / FFT"] = (f"{get(g, D, dev, 'peak_MB'):.0f} / "
                                                    f"{get(g, F, dev, 'peak_MB'):.0f}")
                else:
                    mem = [get(g, m, dev, "buffer_MB") + get(g, m, dev, "peak_increment_MB")
                           for m in (D, F)]
                    r["CPU MB Dense / FFT"] = f"{mem[0]:.0f} / {mem[1]:.0f}"
                r[f"{tag} speed-up"] = r[f"{tag} ms Dense"] / r[f"{tag} ms HTF FFT"]
            rows.append(r)
        t = pd.DataFrame(rows)
        fmt = {c: "{:.3f}" for c in t.columns if " ms " in c}
        fmt.update({c: "{:.2f}x" for c in t.columns if "speed-up" in c})
        fmt.update({"W MB (Dense)": "{:.1f}", "spectra MB (FFT)": "{:.2f}"})
        text += [f"\n## {title}\n\n", md_table(t, fmt)]
    if (R / "fft_check.csv").exists():
        f = pd.read_csv(R / "fft_check.csv")
        tr = f[f.case.str.startswith("trained")]
        text.append(f"\nHTFFFT agrees with the HTF forward pass in {int(f.passed.sum())} of "
                    f"{len(f)} checked cases (scripts/check_fft.py): max |diff| "
                    f"{f.max_abs_diff_float64.max():.1e} in float64; in float32, "
                    f"{tr.max_abs_diff_float32.max():.1e} on the {len(tr)} trained coefficient "
                    f"sets and {f.max_abs_diff_float32.max():.1e} over all cases.\n")
    (out / "inference.md").write_text("".join(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    R = Path(args.results_dir)
    out = Path(args.out_dir or args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(main_tables, ["benchmark.csv"]),
            (control_tables, ["benchmark.csv", "closed_form.csv"]),
            (paired_tables, ["benchmark.csv"]),
            (hankel_tables, ["hankel_only.csv", "benchmark.csv"]),
            (synthetic_table, ["synthetic_ar.csv"]),
            (official_tables, ["official_baselines.csv", "benchmark.csv"]),
            (inference_tables, ["inference_benchmark.csv"])]
    for fn, needs in jobs:
        if all((R / n).exists() for n in needs):
            fn(R, out)
            print(f"{fn.__name__}: written")
        else:
            print(f"{fn.__name__}: skipped (needs {', '.join(needs)})")


if __name__ == "__main__":
    main()
