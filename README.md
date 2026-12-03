# From HL to H+L-1 Parameters: A Hankel-Toeplitz Forecaster for Long-Term Time Series Forecasting

Chaoqi Zhang, Yu Wang, Haixu Tang. Indiana University Bloomington. [arXiv:2609.33984](https://arxiv.org/abs/2609.33984)

For a stationary process, the minimum-MSE linear predictor from L past values to H future values is fixed by H+L-1 autocorrelations rather than HL free weights. The Hankel-Toeplitz Forecaster (HTF) learns one impulse response psi_1..psi_{H+L-1} that defines both an inverse filter Pi_L and a Hankel forecast map Psi_L, so W = Psi_L Pi_L stays full rank. On seven standard benchmarks at L = 336, HTF is within 1.2% of Dense Linear on every dataset with 75 to 229 times fewer trainable parameters.

![HTF overview](assets/overview.png)

## Installation

```bash
git clone https://github.com/prncoprs/HTF.git
cd HTF
pip install -r requirements.txt
```

The code needs Python 3.10 or later and PyTorch 2.1 or later. The paper's results were produced on one NVIDIA H200 GPU.

## Datasets

Download the standard LTSF CSV files (for example, from the Autoformer or Time-Series-Library collections) and place them in `./datasets/`:

```
datasets/ETTh1.csv  datasets/ETTh2.csv  datasets/ETTm1.csv  datasets/ETTm2.csv
datasets/weather.csv  datasets/electricity.csv  datasets/traffic.csv
```

ETT datasets are split 12/4/4 months; the others are split 70/10/20% in time order. Channels are standardized with training statistics. Use `--data-dir` to point to another folder.

## Usage

```python
import torch
from htf import HTF, HTFFFT

model = HTF(L=336, H=96)                     # H+L-1 = 431 trainable coefficients
y = model(torch.randn(32, 7, 336))           # (batch, channels, L) -> (batch, channels, H)
fast = HTFFFT(model.psi.detach(), 336, 96)   # same forecasts, no H x L matrix
```

## Reproducing the paper

Every script writes CSV files to `--out-dir` (default `runs/`) and can resume an interrupted grid.

```bash
# Table 1, Table 2 and Fig. 2 (L = 336), and the L = 720 ETT runs
python scripts/run_benchmark.py --L 336
python scripts/run_benchmark.py --L 720 --datasets ETTh1 ETTh2 ETTm1 ETTm2
python scripts/run_benchmark.py --L 336 --models COV-PACF --horizons 96 336
python scripts/run_closed_form.py --L 336              # Ridge and Ridge-projected rank 1/2/8

# Paired seeds for HTF and Dense Linear
python scripts/run_benchmark.py --models HTF Dense --seeds 0 1 2
```

### Ablation studies

```bash
python scripts/run_hankel_only.py --L 336              # Hankel-only (Pi_L = I), trained
python scripts/run_hankel_only.py --L 720 --datasets ETTh1 ETTh2 ETTm1 ETTm2
python scripts/run_closed_form.py --L 720 --datasets ETTh1 ETTh2 ETTm1 ETTm2
python scripts/run_synthetic_ar.py                     # AR(1)/AR(4) vs the Wiener-Hopf optimum
python scripts/run_official_baselines.py               # DiPE-Linear and TimeBase, official recipes
```

### Inference efficiency benchmarks

```bash
python scripts/check_fft.py                            # HTFFFT equals the HTF forward pass
python scripts/benchmark_inference.py --device cuda
python scripts/benchmark_inference.py --device cpu     # one pinned core, one thread (Linux)
```

### Tables

```bash
python scripts/make_tables.py --results-dir runs       # Markdown summaries of your runs
```

## Results

`results/` holds the CSV files behind the paper and the ablations, the Markdown tables generated from them by `scripts/make_tables.py`, and the trained zero-bias HTF coefficients for all 44 settings (`htf_psi.npz`, keys such as `ETTh1_L336_H96`).

| File | Contents |
|---|---|
| `main_results.md` | Table 1 and mean relative MSE against Dense Linear at L = 336 and 720 |
| `controls.md` | Table 2: Ridge, Ridge-projected low-rank maps, Hankel-only least squares, COV-PACF |
| `paired_seeds.md` | Three paired seeds per setting, broken down by horizon |
| `hankel_only.md` | Hankel-only ablation by dataset and horizon |
| `synthetic_ar.md` | Stationary AR(1)/AR(4) check against W* |
| `official_baselines.md` | DiPE-Linear and TimeBase with their official training components |
| `inference.md` | Latency and peak memory of Dense Linear, cached HTF and FFT HTF |

Relative MSE is 100 (MSE_model / MSE_Dense - 1), averaged over (dataset, horizon) settings.

## Citation

```bibtex
@article{zhang2026htf,
  title   = {From {HL} to {H+L-1} Parameters: A {Hankel-Toeplitz} Forecaster for
             Long-Term Time Series Forecasting},
  author  = {Zhang, Chaoqi and Wang, Yu and Tang, Haixu},
  journal = {arXiv preprint arXiv:2609.33984},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`.
