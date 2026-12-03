# Hankel-only ablation

Hankel-only uses W = Psi_L (Pi_L = I) with the same H+L-1 coefficients, zero bias, normalization and training protocol as HTF. Validation-selected rows pick the learning rate (and initialization) with the lowest validation MSE per setting.

## L = 336, 28 settings

| model | settings | mean rel. MSE vs Dense (%) | median (%) | W/T/L vs Dense | HTF vs model (%) | HTF W/T/L |
|---|---|---|---|---|---|---|
| HTF | 28 | -0.12 | -0.15 | 15/2/11 |  |  |
| Hankel-only, HTF protocol (yw, lr 1e-3) | 28 | +4.31 | +3.38 | 2/0/26 | -4.13 | 25/0/3 |
| Hankel-only, yw, val-selected lr | 28 | +4.22 | +3.38 | 2/0/26 | -4.05 | 25/0/3 |
| Hankel-only, rand, val-selected lr | 28 | +4.46 | +3.16 | 2/0/26 | -4.25 | 25/0/3 |
| Hankel-only, val-selected init and lr | 28 | +4.38 | +3.09 | 2/0/26 | -4.18 | 25/0/3 |
| Hankel-only, least squares | 28 | +4.06 | +3.22 | 2/0/26 | -3.91 | 25/0/3 |

### Mean relative MSE vs Dense (%) by dataset, L = 336

| dataset | HTF | Hankel-only, HTF protocol (yw, lr 1e-3) | Hankel-only, yw, val-selected lr | Hankel-only, rand, val-selected lr | Hankel-only, val-selected init and lr | Hankel-only, least squares |
|---|---|---|---|---|---|---|
| ETTh1 | -0.34 | +0.13 | +0.13 | +0.23 | +0.17 | +0.25 |
| ETTh2 | -1.13 | +5.02 | +5.02 | +6.00 | +5.89 | +3.76 |
| ETTm1 | -0.54 | +3.50 | +3.36 | +3.67 | +3.64 | +3.16 |
| ETTm2 | -0.33 | +8.93 | +8.53 | +8.85 | +8.53 | +8.57 |
| Weather | +0.39 | +7.33 | +7.22 | +7.20 | +7.16 | +7.45 |
| Electricity | +0.78 | +4.46 | +4.46 | +4.43 | +4.40 | +4.36 |
| Traffic | +0.30 | +0.85 | +0.85 | +0.83 | +0.83 | +0.90 |

### Mean relative MSE vs Dense (%) by H, L = 336

| H | HTF | Hankel-only, HTF protocol (yw, lr 1e-3) | Hankel-only, yw, val-selected lr | Hankel-only, rand, val-selected lr | Hankel-only, val-selected init and lr | Hankel-only, least squares |
|---|---|---|---|---|---|---|
| 96 | -0.02 | +7.24 | +7.08 | +7.70 | +7.64 | +7.04 |
| 192 | -0.29 | +5.16 | +5.16 | +5.20 | +5.08 | +4.77 |
| 336 | -0.20 | +3.12 | +2.94 | +3.11 | +3.02 | +2.72 |
| 720 | +0.01 | +1.75 | +1.71 | +1.82 | +1.76 | +1.73 |

## L = 720, 16 settings

| model | settings | mean rel. MSE vs Dense (%) | median (%) | W/T/L vs Dense | HTF vs model (%) | HTF W/T/L |
|---|---|---|---|---|---|---|
| HTF | 16 | -1.42 | -1.54 | 15/0/1 |  |  |
| Hankel-only, HTF protocol (yw, lr 1e-3) | 16 | +3.66 | +2.97 | 5/0/11 | -4.68 | 13/0/3 |
| Hankel-only, yw, val-selected lr | 16 | +3.60 | +2.94 | 5/0/11 | -4.62 | 13/0/3 |
| Hankel-only, rand, val-selected lr | 16 | +4.29 | +3.36 | 4/1/11 | -5.24 | 14/0/2 |
| Hankel-only, val-selected init and lr | 16 | +3.96 | +3.01 | 4/1/11 | -4.96 | 14/0/2 |
| Hankel-only, least squares | 16 | +3.53 | +2.54 | 4/1/11 | -4.55 | 14/0/2 |

### Mean relative MSE vs Dense (%) by dataset, L = 720

| dataset | HTF | Hankel-only, HTF protocol (yw, lr 1e-3) | Hankel-only, yw, val-selected lr | Hankel-only, rand, val-selected lr | Hankel-only, val-selected init and lr | Hankel-only, least squares |
|---|---|---|---|---|---|---|
| ETTh1 | -2.51 | -1.38 | -1.38 | -0.94 | -0.94 | -1.02 |
| ETTh2 | -1.71 | +2.10 | +2.11 | +2.97 | +2.14 | +1.53 |
| ETTm1 | -1.05 | +3.02 | +2.78 | +3.74 | +3.74 | +2.62 |
| ETTm2 | -0.40 | +10.91 | +10.89 | +11.38 | +10.90 | +10.99 |

### Mean relative MSE vs Dense (%) by H, L = 720

| H | HTF | Hankel-only, HTF protocol (yw, lr 1e-3) | Hankel-only, yw, val-selected lr | Hankel-only, rand, val-selected lr | Hankel-only, val-selected init and lr | Hankel-only, least squares |
|---|---|---|---|---|---|---|
| 96 | -1.57 | +7.24 | +7.38 | +7.85 | +7.92 | +7.25 |
| 192 | -1.46 | +4.35 | +4.47 | +6.02 | +4.75 | +4.49 |
| 336 | -1.38 | +1.78 | +1.76 | +2.15 | +2.02 | +1.75 |
| 720 | -1.25 | +1.28 | +0.80 | +1.13 | +1.13 | +0.64 |
