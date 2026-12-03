# Main benchmark

Test MSE of HTF, Dense Linear and the compact baselines (seed 0). HTF and Dense Linear use zero forecast bias; the baselines keep their biases.

## Table 1: L = 336, averaged over H in {96, 192, 336, 720}

K = thousands of trainable parameters.

| Dataset | Dense Linear MSE | Dense Linear K | DLinear MSE | DLinear K | FITS MSE | FITS K | SparseTSF MSE | SparseTSF K | DiPE-Linear MSE | DiPE-Linear K | TimeBase MSE | TimeBase K | HTF MSE | HTF K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | 0.4088 | 112.90 | 0.4139 | 226.46 | 0.4112 | 40.35 | 0.4044 | 0.22 | 0.4053 | 1.87 | 0.4093 | 0.19 | 0.4075 | 0.67 |
| ETTh2 | 0.3429 | 112.90 | 0.3436 | 226.46 | 0.3388 | 40.35 | 0.3475 | 0.22 | 0.3441 | 5.64 | 0.3535 | 0.19 | 0.3390 | 0.67 |
| ETTm1 | 0.3614 | 112.90 | 0.3624 | 226.46 | 0.3606 | 16.99 | 0.3834 | 0.11 | 0.3635 | 1.87 | 0.3724 | 0.06 | 0.3595 | 0.67 |
| ETTm2 | 0.2581 | 112.90 | 0.2581 | 226.46 | 0.2568 | 17.62 | 0.2842 | 0.11 | 0.2582 | 1.87 | 0.2940 | 0.06 | 0.2572 | 0.67 |
| Weather | 0.2481 | 112.90 | 0.2477 | 226.46 | 0.2483 | 7.80 | 0.2769 | 0.15 | 0.2249 | 7.58 | 0.2935 | 0.04 | 0.2491 | 0.67 |
| Electricity | 0.1692 | 112.90 | 0.1696 | 226.46 | 0.1695 | 102.88 | 0.1727 | 0.22 | 0.1655 | 8.78 | 0.1761 | 0.19 | 0.1705 | 0.67 |
| Traffic | 0.4333 | 112.90 | 0.4340 | 226.46 | 0.4339 | 102.88 | 0.4360 | 0.22 | 0.4354 | 10.94 | 0.4445 | 0.19 | 0.4347 | 0.67 |

## Mean relative MSE vs Dense Linear, L = 336

| model | settings | mean rel. MSE vs Dense (%) | median (%) | W/T/L vs Dense | HTF vs model (%) | HTF W/T/L |
|---|---|---|---|---|---|---|
| HTF | 28 | -0.12 | -0.15 | 15/2/11 |  |  |
| DLinear | 28 | +0.25 | +0.16 | 7/3/18 | -0.37 | 14/3/11 |
| FITS | 28 | -0.11 | -0.01 | 12/6/10 | -0.01 | 11/4/13 |
| SparseTSF | 28 | +5.06 | +1.95 | 4/1/23 | -4.56 | 22/1/5 |
| DiPE-Linear | 28 | -1.66 | -0.37 | 14/3/11 | +1.77 | 15/2/11 |
| TimeBase | 28 | +7.38 | +3.38 | 3/0/25 | -6.31 | 26/0/2 |

HTF uses 75 to 229 times fewer trainable parameters than Dense Linear at L = 336.

## Mean relative MSE vs Dense Linear, L = 720

| model | settings | mean rel. MSE vs Dense (%) | median (%) | W/T/L vs Dense | HTF vs model (%) | HTF W/T/L |
|---|---|---|---|---|---|---|
| HTF | 16 | -1.42 | -1.54 | 15/0/1 |  |  |
| DLinear | 16 | +0.48 | -0.14 | 8/1/7 | -1.85 | 14/2/0 |
| FITS | 16 | -0.72 | -0.71 | 13/1/2 | -0.70 | 12/1/3 |
| SparseTSF | 16 | +3.22 | +0.15 | 8/0/8 | -4.01 | 11/2/3 |
| DiPE-Linear | 16 | -0.11 | -0.17 | 8/1/7 | -1.24 | 12/0/4 |
| TimeBase | 16 | +5.22 | +1.15 | 6/0/10 | -5.66 | 13/0/3 |

HTF uses 85 to 360 times fewer trainable parameters than Dense Linear at L = 720.
