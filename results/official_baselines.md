# DiPE-Linear and TimeBase with official components, L = 336

DiPE-Linear and TimeBase are the main-benchmark versions. +SFA adds the official loss and normalization to the main protocol; -official uses the full official recipe; TimeBase-official-arch uses the official architecture settings with the main-protocol optimizer.

## All 28 settings

| model | settings | mean rel. MSE vs Dense (%) | median (%) | W/T/L vs Dense | HTF vs model (%) | HTF W/T/L | mean params (K) |
|---|---|---|---|---|---|---|---|
| HTF | 28 | -0.12 | -0.15 | 15/2/11 |  |  | 0.67 |
| DiPE-Linear | 28 | -1.66 | -0.37 | 14/3/11 | +1.77 | 15/2/11 | 5.51 |
| DiPE-Linear+SFA | 28 | -1.87 | -0.15 | 15/0/13 | +2.04 | 14/2/12 | 5.51 |
| DiPE-Linear-official | 28 | -1.42 | +0.04 | 13/1/14 | +1.56 | 16/0/12 | 5.51 |
| TimeBase | 28 | +7.38 | +3.38 | 3/0/25 | -6.31 | 26/0/2 | 0.13 |
| TimeBase-official-arch | 28 | +1.15 | +1.81 | 7/0/21 | -0.88 | 21/0/7 | 4.27 |
| TimeBase-official | 28 | +0.95 | +2.61 | 8/0/20 | -0.71 | 21/0/7 | 4.27 |

## Without Weather (24 settings)

| model | settings | mean rel. MSE vs Dense (%) | median (%) | W/T/L vs Dense | HTF vs model (%) | HTF W/T/L | mean params (K) |
|---|---|---|---|---|---|---|---|
| HTF | 24 | -0.21 | -0.23 | 14/2/8 |  |  | 0.67 |
| DiPE-Linear | 24 | -0.21 | +0.05 | 10/3/11 | +0.02 | 15/2/7 | 5.16 |
| DiPE-Linear+SFA | 24 | -0.27 | +0.23 | 11/0/13 | +0.09 | 14/2/8 | 5.16 |
| DiPE-Linear-official | 24 | +0.01 | +0.51 | 9/1/14 | -0.17 | 16/0/8 | 5.16 |
| TimeBase | 24 | +5.07 | +2.77 | 3/0/21 | -4.64 | 22/0/2 | 0.14 |
| TimeBase-official-arch | 24 | +3.04 | +3.22 | 3/0/21 | -3.03 | 21/0/3 | 1.13 |
| TimeBase-official | 24 | +2.85 | +2.82 | 4/0/20 | -2.89 | 21/0/3 | 1.13 |

## Test MSE averaged over H

| Dataset | Dense Linear | HTF | DiPE-Linear | DiPE-Linear+SFA | DiPE-Linear-official | TimeBase | TimeBase-official-arch | TimeBase-official |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | 0.4088 | 0.4075 | 0.4053 | 0.4047 | 0.4054 | 0.4093 | 0.4077 | 0.4069 |
| ETTh2 | 0.3429 | 0.3390 | 0.3441 | 0.3457 | 0.3399 | 0.3535 | 0.3543 | 0.3654 |
| ETTm1 | 0.3614 | 0.3595 | 0.3635 | 0.3645 | 0.3649 | 0.3724 | 0.3673 | 0.3710 |
| ETTm2 | 0.2581 | 0.2572 | 0.2582 | 0.2572 | 0.2646 | 0.2940 | 0.2611 | 0.2594 |
| Weather | 0.2481 | 0.2491 | 0.2249 | 0.2222 | 0.2263 | 0.2935 | 0.2252 | 0.2248 |
| Electricity | 0.1692 | 0.1705 | 0.1655 | 0.1636 | 0.1635 | 0.1761 | 0.1843 | 0.1764 |
| Traffic | 0.4333 | 0.4347 | 0.4354 | 0.4386 | 0.4381 | 0.4445 | 0.4487 | 0.4460 |
