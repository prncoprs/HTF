# Stationary AR check, L = 336, H = 96

AR(1) with phi = 0.9 and AR(4) with poles 0.95 exp(+-i 2 pi/24), 0.8 exp(+-i 2 pi/7). Population rows use exact autocovariances; test rows use a simulated series (40k/8k/8k samples by default). Off-support energy is the share of ||W||_F^2 on lags older than the AR order.

| process | evaluation | model | excess MSE over W* (%) | off-support energy | coefficients | note |
|---|---|---|---|---|---|---|
| AR(1) | population | W* (Wiener-Hopf) | +0.00 | 0.000 | 32256 |  |
| AR(1) | population | HTF, true psi | +0.00 | 0.000 | 431 | max abs(W - W*) = 5.0e-15 |
| AR(1) | population | Hankel-only, optimal psi | +1.59 | 0.595 | 431 |  |
| AR(1) | test | W* (Wiener-Hopf) | +0.00 | 0.000 | 32256 |  |
| AR(1) | test | Dense Linear, least squares | -0.10 | 0.159 | 32256 |  |
| AR(1) | test | Hankel-only, least squares | +1.54 | 0.850 | 431 |  |
| AR(1) | test | Dense Linear | +0.20 | 0.262 | 32256 |  |
| AR(1) | test | HTF | -0.29 | 0.186 | 431 |  |
| AR(1) | test | Hankel-only, trained | +1.20 | 0.845 | 431 | validation-selected: Hankel-only [yw, lr=0.001] |
| AR(4) | population | W* (Wiener-Hopf) | +0.00 | 0.000 | 32256 |  |
| AR(4) | population | HTF, true psi | +0.00 | 0.000 | 431 | max abs(W - W*) = 3.5e-11 |
| AR(4) | population | Hankel-only, optimal psi | +4.40 | 0.469 | 431 |  |
| AR(4) | test | W* (Wiener-Hopf) | +0.00 | 0.000 | 32256 |  |
| AR(4) | test | Dense Linear, least squares | +0.63 | 0.010 | 32256 |  |
| AR(4) | test | Hankel-only, least squares | +4.76 | 0.845 | 431 |  |
| AR(4) | test | Dense Linear | +2.17 | 0.617 | 32256 |  |
| AR(4) | test | HTF | +0.83 | 0.048 | 431 |  |
| AR(4) | test | Hankel-only, trained | +4.29 | 0.961 | 431 | validation-selected: Hankel-only [rand, lr=0.001] |
