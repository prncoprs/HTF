# Zero-bias internal controls, L = 336

Ridge is the closed-form zero-bias least-squares map; Ridge-rank-r is its best rank-r projection; HankelOnly-LS is the least-squares Hankel map (Pi_L = I).

| model | coefficients | settings | mean rel. MSE vs Dense (%) |
|---|---|---|---|
| HTF | H+L-1 | 28 | -0.12 |
| Ridge | HL | 28 | -0.61 |
| Ridge-rank1 | H+L | 28 | +80.45 |
| Ridge-rank2 | 2(H+L) | 28 | +39.19 |
| Ridge-rank8 | 8(H+L) | 28 | +10.69 |
| HankelOnly-LS | H+L-1 | 28 | +4.06 |

## Settings with COV-PACF runs

| model | coefficients | settings | mean rel. MSE vs Dense (%) |
|---|---|---|---|
| HTF | H+L-1 | 14 | -0.11 |
| COV-PACF | H+L-1 | 14 | +1.43 |
