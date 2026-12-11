# AnemoCore `v0.3.5` Benchmark Summary

- **Zenodo DOI:** [`10.5281/zenodo.24495520`](https://doi.org/10.5281/zenodo.24495520)
- **Comparative Harness Peak RSS:** `353.1 MiB` (includes co-loaded Python baselines: `pandas`, `pyarrow`, `xgboost`, `lightgbm`, `catboost`, `ngboost`)
- **Standalone Pure-Rust Engine Footprint:** `28.86 – 30.13 MiB` (~5x below the `150.0 MiB` budget)

## 1. Breakdown by Dataset

### [Tier I: Synthetic] Weibull-MLE

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `AnemoCore` | `0.000` | `0.088` | `0.101` | `k~2.10, Warmup=3 (stable p99)` |

### [Tier I: Synthetic] PowerCurve-Proxy

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `AnemoCore` | `0.000` | `0.069` | `1.111` | `RMSE=6.051, MAE=4.364, R2=0.9804` |
| `LightGBM` | `76.856` | `1.605` | `2.831` | `RMSE=1.662, MAE=1.327, R2=0.9985` |
| `NGBoost` | `603.700` | `18.346` | `20.430` | `RMSE=19.378, MAE=18.285, R2=0.7988` |

### [Tier II: Real-World] Kelmarsh-SCADA

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `AnemoCore` | `0.000` | `0.038` | `0.213` | `RMSE=567.566, MAE=458.291, R2=0.0029` |
| `LightGBM` | `33.524` | `2.340` | `3.779` | `RMSE=42.624, MAE=23.404, R2=0.9944` |
| `NGBoost` | `634.074` | `19.557` | `119.642` | `RMSE=270.400, MAE=232.671, R2=0.7737` |

### [Tier II: Real-World] Penmanshiel-SCADA

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `AnemoCore` | `0.000` | `0.038` | `0.145` | `RMSE=315.872, MAE=217.095, R2=0.8064` |
| `LightGBM` | `22.205` | `2.457` | `4.014` | `RMSE=28.528, MAE=15.864, R2=0.9984` |
| `NGBoost` | `710.530` | `19.471` | `20.705` | `RMSE=333.537, MAE=270.540, R2=0.7842` |

### [Tier II: Real-World] LaHauteBorne-PW-AD

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `AnemoCore (A2_PW)` | `0.000` | `0.136` | `0.227` | `A2_PW=35.8275` |

### [Tier II: Real-World] SMARTEOLE-WindCube-Wake

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `AnemoCore (Analytic-Wake)` | `0.000` | `0.004` | `0.005` | `N_cal=150, N_test=150, Deficit_MAE=0.0333, L2=0.0780, kw=0.08` |
| `AnemoCore (Parabolic-ROM)` | `0.000` | `0.100` | `0.116` | `N_cal=150, N_test=150, Deficit_MAE=0.0333, L2=0.0781, kmix=0.01` |
| `AnemoCore (LBM-3D-LES)` | `0.000` | `187.637` | `344.682` | `N_cal=150, N_test=150, Deficit_MAE=0.0333, L2=0.0781, MLUPS=1.99, GridRSS=1.67MiB` |

## 2. Breakdown by Model / Engine

### `AnemoCore`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Weibull-MLE | `0.000` | `0.088` | `0.101` | `k~2.10, Warmup=3 (stable p99)` |
| [Tier I: Synthetic] PowerCurve-Proxy | `0.000` | `0.069` | `1.111` | `RMSE=6.051, MAE=4.364, R2=0.9804` |
| [Tier II: Real-World] Kelmarsh-SCADA | `0.000` | `0.038` | `0.213` | `RMSE=567.566, MAE=458.291, R2=0.0029` |
| [Tier II: Real-World] Penmanshiel-SCADA | `0.000` | `0.038` | `0.145` | `RMSE=315.872, MAE=217.095, R2=0.8064` |

### `LightGBM`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] PowerCurve-Proxy | `76.856` | `1.605` | `2.831` | `RMSE=1.662, MAE=1.327, R2=0.9985` |
| [Tier II: Real-World] Kelmarsh-SCADA | `33.524` | `2.340` | `3.779` | `RMSE=42.624, MAE=23.404, R2=0.9944` |
| [Tier II: Real-World] Penmanshiel-SCADA | `22.205` | `2.457` | `4.014` | `RMSE=28.528, MAE=15.864, R2=0.9984` |

### `NGBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] PowerCurve-Proxy | `603.700` | `18.346` | `20.430` | `RMSE=19.378, MAE=18.285, R2=0.7988` |
| [Tier II: Real-World] Kelmarsh-SCADA | `634.074` | `19.557` | `119.642` | `RMSE=270.400, MAE=232.671, R2=0.7737` |
| [Tier II: Real-World] Penmanshiel-SCADA | `710.530` | `19.471` | `20.705` | `RMSE=333.537, MAE=270.540, R2=0.7842` |

### `AnemoCore (A2_PW)`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier II: Real-World] LaHauteBorne-PW-AD | `0.000` | `0.136` | `0.227` | `A2_PW=35.8275` |

### `AnemoCore (Analytic-Wake)`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier II: Real-World] SMARTEOLE-WindCube-Wake | `0.000` | `0.004` | `0.005` | `N_cal=150, N_test=150, Deficit_MAE=0.0333, L2=0.0780, kw=0.08` |

### `AnemoCore (Parabolic-ROM)`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier II: Real-World] SMARTEOLE-WindCube-Wake | `0.000` | `0.100` | `0.116` | `N_cal=150, N_test=150, Deficit_MAE=0.0333, L2=0.0781, kmix=0.01` |

### `AnemoCore (LBM-3D-LES)`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier II: Real-World] SMARTEOLE-WindCube-Wake | `0.000` | `187.637` | `344.682` | `N_cal=150, N_test=150, Deficit_MAE=0.0333, L2=0.0781, MLUPS=1.99, GridRSS=1.67MiB` |

