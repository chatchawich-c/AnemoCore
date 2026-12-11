## Converged Physical Validation: SMARTEOLE + WindCube Lidar (`10.5281/zenodo.7342466`)

- **Protocol:** Strict Out-of-Sample (`N_cal = 182`, `N_test = 183`, `SEED = 42`), `96 x 48 x 40` 3D LBM-LES (`1,600` convective flush-through steps, `tau0 = 0.54`, `u_inlet = 0.08`, Trilinear Interpolation)
- **Formal Certificates (`emit_smt2` / `emit_lean4`):** `PASS` | **Process Peak RSS:** `199.99 MiB` | **Yaw Steering Deficit Delta (Obs vs LBM-3D):** `-0.0297` vs `-0.0054`

| Engine | Out-of-Sample `Deficit_MAE` | Out-of-Sample `L2 / RMSE` | Wall-Clock (ms) | `MLUPS` |
| :--- | ---: | ---: | ---: | ---: |
| `AnemoCore (Analytic-Wake)` | `0.0316` | `0.0880` | `15.03` | — |
| `AnemoCore (Parabolic-ROM)` | `0.0726` | `0.0906` | `25.73` | — |
| `AnemoCore (LBM-3D-LES Converged)` | `0.0896` | `0.1035` | `235950.02` | `2.50` |
