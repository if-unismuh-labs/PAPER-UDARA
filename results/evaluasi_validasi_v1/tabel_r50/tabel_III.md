**TABLE III – Validation 2023, r = 50 km**

| Method | Config. | Hourly MAE (µg/m³) | Hourly RMSE (µg/m³) | Peak magnitude abs. error (µg/m³) | Peak magnitude bias (µg/m³) | Peak timing abs. error (h) | Duration abs. error (h) | Missed episodes (%) | False alarms (% of control blocks) |
|---|---|---|---|---|---|---|---|---|---|
| Linear interpolation | – | 15.14 | 19.25 | 30.71 | -30.48 | 5.06 | 3.77 | 53.55 | 0.11 |
| IDW (β = 2) | – | 10.90 | 14.11 | 20.10 | -13.94 | 1.71 | 2.25 | 30.18 | 0.23 |
| Ridge | A | 14.61 | 18.57 | 28.44 | -27.91 | 4.56 | 3.46 | 42.73 | 0.10 |
| Ridge | B | 9.19 | 12.12 | 17.34 | -13.80 | 1.94 | 1.97 | 21.84 | 0.18 |
| Random forest | A | 13.02 | 16.78 | 24.72 | -23.37 | 3.49 | 2.90 | 29.86 | 0.44 |
| Random forest | B | 8.49 | 11.37 | 16.07 | -12.79 | 1.86 | 1.70 | 15.55 | 0.26 |
| XGBoost | A | 13.46 | 17.25 | 25.82 | -24.79 | 3.71 | 3.09 | 34.77 | 0.22 |
| XGBoost | B | 8.61 | 11.50 | 16.04 | -12.18 | 1.83 | 1.67 | 14.26 | 0.24 |
| LightGBM | A | 13.22 | 16.95 | 25.16 | -23.83 | 3.37 | 2.97 | 30.96 | 0.43 |
| LightGBM | B | 8.47 | 11.43 | 16.68 | -14.14 | 1.80 | 1.67 | 16.18 | 0.17 |
| MLP | A | 13.22 | 17.00 | 24.51 | -22.17 | 3.46 | 2.96 | 31.69 | 0.52 |
| MLP | B | 8.48 | 11.36 | 15.88 | -12.30 | 1.77 | 1.72 | 16.03 | 0.29 |

Validation 2023, r = 50 km. Hourly MAE/RMSE: mean over 23,545 unique physical outage blocks (each block weighted equally). Peak metrics and missed episodes: scenarios with ξ = 1 averaged within each episode, then episodes weighted equally (2,761 episodes: 971 local, 1,790 regional; 22,272 entries). False alarms: 12,619 control blocks. Per-entry values following (19) are in tabel_III.csv. Status of peak and false-alarm metrics: terverifikasi_rev08.
