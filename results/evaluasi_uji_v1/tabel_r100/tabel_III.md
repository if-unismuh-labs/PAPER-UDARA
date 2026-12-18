**TABLE III – Test 2024–2025, r = 100 km**

| Method | Config. | Hourly MAE (µg/m³) | Hourly RMSE (µg/m³) | Peak magnitude abs. error (µg/m³) | Peak magnitude bias (µg/m³) | Peak timing abs. error (h) | Duration abs. error (h) | Missed episodes (%) | False alarms (% of control blocks) |
|---|---|---|---|---|---|---|---|---|---|
| Linear interpolation | – | 18.11 | 24.15 | 43.74 | -43.42 | 5.17 | 3.86 | 62.22 | 0.07 |
| IDW (β = 2) | – | 15.97 | 21.07 | 33.27 | -25.64 | 2.00 | 2.86 | 45.47 | 0.17 |
| Ridge | A | 17.60 | 23.46 | 41.80 | -41.30 | 4.57 | 3.67 | 54.64 | 0.08 |
| Ridge | B | 13.11 | 17.70 | 28.96 | -25.79 | 2.28 | 2.49 | 34.14 | 0.11 |
| Random forest | A | 15.66 | 21.17 | 37.10 | -36.02 | 3.36 | 3.06 | 39.58 | 0.38 |
| Random forest | B | 12.18 | 16.75 | 27.30 | -24.30 | 2.11 | 2.13 | 24.67 | 0.16 |
| XGBoost | A | 15.97 | 21.57 | 38.29 | -37.48 | 3.63 | 3.23 | 44.78 | 0.21 |
| XGBoost | B | 12.20 | 16.80 | 27.20 | -23.38 | 2.03 | 2.08 | 23.28 | 0.17 |
| LightGBM | A | 15.78 | 21.30 | 37.41 | -36.33 | 3.28 | 3.08 | 40.23 | 0.37 |
| LightGBM | B | 12.31 | 17.18 | 28.97 | -26.71 | 2.06 | 2.14 | 27.03 | 0.10 |
| MLP | A | 16.17 | 21.83 | 38.18 | -36.80 | 3.31 | 3.25 | 44.98 | 0.21 |
| MLP | B | 12.25 | 16.83 | 26.73 | -22.94 | 2.00 | 2.16 | 26.18 | 0.14 |

Test 2024–2025, r = 100 km. Hourly MAE/RMSE: mean over 53,941 unique physical outage blocks (each block weighted equally). Peak metrics and missed episodes: scenarios with ξ = 1 averaged within each episode, then episodes weighted equally (6,310 episodes: 3,453 local, 2,857 regional; 51,550 entries). False alarms: 48,199 control blocks. Per-entry values following (19) are in tabel_III.csv. Status of peak and false-alarm metrics: terverifikasi_rev08.
