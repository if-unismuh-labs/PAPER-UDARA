**TABLE III – Test 2024–2025, r = 50 km**

| Method | Config. | Hourly MAE (µg/m³) | Hourly RMSE (µg/m³) | Peak magnitude abs. error (µg/m³) | Peak magnitude bias (µg/m³) | Peak timing abs. error (h) | Duration abs. error (h) | Missed episodes (%) | False alarms (% of control blocks) |
|---|---|---|---|---|---|---|---|---|---|
| Linear interpolation | – | 18.73 | 25.12 | 45.93 | -45.58 | 5.20 | 3.91 | 61.95 | 0.07 |
| IDW (β = 2) | – | 14.48 | 19.40 | 29.32 | -19.91 | 1.80 | 2.49 | 35.83 | 0.18 |
| Ridge | A | 18.25 | 24.50 | 43.95 | -43.35 | 4.59 | 3.70 | 53.90 | 0.07 |
| Ridge | B | 12.37 | 16.85 | 26.36 | -21.64 | 1.97 | 2.21 | 27.74 | 0.09 |
| Random forest | A | 16.27 | 22.15 | 39.10 | -37.95 | 3.39 | 3.09 | 39.37 | 0.36 |
| Random forest | B | 11.74 | 16.32 | 26.20 | -22.35 | 1.89 | 1.91 | 20.00 | 0.17 |
| XGBoost | A | 16.51 | 22.46 | 40.14 | -39.21 | 3.62 | 3.24 | 44.07 | 0.24 |
| XGBoost | B | 11.77 | 16.39 | 26.32 | -21.67 | 1.85 | 1.88 | 19.00 | 0.17 |
| LightGBM | A | 16.35 | 22.19 | 39.10 | -37.73 | 3.25 | 3.10 | 39.25 | 0.34 |
| LightGBM | B | 11.82 | 16.64 | 27.82 | -24.82 | 1.85 | 1.93 | 22.03 | 0.10 |
| MLP | A | 16.78 | 22.78 | 39.45 | -37.14 | 3.39 | 3.18 | 41.45 | 0.27 |
| MLP | B | 11.72 | 16.28 | 26.00 | -21.98 | 1.82 | 1.94 | 20.82 | 0.17 |

Test 2024–2025, r = 50 km. Hourly MAE/RMSE: mean over 35,503 unique physical outage blocks (each block weighted equally). Peak metrics and missed episodes: scenarios with ξ = 1 averaged within each episode, then episodes weighted equally (4,129 episodes: 1,877 local, 2,252 regional; 33,960 entries). False alarms: 31,412 control blocks. Per-entry values following (19) are in tabel_III.csv. Status of peak and false-alarm metrics: terverifikasi_rev08.
