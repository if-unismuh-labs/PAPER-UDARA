**TABLE III – Validation 2023, r = 100 km**

| Method | Config. | Hourly MAE (µg/m³) | Hourly RMSE (µg/m³) | Peak magnitude abs. error (µg/m³) | Peak magnitude bias (µg/m³) | Peak timing abs. error (h) | Duration abs. error (h) | Missed episodes (%) | False alarms (% of control blocks) |
|---|---|---|---|---|---|---|---|---|---|
| Linear interpolation | – | 16.11 | 20.67 | 33.81 | -33.55 | 5.10 | 3.73 | 53.46 | 0.09 |
| IDW (β = 2) | – | 13.65 | 17.53 | 26.27 | -21.63 | 1.96 | 2.56 | 37.43 | 0.21 |
| Ridge | A | 15.65 | 20.01 | 31.78 | -31.24 | 4.60 | 3.50 | 44.81 | 0.10 |
| Ridge | B | 11.21 | 14.73 | 22.48 | -20.03 | 2.29 | 2.26 | 27.45 | 0.12 |
| Random forest | A | 13.96 | 18.10 | 27.81 | -26.59 | 3.49 | 2.94 | 31.54 | 0.45 |
| Random forest | B | 10.29 | 13.76 | 20.63 | -17.96 | 2.10 | 1.92 | 19.78 | 0.24 |
| XGBoost | A | 14.37 | 18.57 | 29.03 | -28.19 | 3.74 | 3.11 | 36.28 | 0.27 |
| XGBoost | B | 10.38 | 13.86 | 20.43 | -17.20 | 2.04 | 1.88 | 18.61 | 0.25 |
| LightGBM | A | 14.23 | 18.38 | 28.45 | -27.30 | 3.42 | 2.99 | 32.26 | 0.45 |
| LightGBM | B | 10.29 | 13.92 | 21.58 | -19.56 | 2.03 | 1.89 | 21.04 | 0.16 |
| MLP | A | 14.16 | 18.34 | 28.23 | -26.75 | 3.39 | 3.10 | 36.21 | 0.28 |
| MLP | B | 10.37 | 13.87 | 20.63 | -17.87 | 2.00 | 1.94 | 20.94 | 0.20 |

Validation 2023, r = 100 km. Hourly MAE/RMSE: mean over 37,145 unique physical outage blocks (each block weighted equally). Peak metrics and missed episodes: scenarios with ξ = 1 averaged within each episode, then episodes weighted equally (4,352 episodes: 1,856 local, 2,496 regional; 35,222 entries). False alarms: 20,833 control blocks. Per-entry values following (19) are in tabel_III.csv. Status of peak and false-alarm metrics: terverifikasi_rev08.
