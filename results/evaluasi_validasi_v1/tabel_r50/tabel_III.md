**Tabel III (validasi 2023, r = 50 km)**

| Metode | MAE (µg/m³) | RMSE (µg/m³) | |galat besaran puncak| (µg/m³) | bias puncak (µg/m³) | galat waktu (jam) | galat durasi (jam) | terlewat (%) | |galat puncak| lokal (µg/m³) | |galat puncak| regional (µg/m³) | alarm palsu (n) | alarm palsu (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LI | 15.14 | 19.25 | 30.71 | -30.48 | 5.06 | 3.77 | 53.55 | 31.56 | 30.26 | 14 | 0.11 |
| IDW | 10.90 | 14.11 | 20.10 | -13.94 | 1.71 | 2.25 | 30.18 | 31.16 | 14.10 | 29 | 0.23 |
| Ridge A | 14.61 | 18.57 | 28.44 | -27.91 | 4.56 | 3.46 | 42.73 | 29.22 | 28.02 | 12 | 0.10 |
| Ridge B | 9.19 | 12.12 | 17.34 | -13.80 | 1.94 | 1.97 | 21.84 | 25.77 | 12.77 | 23 | 0.18 |
| LightGBM A | 13.22 | 16.95 | 25.16 | -23.83 | 3.37 | 2.97 | 30.96 | 25.43 | 25.01 | 54 | 0.43 |
| LightGBM B | 8.47 | 11.43 | 16.68 | -14.14 | 1.80 | 1.67 | 16.18 | 22.89 | 13.31 | 22 | 0.17 |
| XGBoost A | 13.46 | 17.25 | 25.82 | -24.79 | 3.71 | 3.09 | 34.77 | 26.53 | 25.44 | 28 | 0.22 |
| XGBoost B | 8.61 | 11.50 | 16.04 | -12.18 | 1.83 | 1.67 | 14.26 | 21.75 | 12.95 | 30 | 0.24 |
| Random Forest A | 13.02 | 16.78 | 24.72 | -23.37 | 3.49 | 2.90 | 29.86 | 25.39 | 24.36 | 56 | 0.44 |
| Random Forest B | 8.49 | 11.37 | 16.07 | -12.79 | 1.86 | 1.70 | 15.55 | 22.63 | 12.51 | 33 | 0.26 |
| MLP A | 13.22 | 17.00 | 24.51 | -22.17 | 3.46 | 2.96 | 31.69 | 25.10 | 24.19 | 65 | 0.52 |
| MLP B | 8.48 | 11.36 | 15.88 | -12.30 | 1.77 | 1.72 | 16.03 | 22.11 | 12.50 | 36 | 0.29 |

Periode: validasi 2023. Radius tetangga: 50 km. MAE/RMSE: rata-rata antarblok fisik (n = 23,545 blok). Metrik puncak: rata-rata skenario xi = 1 per episode, bobot setara antar-episode (n = 2,761 episode; 22,272 entri; lokal 971, regional 1,790). Alarm palsu: n = 12,619 blok kontrol. Status metrik puncak dan alarm palsu: sementara.
