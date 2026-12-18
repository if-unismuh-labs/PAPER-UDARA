**Tabel III (validasi 2023, r = 100 km)**

| Metode | MAE (µg/m³) | RMSE (µg/m³) | |galat besaran puncak| (µg/m³) | bias puncak (µg/m³) | galat waktu (jam) | galat durasi (jam) | terlewat (%) | |galat puncak| lokal (µg/m³) | |galat puncak| regional (µg/m³) | alarm palsu (n) | alarm palsu (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LI | 16.11 | 20.67 | 33.81 | -33.55 | 5.10 | 3.73 | 53.46 | 38.28 | 30.49 | 19 | 0.09 |
| IDW | 13.65 | 17.53 | 26.27 | -21.63 | 1.96 | 2.56 | 37.43 | 41.01 | 15.30 | 44 | 0.21 |
| Ridge A | 15.65 | 20.01 | 31.78 | -31.24 | 4.60 | 3.50 | 44.81 | 35.99 | 28.65 | 21 | 0.10 |
| Ridge B | 11.21 | 14.73 | 22.48 | -20.03 | 2.29 | 2.26 | 27.45 | 33.26 | 14.46 | 24 | 0.12 |
| LightGBM A | 14.23 | 18.38 | 28.45 | -27.30 | 3.42 | 2.99 | 32.26 | 31.93 | 25.87 | 93 | 0.45 |
| LightGBM B | 10.29 | 13.92 | 21.58 | -19.56 | 2.03 | 1.89 | 21.04 | 30.52 | 14.92 | 33 | 0.16 |
| XGBoost A | 14.37 | 18.57 | 29.03 | -28.19 | 3.74 | 3.11 | 36.28 | 33.07 | 26.02 | 57 | 0.27 |
| XGBoost B | 10.38 | 13.86 | 20.43 | -17.20 | 2.04 | 1.88 | 18.61 | 28.76 | 14.23 | 53 | 0.25 |
| Random Forest A | 13.96 | 18.10 | 27.81 | -26.59 | 3.49 | 2.94 | 31.54 | 31.79 | 24.85 | 93 | 0.45 |
| Random Forest B | 10.29 | 13.76 | 20.63 | -17.96 | 2.10 | 1.92 | 19.78 | 29.93 | 13.72 | 49 | 0.24 |
| MLP A | 14.16 | 18.34 | 28.23 | -26.75 | 3.39 | 3.10 | 36.21 | 32.41 | 25.12 | 59 | 0.28 |
| MLP B | 10.37 | 13.87 | 20.63 | -17.87 | 2.00 | 1.94 | 20.94 | 29.43 | 14.09 | 42 | 0.20 |

Periode: validasi 2023. Radius tetangga: 100 km. MAE/RMSE: rata-rata antarblok fisik (n = 37,145 blok). Metrik puncak: rata-rata skenario xi = 1 per episode, bobot setara antar-episode (n = 4,352 episode; 35,222 entri; lokal 1,856, regional 2,496). Alarm palsu: n = 20,833 blok kontrol. Status metrik puncak dan alarm palsu: sementara.
