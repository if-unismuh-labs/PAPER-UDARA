# Protokol kelayakan episode v4

Ditetapkan 12 Desember 2026. Revisi ini menggantikan [protokol v3](../kelayakan_v3/protokol_kelayakan_v3.md). Semua isi v3 tetap berlaku, kecuali yang tercantum di §1. Peneliti menyetujui persamaan (12) sebagai aturan utama pemulihan puncak **episode target**. Status: **definisi sampel dan evaluasi dikunci; training belum dimulai**. Data 2024–2025 belum dipakai untuk keputusan apa pun.

## 0. Yang tidak berubah dari v3

- **Parameter episode:** θ = 35,5 µg/m³ (ambang operasional per jam), d = 3 jam, g = 2 jam, m = 3 tetangga melapor, q0 = 0,25, q1 = 0,50, jendela ±3 jam.
- **Radius tetangga:** r = 50 km (utama) dan 100 km (sensitivitas).
- **Blok:** posisi puncak i = ⌊f·L⌋ dengan f ∈ {0,75; 0,50; 0,25}. Syarat layak tetap sama, puncak seri tetap diambil dari jam paling awal, dan 7 hubungan pasangan dekat tetap diputus.
- **Sumber blok:** `results/kelayakan_v3/{latih,validasi}/blok.parquet` (tidak dihitung ulang).

## 1. Perubahan dari v3

| # | Bagian | v3 | v4 |
|---|---|---|---|
| 1 | Sampel utama pemulihan puncak | Hanya membuang blok yang punya jam episode di luar blok bernilai sama dengan puncak (687 entri, latih 50 km) | Persamaan (12): ξ_k = 1 bila tidak ada jam valid pada **selisih simetris** [a_e, b_e] △ B_k yang nilainya ≥ y(t_p). Aturan lama menjadi alasan A; alasan baru B adalah jam di dalam blok tetapi di luar episode e |
| 2 | Bukti makna (12) | — | Uji rekonstruksi sempurna (§2) |
| 3 | Metrik per jam (MAE/RMSE) | Belum ditetapkan | Memakai **semua** blok layak; tiap blok fisik unik dihitung sekali |
| 4 | Acuan sensitivitas | — | Maksimum observasi di dalam blok dan jam paling awalnya (`y_maks_blok`, `t_maks_blok_gmt`) |
| 5 | IDW utama | Pangkat belum ditetapkan | β = 2 |
| 6 | Alarm palsu | Belum ditetapkan | §4 |
| 7 | Klaster bootstrap | Belum ditetapkan | §5 |
| 8 | Persamaan Bab III | rev07 (22 persamaan) | rev08 (23 persamaan): interpolasi linear dihapus dari daftar persamaan, MR dan FA dipisah, aturan hubung klaster ditambahkan |

## 2. Uji rekonstruksi sempurna

Uji ini memakai ŷ_t = y_t untuk setiap jam blok, dan aturan maksimum seri yang sama (jam paling awal) di kedua sisi.

| Periode | r | Entri L/R | Lolos (12) | Bias ≠ 0 | \|bias\| ≠ 0 | Galat waktu ≠ 0 | MAE/RMSE/durasi ≠ 0 | Keluar dari (12) | Keluar dengan bias ≠ 0 (definisi episode) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| latih | 50 | 89.401 | 84.022 | 0 | 0 | 0 | 0 | 5.379 | 4.469 |
| latih | 100 | 143.864 | 134.904 | 0 | 0 | 0 | 0 | 8.960 | 7.568 |
| validasi | 50 | 23.632 | 22.272 | 0 | 0 | 0 | 0 | 1.360 | 1.196 |
| validasi | 100 | 37.270 | 35.222 | 0 | 0 | 0 | 0 | 2.048 | 1.817 |

**Hasil: LULUS.** Pada semua entri yang lolos (12), maksimum observasi di dalam blok sama dengan puncak e. Contoh nyata ada di `contoh_uji.csv` dan `_contoh_dua_episode.txt`.

## 3. Penyebut final dan tumpang tindih alasan

Rincian per tipe dan per L ada di `penyebut_final.csv`. Setelah (12), satu entri = satu blok fisik unik.

**Tumpang tindih alasan eksklusi:**

| Periode | r | A (aturan lama) | B total | B > | B = | A saja | B saja | A dan B | Keluar (12) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| latih | 50 | 687 | 4.720 | 4.469 | 741 | 659 | 4.692 | 28 | 5.379 |
| latih | 100 | 993 | 8.012 | 7.568 | 1.256 | 948 | 7.967 | 45 | 8.960 |
| validasi | 50 | 124 | 1.245 | 1.196 | 117 | 115 | 1.236 | 9 | 1.360 |
| validasi | 100 | 183 | 1.876 | 1.817 | 151 | 172 | 1.865 | 11 | 2.048 |

- **Total keluar = A + B − (A dan B).** Contoh latih 50 km: 687 + 4.720 − 28 = 5.379.
- **Isi B > (latih 50 km):** dari 4.469 entri, 2.385 memuat puncak episode lain yang lebih tinggi di stasiun yang sama. Sisanya memuat lonjakan pendek (< d jam) yang bukan episode, atau jam dari episode lain yang puncaknya berada di luar blok.

## 4. Alarm palsu (persamaan 20)

- **Blok kontrol:** dibuat per periode, r, stasiun target, bulan GMT, dan L ∈ {6, 12, 24}. Awal blok τ dipilih dari kandidat yang memenuhi kelima syarat ini:
  1. target valid di [τ−1, τ+L];
  2. tidak ada jam observasi ≥ θ di dalam blok;
  3. tidak ada jam episode target dalam [τ−24, τ+L−1+24];
  4. ≥ 3 tetangga dalam r valid di setiap jam blok;
  5. seluruh blok dan jam tepinya berada di dalam split.
- **Pemilihan:** satu blok per (stasiun, bulan, L, r), diambil acak seragam dengan seed `crc32("site|bulan|L|r")`.
- **Aturan alarm palsu:** rekonstruksi di dalam blok kontrol memuat episode menurut (2)–(3), yaitu ≥ 3 jam ≥ θ dengan jeda < 2 jam. Jendela evaluasinya hanya jam blok kontrol.
- **Penyebut FAR:** jumlah blok kontrol, |𝒦_c|.

| Periode | r | L = 6 | L = 12 | L = 24 | Total | Stasiun |
|---|---|---:|---:|---:|---:|---:|
| latih | 50 | 20.308 | 20.269 | 20.228 | 60.805 | 393 |
| latih | 100 | 33.600 | 33.527 | 33.473 | 100.600 | 643 |
| validasi | 50 | 4.209 | 4.208 | 4.202 | 12.619 | 390 |
| validasi | 100 | 6.953 | 6.945 | 6.935 | 20.833 | 632 |

- **Episode terlewat (19):** penyebutnya adalah entri sampel utama (ξ = 1).
- **CI FAR:** dihitung dengan bootstrap per stasiun, karena blok kontrol tidak terikat pada episode.

## 5. Klaster bootstrap (persamaan 22–23)

- **Unit:** episode yang punya ≥ 1 entri layak lokal/regional.
- **Jejak waktu:** F_e = [a_e−3, b_e+3] ∪ seluruh blok milik e.
- **Hubungan:** dua episode dihubungkan bila jejak waktunya beririsan **dan** jarak lokasinya ≤ 50 km (lokasi yang sama dihitung 0 km). Jarak memakai jarak sebenarnya, termasuk untuk 7 pasangan yang hubungan tetangganya diputus.
- **Klaster:** komponen terhubung. Jarak hubung 50 km yang sama dipakai untuk kedua radius analisis.
- **Pasangan A/B:** setiap klaster yang terambil membawa semua entrinya beserta hasil A dan B.

| Periode | r analisis | Klaster | Median ukuran (episode) | Terbesar (episode / entri / % entri) | Klaster terbesar |
|---|---|---:|---:|---|---|
| latih | 50 | 3.214 | 1 | 174 / 1.522 / 1,7% | 14,2 hari, 185 km, 22 lokasi, 1 negara bagian (mulai 18 Agu 2020) |
| latih | 100 | 6.186 | 1 | 152 / 1.324 / 0,9% | 9,0 hari, 244 km |
| validasi | 50 | 692 | 2 | 111 / 970 / 4,1% | 4,9 hari, 362 km, 7 negara bagian (mulai 27 Jun 2023) |
| validasi | 100 | 1.536 | 1 | 117 / 1.022 / 2,7% | 5,2 hari, 362 km |

**Pemeriksaan rantai:**
- Kalau episode dihubungkan dalam radius analisis 100 km, rantai menyatukan 672 episode California Agustus–September 2020 menjadi satu klaster: 36,2 hari, 893 km, 4,0% entri.
- Syarat jangkar |t_p − t_p'| ≤ 24 jam hanya sedikit mengurangi efek ini (32,7 hari).
- Karena itu jarak hubung dikunci pada 50 km.
- Dengan aturan ini pun, latih 50 km masih punya 44 klaster yang berentang > 7 hari. Klaster terbesar adalah periode asap California yang padat secara spasial (185 km, satu negara bagian). Penggabungan di sini bersifat konservatif: CI menjadi lebih lebar, bukan lebih sempit.
- Jumlah replikasi bootstrap belum ditetapkan.

## 6. Asal angka untuk Bab III (rev08)

| Angka | Sumber | Penyaringan |
|---|---|---|
| Praproses (71.601.212 baris; 60.363.737 / 56.173.276 lokasi–jam; 1.123 lokasi; 898 target) | `results/praproses/` | Tidak dipengaruhi pasangan maupun (12) |
| Episode, label, dan entri layak | v3 (`results/kelayakan_v3/`) | Sesudah 7 hubungan diputus |
| Entri lolos (12), uji rekonstruksi, blok kontrol, klaster | v4 (folder ini) | Sesudah 7 hubungan diputus dan aturan (12) |

## 7. Versi skrip dan keluaran (SHA-256)

| Berkas | SHA-256 |
|---|---|
| scripts/evaluasi_puncak.py | 4527ff6075c2708f53b285f840ea0b6e45d79ef80410e0280203f3e992495a77 |
| scripts/23_uji_rekonstruksi_sempurna.py | f42345f6d1435c88e1a493985313464dbb96ae3e926b8b4fe0a2edd2c8016cda |
| scripts/24_blok_kontrol.py | aba137de7cbe2d0ac22e210a58961fd6f7a43349e26ffa69965c4b705a6158a8 |
| scripts/25_klaster_bootstrap.py | 8cf199d497efd94c1efa55cb79d362d6431e4f26ed89957f21a389b6160aa0d5 |
| paper/alat/rumus_bab3_rev08.py | a5bad090b8498d97f03d88bd2498bbe05f0ddaaa169f1bfecf807efb50fd237c |
| paper/alat/tulis_bab3_rev08.py | f1e9fe8accd97002ee22382e948aae1b2d7feec3af3dab138205632b8f9d2439 |
| results/kelayakan_v4/uji_rekonstruksi_sempurna.csv | 6130d1ced74d26c4c75dd1f8db11f5eb8b9784803edc3a8b05f1c4ec05505466 |
| results/kelayakan_v4/penyebut_final.csv | a59116e011e82487afce11ba04bfc5ce0cc323f2162272beff77e4ab71756ce5 |

**Keluaran:**
- `{latih,validasi}/blok_evaluasi.parquet` (berisi ξ, alasan, acuan maksimum blok, dan hasil uji)
- `{latih,validasi}/blok_kontrol.parquet`
- `{latih,validasi}/klaster_episode.parquet`
- `uji_rekonstruksi_sempurna.csv`, `penyebut_final.csv`, `tumpang_alasan.csv`, `penyebut_kontrol.csv`, `ringkasan_klaster.csv`, `contoh_uji.csv`

## 8. Masih terbuka (tidak menghalangi uji di atas)

- Bobot ringkasan MAE/RMSE: rata-rata per blok atau gabungan semua jam.
- Fitur dan lag konfigurasi A/B.
- Aturan untuk konteks yang lebih panjang dari 1 jam tepi.
- Ruang hiperparameter dan arsitektur MLP.
- Jumlah replikasi bootstrap.
- Toleransi waktu ±δ (opsional).
