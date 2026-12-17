# Protokol dataset v5

Ditetapkan 13 Desember 2026. Revisi ini melanjutkan [protokol kelayakan v4](../kelayakan_v4/protokol_kelayakan_v4.md). Semua isi v4 tetap berlaku: parameter episode, aturan (12), blok kontrol, klaster, dan β = 2. Protokol ini menambahkan definisi dataset fitur untuk konfigurasi A dan B.

Status: **dataset latih dan validasi dikunci. Set uji 2024–2025 belum dibentuk.** Set uji akan dibentuk dengan skrip dan aturan yang sama persis setelah protokol ini disetujui.

## 1. Keputusan tahap 1–2 (disetujui peneliti, 13 Des 2026)

| Kode | Keputusan |
|---|---|
| D1 | Konteks K = 6 jam di tiap sisi blok, dipotong pada batas split. Jam yang tidak valid → NaN, dengan penanda `pra_n_valid6` / `pasca_n_valid6`. Tidak ada blok yang dibuang karena konteks kurang. |
| D2 | Baris latih berasal dari tiga sumber: `episode_geser` (posisi puncak *i* diundi seragam 0..L−1), `kontrol` (v4), dan `acak` (satu per stasiun × bulan × L × r). Ketiganya tidak dibobot. Validasi hanya memakai blok `protokol` (posisi tetap ¼, ½, ¾) dan `kontrol`. |
| D3 | Fitur tetangga mencakup ringkasan serentak dan 3 tetangga terdekat yang valid (nilai dan jarak). |
| D4 | Target model adalah `y_resid_li` = y − interpolasi linear. Kolom `y` tetap disimpan untuk evaluasi. |

## 2. Fitur

Kamus lengkap ada di `kamus_fitur.csv`.

- **Konfigurasi A (21 fitur):**
  - tepi blok (2);
  - interpolasi linear (1);
  - konteks sebelum dan sesudah blok (8);
  - posisi di dalam blok (4);
  - kalender lokal (6), dihitung dari jam GMT + GMT Offset EPA.
- **Konfigurasi B:** A ditambah 18 fitur tetangga dalam radius r:
  - ringkasan serentak (6), porsi tetangga ≥ θ (1);
  - perubahan relatif terhadap tepi (5);
  - 3 tetangga terdekat (6).
- **Kolom yang dilarang menjadi fitur:** `y`, `y_resid_li`, `episode_id`, `tipe`, `posisi`, `i_puncak`, `xi`, `y_maks_blok`, dan semua kolom kunci.
- **Sumber jam:**
  - Fitur A hanya membaca target di [τ−6, τ−1] dan [τ+L, τ+L+5].
  - Fitur B membaca tetangga di [τ−1, τ+L].
  - Nilai target di dalam blok tidak pernah dibaca untuk membentuk fitur.

## 3. Komposisi dataset

| Periode | r | Jenis blok | Blok fisik | Baris per jam | Rata-rata y (µg/m³) | % jam y ≥ 35,5 |
|---|---|---|---:|---:|---:|---:|
| Latih | 50 | episode_geser | 34.232 | 468.390 | 35,34 | 41,73 |
| | | acak | 60.838 | 851.040 | 8,11 | 0,96 |
| | | kontrol | 60.805 | 850.548 | 7,32 | 0,00 |
| Latih | 100 | episode_geser | 56.936 | 782.334 | 35,94 | 41,69 |
| | | acak | 100.648 | 1.408.080 | 7,90 | 0,98 |
| | | kontrol | 100.600 | 1.407.276 | 7,12 | 0,00 |
| Validasi | 50 | protokol | 23.545 | 324.600 | 41,56 | 48,91 |
| | | kontrol | 12.619 | 176.598 | 7,39 | 0,00 |
| Validasi | 100 | protokol | 37.145 | 511.932 | 41,87 | 48,74 |
| | | kontrol | 20.833 | 291.498 | 7,34 | 0,00 |

Catatan komposisi:
- **Entri episode:** `episode_geser` latih 50 km berasal dari 34.282 entri episode. Di validasi, blok `protokol` berasal dari 23.632 entri (50 km) dan 37.270 entri (100 km). Beberapa entri berbagi blok fisik yang sama.
- **Porsi baris latih berisi puncak:** blok episode hanya 22% dari baris latih (50 km), sehingga model juga melihat blok tanpa puncak.
- **Nilai ekstrem:** nilai tertinggi di data latih mencapai 1.465,3 µg/m³ (100 km) dan 979,0 µg/m³ (50 km). Nilai ≥ 500 µg/m³ tidak dibuang (sesuai keputusan QC). Ini perlu diperhatikan saat memilih loss atau transformasi target di tahap model.

## 4. Nilai kosong per fitur

Rincian ada di `nilai_kosong_fitur.csv`.

- **Hanya dua fitur yang punya nilai kosong:** `pra_kemiringan6` (0,05–0,11%) dan `pasca_kemiringan6` (0,02–0,10%). Penyebabnya, kemiringan butuh minimal 2 jam valid di jendela konteks.
- **Fitur lain terisi penuh**, termasuk fitur tetangga yang memerlukan nilai tepi (0% kosong).
- **Konsekuensinya**, aturan pengisian nilai kosong untuk Ridge dan MLP hanya menyentuh kurang dari 0,11% baris.

## 5. Uji kebocoran dan integritas

Rincian ada di `uji_kebocoran.csv`. Hasilnya **semua lulus**:

| Uji | Isi |
|---|---|
| U1 | Perturbasi nilai target di dalam blok → 39 fitur A+B tidak berubah. Diuji pada 410 blok × 10 berkas, 0 gagal. |
| U2 | Perturbasi nilai tetangga di dalam blok → 21 fitur A tidak berubah. 0 gagal. |
| U3 | Fitur di berkas sama dengan fitur yang dihitung ulang dari grid. 0 gagal. |
| U4 | Setiap entri punya L baris dengan `k_jam` 0..L−1, dan A/B berbagi baris yang sama. |
| U5 | Semua jam berada di dalam split, termasuk blok yang paling dekat dengan batas split. |
| U6 | Kedua tepi blok selalu valid, dan minimal 3 tetangga valid di setiap baris. |
| U7 | Ketujuh pasangan yang diputus tidak pernah muncul sebagai tetangga. |
| U8 | Kolom target dan evaluasi tidak ada di daftar fitur. |

## 6. Manifest

| Berkas | Baris | SHA-256 |
|---|---:|---|
| latih/r50_episode_geser.parquet | 468.390 | 2f24b1db1c3c69a88d718ceee08873f278878954ad9a4c7ac66449b6d4a1b3a8 |
| latih/r50_acak.parquet | 851.040 | 054f3390be37bd135c529801262128c150edea2778039af553ed754d0954bd6f |
| latih/r50_kontrol.parquet | 850.548 | 12b1331daa1348b6438f4f309eeac4d537e868cf6ef27396d313dc1c7393da07 |
| latih/r100_episode_geser.parquet | 782.334 | 79808ac96c8fb03fda137c829f3b213a8f79984a8ac6e11826e3a6dc2d8345ef |
| latih/r100_acak.parquet | 1.408.080 | c2b4b478393b290112fbe60bfeeaff96b6b94ffaf84d5ef20670dc85a3b10a99 |
| latih/r100_kontrol.parquet | 1.407.276 | f9f073f2ae14c48cdb0eeb1284d88f17f6b6aa2d4f3de8b185ec6ad829c3fe0a |
| validasi/r50_protokol.parquet | 324.600 | 68f9d8681ace2abcac6319940de8ac266c6de00b95bbee2473fb9b8f8af67112 |
| validasi/r50_kontrol.parquet | 176.598 | bb374ff3265023c198ffcd53221f46be5b22319a3ddae576a629a26d5c2d7cc5 |
| validasi/r100_protokol.parquet | 511.932 | 4c35d4b7a6d03377a0a5ac3c1a29785ac763a104d012dc606f17de2493f8220a |
| validasi/r100_kontrol.parquet | 291.498 | c1d83e331053d60272f0a4675da5426c0d125244d03633b0558892d8f8d07b19 |

**Kode dan dokumen:**

| Berkas | SHA-256 |
|---|---|
| scripts/fitur_dataset.py | 5bbe27bcb4c9442165270a93186ff0497c6e63ad5e83c10df87c2568dcca8e7b |
| scripts/26_bangun_dataset.py | 2f2cdbd8cc2515aa21b5c51551b909cc170623085099ea598bd130d234331fab |
| scripts/27_uji_kebocoran_dataset.py | e76cc7ca10e5eee42c6bab9daa1533ddd5ebbfd1b6f313f2999cc2e5d1aa22f2 |
| scripts/28_manifest_dataset.py | 37c5dfd4b6706c9f60098739e5ba8d6772204932e405a36b9d0253fa163ba4c2 |
| results/dataset_v1/kamus_fitur.csv | bb0447526d2a425de8d0cb630edfa1ea4c76312112e0dbad976b221b945e2f24 |
| results/dataset_v1/uji_kebocoran.csv | 7e8e94bbe3860b55d6be9a574fd1f4c4b7ea2964b4cd4098e6bb836c3bc728f5 |

## 7. Rencana set uji (tahap 6–7)

Set uji dibentuk dengan skrip yang sama untuk periode 2024–2025:
- **Skrip 21:** episode dan blok protokol.
- **Skrip 23:** aturan (12) dan acuan maksimum blok, **tanpa** melaporkan metrik apa pun.
- **Skrip 24:** blok kontrol.
- **Skrip 25:** klaster.
- **Skrip 26–28:** fitur `protokol` dan `kontrol`, uji kebocoran, dan manifest.

Ringkasan yang boleh dilihat sebelum evaluasi hanya jumlah entri, blok, stasiun, dan hasil uji kebocoran.

## 8. Adendum 14 Desember 2026: protokol disetujui dan set uji dibentuk

Peneliti menyetujui protokol v5 pada 14 Desember 2026. Set uji 2024–2025 dibentuk dengan aturan yang sama, tanpa membuka metrik apa pun.

**Perubahan kode** hanya menambahkan periode `uji` (2024–2025) dan argumen pemilihan periode. Perilaku bawaannya tetap latih + validasi. Ringkasan periode uji ditulis ke berkas bersufiks `_uji`, sehingga ringkasan latih/validasi tidak tertimpa. Setelah perubahan ini, hash 10 berkas dataset latih dan validasi di manifest tetap sama.

**Jumlah set uji** (hanya hitungan):

| r | Entri L/R | Blok fisik unik | Episode | Stasiun | Lolos (12) | Blok kontrol | Klaster (hubung 50 km) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 35.577 (lokal 16.160 / regional 19.417) | 35.503 | 4.130 | 451 | 33.960 | 31.412 | 1.261 (terbesar 117 episode) |
| 100 | 54.047 (lokal 29.411 / regional 24.636) | 53.941 | 6.311 | 670 | 51.550 | 48.199 | 2.470 (terbesar 131 episode) |

- **Stasiun target:** 978.
- **Uji rekonstruksi sempurna:** lulus (0 galat pada semua entri yang lolos (12)).
- **Uji kebocoran U1–U8:** semua lulus (`uji_kebocoran_uji.csv`).

**Berkas dataset uji:**

| Berkas | Baris | SHA-256 |
|---|---:|---|
| uji/r50_protokol.parquet | 489.702 | 5332436f19d8275ef0a3cf0ef832eac1470d7001cabdaecba156a1c20eaa6702 |
| uji/r50_kontrol.parquet | 439.434 | 6f31e8989d9ca1c868aed8f08e2e483e8f262974c9673e3c5e7b497b90eb8e94 |
| uji/r100_protokol.parquet | 742.008 | 85a1fd8e8871300ecdf53b53c6eb952d8013f845322b5c8d3e3e10a66f79f33f |
| uji/r100_kontrol.parquet | 674.262 | 31924de1f0d8215bf09f82dcadc444f352d01be14751bb2792dc4a0ca2d7ed3d |

**Kode setelah adendum:**

| Berkas | SHA-256 |
|---|---|
| scripts/evaluasi_puncak.py | 6a5a36972c52ae8e98e42597c39a851dc05c4b2ea57cc99faa36331f947a1cf7 |
| scripts/21_kelayakan_v3.py | e1e82d9485bb1daf903db3e1af4fb61dd035f1d983029b25323135973ac05ce0 |
| scripts/23_uji_rekonstruksi_sempurna.py | 968f7dbe755f571d08afd9fef8045b0dd97a8b8a51b0193a9cba82a23a360c87 |
| scripts/24_blok_kontrol.py | d1b858284ad239abaaaafcdab94fb4d1c4d6a3f56daf1f23c7626eb8bf4de196 |
| scripts/25_klaster_bootstrap.py | afff441adfdb59fa0fe2c4e1cced5b33ed399365384b09ca25b3af74fb9625ad |
| scripts/26_bangun_dataset.py | c390167b09c100ab4d29b1f49523372f35b142787ec0aaa8fc3dc197d8d01a33 |
| scripts/27_uji_kebocoran_dataset.py | 4892fe41a9951728c32aad041feb28ff098d4fee6c45e98f22d70bfe4c5b3ebc |
| results/dataset_v1/manifest_dataset.csv (14 berkas) | cb659f5b4626230440c197a252d02b5b00795feabdaf7f0d09d98962973cd52d |

**Catatan disiplin data uji:** skrip 28 juga menghitung statistik deskriptif target (`komposisi_dataset.csv`) untuk berkas uji. Kolom target periode uji di berkas itu tidak dibuka dan tidak dipakai untuk keputusan apa pun sebelum evaluasi akhir.
