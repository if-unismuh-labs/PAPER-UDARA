"""Kunci keputusan pemodelan sebelum skor 2024-2025 dibuka (langkah 5).

Membuat results/kunci_model_v1/manifest_kunci_<tanggal>.json (+ .csv) berisi, untuk setiap algoritma x konfigurasi x
radius: path dan SHA-256 artefak model, fitur, hiperparameter, praproses, iterasi/epoch, target, ambang episode,
definisi metrik, hash evaluator, hash data latih/validasi. Juga memverifikasi bahwa artefak terkunci mereproduksi
prediksi validasi tersimpan (selisih maksimum harus 0).
"""
from __future__ import annotations

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eksperimen_umum as U  # noqa: E402
import evaluasi_puncak as EP  # noqa: E402
import model_terkunci as MT  # noqa: E402

OUT = U.ROOT / "results/kunci_model_v1"
R = U.ROOT / "results"
PRED_VAL = {50: [R / "eksperimen_xgboost_v1/prediksi_gabungan_validasi_r50.parquet",
                 R / "eksperimen_rf_v1/prediksi_validasi_r50.parquet",
                 R / "eksperimen_mlp_v1/prediksi_validasi_r50.parquet"],
            100: [R / "sensitivitas_r100_v1/prediksi_gabungan_validasi_r100.parquet"]}


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(U.ROOT).as_posix()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tanggal = time.strftime("%Y-%m-%d")
    fa, fb = U.fitur_kamus()
    fitur = {"A": fa, "B": fb}
    cfg50 = MT.konfigurasi_50km()
    baris, cek = [], []
    for r in (50, 100):
        val = U.muat_periode("validasi", r)
        tersimpan = pd.concat([pd.read_parquet(f).set_index(U.KUNCI).filter(like="yhat_") for f in PRED_VAL[r]], axis=1)
        tersimpan = tersimpan.loc[:, ~tersimpan.columns.duplicated()]
        tersimpan = tersimpan.loc[pd.MultiIndex.from_frame(val[U.KUNCI])]
        for algo in MT.ALGO:
            for k in "AB":
                paths = MT.path_artefak_50km(algo, k) if r == 50 else \
                    MT.path_artefak_dir(R / "sensitivitas_r100_v1/model", algo, k)
                res = MT.prediksi_resid(algo, k, paths, val, fitur[k])
                res2 = MT.prediksi_resid(algo, k, paths, val, fitur[k])
                d_ulang = float(np.abs(res - res2).max())
                # prediksi tersimpan dihitung dengan urutan baris lain; BLAS dapat berbeda di digit terakhir (~1e-14)
                dmax = float(np.abs(val.li.to_numpy(np.float64) + res - tersimpan[f"yhat_{algo}{k}"].to_numpy()).max())
                cek.append({"r_km": r, "metode": f"{algo}{k}", "selisih_maks_muat_ulang_dua_kali": d_ulang,
                            "selisih_maks_vs_prediksi_validasi_tersimpan": dmax, "toleransi": 1e-9})
                assert d_ulang == 0.0 and dmax < 1e-9, (r, algo, k, d_ulang, dmax)
                baris.append({"r_km": r, "algoritma": algo, "konfigurasi": k, "n_fitur": len(fitur[k]),
                              "fitur": fitur[k], "hiperparameter": cfg50[(algo, k)],
                              "artefak": {n: rel(p) for n, p in paths.items()},
                              "sha256": {n: U.sha(p) for n, p in paths.items()},
                              "asal_hiperparameter": "dipilih pada validasi 2023 r = 50 km" if r == 50 else
                              "konfigurasi terpilih 50 km, dilatih ulang pada latih 100 km (kebijakan sensitivitas)"})
    manifest = {
        "tanggal_kunci": tanggal,
        "status": "TERKUNCI - semua keputusan pemodelan selesai sebelum skor 2024-2025 dibuka",
        "catatan_validasi": "validasi 2023 dipakai untuk pemilihan model (alpha, kandidat, iterasi/epoch); skor validasi bersifat optimistis",
        "data": {"latih": "2016-2022, episode_geser + acak + kontrol, dedup (block_id, t_gmt)",
                 "validasi": "2023, protokol + kontrol", "uji": "2024-2025 (belum dibaca saat penguncian)",
                 "sha256_berkas": {f.name + f"@{f.parent.name}": U.sha(f) for f in
                                   sorted((R / "dataset_v1/latih").glob("*.parquet")) +
                                   sorted((R / "dataset_v1/validasi").glob("*.parquet"))}},
        "target": "y_resid_li = y - li; y_hat = li + prediksi residual",
        "praproses": {"Ridge": "SimpleImputer(median) + StandardScaler, fit latih", "LGBM": "NaN native",
                      "XGB": "NaN native, float32", "RF": "SimpleImputer(median), fit latih, float32",
                      "MLP": "SimpleImputer(median) + StandardScaler fit latih; target distandardisasi (rata, sd latih)"},
        "ambang": {"theta_ug_m3": EP.THETA, "d_jam": EP.D, "g_jam": EP.G, "m_tetangga": EP.M, "beta_idw": EP.BETA},
        "metrik": {
            "MAE_RMSE": "per blok fisik unik, lalu rata-rata antarblok",
            "E_mag_bias": "maks y_hat di blok - y(t_p); E_mag = |bias|",
            "E_time": "|argmax_awal(y_hat) - t_p| (jam paling awal pada seri)",
            "E_dur": "| #jam y_hat >= theta - #jam y >= theta | di dalam blok",
            "terlewat": "maks y_hat < theta",
            "alarm_palsu": "episode_satu(y_hat) tidak kosong di blok kontrol (rentang b-a+1 >= d, jeda < g digabung)",
            "agregasi_utama": "rata skenario xi = 1 di dalam episode, lalu bobot setara antar-episode",
            "delta": "A - B (positif = fitur tetangga memperbaiki)"},
        "evaluator": {"scripts/evaluasi_puncak.py": U.sha(U.ROOT / "scripts/evaluasi_puncak.py"),
                      "scripts/31_evaluasi_prediksi.py": U.sha(U.ROOT / "scripts/31_evaluasi_prediksi.py"),
                      "scripts/model_terkunci.py": U.sha(U.ROOT / "scripts/model_terkunci.py"),
                      "status_metrik_puncak": "sementara (hash cocok adendum v5 §8; kesetaraan dengan teks persamaan "
                                              "Bab III belum terverifikasi; 143 uji perilaku lulus)"},
        "versi_paket": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "torch")},
        "model": baris,
    }
    f = OUT / f"manifest_kunci_{tanggal}.json"
    f.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    pd.DataFrame([{**{k: v for k, v in b.items() if k not in ("fitur", "hiperparameter", "artefak", "sha256")},
                   "artefak_model": b["artefak"]["model"], "sha256_model": b["sha256"]["model"],
                   "hiperparameter": json.dumps(b["hiperparameter"], default=str)} for b in baris]) \
        .to_csv(OUT / f"manifest_kunci_{tanggal}.csv", index=False)
    pd.DataFrame(cek).to_csv(OUT / "cek_reproduksi_validasi.csv", index=False)
    (OUT / "TERKINI.txt").write_text(f.name + "\n" + U.sha(f) + "\n")
    print(f"terkunci: {rel(f)} ({len(baris)} model) sha256 {U.sha(f)}")


if __name__ == "__main__":
    main()
