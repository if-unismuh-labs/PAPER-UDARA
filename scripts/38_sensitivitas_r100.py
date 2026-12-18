"""Sensitivitas radius 100 km: latih ulang 5 algoritma x A/B dengan konfigurasi terpilih 50 km (tanpa tuning),
prediksi validasi 2023 r = 100 km. Mengikuti results/sensitivitas_r100_v1/kebijakan.json. Dapat dilanjutkan per model.

Keluaran: model/, prediksi_bagian/, prediksi_gabungan_validasi_r100.parquet, konfigurasi_dipakai.json,
waktu_training.csv, log_38.txt
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eksperimen_umum as U  # noqa: E402
import model_terkunci as MT  # noqa: E402

OUT = U.ROOT / "results/sensitivitas_r100_v1"
LOGF = OUT / "log_38.txt"


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True)
    with open(LOGF, "a") as f:
        f.write(s + "\n")


def main():
    log("mulai; kebijakan sha256", U.sha(OUT / "kebijakan.json"))
    (OUT / "model").mkdir(exist_ok=True)
    (OUT / "prediksi_bagian").mkdir(exist_ok=True)
    cfg = MT.konfigurasi_50km()
    (OUT / "konfigurasi_dipakai.json").write_text(json.dumps({f"{a}_{k}": v for (a, k), v in cfg.items()}, indent=2,
                                                            default=str))
    shutil.copyfile(U.ROOT / "results/eksperimen_mlp_v1/konfigurasi_terpilih.json", OUT / "model/MLP_konfigurasi.json")
    fa, fb = U.fitur_kamus()
    fitur = {"A": fa, "B": fb}
    latih = U.muat_latih(100, log)
    val = U.muat_periode("validasi", 100, log)
    waktu = U.jsonl_baca(OUT / "waktu.jsonl")
    sudah = {(w["algoritma"], w["konfigurasi"]) for w in waktu}
    for algo in MT.ALGO:
        for k in "AB":
            paths = MT.path_artefak_dir(OUT / "model", algo, k)
            fpred = OUT / "prediksi_bagian" / f"{algo}{k}.parquet"
            if (algo, k) in sudah and fpred.exists():
                log(f"{algo} {k} sudah selesai, dilewati")
                continue
            log(f"{algo} {k}: latih ulang dengan konfigurasi 50 km {cfg[(algo, k)]}")
            dt = MT.latih_tetap(algo, k, cfg[(algo, k)], latih, fitur[k], paths, log)
            r = MT.prediksi_resid(algo, k, paths, val, fitur[k])
            pd.DataFrame({"resid": r}).to_parquet(fpred, index=False)
            U.jsonl_tambah(OUT / "waktu.jsonl", {"algoritma": algo, "konfigurasi": k, "detik_fit": dt,
                                                 "n_baris_latih": len(latih), "rss_puncak_gb": U.rss_puncak_gb()})
            log(f"{algo} {k}: selesai ({dt:.0f} s)")
    pred = U.kolom_prediksi(val)
    li = val.li.to_numpy(np.float64)
    pred["yhat_LI"] = li
    pred["yhat_IDW"] = val.tet_idw.to_numpy(np.float64)
    for algo in MT.ALGO:
        for k in "AB":
            r0 = pd.read_parquet(OUT / "prediksi_bagian" / f"{algo}{k}.parquet").resid.to_numpy()
            r1 = MT.prediksi_resid(algo, k, MT.path_artefak_dir(OUT / "model", algo, k), val, fitur[k])
            dmax = float(np.abs(r0 - r1).max())
            log(f"{algo} {k}: reproduksi model dimuat ulang, selisih maksimum = {dmax}")
            assert dmax == 0.0
            pred[f"yhat_{algo}{k}"] = li + r0
    pred.to_parquet(OUT / "prediksi_gabungan_validasi_r100.parquet", index=False)
    pd.DataFrame(U.jsonl_baca(OUT / "waktu.jsonl")).to_csv(OUT / "waktu_training.csv", index=False)
    log("selesai")


if __name__ == "__main__":
    main()
