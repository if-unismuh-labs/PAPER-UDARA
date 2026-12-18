"""Random Forest A/B (r = 50 km) menurut results/eksperimen_rf_v1/konfigurasi.json. Dapat dilanjutkan.

Keluaran: kandidat.jsonl, prediksi_kandidat/{A,B}_k{i}.parquet, model_rf_{A,B}.joblib, tuning.csv,
konfigurasi_terpilih.json, prediksi_validasi_r50.parquet, waktu_training.csv, versi_paket.json, log_35.txt
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eksperimen_umum as U  # noqa: E402

OUT = U.ROOT / "results/eksperimen_rf_v1"
LOGF = OUT / "log_35.txt"


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True)
    with open(LOGF, "a") as f:
        f.write(s + "\n")


def main():
    cfg = json.loads((OUT / "konfigurasi.json").read_text())
    log("mulai; konfigurasi sha256", U.sha(OUT / "konfigurasi.json"))
    fa, fb = U.fitur_kamus()
    fitur = {"A": fa, "B": fb}
    latih = U.muat_latih(50, log)
    val = U.muat_periode("validasi", 50, log)
    skor = U.SkorBlok(val)
    (OUT / "prediksi_kandidat").mkdir(exist_ok=True)
    ruang = cfg["ruang_pencarian"]
    kandidat = [dict(zip(ruang, v)) for v in itertools.product(*ruang.values())]
    selesai = {(r["konfigurasi"], r["kandidat"]): r for r in U.jsonl_baca(OUT / "kandidat.jsonl")}
    y_tr = latih.y_resid_li.to_numpy(np.float64)

    for konf in ("A", "B"):
        X_tr = latih[fitur[konf]].to_numpy(np.float32)
        X_va = val[fitur[konf]].to_numpy(np.float32)
        for ki, hp in enumerate(kandidat):
            if (konf, ki) in selesai:
                log(f"{konf} k{ki} sudah selesai, dilewati")
                continue
            pipe = Pipeline([("imputasi", SimpleImputer(strategy="median")),
                             ("rf", RandomForestRegressor(**cfg["parameter_tetap"], **hp))])
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            dt = time.perf_counter() - t0
            r = pipe.predict(X_va)
            s = skor(r)
            pd.DataFrame({"resid": r}).to_parquet(OUT / "prediksi_kandidat" / f"{konf}_k{ki}.parquet", index=False)
            row = {"konfigurasi": konf, "kandidat": ki, **hp, "skor": s, "skor_bulat4": round(s, 4), "detik_fit": dt,
                   "rss_puncak_gb": U.rss_puncak_gb()}
            urut = lambda x: (x["skor_bulat4"], -x["min_samples_leaf"], x["max_features"], x["kandidat"])
            terbaik = min([v for (k, _), v in selesai.items() if k == konf], key=urut, default=None)
            if terbaik is None or urut(row) < urut(terbaik):
                joblib.dump({"pipeline": pipe, "fitur": fitur[konf], "kandidat": ki, "hp": hp,
                             "prediksi": "li + pipeline.predict(X float32)"}, OUT / f"model_rf_{konf}.joblib", compress=3)
                row["disimpan_sebagai_terbaik"] = True
            U.jsonl_tambah(OUT / "kandidat.jsonl", row)
            selesai[(konf, ki)] = row
            log(f"{konf} k{ki} {hp}: MAE rata blok {s:.4f} ({dt:.0f} s, RSS puncak {row['rss_puncak_gb']:.1f} GB)")
            del pipe

    tb = pd.DataFrame(sorted(selesai.values(), key=lambda x: (x["konfigurasi"], x["kandidat"])))
    pred = U.kolom_prediksi(val)
    terpilih = {}
    for konf in ("A", "B"):
        g = tb[tb.konfigurasi == konf]
        g = g.assign(_u=list(zip(g.skor_bulat4, -g.min_samples_leaf, g.max_features, g.kandidat))).sort_values("_u")
        ki = int(g.kandidat.iloc[0])
        m = joblib.load(OUT / f"model_rf_{konf}.joblib")
        assert m["kandidat"] == ki, (konf, m["kandidat"], ki)
        # prediksi paralel sklearn menjumlahkan pohon dengan urutan tak tetap (selisih ~1e-14);
        # prediksi final memakai n_jobs = 1 agar deterministik dan dapat direproduksi persis
        m["pipeline"].named_steps["rf"].n_jobs = 1
        Xv = val[fitur[konf]].to_numpy(np.float32)
        r = m["pipeline"].predict(Xv)
        r_ulang = joblib.load(OUT / f"model_rf_{konf}.joblib")["pipeline"].set_params(rf__n_jobs=1).predict(Xv)
        r0 = pd.read_parquet(OUT / "prediksi_kandidat" / f"{konf}_k{ki}.parquet").resid.to_numpy()
        dmax, dpar = float(np.abs(r - r_ulang).max()), float(np.abs(r - r0).max())
        log(f"{konf}: terpilih k{ki} {kandidat[ki]}; muat ulang n_jobs=1 dua kali, selisih maksimum = {dmax}; "
            f"vs prediksi kandidat paralel = {dpar:.2e}")
        assert dmax == 0.0 and dpar < 1e-9
        pred[f"resid_rf_{konf}"] = r
        pred[f"yhat_RF{konf}"] = val.li.to_numpy(np.float64) + r
        terpilih[konf] = {"kandidat": ki, **kandidat[ki], **cfg["parameter_tetap"]}
    tb["terpilih"] = [terpilih[k]["kandidat"] == i for k, i in zip(tb.konfigurasi, tb.kandidat)]
    tb.to_csv(OUT / "tuning.csv", index=False)
    tb[["konfigurasi", "kandidat", "detik_fit", "rss_puncak_gb"]].assign(n_baris_latih=len(latih)) \
        .to_csv(OUT / "waktu_training.csv", index=False)
    (OUT / "konfigurasi_terpilih.json").write_text(json.dumps(terpilih, indent=2))
    pred.to_parquet(OUT / "prediksi_validasi_r50.parquet", index=False)
    paket = {p: version(p) for p in ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "pyarrow")}
    paket.update({"python": sys.version, "platform": platform.platform()})
    (OUT / "versi_paket.json").write_text(json.dumps(paket, indent=2))
    log("selesai")


if __name__ == "__main__":
    main()
