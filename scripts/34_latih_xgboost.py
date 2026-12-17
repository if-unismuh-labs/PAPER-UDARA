"""Training XGBoost A/B (r = 50 km) menurut results/eksperimen_xgboost_v1/konfigurasi.json.

Pemilihan baris, deduplikasi, daftar fitur, target dipakai ulang dari skrip 30/32.
Keluaran (results/eksperimen_xgboost_v1/): model_xgb_{A,B}.json, fitur_{A,B}.json, tuning.csv, riwayat_iterasi.parquet,
waktu_training.csv, prediksi_validasi_r50.parquet, prediksi_gabungan_validasi_r50.parquet (8 metode),
versi_paket.json, log_34.txt. Data uji 2024-2025 tidak dibaca.
"""
from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
r30 = importlib.import_module("30_latih_ridge")
r32 = importlib.import_module("32_latih_lightgbm")

ROOT, KUNCI, sha = r30.ROOT, r30.KUNCI, r30.sha
OUT = ROOT / "results/eksperimen_xgboost_v1"
log = r32.log


def hash_kunci(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df[KUNCI], index=False).to_numpy().tobytes()).hexdigest()


def main():
    cfg = json.loads((OUT / "konfigurasi.json").read_text())
    assert xgb.__version__ == cfg["versi_xgboost"], xgb.__version__
    log("konfigurasi", sha(OUT / "konfigurasi.json"))
    fa, fb = r30.fitur_kamus()
    fitur = {"A": fa, "B": fb}
    latih, val = r32.muat(fb)
    assert len(latih) == cfg["n_baris_latih_wajib"]
    latih = latih.sort_values(KUNCI, kind="stable").reset_index(drop=True)
    rp = pd.read_parquet(ROOT / "results/eksperimen_ridge_v1/prediksi_validasi_r50.parquet")
    val = rp[KUNCI].merge(val, on=KUNCI, how="left", validate="1:1")
    ep = (val.jenis_blok == "protokol").to_numpy()
    kode, _ = pd.factorize(val.block_id[ep])
    n_blok = np.bincount(kode)
    y_ep = val.y_resid_li.to_numpy(np.float64)[ep]
    y_tr = latih.y_resid_li.to_numpy(np.float32)

    def metrik(pred, _d):
        return "mae_rata_blok", float(np.mean(np.bincount(kode, np.abs(pred.astype(np.float64) - y_ep)) / n_blok))

    ruang = cfg["ruang_pencarian"]
    kandidat = [dict(zip(ruang, v)) for v in itertools.product(*ruang.values())]
    tuning, riwayat, hasil, kunci_hash = [], [], {}, {}
    for konf in ("A", "B"):
        kunci_hash[konf] = hash_kunci(latih)
        dtr = xgb.QuantileDMatrix(latih[fitur[konf]].to_numpy(np.float32), y_tr, feature_names=fitur[konf],
                                  max_bin=cfg["parameter_tetap"]["max_bin"])
        dva = xgb.QuantileDMatrix(val.loc[ep, fitur[konf]].to_numpy(np.float32), y_ep, ref=dtr,
                                  feature_names=fitur[konf])
        for ki, hp in enumerate(kandidat):
            par = {**cfg["parameter_tetap"], **hp}
            rek: dict = {}
            t0 = time.perf_counter()
            bst = xgb.train(par, dtr, num_boost_round=cfg["iterasi_maksimum"], evals=[(dva, "ep")],
                            custom_metric=metrik, early_stopping_rounds=cfg["early_stopping"]["kesabaran"],
                            maximize=False, evals_result=rek, verbose_eval=False)
            dt = time.perf_counter() - t0
            sk = np.asarray(rek["ep"]["mae_rata_blok"])
            sb = np.round(sk, 4)
            it = int(np.flatnonzero(sb == sb.min())[0]) + 1
            row = {"konfigurasi": konf, "kandidat": ki, **hp, "iterasi_terbaik": it, "iterasi_dijalankan": len(sk),
                   "skor": float(sk[it - 1]), "skor_bulat4": float(sb[it - 1]), "detik_fit": dt,
                   "berhenti_dini": len(sk) < cfg["iterasi_maksimum"]}
            tuning.append(row)
            riwayat.append(pd.DataFrame({"konfigurasi": konf, "kandidat": ki, "iterasi": np.arange(1, len(sk) + 1),
                                         "mae_rata_blok": sk}))
            log(f"  {konf} k{ki} {hp} -> iter {it}/{len(sk)}  MAE rata blok {sk[it - 1]:.4f}  ({dt:.0f} s)")
            urut = (row["skor_bulat4"], hp["max_depth"], -hp["min_child_weight"], -hp["reg_lambda"], it)
            if konf not in hasil or urut < hasil[konf][0]:
                hasil[konf] = (urut, ki, bst[:it], it)
        _, ki, bst, it = hasil[konf]
        bst.save_model(str(OUT / f"model_xgb_{konf}.json"))
        (OUT / f"fitur_{konf}.json").write_text(json.dumps(fitur[konf], indent=1))
        log(f"{konf}: kandidat terpilih k{ki} {kandidat[ki]}, iterasi {it}")
    assert kunci_hash["A"] == kunci_hash["B"]
    log(f"kunci baris latih A = B: sha256 {kunci_hash['A']}")

    tb = pd.DataFrame(tuning)
    tb["terpilih"] = [hasil[r.konfigurasi][1] == r.kandidat for r in tb.itertuples()]
    tb.to_csv(OUT / "tuning.csv", index=False)
    pd.concat(riwayat).to_parquet(OUT / "riwayat_iterasi.parquet", index=False)
    tb[["konfigurasi", "kandidat", "iterasi_dijalankan", "detik_fit"]].assign(n_baris_latih=len(latih)) \
        .to_csv(OUT / "waktu_training.csv", index=False)
    terpilih = {k: {"kandidat": v[1], **kandidat[v[1]], "iterasi": v[3], **cfg["parameter_tetap"]} for k, v in hasil.items()}
    (OUT / "konfigurasi_terpilih.json").write_text(json.dumps(terpilih, indent=2))

    pred = rp[KUNCI + ["site_id", "jenis_blok", "k_jam", "L_jam", "y", "li"]].copy()
    li = val.li.to_numpy(np.float64)
    for konf in ("A", "B"):
        _, ki, bst, it = hasil[konf]
        dm = xgb.DMatrix(val[fitur[konf]].to_numpy(np.float32), feature_names=fitur[konf])
        r_mem = bst.predict(dm)
        ulang = xgb.Booster(model_file=str(OUT / f"model_xgb_{konf}.json"))
        assert ulang.feature_names == fitur[konf] and ulang.num_boosted_rounds() == it
        r_file = ulang.predict(dm)
        dmax = float(np.abs(r_mem - r_file).max())
        log(f"{konf}: reproduksi model dimuat ulang, selisih maksimum = {dmax}")
        assert dmax == 0.0
        pred[f"resid_xgb_{konf}"] = r_file
        pred[f"yhat_XGB{konf}"] = li + r_file.astype(np.float64)
    pred.to_parquet(OUT / "prediksi_validasi_r50.parquet", index=False)
    lg = pd.read_parquet(ROOT / "results/eksperimen_lightgbm_v1/prediksi_gabungan_validasi_r50.parquet")
    gab = lg.merge(pred[KUNCI + ["yhat_XGBA", "yhat_XGBB"]], on=KUNCI, how="left", validate="1:1")
    assert gab[["yhat_XGBA", "yhat_XGBB"]].notna().all().all()
    gab.to_parquet(OUT / "prediksi_gabungan_validasi_r50.parquet", index=False)

    paket = {p: version(p) for p in ("xgboost", "lightgbm", "numpy", "pandas", "scikit-learn", "scipy", "pyarrow")}
    paket.update({"python": sys.version, "platform": platform.platform(), "cpu": len(os.sched_getaffinity(0))})
    (OUT / "versi_paket.json").write_text(json.dumps(paket, indent=2))
    (OUT / "log_34.txt").write_text("\n".join(r32.LOG) + "\n")


if __name__ == "__main__":
    main()
