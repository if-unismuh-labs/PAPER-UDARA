"""Perbandingan LightGBM terkontrol: A dan B dengan hiperparameter identik (konfigurasi A terpilih, 93 iterasi).

Model A dipakai ulang dari results/eksperimen_lightgbm_v1; model B (L2, 255 leaves, min_data 1000) dilatih 93 iterasi
tanpa tuning. Keluaran: results/eksperimen_lightgbm_terkontrol_v1/
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
r30 = importlib.import_module("30_latih_ridge")
r32 = importlib.import_module("32_latih_lightgbm")

ROOT, KUNCI, sha = r30.ROOT, r30.KUNCI, r30.sha
SUMBER = ROOT / "results/eksperimen_lightgbm_v1"
OUT = ROOT / "results/eksperimen_lightgbm_terkontrol_v1"


def main():
    cfg = json.loads((OUT / "konfigurasi.json").read_text())
    par = dict(cfg["parameter"])
    n_iter = par.pop("num_boost_round")
    log = r32.log
    log("konfigurasi", sha(OUT / "konfigurasi.json"))
    fa, fb = r30.fitur_kamus()
    latih, val = r32.muat(fb)
    assert len(latih) == 2166300
    latih = latih.sort_values(KUNCI, kind="stable").reset_index(drop=True)
    rp = pd.read_parquet(ROOT / "results/eksperimen_ridge_v1/prediksi_validasi_r50.parquet")
    val = rp[KUNCI].merge(val, on=KUNCI, how="left", validate="1:1")

    # A: pakai ulang, periksa parameter
    mA = lgb.Booster(model_file=str(SUMBER / "model_lgbm_A.txt"))
    assert mA.num_trees() == n_iter and mA.feature_name() == fa
    teks = (SUMBER / "model_lgbm_A.txt").read_text()
    for k in ("objective", "num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction", "lambda_l2",
              "max_bin", "seed", "bagging_fraction", "bagging_freq"):
        v = par[k]
        v = {True: 1, False: 0}.get(v, v) if isinstance(v, bool) else v
        assert f"[{k}: {v if not isinstance(v, float) or v != int(v) else int(v)}]" in teks, k

    # B: latih 93 iterasi
    t0 = time.perf_counter()
    dtr = lgb.Dataset(latih[fb].to_numpy(np.float64), latih.y_resid_li.to_numpy(np.float64), feature_name=fb,
                      params={"max_bin": par["max_bin"]})
    mB = lgb.train(par, dtr, num_boost_round=n_iter)
    dt = time.perf_counter() - t0
    mB.save_model(str(OUT / "model_lgbm93_B.txt"))
    (OUT / "fitur_A.json").write_text(json.dumps(fa, indent=1))
    (OUT / "fitur_B.json").write_text(json.dumps(fb, indent=1))
    log(f"B dilatih {n_iter} iterasi dalam {dt:.1f} s")

    pred = rp[KUNCI + ["site_id", "jenis_blok", "k_jam", "L_jam", "y", "li"]].copy()
    li = val.li.to_numpy(np.float64)
    rA = mA.predict(val[fa].to_numpy(np.float64))
    rB_mem = mB.predict(val[fb].to_numpy(np.float64))
    rB = lgb.Booster(model_file=str(OUT / "model_lgbm93_B.txt")).predict(val[fb].to_numpy(np.float64))
    assert np.abs(rB - rB_mem).max() == 0.0
    lama = pd.read_parquet(SUMBER / "prediksi_validasi_r50.parquet")
    assert (lama[KUNCI].to_numpy() == val[KUNCI].to_numpy()).all() and np.abs(lama.resid_lgbm_A - rA).max() == 0.0
    pred["yhat_LGBM93A"], pred["yhat_LGBM93B"] = li + rA, li + rB

    # cek silang terhadap riwayat tuning kandidat B k3
    ep = (val.jenis_blok == "protokol").to_numpy()
    skor = pd.Series(np.abs(rB[ep] - val.y_resid_li.to_numpy(np.float64)[ep])).groupby(val.block_id[ep].to_numpy()) \
        .mean().mean()
    rw = pd.read_parquet(SUMBER / "riwayat_iterasi.parquet")
    acuan = rw.query("konfigurasi == 'B' and kandidat == 3 and iterasi == @n_iter").mae_rata_blok.iloc[0]
    log(f"cek silang B: skor ulang {skor:.8f} vs riwayat tuning {acuan:.8f} (selisih {abs(skor - acuan):.2e})")
    assert abs(skor - acuan) < 1e-6

    pred.to_parquet(OUT / "prediksi_validasi_r50.parquet", index=False)
    pd.DataFrame([{"model": "A", "sumber": "dipakai ulang", "detik_fit": np.nan},
                  {"model": "B", "sumber": "dilatih", "detik_fit": dt, "n_baris_latih": len(latih)}]) \
        .to_csv(OUT / "waktu_training.csv", index=False)
    (OUT / "log_33.txt").write_text("\n".join(r32.LOG) + "\n")


if __name__ == "__main__":
    main()
