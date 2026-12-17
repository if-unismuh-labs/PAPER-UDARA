"""Training LightGBM A/B (r = 50 km) menurut results/eksperimen_lightgbm_v1/konfigurasi.json.

Pemilihan baris, deduplikasi, daftar fitur, dan target dipakai ulang dari scripts/30_latih_ridge.py.
Keluaran (results/eksperimen_lightgbm_v1/):
  model_lgbm_{A,B}.txt, fitur_{A,B}.json, tuning.csv, riwayat_iterasi.parquet, waktu_training.csv,
  prediksi_validasi_r50.parquet (hanya LightGBM), prediksi_gabungan_validasi_r50.parquet (+ LI, IDW, Ridge),
  versi_paket.json, log_32.txt
Data uji 2024-2025 tidak dibaca.
"""
from __future__ import annotations

import importlib
import itertools
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
r30 = importlib.import_module("30_latih_ridge")

ROOT, DATA, KUNCI, sha = r30.ROOT, r30.DATA, r30.KUNCI, r30.sha
OUT = ROOT / "results/eksperimen_lightgbm_v1"
RIDGE = ROOT / "results/eksperimen_ridge_v1/prediksi_validasi_r50.parquet"
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def muat(fb):
    rcfg = json.loads((ROOT / "results/eksperimen_ridge_v1/konfigurasi.json").read_text())
    bag = []
    for s in rcfg["data"]["latih"]["sumber"]:
        f = DATA / "latih" / f"r50_{s}.parquet"
        bag.append(pd.read_parquet(f, columns=KUNCI + ["y", "y_resid_li"] + fb).assign(sumber=s))
        log(f"latih {s}: {len(bag[-1]):,} baris, sha256 {sha(f)[:16]}")
    latih = pd.concat(bag, ignore_index=True)
    n0 = len(latih)
    latih, nd = r30.dedup(latih, ["y", "y_resid_li"] + fb, "latih")
    log(f"latih: {n0:,} -> {len(latih):,} baris ({nd:,} salinan identik dibuang)")
    val = []
    for s in rcfg["data"]["validasi"]["sumber"]:
        kol = list(dict.fromkeys(KUNCI + ["jenis_blok", "y", "y_resid_li"] + fb))
        d, _ = r30.dedup(pd.read_parquet(DATA / "validasi" / f"r50_{s}.parquet", columns=kol),
                         ["y", "y_resid_li"] + fb, s)
        val.append(d)
    return latih, pd.concat(val, ignore_index=True)


def main():
    cfg_path = OUT / "konfigurasi.json"
    cfg = json.loads(cfg_path.read_text())
    assert lgb.__version__ == cfg["versi_lightgbm"], lgb.__version__
    log("konfigurasi", cfg_path.relative_to(ROOT), sha(cfg_path))
    fa, fb = r30.fitur_kamus()
    fitur = {"A": fa, "B": fb}
    latih, val = muat(fb)
    assert len(latih) == cfg["n_baris_latih_wajib"]

    # urutan baris kanonik; validasi mengikuti urutan berkas prediksi Ridge agar bisa digabung 1:1
    latih = latih.sort_values(KUNCI, kind="stable").reset_index(drop=True)
    rp = pd.read_parquet(RIDGE)
    val = rp[KUNCI].merge(val, on=KUNCI, how="left", validate="1:1")
    assert val.y.notna().all() and np.allclose(val.y, rp.y)
    ep = (val.jenis_blok == "protokol").to_numpy()
    kode, _ = pd.factorize(val.block_id[ep])
    n_blok = np.bincount(kode)
    y_ep = val.y_resid_li.to_numpy(np.float64)[ep]
    log(f"validasi: {len(val):,} jam (protokol {ep.sum():,} pada {len(n_blok):,} blok, kontrol {(~ep).sum():,})")

    def feval(pred, _data):
        return "mae_rata_blok", float(np.mean(np.bincount(kode, np.abs(pred - y_ep)) / n_blok)), False

    ruang = cfg["ruang_pencarian"]
    kandidat = [dict(zip(ruang, v)) for v in itertools.product(*ruang.values())]
    y_tr = latih.y_resid_li.to_numpy(np.float64)
    tuning, riwayat, hasil = [], [], {}
    for konf in ("A", "B"):
        dtr = lgb.Dataset(latih[fitur[konf]].to_numpy(np.float64), y_tr, feature_name=fitur[konf],
                          free_raw_data=False, params={"max_bin": cfg["parameter_tetap"]["max_bin"]})
        X_ep = val.loc[ep, fitur[konf]].to_numpy(np.float64)
        dva = lgb.Dataset(X_ep, y_ep, reference=dtr)
        for ki, hp in enumerate(kandidat):
            par = {**cfg["parameter_tetap"], **hp}
            rek: dict = {}
            t0 = time.perf_counter()
            bst = lgb.train(par, dtr, num_boost_round=cfg["iterasi_maksimum"], valid_sets=[dva], valid_names=["ep"],
                            feval=feval, callbacks=[lgb.early_stopping(cfg["early_stopping"]["kesabaran"], verbose=False),
                                                    lgb.record_evaluation(rek)])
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
            urut = (row["skor_bulat4"], hp["num_leaves"], -hp["min_data_in_leaf"], it,
                    ruang["objective"].index(hp["objective"]))
            if konf not in hasil or urut < hasil[konf][0]:
                hasil[konf] = (urut, ki, bst, it)
        _, ki, bst, it = hasil[konf]
        bst.save_model(str(OUT / f"model_lgbm_{konf}.txt"), num_iteration=it)
        (OUT / f"fitur_{konf}.json").write_text(json.dumps(fitur[konf], indent=1))
        log(f"{konf}: kandidat terpilih k{ki} {kandidat[ki]}, iterasi {it}")

    tb = pd.DataFrame(tuning)
    tb["terpilih"] = [hasil[r.konfigurasi][1] == r.kandidat for r in tb.itertuples()]
    tb.to_csv(OUT / "tuning.csv", index=False)
    pd.concat(riwayat).to_parquet(OUT / "riwayat_iterasi.parquet", index=False)
    tb[["konfigurasi", "kandidat", "iterasi_dijalankan", "detik_fit"]].assign(n_baris_latih=len(latih)) \
        .to_csv(OUT / "waktu_training.csv", index=False)

    # --- prediksi dengan model tersimpan + cek reproduksi ---
    pred = val[KUNCI + ["jenis_blok", "y", "li"]].copy()
    for konf in ("A", "B"):
        _, ki, bst, it = hasil[konf]
        X = val[fitur[konf]].to_numpy(np.float64)
        r_mem = bst.predict(X, num_iteration=it)
        muat_ulang = lgb.Booster(model_file=str(OUT / f"model_lgbm_{konf}.txt"))
        assert muat_ulang.feature_name() == fitur[konf]
        r_file = muat_ulang.predict(X)
        dmax = float(np.abs(r_mem - r_file).max())
        log(f"{konf}: reproduksi model dimuat ulang, selisih maksimum = {dmax}")
        assert dmax == 0.0
        pred[f"resid_lgbm_{konf}"] = r_file
        pred[f"yhat_LGBM{konf}"] = val.li.to_numpy(np.float64) + r_file
    pred.to_parquet(OUT / "prediksi_validasi_r50.parquet", index=False)
    gab = rp.merge(pred[KUNCI + ["yhat_LGBMA", "yhat_LGBMB"]], on=KUNCI, how="left", validate="1:1")
    gab.to_parquet(OUT / "prediksi_gabungan_validasi_r50.parquet", index=False)

    paket = {p: version(p) for p in ("lightgbm", "numpy", "pandas", "scikit-learn", "scipy", "pyarrow")}
    paket.update({"python": sys.version, "platform": platform.platform(), "cpu": len(__import__("os").sched_getaffinity(0))})
    (OUT / "versi_paket.json").write_text(json.dumps(paket, indent=2))
    (OUT / "log_32.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
