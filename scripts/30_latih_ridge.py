"""Training Ridge A/B (r = 50 km) menurut protokol dataset v5 dan konfigurasi results/eksperimen_ridge_v1/konfigurasi.json.

Keluaran (results/eksperimen_ridge_v1/):
  deduplikasi_latih.csv, tuning_alpha.csv, model_ridge_{A,B}.joblib, prediksi_validasi_r50.parquet,
  versi_paket.json, waktu_training.csv, log_30.txt
Evaluasi dilakukan terpisah oleh scripts/31_evaluasi_prediksi.py (bisa diulang tanpa melatih ulang).
Data uji 2024-2025 tidak dibaca.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/dataset_v1"
OUT = ROOT / "results/eksperimen_ridge_v1"
KUNCI = ["block_id", "t_gmt"]
LOG: list[str] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fitur_kamus() -> tuple[list[str], list[str]]:
    # kamus_fitur.csv memuat koma tak berkutip pada kolom deskripsi; tiga kolom pertama selalu utuh.
    baris = [l.split(",", 3)[:3] for l in (DATA / "kamus_fitur.csv").read_text().splitlines()[1:]]
    fa = [n for n, p, k in baris if p == "fitur" and k == "A"]
    fb = fa + [n for n, p, k in baris if p == "fitur" and k == "B"]
    assert len(fa) == 21 and len(fb) == 39
    return fa, fb


def dedup(df: pd.DataFrame, kolom_isi: list[str], nama: str) -> tuple[pd.DataFrame, int]:
    n_kunci = int(df.duplicated(KUNCI).sum())
    n_identik = int(df.duplicated(KUNCI + kolom_isi).sum())
    if n_kunci != n_identik:
        sys.exit(f"{nama}: {n_kunci - n_identik} jam duplikat dengan fitur/target berbeda; aturan dedup tidak berlaku.")
    return df.drop_duplicates(KUNCI).reset_index(drop=True), n_kunci


def mae_rata_blok(blok: np.ndarray, y: np.ndarray, yhat: np.ndarray) -> float:
    s = pd.Series(np.abs(yhat - y)).groupby(blok).mean()
    return float(s.mean())


def main():
    cfg_path = OUT / "konfigurasi.json"
    cfg = json.loads(cfg_path.read_text())
    assert cfg["radius_km"] == 50
    fa, fb = fitur_kamus()
    fitur = {"A": fa, "B": fb}
    log("konfigurasi", cfg_path.relative_to(ROOT), sha(cfg_path))

    # --- data latih ---------------------------------------------------------
    bag, dup_rows = [], []
    for s in cfg["data"]["latih"]["sumber"]:
        f = DATA / "latih" / f"r50_{s}.parquet"
        d = pd.read_parquet(f, columns=KUNCI + ["site_id", "jenis_blok", "y", "y_resid_li"] + fb)
        log(f"latih {s}: {len(d):,} baris, {d.block_id.nunique():,} blok fisik, sha256 {sha(f)[:16]}")
        bag.append(d.assign(sumber=s))
    latih = pd.concat(bag, ignore_index=True)
    n0 = len(latih)
    pasang = latih[latih.duplicated(KUNCI, keep=False)].groupby(KUNCI).sumber.agg(lambda x: "+".join(sorted(x)))
    for k, v in pasang.value_counts().items():
        dup_rows.append({"periode": "latih", "kombinasi_sumber": k, "kunci_jam": int(v), "salinan_berlebih": int(v)})
    latih, n_dup = dedup(latih, ["y", "y_resid_li"] + fb, "latih")
    log(f"latih gabungan: {n0:,} baris -> {len(latih):,} setelah dedup ({n_dup:,} salinan identik dibuang)")
    for s, g in latih.groupby("sumber"):
        log(f"  sesudah dedup, baris dipertahankan dari {s}: {len(g):,}")

    # --- data validasi ------------------------------------------------------
    val = []
    for s in cfg["data"]["validasi"]["sumber"]:
        f = DATA / "validasi" / f"r50_{s}.parquet"
        kol = list(dict.fromkeys(KUNCI + ["site_id", "jenis_blok", "k_jam", "L_jam", "y", "y_resid_li"] + fb))
        d = pd.read_parquet(f, columns=kol)
        nd = len(d)
        d, nk = dedup(d, ["y", "y_resid_li"] + fb, f"validasi {s}")
        log(f"validasi {s}: {nd:,} baris entri -> {len(d):,} jam fisik unik ({nk:,} jam dipakai bersama >1 entri)")
        dup_rows.append({"periode": "validasi", "kombinasi_sumber": f"{s} (antarentri)", "kunci_jam": nk,
                         "salinan_berlebih": nk})
        val.append(d)
    val = pd.concat(val, ignore_index=True)
    assert not val.duplicated(KUNCI).any()
    pd.DataFrame(dup_rows + [{"periode": "latih", "kombinasi_sumber": "TOTAL sebelum", "kunci_jam": n0,
                              "salinan_berlebih": np.nan},
                             {"periode": "latih", "kombinasi_sumber": "TOTAL sesudah", "kunci_jam": len(latih),
                              "salinan_berlebih": np.nan}]).to_csv(OUT / "deduplikasi_latih.csv", index=False)
    ep = (val.jenis_blok == "protokol").to_numpy()

    # --- tuning + model akhir -----------------------------------------------
    grid = cfg["tuning"]["grid_alpha"]
    tuning, waktu, model, prediksi_resid = [], [], {}, {}
    y_tr = latih.y_resid_li.to_numpy(np.float64)
    for konf in ("A", "B"):
        X_tr = latih[fitur[konf]].to_numpy(np.float64)
        X_va = val[fitur[konf]].to_numpy(np.float64)
        terbaik = None
        for a in grid:
            pipe = Pipeline([("imputasi", SimpleImputer(strategy="median")), ("skala", StandardScaler()),
                             ("ridge", Ridge(alpha=a, fit_intercept=True))])
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            dt = time.perf_counter() - t0
            r = pipe.predict(X_va)
            yhat = val.li.to_numpy(np.float64) + r
            skor = mae_rata_blok(val.block_id.to_numpy()[ep], val.y.to_numpy(np.float64)[ep], yhat[ep])
            tuning.append({"konfigurasi": konf, "alpha": a, "MAE_rata_blok_episode_val": skor,
                           "skor_bulat4": round(skor, 4), "detik_fit": dt})
            log(f"  {konf} alpha={a:<12g} MAE rata blok = {skor:.6f}  ({dt:.1f} s)")
            waktu.append({"konfigurasi": konf, "alpha": a, "detik_fit": dt, "n_baris_latih": len(X_tr),
                          "n_fitur": X_tr.shape[1]})
            kandidat = (round(skor, 4), -a)
            if terbaik is None or kandidat < terbaik[0]:
                terbaik = (kandidat, a, pipe, r)
        _, a_best, pipe, r = terbaik
        tb = pd.DataFrame([t for t in tuning if t["konfigurasi"] == konf])
        seri = tb[tb.skor_bulat4 == tb.skor_bulat4.min()].alpha.tolist()
        log(f"{konf}: alpha terpilih = {a_best:g} (alpha seri pada skor terbaik: {seri}); "
            f"di tepi grid: {a_best in (grid[0], grid[-1])}")
        model[konf], prediksi_resid[konf] = pipe, r
        joblib.dump({"pipeline": pipe, "fitur": fitur[konf], "alpha": a_best, "target": "y_resid_li",
                     "prediksi": "li + pipeline.predict(X)"}, OUT / f"model_ridge_{konf}.joblib")

    tb = pd.DataFrame(tuning)
    tb["terpilih"] = False
    for konf, m in model.items():
        tb.loc[(tb.konfigurasi == konf) & (tb.alpha == m.named_steps["ridge"].alpha), "terpilih"] = True
    tb.to_csv(OUT / "tuning_alpha.csv", index=False)
    pd.DataFrame(waktu).to_csv(OUT / "waktu_training.csv", index=False)

    # --- koefisien (skala terstandar) ---------------------------------------
    koef = []
    for konf, m in model.items():
        for f_, c in zip(fitur[konf], m.named_steps["ridge"].coef_):
            koef.append({"konfigurasi": konf, "fitur": f_, "koef_terstandar": c})
        koef.append({"konfigurasi": konf, "fitur": "(intersep)", "koef_terstandar": m.named_steps["ridge"].intercept_})
    pd.DataFrame(koef).to_csv(OUT / "koefisien.csv", index=False)

    # --- prediksi per jam ---------------------------------------------------
    pred = val[KUNCI + ["site_id", "jenis_blok", "k_jam", "L_jam", "y", "li", "tet_idw"]].copy()
    pred["resid_ridge_A"], pred["resid_ridge_B"] = prediksi_resid["A"], prediksi_resid["B"]
    pred["yhat_LI"] = pred.li.astype(np.float64)
    pred["yhat_IDW"] = pred.tet_idw.astype(np.float64)
    pred["yhat_RidgeA"] = pred.li.astype(np.float64) + pred.resid_ridge_A
    pred["yhat_RidgeB"] = pred.li.astype(np.float64) + pred.resid_ridge_B
    pred.to_parquet(OUT / "prediksi_validasi_r50.parquet", index=False)
    log(f"prediksi: {len(pred):,} jam fisik unik (protokol {ep.sum():,}, kontrol {(~ep).sum():,})")

    paket = {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "pyarrow", "duckdb", "pyproj")}
    paket.update({"python": sys.version, "platform": platform.platform(), "cpu": joblib.cpu_count()})
    (OUT / "versi_paket.json").write_text(json.dumps(paket, indent=2))
    (OUT / "log_30.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
