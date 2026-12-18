"""Menilai prediksi yang tersimpan (tanpa melatih ulang). Definisi metrik dari scripts/evaluasi_puncak.py.

Pemakaian: python scripts/31_evaluasi_prediksi.py [berkas_prediksi] [folder_keluaran] [--r=50|100] [--periode=validasi|uji]
  bawaan: results/eksperimen_ridge_v1/prediksi_validasi_r50.parquet -> results/eksperimen_ridge_v1/evaluasi/, r=50, validasi
Kolom metode = semua kolom berawalan `yhat_`.

Ringkasan utama:
  - per jam: MAE/RMSE per blok fisik unik, lalu rata-rata antarblok (pelengkap: gabungan semua jam)
  - puncak: rata-rata skenario xi = 1 di dalam episode, lalu bobot setara antar-episode (pelengkap: per entri)
  - alarm palsu: blok kontrol, persamaan (20); CI bootstrap per stasiun (v4 §4)
  - selisih A - B per episode; CI bootstrap per klaster peristiwa bila peta klaster tersedia (v4 §5)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluasi_puncak as ep  # noqa: E402

ROOT = ep.ROOT
SHA_V4 = "4527ff6075c2708f53b285f840ea0b6e45d79ef80410e0280203f3e992495a77"
SHA_V5_ADENDUM = "6a5a36972c52ae8e98e42597c39a851dc05c4b2ea57cc99faa36331f947a1cf7"
N_BOOT, SEED = 2000, 20261217
# (entri L/R, entri xi = 1, blok kontrol) menurut protokol v4 §2/§4 dan adendum v5 §8
PENYEBUT_ACUAN = {("validasi", 50): (23632, 22272, 12619), ("validasi", 100): (37270, 35222, 20833),
                  ("uji", 50): (35577, 33960, 31412), ("uji", 100): (54047, 51550, 48199)}
METRIK_EP = ["E_mag", "bias_mag", "E_time", "E_dur", "terlewat"]
METRIK_DELTA = METRIK_EP + ["MAE", "RMSE"]
BIN_TETANGGA = [(3, 4, "3-4"), (5, 9, "5-9"), (10, 10 ** 6, ">=10")]


def bin_tetangga(n: pd.Series) -> pd.Series:
    out = pd.Series(index=n.index, dtype=object)
    for lo, hi, lab in BIN_TETANGGA:
        out[(n >= lo) & (n <= hi)] = lab
    return out


def peta_klaster(kl: pd.DataFrame, r: int) -> pd.DataFrame:
    """Klaster peristiwa (pers. 22, hubung 50 km untuk kedua radius): r = 50 -> k_berantai; r = 100 -> k_berantai_hubung50."""
    kl = kl[kl.r_km.astype(int) == r]
    kol = "k_berantai" if r == 50 else "k_berantai_hubung50"
    if "klaster_id" in kl.columns:
        kol = "klaster_id"
    out = kl[["episode_id", kol]].rename(columns={kol: "klaster_id"})
    assert out.klaster_id.notna().all() and out.episode_id.is_unique
    return out


def berkas_klaster(periode: str) -> Path:
    return ROOT / f"results/kelayakan_v4/{periode}/klaster_episode.parquet"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def kelompok(df: pd.DataFrame, kunci: list[str]):
    df = df.sort_values(kunci + ["k_jam"], kind="stable").reset_index(drop=True)
    v = df[kunci].to_numpy()
    awal = np.flatnonzero(np.r_[True, (v[1:] != v[:-1]).any(axis=1)])
    return df, np.r_[awal, len(df)]


def eval_entri(p: pd.DataFrame, metode: list[str]) -> pd.DataFrame:
    df, b = kelompok(p, ["block_id", "episode_id", "posisi"])
    y = df.y.to_numpy(np.float64)
    tet = df.tet_n_valid.to_numpy(np.float64)
    yh = {m: df[f"yhat_{m}"].to_numpy(np.float64) for m in metode}
    meta = df.iloc[b[:-1]]
    baris = []
    for (i0, i1), r in zip(zip(b[:-1], b[1:]), meta.itertuples()):
        yy, ip = y[i0:i1], int(r.i_puncak)
        ims = ep.argmax_awal(yy)
        ntet = int(tet[i0:i1].min())
        for m in metode:
            u = ep.metrik_blok(yy, yh[m][i0:i1], 0, ip)
            s = ep.metrik_blok(yy, yh[m][i0:i1], 0, ims)
            baris.append({"block_id": r.block_id, "episode_id": r.episode_id, "posisi": r.posisi, "tipe": r.tipe,
                          "site_id": r.site_id, "L": int(r.L_jam), "xi": int(r.xi), "i_puncak": ip,
                          "i_maks_blok": ims, "n_tetangga_min": ntet, "y_puncak": float(yy[ip]), "metode": m, **u,
                          **{f"sens_{k}": v for k, v in s.items() if k not in ("MAE", "RMSE", "E_dur")}})
    return pd.DataFrame(baris)


def eval_kontrol(k: pd.DataFrame, metode: list[str]) -> pd.DataFrame:
    df, b = kelompok(k, ["block_id"])
    meta = df.iloc[b[:-1]]
    baris = []
    for (i0, i1), r in zip(zip(b[:-1], b[1:]), meta.itertuples()):
        for m in metode:
            baris.append({"block_id": r.block_id, "site_id": r.site_id, "L": int(r.L_jam), "metode": m,
                          "alarm_palsu": ep.episode_rekonstruksi_ada(df[f"yhat_{m}"].to_numpy(np.float64)[i0:i1])})
    return pd.DataFrame(baris)


def per_jam(pred: pd.DataFrame, metode: list[str], jenis: str):
    j = pred[pred.jenis_blok == jenis]
    blk_all, out = [], []
    for m in metode:
        e = j[f"yhat_{m}"].astype(np.float64) - j.y.astype(np.float64)
        blk = pd.DataFrame({"block_id": j.block_id, "L": j.L_jam.astype(int), "ae": e.abs(), "se": e ** 2}) \
            .groupby("block_id").agg(L=("L", "first"), n_jam=("ae", "size"), MAE=("ae", "mean"), MSE=("se", "mean"))
        blk["RMSE"] = np.sqrt(blk.MSE)
        blk_all.append(blk.drop(columns="MSE").assign(metode=m, jenis_blok=jenis).reset_index())
        for L in ["semua", 6, 12, 24]:
            bk = blk if L == "semua" else blk[blk.L == L]
            out.append({"jenis_blok": jenis, "metode": m, "L": L, "n_blok_fisik": len(bk), "n_jam": int(bk.n_jam.sum()),
                        "MAE_rata_blok": bk.MAE.mean(), "RMSE_rata_blok": bk.RMSE.mean(),
                        "MAE_gabungan_jam": (bk.MAE * bk.n_jam).sum() / bk.n_jam.sum(),
                        "RMSE_gabungan_jam": np.sqrt((bk.RMSE ** 2 * bk.n_jam).sum() / bk.n_jam.sum())})
    return pd.DataFrame(out), pd.concat(blk_all, ignore_index=True)


def ringkas(d: pd.DataFrame, unit: str, strata: list[str], awalan: str = "") -> pd.DataFrame:
    out = []
    for m, dm in d.groupby("metode", sort=False):
        for st in strata:
            for nilai, g in ([("semua", dm)] if st == "semua" else dm.groupby(st, sort=True)):
                row = {"metode": m, "strata": st, "nilai": nilai, f"n_{unit}": len(g)}
                if unit == "episode":
                    row["n_entri"] = int(g.n_skenario.sum())
                for k in METRIK_EP:
                    kk = k if k == "E_dur" else f"{awalan}{k}"
                    nama = "MR" if k == "terlewat" else k
                    row[f"{nama}_rata"] = g[kk].mean()
                    if k != "terlewat":
                        row[f"{nama}_median"] = g[kk].median()
                if unit == "entri":
                    row["n_terlewat"] = int(g[f"{awalan}terlewat"].sum())
                out.append(row)
    return pd.DataFrame(out)


def _bobot_bootstrap(n_unit: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n_unit, size=(N_BOOT, n_unit))
    return np.stack([np.bincount(r, minlength=n_unit) for r in idx]).astype(np.float64)


def bootstrap_klaster(pas: pd.DataFrame, peta: pd.DataFrame, strata: list[tuple[str, str]],
                      metrik: list[str]) -> pd.DataFrame:
    """Bootstrap berpasangan per klaster peristiwa (pers. 23). `pas` berisi kolom d_<metrik>, episode_id, dan kolom strata
    (satu baris per unit: episode atau entri). Satu set bobot klaster per replikasi dipakai bersama untuk semua strata dan
    metrik, sehingga pasangan A/B dan selisih antarstrata (mis. regional - lokal) tetap berpasangan."""
    pas = pas.merge(peta, on="episode_id", how="left", validate="m:1")
    assert pas.klaster_id.notna().all(), "ada episode tanpa klaster"
    kode, ids = pd.factorize(pas.klaster_id)
    W = _bobot_bootstrap(len(ids))
    out = []
    for k in metrik:
        x = pas[f"d_{k}"].to_numpy(float)
        rep = {}
        for kol, nilai in strata:
            m = np.ones(len(pas), bool) if kol == "semua" else (pas[kol] == nilai).to_numpy()
            if not m.any():
                continue
            S = np.bincount(kode[m], x[m], minlength=len(ids))
            N = np.bincount(kode[m], minlength=len(ids)).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                rep[(kol, nilai)] = (W @ S) / (W @ N)
            r_ = rep[(kol, nilai)]
            out.append({"strata": kol, "nilai": nilai, "metrik": k, "n_klaster": int((N > 0).sum()),
                        "n_unit": int(m.sum()), "selisih_A_min_B": float(S.sum() / N.sum()),
                        "CI95_bawah": np.nanquantile(r_, 0.025), "CI95_atas": np.nanquantile(r_, 0.975),
                        "replikasi_valid": int(np.isfinite(r_).sum()), "replikasi": N_BOOT, "seed": SEED})
        if ("tipe", "regional") in rep and ("tipe", "lokal") in rep:
            dd = rep[("tipe", "regional")] - rep[("tipe", "lokal")]
            g = pas.groupby("tipe")[f"d_{k}"].mean()
            out.append({"strata": "tipe", "nilai": "regional_min_lokal", "metrik": k, "n_klaster": len(ids),
                        "n_unit": len(pas), "selisih_A_min_B": float(g["regional"] - g["lokal"]),
                        "CI95_bawah": np.nanquantile(dd, 0.025), "CI95_atas": np.nanquantile(dd, 0.975),
                        "replikasi_valid": int(np.isfinite(dd).sum()), "replikasi": N_BOOT, "seed": SEED})
    return pd.DataFrame(out)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def korelasi_peringkat(blk: pd.DataFrame, epi: pd.DataFrame, blok_ke_ep: pd.DataFrame, peta: pd.DataFrame | None,
                       metode: list[str]) -> dict:
    """RQ4: korelasi Spearman antara peringkat metode menurut MAE per jam (rata antarblok) dan menurut |galat besaran
    puncak| (bobot episode). CI: bootstrap klaster peristiwa yang sama untuk blok dan episode."""
    mae = blk.pivot(index="block_id", columns="metode", values="MAE")[metode]
    emag = epi.pivot(index="episode_id", columns="metode", values="E_mag")[metode]
    rho = spearman(mae.mean().to_numpy(), emag.mean().to_numpy())
    hasil = {"n_metode": len(metode), "spearman_rho": rho, "peringkat_MAE": list(mae.mean().sort_values().index),
             "peringkat_E_mag": list(emag.mean().sort_values().index)}
    if peta is None:
        hasil["CI95"] = None
        return hasil
    be = blok_ke_ep.drop_duplicates("block_id").merge(peta, on="episode_id", how="left")
    kb = mae.index.to_series().map(be.set_index("block_id").klaster_id)
    ke = emag.index.to_series().map(peta.set_index("episode_id").klaster_id)
    assert kb.notna().all() and ke.notna().all()
    ids = pd.Index(pd.unique(pd.concat([kb, ke])))
    cb, ce = ids.get_indexer(kb), ids.get_indexer(ke)
    W = _bobot_bootstrap(len(ids))
    Sb = np.stack([np.bincount(cb, mae[m].to_numpy(), minlength=len(ids)) for m in metode], 1)
    Nb = np.bincount(cb, minlength=len(ids)).astype(float)
    Se = np.stack([np.bincount(ce, emag[m].to_numpy(), minlength=len(ids)) for m in metode], 1)
    Ne = np.bincount(ce, minlength=len(ids)).astype(float)
    mb, me = (W @ Sb) / (W @ Nb)[:, None], (W @ Se) / (W @ Ne)[:, None]
    reps = np.array([spearman(mb[i], me[i]) for i in range(len(W))])
    hasil.update(CI95=[float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))], replikasi=N_BOOT, seed=SEED)
    return hasil


def bootstrap_far_stasiun(dk: pd.DataFrame, model_ab: list[str]) -> pd.DataFrame:
    """CI FAR dan ΔFAR = FAR_A - FAR_B dengan bootstrap per stasiun (v4 §4), bobot stasiun sama untuk semua metode."""
    kode, ids = pd.factorize(dk.site_id)
    dk = dk.assign(_s=kode)
    W = _bobot_bootstrap(len(ids))
    rep, out = {}, []
    for m, g in dk.groupby("metode", sort=False):
        a = np.bincount(g._s, g.alarm_palsu.astype(float), minlength=len(ids))
        n = np.bincount(g._s, minlength=len(ids)).astype(float)
        rep[m] = (W @ a) / (W @ n)
        out.append({"besaran": "FAR", "metode": m, "n_stasiun": int((n > 0).sum()), "n_blok_kontrol": int(n.sum()),
                    "nilai": a.sum() / n.sum(), "CI95_bawah": np.quantile(rep[m], 0.025),
                    "CI95_atas": np.quantile(rep[m], 0.975), "replikasi": N_BOOT, "seed": SEED})
    for mdl in model_ab:
        d = rep[f"{mdl}A"] - rep[f"{mdl}B"]
        nA = int(dk[(dk.metode == f"{mdl}A")].alarm_palsu.sum())
        nB = int(dk[(dk.metode == f"{mdl}B")].alarm_palsu.sum())
        n = int((dk.metode == f"{mdl}A").sum())
        out.append({"besaran": "ΔFAR = A - B", "metode": mdl, "n_stasiun": len(ids), "n_blok_kontrol": n,
                    "selisih_alarm_A_min_B": nA - nB, "nilai": (nA - nB) / n, "CI95_bawah": np.quantile(d, 0.025),
                    "CI95_atas": np.quantile(d, 0.975), "replikasi": N_BOOT, "seed": SEED})
    return pd.DataFrame(out)


def main(argv):
    opsi = dict(a[2:].split("=", 1) for a in argv if a.startswith("--"))
    argv = [a for a in argv if not a.startswith("--")]
    r_km, periode = int(opsi.get("r", 50)), opsi.get("periode", "validasi")
    fpred = Path(argv[0]).resolve() if argv else ROOT / "results/eksperimen_ridge_v1/prediksi_validasi_r50.parquet"
    out = Path(argv[1]).resolve() if len(argv) > 1 else fpred.parent / "evaluasi"
    out.mkdir(parents=True, exist_ok=True)
    DATA = ROOT / "results/dataset_v1" / periode
    KLASTER = berkas_klaster(periode)
    sha_eval = sha(ROOT / "scripts/evaluasi_puncak.py")
    fver = ROOT / "results/verifikasi_evaluator_v1/ringkasan.json"
    ver = json.loads(fver.read_text()) if fver.exists() else {}
    if sha_eval == SHA_V4:
        status = "final"
    elif ver.get("kesetaraan_persamaan_rev08") == "terverifikasi" and ver.get("sha256_evaluasi_puncak") == sha_eval:
        status = "terverifikasi_rev08"
    else:
        status = "sementara"

    pred = pd.read_parquet(fpred)
    metode = [c[5:] for c in pred.columns if c.startswith("yhat_")]
    assert not pred.duplicated(["block_id", "t_gmt"]).any()
    fp, fk = DATA / f"r{r_km}_protokol.parquet", DATA / f"r{r_km}_kontrol.parquet"
    meta_kol = ["block_id", "t_gmt", "site_id", "k_jam", "L_jam", "y", "episode_id", "tipe", "posisi", "i_puncak", "xi",
                "tet_n_valid"]
    p = pd.read_parquet(fp, columns=meta_kol)
    k = pd.read_parquet(fk, columns=["block_id", "t_gmt", "site_id", "k_jam", "L_jam", "y"])
    yhat = pred[["block_id", "t_gmt", "y"] + [f"yhat_{m}" for m in metode]].rename(columns={"y": "y_pred"})
    p = p.merge(yhat, on=["block_id", "t_gmt"], how="left", validate="m:1")
    k = k.merge(yhat, on=["block_id", "t_gmt"], how="left", validate="1:1")
    for d in (p, k):
        assert d[[f"yhat_{m}" for m in metode]].notna().all().all() and np.allclose(d.y, d.y_pred)

    # --- per jam ---
    pj_p, blk_p = per_jam(pred, metode, "protokol")
    pj_k, blk_k = per_jam(pred, metode, "kontrol")
    pj = pd.concat([pj_p, pj_k], ignore_index=True)

    # --- per entri, per episode ---
    d = eval_entri(p, metode)
    dk = eval_kontrol(k, metode)
    n_ent = len(d) // len(metode)
    n_xi = int((d[d.metode == metode[0]].xi == 1).sum())
    acuan_n = PENYEBUT_ACUAN.get((periode, r_km))
    assert acuan_n is None or (n_ent, n_xi, dk.block_id.nunique()) == acuan_n, \
        f"penyebut {(n_ent, n_xi, dk.block_id.nunique())} != acuan {acuan_n}"
    x1 = d[d.xi == 1]
    epi = x1.groupby(["metode", "episode_id"], sort=False).agg(
        tipe=("tipe", "first"), site_id=("site_id", "first"), n_skenario=("xi", "size"),
        **{k_: (k_, "mean") for k_ in METRIK_DELTA}).reset_index()
    epi_ringkas = ringkas(epi, "episode", ["semua", "tipe"])
    entri_ringkas = ringkas(x1, "entri", ["semua", "tipe", "L", "posisi"])
    sens = ringkas(d.drop_duplicates(["block_id", "metode"]), "entri", ["semua", "tipe", "L"], awalan="sens_")

    far = []
    for m, g in dk.groupby("metode", sort=False):
        for L, h in [("semua", g)] + list(g.groupby("L")):
            far.append({"metode": m, "L": L, "n_blok_kontrol": len(h), "n_stasiun": h.site_id.nunique(),
                        "n_alarm_palsu": int(h.alarm_palsu.sum()), "FAR": h.alarm_palsu.mean()})
    far = pd.DataFrame(far)

    # --- berpasangan A - B, untuk setiap model yang punya varian A dan B ---
    model_ab = [m[:-1] for m in metode if m.endswith("A") and f"{m[:-1]}B" in metode]
    peta = peta_klaster(pd.read_parquet(KLASTER), r_km) if KLASTER.exists() else None
    ab, semua_pasang, semua_entri, boot_ep, boot_en = None, [], [], [], []
    boot_status = "tidak ada pasangan A/B"
    kunci_en = ["block_id", "episode_id", "posisi"]
    for mdl in model_ab:
        a_ = epi[epi.metode == f"{mdl}A"].set_index("episode_id")
        b_ = epi[epi.metode == f"{mdl}B"].set_index("episode_id")
        pasang = a_[["tipe", "site_id", "n_skenario"]].copy()
        for k_ in METRIK_DELTA:
            pasang[f"A_{k_}"], pasang[f"B_{k_}"] = a_[k_], b_.loc[a_.index, k_]
            pasang[f"d_{k_}"] = pasang[f"A_{k_}"] - pasang[f"B_{k_}"]
        pasang = pasang.reset_index().assign(model=mdl)
        semua_pasang.append(pasang)
        ea = x1[x1.metode == f"{mdl}A"].set_index(kunci_en)
        eb = x1[x1.metode == f"{mdl}B"].set_index(kunci_en).loc[ea.index]
        en = ea[["tipe", "site_id", "L", "n_tetangga_min"]].copy()
        for k_ in METRIK_DELTA:
            en[f"A_{k_}"], en[f"B_{k_}"] = ea[k_].astype(float), eb[k_].astype(float)
            en[f"d_{k_}"] = en[f"A_{k_}"] - en[f"B_{k_}"]
        en = en.reset_index().assign(model=mdl, bin_tetangga=lambda z: bin_tetangga(z.n_tetangga_min))
        semua_entri.append(en)
        rows = []
        for tipe, g in [("semua", pasang)] + list(pasang.groupby("tipe")):
            for k_ in METRIK_DELTA:
                dd = g[f"d_{k_}"]
                rows.append({"model": mdl, "tipe": tipe, "metrik": k_, "n_episode": len(g),
                             "n_entri": int(g.n_skenario.sum()),
                             "rata_A": g[f"A_{k_}"].mean(), "rata_B": g[f"B_{k_}"].mean(),
                             "selisih_rata_A_min_B": dd.mean(), "selisih_median_A_min_B": dd.median(),
                             "porsi_B_lebih_kecil": (dd > 0).mean(), "porsi_seri": (dd == 0).mean(),
                             "porsi_A_lebih_kecil": (dd < 0).mean()})
        rows.append({"model": mdl, "tipe": "regional_min_lokal", "metrik": "E_mag",
                     "n_episode": len(pasang), "n_entri": int(pasang.n_skenario.sum()),
                     "selisih_rata_A_min_B": float(pasang[pasang.tipe == "regional"].d_E_mag.mean()
                                                   - pasang[pasang.tipe == "lokal"].d_E_mag.mean())})
        ab = pd.concat([ab, pd.DataFrame(rows)], ignore_index=True)
        if peta is not None:
            st_tipe = [("semua", "semua"), ("tipe", "lokal"), ("tipe", "regional")]
            boot_ep.append(bootstrap_klaster(pasang, peta, st_tipe, METRIK_DELTA).assign(model=mdl, unit="episode"))
            st_en = st_tipe + [("L", v) for v in (6, 12, 24)] + \
                [("posisi", v) for v in ("puncak_akhir", "puncak_tengah", "puncak_awal")] + \
                [("bin_tetangga", lab) for _, _, lab in BIN_TETANGGA]
            b_en = bootstrap_klaster(en, peta, st_en, METRIK_DELTA)
            # strata silang tipe x (L, posisi, tetangga) untuk Gambar 7
            for tipe in ("lokal", "regional"):
                sub = en[en.tipe == tipe]
                b_x = bootstrap_klaster(sub, peta, [("L", v) for v in (6, 12, 24)] +
                                        [("posisi", v) for v in ("puncak_akhir", "puncak_tengah", "puncak_awal")] +
                                        [("bin_tetangga", lab) for _, _, lab in BIN_TETANGGA], ["E_mag"])
                b_en = pd.concat([b_en, b_x.assign(tipe_episode=tipe)], ignore_index=True)
            boot_en.append(b_en.assign(model=mdl, unit="entri"))
    if model_ab:
        if peta is not None:
            pd.concat(boot_ep).assign(status=status).to_csv(out / "bootstrap_AB_klaster.csv", index=False)
            pd.concat(boot_en).assign(status=status).to_csv(out / "bootstrap_AB_klaster_entri.csv", index=False)
            boot_status = (f"dihitung ({N_BOOT} replikasi, seed {SEED}); unit episode (utama, bobot setara episode) dan "
                           f"unit entri (pers. 21/23)")
        else:
            boot_status = f"TIDAK dihitung: peta klaster {KLASTER.relative_to(ROOT)} tidak tersedia"
        pd.concat(semua_pasang).to_parquet(out / "berpasangan_AB_episode.parquet", index=False)
        pd.concat(semua_entri).to_parquet(out / "berpasangan_AB_entri.parquet", index=False)
        ab.assign(status=status).to_csv(out / "selisih_AB.csv", index=False)
    bootstrap_far_stasiun(dk, model_ab).assign(status=status).to_csv(out / "bootstrap_far_stasiun.csv", index=False)
    blok_ep = d[d.metode == metode[0]][["block_id", "episode_id"]]
    kor = korelasi_peringkat(blk_p, epi, blok_ep, peta, metode)
    (out / "korelasi_peringkat_RQ4.json").write_text(json.dumps(kor, indent=2))

    # --- penelusuran ke hasil sebelumnya (baseline skrip 29, eksperimen Ridge), hanya validasi 50 km ---
    jejak = []
    acuan = [ROOT / "results/baseline_v4/validasi_r50/per_entri.parquet",
             ROOT / "results/eksperimen_ridge_v1/evaluasi/per_entri.parquet"] if (periode, r_km) == ("validasi", 50) else []
    for fb in acuan:
        if not fb.exists() or fb.parent == out:
            continue
        b0 = pd.read_parquet(fb)
        for m in sorted(set(metode) & set(b0.metode)):
            u = d[d.metode == m].merge(b0[b0.metode == m], on=["block_id", "episode_id", "posisi"],
                                       suffixes=("", "_lama"), validate="1:1")
            for k_ in ["MAE", "RMSE", "E_mag", "bias_mag", "E_time", "E_dur", "terlewat"]:
                jejak.append({"acuan": fb.relative_to(ROOT).as_posix(), "metode": m, "metrik": k_, "n_entri": len(u),
                              "maks_selisih_abs": float(np.abs(u[k_].astype(float) - u[f"{k_}_lama"].astype(float)).max())})
    pd.DataFrame(jejak).to_csv(out / "jejak_baseline_29.csv", index=False)

    # --- tabel perbandingan utama ---
    utama = []
    for m in metode:
        r = {"metode": m}
        pp = pj_p[(pj_p.metode == m) & (pj_p.L == "semua")].iloc[0]
        r.update(MAE_rata_blok=pp.MAE_rata_blok, RMSE_rata_blok=pp.RMSE_rata_blok)
        for tipe in ["semua", "lokal", "regional"]:
            e_ = epi_ringkas[(epi_ringkas.metode == m) & (epi_ringkas.nilai == tipe)].iloc[0]
            suf = "" if tipe == "semua" else f"_{tipe}"
            r[f"E_mag_ep{suf}"] = e_.E_mag_rata
            if tipe == "semua":
                r.update(bias_ep=e_.bias_mag_rata, E_time_ep=e_.E_time_rata, E_dur_ep=e_.E_dur_rata, MR_ep=e_.MR_rata)
            else:
                r[f"MR_ep{suf}"] = e_.MR_rata
        en = entri_ringkas[(entri_ringkas.metode == m) & (entri_ringkas.strata == "semua")].iloc[0]
        r.update(E_mag_entri=en.E_mag_rata, MR_entri=en.MR_rata)
        f_ = far[(far.metode == m) & (far.L == "semua")].iloc[0]
        r.update(n_alarm_palsu=f_.n_alarm_palsu, FAR=f_.FAR, FAR_persen=100 * f_.FAR)
        kk = pj_k[(pj_k.metode == m) & (pj_k.L == "semua")].iloc[0]
        r.update(MAE_rata_blok_kontrol=kk.MAE_rata_blok)
        utama.append(r)
    utama = pd.DataFrame(utama)

    n_epi = epi[epi.metode == metode[0]]
    penyebut = pd.DataFrame([
        ("MAE/RMSE per jam (utama)", "blok fisik unik protokol", pj_p.n_blok_fisik.iloc[0], "jam", pj_p.n_jam.iloc[0]),
        ("MAE/RMSE per jam blok kontrol", "blok kontrol", pj_k.n_blok_fisik.iloc[0], "jam", pj_k.n_jam.iloc[0]),
        ("puncak per episode (utama)", "episode unik dengan >=1 entri xi=1", len(n_epi), "entri xi=1", n_xi),
        ("puncak per episode lokal", "episode", int((n_epi.tipe == "lokal").sum()), "entri xi=1",
         int(n_epi[n_epi.tipe == "lokal"].n_skenario.sum())),
        ("puncak per episode regional", "episode", int((n_epi.tipe == "regional").sum()), "entri xi=1",
         int(n_epi[n_epi.tipe == "regional"].n_skenario.sum())),
        ("puncak per entri (pelengkap)", "entri xi=1", n_xi, "entri L/R total", n_ent),
        ("sensitivitas y_maks_blok", "blok fisik unik", d.block_id.nunique(), "-", np.nan),
        ("alarm palsu (FAR)", "blok kontrol", dk.block_id.nunique(), "stasiun", dk.site_id.nunique()),
    ], columns=["metrik", "unit_1", "n_1", "unit_2", "n_2"])

    tergantung = {"metrik_per_jam.csv": "tidak (dihitung di skrip 31)", "perbandingan_utama.csv": "ya (kolom puncak dan FAR)"}
    for nama, df_ in [("metrik_per_jam.csv", pj), ("pemulihan_puncak_episode.csv", epi_ringkas),
                      ("pemulihan_puncak_entri.csv", entri_ringkas), ("pemulihan_puncak_sensitivitas.csv", sens),
                      ("alarm_palsu.csv", far), ("perbandingan_utama.csv", utama)]:
        df_.assign(status="final" if nama == "metrik_per_jam.csv" else status).to_csv(out / nama, index=False)
    penyebut.to_csv(out / "penyebut.csv", index=False)
    d.to_parquet(out / "per_entri.parquet", index=False)
    epi.to_parquet(out / "per_episode.parquet", index=False)
    dk.to_parquet(out / "per_blok_kontrol.parquet", index=False)
    pd.concat([blk_p, blk_k]).to_parquet(out / "per_blok_jam.parquet", index=False)

    info = {"periode": periode, "r_km": r_km, "penyebut_acuan_protokol": acuan_n,
            "prediksi": fpred.relative_to(ROOT).as_posix(), "sha256_prediksi": sha(fpred),
            "skrip_evaluasi": "scripts/evaluasi_puncak.py", "sha256_skrip_evaluasi_aktual": sha_eval,
            "sha256_v4_par7": SHA_V4, "sha256_v5_adendum_par8": SHA_V5_ADENDUM,
            "cocok_v4": sha_eval == SHA_V4, "cocok_v5_adendum": sha_eval == SHA_V5_ADENDUM,
            "asal_versi": ("jelas: identik dengan hash adendum v5 §8" if sha_eval == SHA_V5_ADENDUM
                           else "TIDAK jelas: hash tidak cocok dengan v4 §7 maupun adendum v5 §8"),
            "dampak_pada_fungsi_metrik": (
                "terverifikasi terhadap persamaan rev08: fungsi metrik identik dengan implementasi literal persamaan (3), "
                "(15)-(20) pada 20.000 seri acak (results/verifikasi_evaluator_v1/ringkasan.json); berkas versi v4 "
                "(4527ff…) tetap tidak tersedia untuk diff"
                if status == "terverifikasi_rev08" else
                "belum terverifikasi: berkas versi v4 tidak tersedia dan uji kesetaraan persamaan belum lulus"),
            "status_metrik_bergantung_skrip_evaluasi": status,
            "peta_klaster": KLASTER.relative_to(ROOT).as_posix() if peta is not None else None,
            "sha256_peta_klaster": sha(KLASTER) if peta is not None else None,
            "korelasi_peringkat_RQ4": kor,
            "bergantung_skrip_evaluasi": "metrik puncak (bias, E_mag, E_time, E_dur, MR), sensitivitas, FAR",
            "tidak_bergantung": "MAE/RMSE per jam (dihitung langsung di skrip 31)",
            "sha256_skrip_31": sha(Path(__file__)), "bootstrap_klaster": boot_status,
            "sha256_data": {f.name: sha(f) for f in (fp, fk)}, "metode": metode, "catatan": tergantung}
    (out / "info_evaluasi.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format):
        print(penyebut.to_string(index=False), utama.T.to_string(), ab.to_string(index=False) if ab is not None else "",
              pd.DataFrame(jejak).to_string(index=False), json.dumps(info, indent=1), sep="\n\n")


if __name__ == "__main__":
    main(sys.argv[1:])
