"""Menilai prediksi validasi yang tersimpan (tanpa melatih ulang). Definisi metrik dari scripts/evaluasi_puncak.py.

Pemakaian: python scripts/31_evaluasi_prediksi.py [berkas_prediksi] [folder_keluaran]
  bawaan: results/eksperimen_ridge_v1/prediksi_validasi_r50.parquet -> results/eksperimen_ridge_v1/evaluasi/
Kolom metode = semua kolom berawalan `yhat_`.

Ringkasan utama:
  - per jam: MAE/RMSE per blok fisik unik, lalu rata-rata antarblok (pelengkap: gabungan semua jam)
  - puncak: rata-rata skenario xi = 1 di dalam episode, lalu bobot setara antar-episode (pelengkap: per entri)
  - alarm palsu: blok kontrol, persamaan (20)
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
DATA = ROOT / "results/dataset_v1/validasi"
SHA_V4 = "4527ff6075c2708f53b285f840ea0b6e45d79ef80410e0280203f3e992495a77"
SHA_V5_ADENDUM = "6a5a36972c52ae8e98e42597c39a851dc05c4b2ea57cc99faa36331f947a1cf7"
KLASTER = ROOT / "results/kelayakan_v4/validasi/klaster_episode.parquet"
N_BOOT, SEED = 2000, 20261217
PENYEBUT_V4 = {"entri": 23632, "xi1": 22272, "kontrol": 12619}
METRIK_EP = ["E_mag", "bias_mag", "E_time", "E_dur", "terlewat"]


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
    yh = {m: df[f"yhat_{m}"].to_numpy(np.float64) for m in metode}
    meta = df.iloc[b[:-1]]
    baris = []
    for (i0, i1), r in zip(zip(b[:-1], b[1:]), meta.itertuples()):
        yy, ip = y[i0:i1], int(r.i_puncak)
        ims = ep.argmax_awal(yy)
        for m in metode:
            u = ep.metrik_blok(yy, yh[m][i0:i1], 0, ip)
            s = ep.metrik_blok(yy, yh[m][i0:i1], 0, ims)
            baris.append({"block_id": r.block_id, "episode_id": r.episode_id, "posisi": r.posisi, "tipe": r.tipe,
                          "site_id": r.site_id, "L": int(r.L_jam), "xi": int(r.xi), "i_puncak": ip,
                          "i_maks_blok": ims, "metode": m, **u,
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


def bootstrap_klaster(pas: pd.DataFrame, kl: pd.DataFrame) -> pd.DataFrame:
    """Bootstrap berpasangan per klaster: rata-rata episode dari selisih A - B, per strata tipe."""
    pas = pas.merge(kl[["episode_id", "klaster_id"]], on="episode_id", how="left", validate="m:1")
    assert pas.klaster_id.notna().all()
    rng = np.random.default_rng(SEED)
    out = []
    for tipe, g in [("semua", pas)] + list(pas.groupby("tipe")):
        ids = g.klaster_id.unique()
        for k in METRIK_EP:
            s = g.groupby("klaster_id")[f"d_{k}"].agg(["sum", "size"]).loc[ids]
            idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
            rep = s["sum"].to_numpy()[idx].sum(1) / s["size"].to_numpy()[idx].sum(1)
            out.append({"tipe": tipe, "metrik": k, "n_klaster": len(ids), "n_episode": len(g),
                        "selisih_A_min_B": g[f"d_{k}"].mean(), "CI95_bawah": np.quantile(rep, 0.025),
                        "CI95_atas": np.quantile(rep, 0.975), "replikasi": N_BOOT, "seed": SEED})
    return pd.DataFrame(out)


def main(argv):
    fpred = Path(argv[0]).resolve() if argv else ROOT / "results/eksperimen_ridge_v1/prediksi_validasi_r50.parquet"
    out = Path(argv[1]).resolve() if len(argv) > 1 else fpred.parent / "evaluasi"
    out.mkdir(parents=True, exist_ok=True)
    sha_eval = sha(ROOT / "scripts/evaluasi_puncak.py")
    status = "sementara" if sha_eval != SHA_V4 else "final"

    pred = pd.read_parquet(fpred)
    metode = [c[5:] for c in pred.columns if c.startswith("yhat_")]
    assert not pred.duplicated(["block_id", "t_gmt"]).any()
    fp, fk = DATA / "r50_protokol.parquet", DATA / "r50_kontrol.parquet"
    meta_kol = ["block_id", "t_gmt", "site_id", "k_jam", "L_jam", "y", "episode_id", "tipe", "posisi", "i_puncak", "xi"]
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
    assert (n_ent, n_xi, dk.block_id.nunique()) == (PENYEBUT_V4["entri"], PENYEBUT_V4["xi1"], PENYEBUT_V4["kontrol"])
    x1 = d[d.xi == 1]
    epi = x1.groupby(["metode", "episode_id"], sort=False).agg(
        tipe=("tipe", "first"), site_id=("site_id", "first"), n_skenario=("xi", "size"),
        **{k_: (k_, "mean") for k_ in METRIK_EP}).reset_index()
    epi_ringkas = ringkas(epi, "episode", ["semua", "tipe"])
    entri_ringkas = ringkas(x1, "entri", ["semua", "tipe", "L", "posisi"])
    sens = ringkas(d.drop_duplicates(["block_id", "metode"]), "entri", ["semua", "tipe", "L"], awalan="sens_")

    far = []
    for m, g in dk.groupby("metode", sort=False):
        for L, h in [("semua", g)] + list(g.groupby("L")):
            far.append({"metode": m, "L": L, "n_blok_kontrol": len(h), "n_stasiun": h.site_id.nunique(),
                        "n_alarm_palsu": int(h.alarm_palsu.sum()), "FAR": h.alarm_palsu.mean()})
    far = pd.DataFrame(far)

    # --- berpasangan A - B (episode), untuk setiap model yang punya varian A dan B ---
    model_ab = [m[:-1] for m in metode if m.endswith("A") and f"{m[:-1]}B" in metode]
    ab, semua_pasang, semua_boot = None, [], []
    boot_status = "tidak ada pasangan A/B"
    for mdl in model_ab:
        a_ = epi[epi.metode == f"{mdl}A"].set_index("episode_id")
        b_ = epi[epi.metode == f"{mdl}B"].set_index("episode_id")
        pasang = a_[["tipe", "site_id", "n_skenario"]].copy()
        for k_ in METRIK_EP:
            pasang[f"A_{k_}"], pasang[f"B_{k_}"] = a_[k_], b_.loc[a_.index, k_]
            pasang[f"d_{k_}"] = pasang[f"A_{k_}"] - pasang[f"B_{k_}"]
        pasang = pasang.reset_index().assign(model=mdl)
        semua_pasang.append(pasang)
        rows = []
        for tipe, g in [("semua", pasang)] + list(pasang.groupby("tipe")):
            for k_ in METRIK_EP:
                dd = g[f"d_{k_}"]
                rows.append({"model": mdl, "tipe": tipe, "metrik": k_, "n_episode": len(g),
                             "n_entri": int(g.n_skenario.sum()),
                             "rata_A": g[f"A_{k_}"].mean(), "rata_B": g[f"B_{k_}"].mean(),
                             "selisih_rata_A_min_B": dd.mean(), "selisih_median_A_min_B": dd.median(),
                             "porsi_B_lebih_kecil": (dd > 0).mean(), "porsi_seri": (dd == 0).mean(),
                             "porsi_A_lebih_kecil": (dd < 0).mean()})
        ab = pd.concat([ab, pd.DataFrame(rows)], ignore_index=True)
        if KLASTER.exists():
            semua_boot.append(bootstrap_klaster(pasang, pd.read_parquet(KLASTER)).assign(model=mdl))
    if model_ab:
        if semua_boot:
            pd.concat(semua_boot).assign(status=status).to_csv(out / "bootstrap_AB_klaster.csv", index=False)
            boot_status = f"dihitung ({N_BOOT} replikasi, seed {SEED})"
        else:
            boot_status = f"TIDAK dihitung: peta klaster {KLASTER.relative_to(ROOT)} tidak tersedia"
        pd.concat(semua_pasang).to_parquet(out / "berpasangan_AB_episode.parquet", index=False)
        ab.assign(status=status).to_csv(out / "selisih_AB.csv", index=False)

    # --- penelusuran ke hasil sebelumnya (baseline skrip 29, eksperimen Ridge) ---
    jejak = []
    for fb in [ROOT / "results/baseline_v4/validasi_r50/per_entri.parquet",
               ROOT / "results/eksperimen_ridge_v1/evaluasi/per_entri.parquet"]:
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

    info = {"prediksi": fpred.relative_to(ROOT).as_posix(), "sha256_prediksi": sha(fpred),
            "skrip_evaluasi": "scripts/evaluasi_puncak.py", "sha256_skrip_evaluasi_aktual": sha_eval,
            "sha256_v4_par7": SHA_V4, "sha256_v5_adendum_par8": SHA_V5_ADENDUM,
            "cocok_v4": sha_eval == SHA_V4, "cocok_v5_adendum": sha_eval == SHA_V5_ADENDUM,
            "asal_versi": ("jelas: identik dengan hash adendum v5 §8" if sha_eval == SHA_V5_ADENDUM
                           else "TIDAK jelas: hash tidak cocok dengan v4 §7 maupun adendum v5 §8"),
            "dampak_pada_fungsi_metrik": ("belum terverifikasi: adendum v5 §8 menyatakan perubahan hanya menambah periode "
                                          "uji dan argumen pemilihan periode (tidak menyebut fungsi metrik); berkas versi "
                                          "v4 (4527ff…) tidak tersedia untuk dibandingkan, dan rekonstruksi dengan membuang "
                                          "kedua tambahan itu tidak menghasilkan hash v4"),
            "status_metrik_bergantung_skrip_evaluasi": status,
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
