"""Evaluasi baseline LI dan IDW (beta = 2) menurut protokol kelayakan v4.

Sumber: results/dataset_v1/{periode}/r{r}_protokol.parquet dan r{r}_kontrol.parquet
  - LI  = kolom `li`      (interpolasi linear antar tepi blok)
  - IDW = kolom `tet_idw` (persamaan 14, beta = 2, tetangga dalam r yang valid pada jam t)

Metrik (definisi dari scripts/evaluasi_puncak.py):
  1. Per jam (v4 §1 no. 3): MAE/RMSE atas SEMUA blok layak; tiap blok fisik unik dihitung sekali.
     Bobot ringkasan belum diputuskan (v4 §8), jadi dilaporkan dua-duanya: gabungan semua jam dan rata-rata per blok.
  2. Pemulihan puncak: sampel utama = entri dengan xi = 1 (persamaan 12); penyebut MR (19) = jumlah entri tersebut.
     Sensitivitas: acuan maksimum blok (y_maks_blok, jam paling awal) atas semua blok fisik unik.
  3. Alarm palsu (20): blok kontrol; penyebut FAR = |K_c|.
CI bootstrap tidak dihitung: jumlah replikasi belum ditetapkan (v4 §8).

Pemakaian: python scripts/29_baseline_li_idw.py [validasi|latih] [50|100]
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluasi_puncak as ep  # noqa: E402

ROOT = ep.ROOT
METODE = {"LI": "li", "IDW": "tet_idw"}
PENYEBUT_V4 = {("validasi", 50): (23632, 22272, 12619), ("validasi", 100): (37270, 35222, 20833),
               ("latih", 50): (89401, 84022, 60805), ("latih", 100): (143864, 134904, 100600)}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def kelompok(df: pd.DataFrame, kunci: list[str]):
    df = df.sort_values(kunci + ["k_jam"], kind="stable")
    awal = np.flatnonzero(np.r_[True, (df[kunci].to_numpy()[1:] != df[kunci].to_numpy()[:-1]).any(axis=1)])
    return df.reset_index(drop=True), np.r_[awal, len(df)]


def eval_episode(p: pd.DataFrame) -> pd.DataFrame:
    kunci = ["block_id", "episode_id", "posisi"]
    df, b = kelompok(p, kunci)
    y = df.y.to_numpy(np.float64)
    yh = {m: df[c].to_numpy(np.float64) for m, c in METODE.items()}
    baris = []
    for i0, i1 in zip(b[:-1], b[1:]):
        r = df.iloc[i0]
        yy = y[i0:i1]
        ip = int(r.i_puncak)
        ims = ep.argmax_awal(yy)
        if r.xi == 1:
            cek = ep.metrik_blok(yy, yy, 0, ip)
            assert all(v == 0 for k, v in cek.items() if k != "terlewat") and not cek["terlewat"]
        for m in METODE:
            u = ep.metrik_blok(yy, yh[m][i0:i1], 0, ip)
            s = ep.metrik_blok(yy, yh[m][i0:i1], 0, ims)
            baris.append({"block_id": r.block_id, "episode_id": r.episode_id, "posisi": r.posisi, "tipe": r.tipe,
                          "site_id": r.site_id, "L": int(r.L_jam), "xi": int(r.xi), "i_puncak": ip,
                          "i_maks_blok": ims, "metode": m, "n_jam": i1 - i0,
                          **u, **{f"sens_{k}": v for k, v in s.items() if k not in ("MAE", "RMSE", "E_dur")}})
    return pd.DataFrame(baris)


def eval_kontrol(k: pd.DataFrame) -> pd.DataFrame:
    df, b = kelompok(k, ["block_id"])
    baris = []
    for i0, i1 in zip(b[:-1], b[1:]):
        r = df.iloc[i0]
        assert not ep.episode_rekonstruksi_ada(df.y.to_numpy()[i0:i1])
        for m, c in METODE.items():
            yh = df[c].to_numpy(np.float64)[i0:i1]
            e = yh - df.y.to_numpy(np.float64)[i0:i1]
            baris.append({"block_id": r.block_id, "site_id": r.site_id, "L": int(r.L_jam), "metode": m,
                          "n_jam": i1 - i0, "alarm_palsu": ep.episode_rekonstruksi_ada(yh),
                          "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2)))})
    return pd.DataFrame(baris)


def per_jam(p: pd.DataFrame) -> pd.DataFrame:
    jam = p.drop_duplicates(["block_id", "t_gmt"])
    out = []
    for m, c in METODE.items():
        jam = jam.assign(e=jam[c].astype(np.float64) - jam.y.astype(np.float64))
        blk = jam.groupby("block_id").agg(L=("L_jam", "first"), mae=("e", lambda e: np.abs(e).mean()),
                                          rmse=("e", lambda e: np.sqrt((e ** 2).mean())))
        for L, sel in [("semua", slice(None))] + [(int(v), jam.L_jam == v) for v in (6, 12, 24)]:
            j = jam if L == "semua" else jam[sel]
            bk = blk if L == "semua" else blk[blk.L == L]
            out.append({"metode": m, "L": L, "n_blok_fisik": len(bk), "n_jam": len(j),
                        "MAE_gabungan_jam": np.abs(j.e).mean(), "RMSE_gabungan_jam": np.sqrt((j.e ** 2).mean()),
                        "MAE_rata_blok": bk.mae.mean(), "RMSE_rata_blok": bk.rmse.mean()})
    return pd.DataFrame(out)


def ringkas_puncak(d: pd.DataFrame, awalan: str = "") -> pd.DataFrame:
    out = []
    strata = [("semua", None)] + [("L", "L"), ("posisi", "posisi"), ("tipe", "tipe")]
    for m in METODE:
        dm = d[d.metode == m]
        for nama, kol in strata:
            for nilai, g in ([("semua", dm)] if kol is None else dm.groupby(kol, sort=True)):
                out.append({"metode": m, "strata": nama, "nilai": nilai, "n_entri": len(g),
                            "n_terlewat": int(g[f"{awalan}terlewat"].sum()),
                            "MR": g[f"{awalan}terlewat"].mean(),
                            "bias_mag_rata": g[f"{awalan}bias_mag"].mean(),
                            "bias_mag_median": g[f"{awalan}bias_mag"].median(),
                            "E_mag_rata": g[f"{awalan}E_mag"].mean(), "E_mag_median": g[f"{awalan}E_mag"].median(),
                            "E_time_rata": g[f"{awalan}E_time"].mean(),
                            "E_time_median": g[f"{awalan}E_time"].median(),
                            "E_dur_rata": g.E_dur.mean(), "E_dur_median": g.E_dur.median()})
    return pd.DataFrame(out)


def ringkas_far(k: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m in METODE:
        km = k[k.metode == m]
        for L, g in [("semua", km)] + list(km.groupby("L")):
            out.append({"metode": m, "L": L, "n_blok_kontrol": len(g), "n_stasiun": g.site_id.nunique(),
                        "n_alarm_palsu": int(g.alarm_palsu.sum()), "FAR": g.alarm_palsu.mean()})
    return pd.DataFrame(out)


def main(argv):
    periode = next((a for a in argv if a in ("latih", "validasi", "uji")), "validasi")
    if periode == "uji":
        sys.exit("Data uji 2024-2025 tidak boleh dipakai pada tahap baseline ini.")
    r = int(next((a for a in argv if a in ("50", "100")), "50"))
    sumber = ROOT / "results/dataset_v1" / periode
    fp, fk = sumber / f"r{r}_protokol.parquet", sumber / f"r{r}_kontrol.parquet"
    if periode == "latih":
        sys.exit("Latih tidak punya blok `protokol` (D2); baseline hanya dievaluasi pada validasi.")
    keluar = ROOT / "results/baseline_v4" / f"{periode}_r{r}"
    keluar.mkdir(parents=True, exist_ok=True)

    p, k = pd.read_parquet(fp), pd.read_parquet(fk)
    n_ent, n_xi, n_kon = PENYEBUT_V4[(periode, r)]

    d = eval_episode(p)
    dk = eval_kontrol(k)
    d1 = d[d.metode == "LI"]
    assert len(d1) == n_ent and (d1.xi == 1).sum() == n_xi and dk.block_id.nunique() == n_kon, "penyebut != v4"

    pj = per_jam(p)
    utama = ringkas_puncak(d[d.xi == 1])
    sens = ringkas_puncak(d.drop_duplicates(["block_id", "metode"]), awalan="sens_")
    far = ringkas_far(dk)

    pj.to_csv(keluar / "metrik_per_jam.csv", index=False)
    utama.to_csv(keluar / "pemulihan_puncak_utama.csv", index=False)
    sens.to_csv(keluar / "pemulihan_puncak_sensitivitas.csv", index=False)
    far.to_csv(keluar / "alarm_palsu.csv", index=False)
    d.to_parquet(keluar / "per_entri.parquet", index=False)
    dk.to_parquet(keluar / "per_blok_kontrol.parquet", index=False)

    n_jam = p.drop_duplicates(["block_id", "t_gmt"]).shape[0]
    peny = pd.DataFrame([
        ("metrik per jam (MAE, RMSE)", "blok layak fisik unik", p.block_id.nunique(), "§1 no.3"),
        ("metrik per jam (MAE, RMSE)", "jam (blok fisik unik)", n_jam, "§1 no.3"),
        ("pemulihan puncak utama (bias, E_mag, E_time, E_dur, MR)", "entri xi = 1", n_xi, "pers. (12), (19)"),
        ("entri keluar dari (12)", "entri xi = 0", n_ent - n_xi, "§2"),
        ("pemulihan puncak sensitivitas", "blok layak fisik unik, acuan y_maks_blok",
         d.drop_duplicates(["block_id", "metode"]).query("metode == 'LI'").shape[0], "§1 no.4"),
        ("alarm palsu (FAR)", "blok kontrol |K_c|", n_kon, "pers. (20), §4"),
    ], columns=["metrik", "unit_penyebut", "n", "rujukan_v4"])
    peny.to_csv(keluar / "penyebut.csv", index=False)

    berkas = [Path(__file__), ROOT / "scripts/evaluasi_puncak.py", fp, fk] + \
        sorted(f for f in keluar.glob("*.csv") if f.name != "manifest.csv") + sorted(keluar.glob("*.parquet"))
    pd.DataFrame({"berkas": [b.relative_to(ROOT).as_posix() for b in berkas], "sha256": [sha(b) for b in berkas]}) \
        .to_csv(keluar / "manifest.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(peny.to_string(index=False), pj.to_string(index=False), utama[utama.strata == "semua"].to_string(index=False),
              far.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main(sys.argv[1:])
