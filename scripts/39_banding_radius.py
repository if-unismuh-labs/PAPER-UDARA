"""Perbandingan 50 km vs 100 km pada sampel bersama (kebijakan sensitivitas_r100_v1, perbandingan ii dan iii).

Masukan: per_entri.parquet dan per_blok_kontrol.parquet dari evaluasi 50 km dan 100 km (skrip 31).
Sampel bersama = entri (block_id, episode_id, posisi) dengan xi = 1 pada kedua radius; diagregasi per episode
(rata skenario, lalu bobot setara antar-episode), dikelompokkan menurut pasangan label (tipe 50 km -> tipe 100 km).
Pemakaian: python scripts/39_banding_radius.py <evaluasi_r50> <evaluasi_r100> <folder_keluaran>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KUNCI = ["block_id", "episode_id", "posisi"]
METRIK = ["E_mag", "bias_mag", "E_time", "E_dur", "terlewat"]


def main(argv):
    e50, e100, out = (Path(a).resolve() for a in argv[:3])
    out.mkdir(parents=True, exist_ok=True)
    d50 = pd.read_parquet(e50 / "per_entri.parquet")
    d100 = pd.read_parquet(e100 / "per_entri.parquet")
    metode = [m for m in d50.metode.unique() if m in set(d100.metode)]
    m0 = metode[0]
    k50 = d50[(d50.metode == m0) & (d50.xi == 1)][KUNCI + ["tipe"]]
    k100 = d100[(d100.metode == m0) & (d100.xi == 1)][KUNCI + ["tipe"]]
    bersama = k50.merge(k100, on=KUNCI, suffixes=("_50", "_100"), validate="1:1")
    tipe_ep = bersama.groupby("episode_id").agg(tipe_50=("tipe_50", "first"), tipe_100=("tipe_100", "first"),
                                                n50=("tipe_50", "nunique"), n100=("tipe_100", "nunique"))
    assert (tipe_ep.n50 == 1).all() and (tipe_ep.n100 == 1).all()
    tipe_ep["label"] = tipe_ep.tipe_50 + "->" + tipe_ep.tipe_100
    ep50_all = d50[(d50.metode == m0) & (d50.xi == 1)].episode_id.nunique()
    ep100_all = d100[(d100.metode == m0) & (d100.xi == 1)].episode_id.nunique()
    cakupan = pd.DataFrame([
        {"unit": "entri xi=1", "r50": len(k50), "r100": len(k100), "bersama": len(bersama)},
        {"unit": "episode (>=1 entri xi=1)", "r50": ep50_all, "r100": ep100_all, "bersama": len(tipe_ep)},
        *[{"unit": f"episode bersama {lab}", "r50": np.nan, "r100": np.nan, "bersama": int(n)}
          for lab, n in tipe_ep.label.value_counts().sort_index().items()]])

    epi = []
    for r, d in (("50", d50), ("100", d100)):
        x = d[d.metode.isin(metode)].merge(bersama[KUNCI], on=KUNCI)
        g = x.groupby(["metode", "episode_id"])[METRIK].mean().reset_index().assign(r_km=r)
        epi.append(g)
    epi = pd.concat(epi).merge(tipe_ep[["label", "tipe_50", "tipe_100"]].reset_index(), on="episode_id")
    epi.to_parquet(out / "per_episode_bersama.parquet", index=False)

    ring = []
    for (m, r), g in epi.groupby(["metode", "r_km"], sort=False):
        for lab, h in [("semua", g)] + list(g.groupby("label")):
            ring.append({"metode": m, "r_km": int(r), "kelompok_label": lab, "n_episode": len(h),
                         **{f"{k}_rata": h[k].mean() for k in METRIK}})
    ring = pd.DataFrame(ring)

    model_ab = sorted({m[:-1] for m in metode if m.endswith("A") and f"{m[:-1]}B" in metode})
    delta = []
    for mdl in model_ab:
        for r in ("50", "100"):
            a = epi[(epi.metode == f"{mdl}A") & (epi.r_km == r)].set_index("episode_id")
            b = epi[(epi.metode == f"{mdl}B") & (epi.r_km == r)].set_index("episode_id").loc[a.index]
            dd = a.assign(d=a.E_mag - b.E_mag)
            for lab, h in [("semua", dd)] + list(dd.groupby("label")) + \
                    [(f"tipe_{r}km=lokal", dd[dd[f"tipe_{r}"] == "lokal"]),
                     (f"tipe_{r}km=regional", dd[dd[f"tipe_{r}"] == "regional"])]:
                delta.append({"model": mdl, "r_km": int(r), "kelompok": lab, "n_episode": len(h),
                              "delta_E_mag_A_min_B": h.d.mean(), "median": h.d.median(),
                              "porsi_B_lebih_kecil": (h.d > 0).mean()})
    delta = pd.DataFrame(delta)
    pasang = []
    for mdl in model_ab:
        for r in ("50", "100"):
            a = epi[(epi.metode == f"{mdl}A") & (epi.r_km == r)].set_index("episode_id")
            b = epi[(epi.metode == f"{mdl}B") & (epi.r_km == r)].set_index("episode_id").loc[a.index]
            pasang.append(pd.DataFrame({"episode_id": a.index, "model": mdl, "r_km": int(r), "label": a.label.values,
                                        **{f"d_{k}": (a[k] - b[k]).values for k in METRIK}}))
    pd.concat(pasang).to_parquet(out / "berpasangan_AB_episode_bersama.parquet", index=False)

    k50 = pd.read_parquet(e50 / "per_blok_kontrol.parquet")
    k100 = pd.read_parquet(e100 / "per_blok_kontrol.parquet")
    kb = sorted(set(k50.block_id) & set(k100.block_id))
    far = []
    for r, k in (("50", k50), ("100", k100)):
        for m, g in k[k.block_id.isin(kb) & k.metode.isin(metode)].groupby("metode"):
            far.append({"metode": m, "r_km": int(r), "n_blok_kontrol_bersama": len(g),
                        "n_alarm_palsu": int(g.alarm_palsu.sum()), "FAR": g.alarm_palsu.mean()})
    far = pd.DataFrame(far)
    cakupan = pd.concat([cakupan, pd.DataFrame([{"unit": "blok kontrol", "r50": k50.block_id.nunique(),
                                                  "r100": k100.block_id.nunique(), "bersama": len(kb)}])])
    cakupan.to_csv(out / "cakupan_sampel.csv", index=False)
    ring.to_csv(out / "puncak_episode_bersama.csv", index=False)
    delta.to_csv(out / "delta_AB_episode_bersama.csv", index=False)
    far.to_csv(out / "alarm_palsu_kontrol_bersama.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(cakupan.to_string(index=False))
        print(delta[delta.kelompok.isin(["semua", "lokal->lokal", "regional->regional", "lokal->regional",
                                         "regional->lokal"])].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
