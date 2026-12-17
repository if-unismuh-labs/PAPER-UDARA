"""Blok kontrol untuk alarm palsu (protokol v4, persamaan 20). Tanpa training; hanya membentuk penyebut.

Aturan (per periode, radius r, stasiun target s, bulan GMT, panjang L in {6,12,24}):
  kandidat awal tau memenuhi
    (i)   o_{s,t} = 1 untuk t in [tau-1, tau+L]            (blok + dua jam tepi valid, sama dengan blok episode)
    (ii)  x_{s,t} < theta untuk t in blok                  (tidak ada jam observasi di atas ambang)
    (iii) tidak ada jam episode target (2)-(3) dalam [tau-24, tau+L-1+24]   (penyangga 24 jam)
    (iv)  >= 3 tetangga dalam r valid pada setiap jam blok (relasi pasangan terputus dihormati)
    (v)   tau jatuh di bulan tsb dan seluruh blok + jam tepi di dalam split
  dari kandidat sebulan dipilih SATU secara acak seragam, deterministik: seed = crc32("site|bulan|L|r").
Keluaran: results/kelayakan_v4/<periode>/blok_kontrol.parquet, results/kelayakan_v4/penyebut_kontrol.csv
Pakai: python scripts/24_blok_kontrol.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluasi_puncak as ev  # noqa: E402

ROOT = ev.ROOT
OUT = ROOT / "results/kelayakan_v4"
PENYANGGA = 24
ring = []
PER, SUF = ev.periode_argv(sys.argv[1:])
for per in PER:
    P = ev.muat_periode(per)
    X, valid, st, T0, njam, Dkm = P["X"], P["valid"], P["st"], P["T0"], P["njam"], P["Dkm"]
    n = len(st)
    n_valid = valid.sum(axis=0)
    target = (st.state_code != "80").to_numpy() & (n_valid > 0)
    jam = T0 + np.arange(njam).astype("timedelta64[h]")
    bulan = jam.astype("datetime64[M]")
    dekat = np.zeros_like(valid)
    for s in range(n):
        if n_valid[s]:
            for a, b in ev.episode_satu(X[:, s]):
                dekat[max(0, a - PENYANGGA):min(njam, b + PENYANGGA + 1), s] = True
    bawah = valid & (np.nan_to_num(X, nan=np.inf) < ev.THETA)
    rows = []
    for r in (50, 100):
        for s in np.flatnonzero(target):
            N = np.flatnonzero(Dkm[s] <= r)
            if len(N) < ev.M:
                continue
            nb = valid[:, N].sum(axis=1) >= ev.M
            ok = bawah[:, s] & ~dekat[:, s] & nb
            cs = np.r_[0, np.cumsum(ok)]
            for L in (6, 12, 24):
                tau = np.arange(1, njam - L)
                cocok = (cs[tau + L] - cs[tau] == L) & valid[tau - 1, s] & valid[tau + L, s]
                tau = tau[cocok]
                if not len(tau):
                    continue
                bl = bulan[tau]
                for m in np.unique(bl):
                    kand = tau[bl == m]
                    rng = np.random.default_rng(zlib.crc32(f"{st.site_id[s]}|{m}|{L}|{r}".encode()))
                    t0 = int(kand[rng.integers(len(kand))])
                    rows.append({"r_km": r, "site_id": st.site_id[s], "L_jam": L, "bulan": str(m), "s0": t0,
                                 "mulai_gmt": T0 + np.timedelta64(t0, "h"), "n_kandidat_bulan": len(kand),
                                 "block_id": f"{st.site_id[s]}|{t0}|{L}"})
        print(f"{per} r={r}: {sum(1 for x in rows if x['r_km'] == r):,} blok kontrol", flush=True)
    K = pd.DataFrame(rows)
    K.to_parquet(OUT / per / "blok_kontrol.parquet", index=False)
    for (r, L), g in K.groupby(["r_km", "L_jam"]):
        ring.append({"periode": per, "r_km": r, "L_jam": L, "blok_kontrol": len(g), "stasiun": g.site_id.nunique(),
                     "stasiun_bulan": g[["site_id", "bulan"]].drop_duplicates().shape[0],
                     "median_kandidat_per_bulan": float(g.n_kandidat_bulan.median())})
    del X, valid, P
R = pd.DataFrame(ring)
R.to_csv(OUT / f"penyebut_kontrol{SUF}.csv", index=False)
print(R.to_string(index=False))
