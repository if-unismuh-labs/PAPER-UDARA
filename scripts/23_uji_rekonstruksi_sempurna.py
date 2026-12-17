"""Uji rekonstruksi sempurna untuk persamaan (12) + penyebut final + acuan maksimum blok (protokol v4).

Untuk setiap entri skenario lokal/regional (episode x L x posisi) di results/kelayakan_v3/<periode>/blok.parquet:
  - hitung xi (12) dan alasan eksklusi A / B> / B= (evaluasi_puncak.xi_blok);
  - set y_hat = y (rekonstruksi sempurna) dan hitung metrik_blok; untuk xi=1 bias, |bias|, dan galat waktu WAJIB 0;
  - simpan acuan sensitivitas: maksimum observasi dalam blok dan jamnya (aturan seri sama).
Keluaran: results/kelayakan_v4/<periode>/blok_evaluasi.parquet, results/kelayakan_v4/{uji_rekonstruksi_sempurna,
          penyebut_final, tumpang_alasan, contoh_uji}.csv
Pakai: python scripts/23_uji_rekonstruksi_sempurna.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluasi_puncak as ev  # noqa: E402

ROOT = ev.ROOT
OUT = ROOT / "results/kelayakan_v4"
LR = ["lokal", "regional"]
uji, peny, tumpang, contoh = [], [], [], []
PER, SUF = ev.periode_argv(sys.argv[1:])

for per in PER:
    P = ev.muat_periode(per)
    X, T0, idx = P["X"], P["T0"], P["idx"]
    E = pd.read_parquet(ROOT / f"results/kelayakan_v3/{per}/episode.parquet")
    B = pd.read_parquet(ROOT / f"results/kelayakan_v3/{per}/blok.parquet")
    (OUT / per).mkdir(parents=True, exist_ok=True)
    semua = []
    for r in (50, 100):
        e = E[E.r_km == r].set_index("episode_id")
        b = B[(B.r_km == r) & B.tipe.isin(LR)].drop(columns=["akhir_gmt"]).join(
            e[["awal_gmt", "akhir_gmt", "puncak_gmt", "nilai_puncak"]], on="episode_id").reset_index(drop=True)
        jam = lambda c: (b[c].to_numpy().astype("datetime64[h]") - T0).astype(int)  # noqa: E731
        A_, Z_, TP = jam("awal_gmt"), jam("akhir_gmt"), jam("puncak_gmt")
        S = b.site_id.map(idx).to_numpy()
        rows = []
        for k in range(len(b)):
            s, s0, L = S[k], int(b.s0.iat[k]), int(b.L_jam.iat[k])
            xi, A, Bl, Bs = ev.xi_blok(X, s, A_[k], Z_[k], TP[k], s0, L)
            y = X[s0:s0 + L, s]
            m = ev.metrik_blok(y, y.copy(), s0, TP[k])
            jmax = s0 + ev.argmax_awal(y)
            rows.append({"xi": xi, "alasan_A_seri_luar_blok": A, "alasan_B_lebih": Bl, "alasan_B_sama": Bs,
                         "n_jam_maks_dalam_blok": int((y == y.max()).sum()),
                         "y_maks_blok": float(y.max()), "t_maks_blok_gmt": T0 + np.timedelta64(int(jmax), "h"),
                         "maks_blok_bukan_puncak_e": int(jmax) != int(TP[k]), **{f"sempurna_{x}": v for x, v in m.items()}})
        R = pd.concat([b, pd.DataFrame(rows)], axis=1)
        assert (R.alasan_A_seri_luar_blok == R.maks_terlihat_luar_blok).all(), "alasan A tidak sama dengan bendera v3"
        semua.append(R)
        lolos = R[R.xi]
        gagal = R[~R.xi]
        uji.append({"periode": per, "r_km": r, "entri_LR": len(R), "entri_xi1": len(lolos),
                    "xi1_bias_tidak_nol": int((lolos.sempurna_bias_mag != 0).sum()),
                    "xi1_Emag_tidak_nol": int((lolos.sempurna_E_mag != 0).sum()),
                    "xi1_Etime_tidak_nol": int((lolos.sempurna_E_time != 0).sum()),
                    "xi1_MAE_RMSE_Edur_tidak_nol": int(((lolos.sempurna_MAE != 0) | (lolos.sempurna_RMSE != 0) |
                                                        (lolos.sempurna_E_dur != 0)).sum()),
                    "xi0_entri": len(gagal),
                    "xi0_bias_tidak_nol": int((gagal.sempurna_bias_mag != 0).sum()),
                    "xi0_Etime_tidak_nol": int((gagal.sempurna_E_time != 0).sum()),
                    "maks_blok_bukan_puncak_e_pada_xi1": int(lolos.maks_blok_bukan_puncak_e.sum())})
        R["uid"] = R.block_id
        for tipe in LR + ["semua"]:
            rt = R if tipe == "semua" else R[R.tipe == tipe]
            for L in (6, 12, 24, "semua"):
                rl = rt if L == "semua" else rt[rt.L_jam == L]
                peny.append({"periode": per, "r_km": r, "tipe": tipe, "L_jam": L, "entri_skenario": len(rl),
                             "blok_fisik_unik": rl.block_id.nunique(), "episode_unik": rl.episode_id.nunique(),
                             "stasiun": rl.site_id.nunique(),
                             "entri_lolos_12": int(rl.xi.sum()), "blok_fisik_unik_lolos_12": rl[rl.xi].block_id.nunique(),
                             "episode_unik_lolos_12": rl[rl.xi].episode_id.nunique()})
        A, Bl, Bs = R.alasan_A_seri_luar_blok, R.alasan_B_lebih, R.alasan_B_sama
        Bx = Bl | Bs
        tumpang.append({"periode": per, "r_km": r, "entri_LR": len(R), "A_lama": int(A.sum()), "B_total": int(Bx.sum()),
                        "B_lebih": int(Bl.sum()), "B_sama": int(Bs.sum()), "B_lebih_dan_sama": int((Bl & Bs).sum()),
                        "A_saja": int((A & ~Bx).sum()), "B_saja": int((~A & Bx).sum()), "A_dan_B": int((A & Bx).sum()),
                        "keluar_12": int((~R.xi).sum()), "cek_A_plus_B_minus_irisan": int(A.sum() + Bx.sum() - (A & Bx).sum())})
        if per == "latih" and r == 50:
            pil = {"dua_episode_B_lebih": R[R.alasan_B_lebih & ~R.alasan_A_seri_luar_blok].sort_values("L_jam").iloc[0],
                   "maksimum_seri_A": R[R.alasan_A_seri_luar_blok & ~Bx].iloc[0],
                   "seri_di_dalam_blok_tetap_layak": R[R.xi & (R.n_jam_maks_dalam_blok > 1)].iloc[0],
                   "layak_biasa": R[R.xi & (R.L_jam == 12) & (R.posisi == "puncak_tengah")].iloc[0]}
            for nama, x in pil.items():
                s = idx[x.site_id]
                a0, z0 = int((np.datetime64(x.awal_gmt, "h") - T0).astype(int)), int((np.datetime64(x.akhir_gmt, "h") - T0).astype(int))
                lo, hi = int(x.s0) - 2, int(x.s0) + int(x.L_jam) + 1
                for t in range(lo, hi + 1):
                    contoh.append({"contoh": nama, "site_id": x.site_id, "tipe": x.tipe, "L_jam": x.L_jam, "posisi": x.posisi,
                                   "jam_gmt": str(T0 + np.timedelta64(t, "h")), "pm25": None if np.isnan(X[t, s]) else float(X[t, s]),
                                   "di_blok": int(x.s0) <= t < int(x.s0) + int(x.L_jam), "di_episode_e": a0 <= t <= z0,
                                   "puncak_e": t == int((np.datetime64(x.puncak_gmt, "h") - T0).astype(int)),
                                   "xi": bool(x.xi), "bias_sempurna_definisi_episode": x.sempurna_bias_mag,
                                   "Etime_sempurna_definisi_episode": x.sempurna_E_time})
        print(f"{per} r={r}: {uji[-1]}", flush=True)
    pd.concat(semua, ignore_index=True).drop(columns=["uid"]).to_parquet(OUT / per / "blok_evaluasi.parquet", index=False)
    del X, P

pd.DataFrame(uji).to_csv(OUT / f"uji_rekonstruksi_sempurna{SUF}.csv", index=False)
pd.DataFrame(peny).to_csv(OUT / f"penyebut_final{SUF}.csv", index=False)
pd.DataFrame(tumpang).to_csv(OUT / f"tumpang_alasan{SUF}.csv", index=False)
if contoh:
    pd.DataFrame(contoh).to_csv(OUT / "contoh_uji.csv", index=False)
U = pd.DataFrame(uji)
ok = (U[["xi1_bias_tidak_nol", "xi1_Emag_tidak_nol", "xi1_Etime_tidak_nol", "xi1_MAE_RMSE_Edur_tidak_nol"]] == 0).all().all()
print("UJI REKONSTRUKSI SEMPURNA:", "LULUS" if ok else "GAGAL")
pd.set_option("display.width", 250, "display.max_columns", 30)
print(pd.DataFrame(tumpang).to_string(index=False))
sys.exit(0 if ok else 1)
