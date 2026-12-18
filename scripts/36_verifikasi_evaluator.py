"""Verifikasi perilaku evaluator (scripts/evaluasi_puncak.py dan agregasi scripts/31) terhadap jawaban yang dihitung tangan.

Keluaran: results/verifikasi_evaluator_v1/hasil_uji.csv, ringkasan.json
Acuan: protokol kelayakan v4 (§0 parameter episode, §2 aturan maksimum jam paling awal, §4 aturan alarm palsu)
dan adendum v5 §8. Teks persamaan Bab III rev08 tidak tersedia di Codespace, sehingga uji ini memverifikasi
perilaku terhadap definisi tertulis di v4/v5 dan docstring evaluator, bukan terhadap teks persamaan.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluasi_puncak as ep  # noqa: E402

ROOT = ep.ROOT
OUT = ROOT / "results/verifikasi_evaluator_v1"
HASIL: list[dict] = []


def cek(kelompok, nama, nilai, harapan, tol=1e-9):
    if isinstance(harapan, bool) or harapan is None:
        ok = nilai == harapan
    else:
        ok = abs(float(nilai) - float(harapan)) <= tol
    HASIL.append({"kelompok": kelompok, "uji": nama, "nilai": nilai, "harapan": harapan, "lulus": bool(ok)})


def m(y, yh, tp):
    return ep.metrik_blok(np.asarray(y, float), np.asarray(yh, float), 0, tp)


def uji_fungsi():
    assert (ep.THETA, ep.D, ep.G, ep.M, ep.BETA) == (35.5, 3, 2, 3, 2.0)
    cek("parameter", "theta, d, g, m, beta = 35.5, 3, 2, 3, 2 (v4 §0, §1 no.5)", 1, 1)

    y = [10, 40, 80, 50, 20, 12]
    r = m(y, y, 2)
    for k in ("MAE", "RMSE", "bias_mag", "E_mag", "E_time", "E_dur"):
        cek("rekonstruksi sempurna", k, r[k], 0)
    cek("rekonstruksi sempurna", "terlewat", r["terlewat"], False)

    r = m([10, 20, 30], [11, 17, 30], 2)
    cek("galat per jam", "MAE = (1+3+0)/3", r["MAE"], 4 / 3)
    cek("galat per jam", "RMSE = sqrt((1+9+0)/3)", r["RMSE"], math.sqrt(10 / 3))

    cek("puncak seri", "argmax_awal([10,50,50,20]) = 1 (jam paling awal)", ep.argmax_awal(np.array([10, 50, 50, 20.])), 1)
    cek("puncak seri", "argmax_awal mengabaikan NaN", ep.argmax_awal(np.array([np.nan, 5, 9, 9.])), 2)
    r = m([10, 50, 50, 20], [10, 40, 60, 60], 1)
    cek("puncak seri", "rekonstruksi seri 60 di jam 2 & 3 -> t_hat = 2, E_time = 1", r["E_time"], 1)
    cek("puncak seri", "bias = 60 - 50", r["bias_mag"], 10)

    r = m([10, 30, 80, 40, 20, 10], [10, 20, 30, 50, 70, 30], 2)
    cek("puncak bergeser", "E_time = |4 - 2|", r["E_time"], 2)
    cek("puncak bergeser", "bias = 70 - 80 (negatif = puncak terlalu rendah)", r["bias_mag"], -10)
    cek("puncak bergeser", "E_mag = |bias|", r["E_mag"], 10)
    r = m([10, 30, 80, 40], [10, 30, 80, 90], 2)
    cek("puncak bergeser", "bias membandingkan maks rekonstruksi dengan y(t_p), bukan y_hat(t_p)", r["bias_mag"], 10)

    r = m([30, 35.5, 40, 50, 20], [30, 36, 20, 20, 20], 3)
    cek("durasi", "jam y >= 35,5: 3 (35,5 dihitung); jam y_hat >= 35,5: 1 -> E_dur = 2", r["E_dur"], 2)
    r = m([30, 40, 40, 30], [40, 40, 40, 40], 1)
    cek("durasi", "rekonstruksi terlalu panjang: |4 - 2| = 2", r["E_dur"], 2)

    cek("terlewat", "maks y_hat 35,4 < 35,5 -> terlewat", m([20, 60, 20], [20, 35.4, 20], 1)["terlewat"], True)
    cek("terlewat", "maks y_hat tepat 35,5 -> tidak terlewat", m([20, 60, 20], [20, 35.5, 20], 1)["terlewat"], False)

    fa = lambda v: ep.episode_rekonstruksi_ada(np.asarray(v, float))
    cek("alarm palsu", "3 jam >= theta berturut -> episode", fa([10, 40, 40, 40, 10]), True)
    cek("alarm palsu", "2 jam >= theta -> bukan episode (d = 3)", fa([10, 40, 40, 10, 10]), False)
    cek("alarm palsu", "jeda 1 jam (< g = 2) digabung: 40,40,0,40 -> episode 4 jam", fa([40, 40, 0, 40]), True)
    cek("alarm palsu", "jeda 2 jam (= g) tidak digabung: 40,40,0,0,40 -> bukan episode", fa([40, 40, 0, 0, 40]), False)
    cek("alarm palsu", "nilai tepat 35,5 dihitung >= theta", fa([35.5, 35.5, 35.5]), True)
    cek("alarm palsu (tafsiran rentang)", "40,NaN,40: jeda 1 jam dijembatani, rentang 3 jam -> episode menurut kode "
        "(hanya 2 jam >= theta; lihat diagnostik)", fa([40, np.nan, 40, 10]), True)
    cek("alarm palsu (tafsiran rentang)", "40,30,40 -> episode menurut kode (rentang b-a+1 = 3 >= d)", fa([40, 30, 40]), True)
    cek("alarm palsu", "semua di bawah ambang", fa([35.4] * 24), False)

    X = np.array([[10, 20, np.nan], [30, np.nan, np.nan]], float)
    w = np.array([1, 2, 4.])
    cek("IDW", "(10*1 + 20*0,25)/(1 + 0,25) = 12", ep.idw(X, w)[0], 15 / 1.25)
    cek("IDW", "hanya tetangga valid berbobot", ep.idw(X, w)[1], 30)

    Xs = np.zeros((10, 1))
    Xs[3:6, 0] = [40, 60, 40]
    cek("xi (12)", "blok hanya memuat episode -> xi = 1", ep.xi_blok(Xs, 0, 3, 5, 4, 2, 6)[0], True)
    Xs2 = Xs.copy()
    Xs2[7, 0] = 70
    cek("xi (12)", "blok memuat jam di luar episode > puncak -> xi = 0 (alasan B>)", ep.xi_blok(Xs2, 0, 3, 5, 4, 2, 6)[2], True)
    Xs3 = Xs.copy()
    Xs3[5, 0] = 60
    cek("xi (12)", "jam episode di luar blok = puncak -> xi = 0 (alasan A)", ep.xi_blok(Xs3, 0, 3, 5, 4, 1, 4)[1], True)


def uji_agregasi(folder: Path, model_ab: list[str], far_ab: dict):
    """Hitung ulang secara independen dari per_entri.parquet: agregasi episode, MR, selisih A-B, dan Δ alarm."""
    d = pd.read_parquet(folder / "per_entri.parquet")
    x = d[d.xi == 1]
    epi = x.groupby(["metode", "episode_id"]).agg(tipe=("tipe", "first"), E_mag=("E_mag", "mean"),
                                                  terlewat=("terlewat", "mean"), n=("xi", "size"))
    rk = pd.read_csv(folder / "pemulihan_puncak_episode.csv")
    for mt in d.metode.unique():
        e = epi.loc[mt]
        for tipe, g in [("semua", e), ("lokal", e[e.tipe == "lokal"]), ("regional", e[e.tipe == "regional"])]:
            r = rk[(rk.metode == mt) & (rk.nilai == tipe)].iloc[0]
            cek(f"agregasi {folder.parent.name}", f"{mt} {tipe}: E_mag = rata episode dari rata skenario xi=1",
                r.E_mag_rata, g.E_mag.mean(), 1e-9)
            cek(f"agregasi {folder.parent.name}", f"{mt} {tipe}: MR = rata episode dari porsi skenario terlewat",
                r.MR_rata, g.terlewat.mean(), 1e-9)
            cek(f"agregasi {folder.parent.name}", f"{mt} {tipe}: n_episode", r.n_episode, len(g))
    cek(f"agregasi {folder.parent.name}", "skenario xi = 0 tidak masuk agregasi episode",
        int(epi.n.sum() // d.metode.nunique()), int((d[d.metode == d.metode.iloc[0]].xi == 1).sum()))
    ab = pd.read_csv(folder / "selisih_AB.csv")
    for mdl in model_ab:
        for tipe in ("semua", "lokal", "regional"):
            a = epi.loc[f"{mdl}A"]
            b = epi.loc[f"{mdl}B"]
            if tipe != "semua":
                a, b = a[a.tipe == tipe], b[b.tipe == tipe]
            harap = (a.E_mag - b.E_mag.loc[a.index]).mean()
            r = ab[(ab.model == mdl) & (ab.tipe == tipe) & (ab.metrik == "E_mag")].iloc[0]
            cek(f"tanda Δ {folder.parent.name}", f"{mdl} {tipe}: Δ E_mag = A - B (positif = B lebih baik)",
                r.selisih_rata_A_min_B, harap, 1e-9)
    far = pd.read_csv(folder / "alarm_palsu.csv")
    far = far[far.L == "semua"].set_index("metode")
    for mdl, harap in far_ab.items():
        dA, dB = int(far.loc[f"{mdl}A"].n_alarm_palsu), int(far.loc[f"{mdl}B"].n_alarm_palsu)
        cek(f"tanda Δ {folder.parent.name}", f"{mdl}: Δ alarm palsu = A - B = {dA} - {dB}", dA - dB, harap)


def diagnostik_rentang(fpred: Path) -> pd.DataFrame:
    """Berapa alarm palsu yang hanya muncul karena tafsiran rentang (run < d jam >= theta setelah digabung)."""
    p = pd.read_parquet(fpred)
    k = p[p.jenis_blok == "kontrol"].sort_values(["block_id", "k_jam"])
    out = []
    for c in [c for c in p.columns if c.startswith("yhat_")]:
        n_rentang = n_hitung = 0
        for _, g in k.groupby("block_id", sort=False):
            v = g[c].to_numpy(float)
            eps = ep.episode_satu(v)
            if eps:
                n_rentang += 1
                atas = v >= ep.THETA
                n_hitung += any(atas[a:b + 1].sum() >= ep.D for a, b in eps)
        out.append({"metode": c[5:], "alarm_tafsiran_rentang": n_rentang,
                    "alarm_tafsiran_hitung_jam_ge_theta": n_hitung, "selisih": n_rentang - n_hitung})
    return pd.DataFrame(out)


def episode_literal_pers3(v, theta=35.5, d=3, g=2) -> bool:
    """Persamaan (2)-(3) ditulis apa adanya: ada a <= b dengan u_a = u_b = 1, b - a + 1 >= d, dan setiap jendela
    [t, t+g-1] di dalam [a, b-g+1] memuat >= 1 jam u = 1 (syarat tepi selalu dapat dipenuhi dengan memperlebar a, b)."""
    u = [int(o and x >= theta) for x, o in ((x, not np.isnan(x)) for x in v)]
    n = len(u)
    for a in range(n):
        for b in range(a + d - 1, n):
            if u[a] and u[b] and all(sum(u[t:t + g]) >= 1 for t in range(a, b - g + 2)):
                return True
    return False


def uji_persamaan_rev08(n_acak=20000):
    """Bandingkan evaluator dengan implementasi literal persamaan (3), (15)-(19) dari paper/rumus_bab3_rev08.tex."""
    rng = np.random.default_rng(1)
    gagal = {"(3)/(20) episode": 0, "(15) MAE": 0, "(15) RMSE": 0, "(16) bias": 0, "(17) t_hat": 0, "(18) dur": 0,
             "(19) terlewat": 0}
    for i in range(n_acak):
        L = (6, 12, 24)[i % 3]
        v = rng.choice([10.0, 30.0, 35.4, 35.5, 40.0, 80.0, np.nan], size=L, p=[.2, .15, .1, .1, .2, .15, .1])
        gagal["(3)/(20) episode"] += ep.episode_rekonstruksi_ada(v) != episode_literal_pers3(v)
        y = rng.choice([5.0, 20.0, 35.5, 50.0, 90.0], size=L)
        yh = np.round(rng.normal(30, 20, size=L), 0)
        tp = int(rng.integers(L))
        r = ep.metrik_blok(y, yh, 0, tp)
        mx = max(yh)
        t_hat = min(t for t in range(L) if yh[t] == mx)
        gagal["(15) MAE"] += not np.isclose(r["MAE"], sum(abs(yh - y)) / L)
        gagal["(15) RMSE"] += not np.isclose(r["RMSE"], math.sqrt(sum((yh - y) ** 2) / L))
        gagal["(16) bias"] += not np.isclose(r["bias_mag"], mx - y[tp])
        gagal["(17) t_hat"] += r["E_time"] != abs(t_hat - tp)
        gagal["(18) dur"] += r["E_dur"] != abs(sum(yh >= 35.5) - sum(y >= 35.5))
        gagal["(19) terlewat"] += r["terlewat"] != (mx < 35.5)
    for k, v in gagal.items():
        cek("kesetaraan persamaan rev08", f"{k}: evaluator = implementasi literal pada {n_acak:,} seri acak", v, 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    uji_fungsi()
    uji_persamaan_rev08()
    dg = diagnostik_rentang(ROOT / "results/eksperimen_xgboost_v1/prediksi_gabungan_validasi_r50.parquet")
    dg.to_csv(OUT / "diagnostik_tafsiran_durasi_alarm.csv", index=False)
    print(dg.to_string(index=False))
    uji_agregasi(ROOT / "results/eksperimen_lightgbm_terkontrol_v1/evaluasi", ["LGBM93"], {"LGBM93": 24})
    uji_agregasi(ROOT / "results/eksperimen_xgboost_v1/evaluasi", ["Ridge", "LGBM", "XGB"],
                 {"Ridge": -11, "LGBM": 32, "XGB": -2})
    h = pd.DataFrame(HASIL)
    h.to_csv(OUT / "hasil_uji.csv", index=False)
    import hashlib
    sha_tex = hashlib.sha256((ROOT / "paper/rumus_bab3_rev08.tex").read_bytes()).hexdigest()
    lulus_pers = bool(h[h.kelompok == "kesetaraan persamaan rev08"].lulus.all()) and \
        (h.kelompok == "kesetaraan persamaan rev08").sum() == 7
    ring = {"sha256_evaluasi_puncak": ep_sha(), "sha256_rumus_bab3_rev08_tex": sha_tex,
            "n_uji": len(h), "n_lulus": int(h.lulus.sum()),
            "kesetaraan_persamaan_rev08": "terverifikasi" if lulus_pers and h.lulus.all() else "GAGAL",
            "gagal": h[~h.lulus].to_dict("records"),
            "cakupan": "perilaku fungsi metrik (rekonstruksi sempurna, puncak seri, puncak bergeser, durasi, terlewat, "
                       "alarm palsu, IDW, xi) + agregasi skenario->episode + tanda Δ = A - B + kesetaraan dengan "
                       "implementasi literal persamaan (3), (15)-(20) rev08 pada 20.000 seri acak",
            "catatan_prosa": "persamaan (3) mendefinisikan episode dengan rentang b-a+1 >= d dan jeda < g; kode sama "
                             "dengan persamaan. Kalimat prosa Bab III-F 'at least d = 3 h at or above theta' lebih "
                             "sempit dari persamaan (contoh 40,30,40 adalah episode menurut (3)); disarankan menyelaraskan prosa.",
            "batas": "berkas evaluasi_puncak.py versi v4 (sha 4527ff…) tidak tersedia; kesetaraan diverifikasi terhadap "
                     "teks persamaan rev08 (paper/rumus_bab3_rev08.tex), bukan terhadap berkas v4"}
    (OUT / "ringkasan.json").write_text(json.dumps(ring, indent=2, ensure_ascii=False, default=str))
    print(h.groupby("kelompok").lulus.agg(["size", "sum"]).to_string())
    print(json.dumps({k: v for k, v in ring.items() if k != "gagal"}, indent=1, ensure_ascii=False))
    for g in ring["gagal"]:
        print("GAGAL", g)


def ep_sha():
    import hashlib
    return hashlib.sha256((ROOT / "scripts/evaluasi_puncak.py").read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
