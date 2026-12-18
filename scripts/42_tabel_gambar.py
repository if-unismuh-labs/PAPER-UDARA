"""Tabel III, tabel Δ, cakupan data, dan Gambar 4-8 Bab IV (kerangka rev08) dari satu folder evaluasi (skrip 31).

Pemakaian: python scripts/42_tabel_gambar.py <folder_evaluasi> <folder_keluaran> <label_periode> <r_km> <berkas_prediksi>

Aturan pemilihan contoh (Gambar 4, Bab IV-E rev08; ditetapkan sebelum hasil uji dilihat):
  untuk tiap tipe episode, dipilih episode uji yang besaran puncak observasinya y(t_p) paling dekat dengan median
  besaran puncak tipe itu, di antara episode dengan data tetangga lengkap. "Data tetangga lengkap" dioperasionalkan
  sebagai: ada entri xi = 1 dengan jumlah tetangga valid minimum di dalam blok = jumlah tetangga valid maksimum yang
  pernah teramati untuk stasiun itu pada periode yang sama (proksi |N_r(s)|; jumlah tetangga total tidak ada di dataset).
  Seri: episode_id terkecil. Blok yang ditampilkan: entri L = 24 posisi puncak_tengah; bila tidak ada, L terbesar
  posisi puncak_tengah; bila tidak ada, entri pertama menurut (L menurun, posisi). Garis: observasi, LI, IDW, dan
  algoritma dengan MAE per jam terendah pada konfigurasi B (A dan B).
Kasus gagal: per algoritma, episode dengan Δ |galat besaran puncak| terbesar positif dan terbesar negatif.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ALGO = ["Ridge", "RF", "XGB", "LGBM", "MLP"]
NAMA = {"Ridge": "Ridge", "RF": "Random forest", "XGB": "XGBoost", "LGBM": "LightGBM", "MLP": "MLP"}
URUT = ["LI", "IDW"] + [f"{a}{k}" for a in ALGO for k in "AB"]
POSISI = {"puncak_akhir": "late (f = 0.75)", "puncak_tengah": "central (f = 0.50)", "puncak_awal": "early (f = 0.25)"}


def nama(m: str) -> tuple[str, str]:
    if m == "LI":
        return "Linear interpolation", "–"
    if m == "IDW":
        return "IDW (β = 2)", "–"
    return NAMA[m[:-1]], m[-1]


def label_m(m: str) -> str:
    return m if m in ("LI", "IDW") else f"{NAMA[m[:-1]]} {m[-1]}"


def fmt(v, n=2):
    return "–" if pd.isna(v) else f"{v:.{n}f}"


def main(argv):
    ev, out, label, r_km, fpred = Path(argv[0]), Path(argv[1]), argv[2], int(argv[3]), Path(argv[4])
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((ev / "info_evaluasi.json").read_text())
    status = info["status_metrik_bergantung_skrip_evaluasi"]
    ut = pd.read_csv(ev / "perbandingan_utama.csv").set_index("metode")
    urut = [m for m in URUT if m in ut.index]
    ut = ut.loc[urut]
    peny = pd.read_csv(ev / "penyebut.csv").set_index("metrik")
    n_blok = int(peny.loc["MAE/RMSE per jam (utama)", "n_1"])
    n_ep = int(peny.loc["puncak per episode (utama)", "n_1"])
    n_ent = int(peny.loc["puncak per episode (utama)", "n_2"])
    n_lok = int(peny.loc["puncak per episode lokal", "n_1"])
    n_reg = int(peny.loc["puncak per episode regional", "n_1"])
    n_kon = int(peny.loc["alarm palsu (FAR)", "n_1"])
    entri = pd.read_csv(ev / "pemulihan_puncak_entri.csv")
    entri = entri[entri.strata == "semua"].set_index("metode")

    # ---------------- Tabel III ----------------
    t3 = []
    for m in urut:
        meth, cfg = nama(m)
        t3.append({"Method": meth, "Config.": cfg, "Hourly MAE (µg/m³)": ut.loc[m, "MAE_rata_blok"],
                   "Hourly RMSE (µg/m³)": ut.loc[m, "RMSE_rata_blok"],
                   "Peak magnitude abs. error (µg/m³)": ut.loc[m, "E_mag_ep"],
                   "Peak magnitude bias (µg/m³)": ut.loc[m, "bias_ep"],
                   "Peak timing abs. error (h)": ut.loc[m, "E_time_ep"],
                   "Duration abs. error (h)": ut.loc[m, "E_dur_ep"],
                   "Missed episodes (%)": 100 * ut.loc[m, "MR_ep"],
                   "False alarms (% of control blocks)": ut.loc[m, "FAR_persen"],
                   "False alarms (n)": int(ut.loc[m, "n_alarm_palsu"]),
                   "Missed, per entry (19) (%)": 100 * entri.loc[m, "MR_rata"],
                   "Peak magnitude abs. error, per entry (µg/m³)": entri.loc[m, "E_mag_rata"]})
    t3 = pd.DataFrame(t3)
    t3.to_csv(out / "tabel_III.csv", index=False)
    kol_utama = list(t3.columns[:10])
    md = ["| " + " | ".join(kol_utama) + " |", "|" + "---|" * len(kol_utama)]
    for _, r in t3.iterrows():
        md.append("| " + " | ".join([r["Method"], r["Config."]] + [fmt(r[c]) for c in kol_utama[2:]]) + " |")
    catatan = (f"{label}, r = {r_km} km. Hourly MAE/RMSE: mean over {n_blok:,} unique physical outage blocks (each block "
               f"weighted equally). Peak metrics and missed episodes: scenarios with ξ = 1 averaged within each episode, "
               f"then episodes weighted equally ({n_ep:,} episodes: {n_lok:,} local, {n_reg:,} regional; {n_ent:,} entries). "
               f"False alarms: {n_kon:,} control blocks. Per-entry values following (19) are in tabel_III.csv. "
               f"Status of peak and false-alarm metrics: {status}.")
    (out / "tabel_III.md").write_text(f"**TABLE III – {label}, r = {r_km} km**\n\n" + "\n".join(md) + f"\n\n{catatan}\n")

    # ---------------- Tabel Δ (Bab IV-C) ----------------
    ab = pd.read_csv(ev / "selisih_AB.csv")
    bt_path = ev / "bootstrap_AB_klaster.csv"
    bt = pd.read_csv(bt_path) if bt_path.exists() else None
    far = pd.read_csv(ev / "bootstrap_far_stasiun.csv")
    algo = [a for a in ALGO if f"{a}A" in ut.index]
    rows = []
    for a in algo:
        for tipe in ("lokal", "regional", "regional_min_lokal"):
            for k, sat in (("E_mag", "µg/m³"), ("E_time", "h"), ("E_dur", "h"), ("terlewat", "proporsi"), ("MAE", "µg/m³")):
                g = ab[(ab.model == a) & (ab.tipe == tipe) & (ab.metrik == k)]
                b = bt[(bt.model == a) & (bt.nilai == tipe) & (bt.metrik == k)] if bt is not None else pd.DataFrame()
                if not len(g) and not len(b):
                    continue
                row = {"Algorithm": NAMA[a], "episode_type": tipe, "metric": k, "unit": sat,
                       "delta_A_minus_B": g.selisih_rata_A_min_B.iloc[0] if len(g) else np.nan}
                if tipe != "regional_min_lokal" and len(g):
                    row["n_episodes"] = int(g.n_episode.iloc[0])
                    row["share_B_better"] = g.porsi_B_lebih_kecil.iloc[0]
                if len(b):
                    row.update(delta_A_minus_B=b.selisih_A_min_B.iloc[0], CI95_low=b.CI95_bawah.iloc[0],
                               CI95_high=b.CI95_atas.iloc[0], n_clusters=int(b.n_klaster.iloc[0]),
                               CI_excludes_0=bool(b.CI95_bawah.iloc[0] > 0 or b.CI95_atas.iloc[0] < 0))
                rows.append(row)
        f = far[(far.metode == a) & far.besaran.str.startswith("Δ")].iloc[0]
        rows.append({"Algorithm": NAMA[a], "episode_type": "control blocks", "metric": "false alarms A - B",
                     "unit": "blocks / % of control blocks", "delta_A_minus_B": f.selisih_alarm_A_min_B,
                     "delta_percent": 100 * f.nilai, "CI95_low": 100 * f.CI95_bawah, "CI95_high": 100 * f.CI95_atas,
                     "CI_excludes_0": bool(f.CI95_bawah > 0 or f.CI95_atas < 0),
                     "n_clusters": int(f.n_stasiun), "catatan": "CI dalam % blok kontrol, bootstrap per stasiun"})
    td = pd.DataFrame(rows)
    td.to_csv(out / "tabel_delta_AB.csv", index=False)

    # ---------------- Cakupan (Bab IV-A) ----------------
    pe = pd.read_parquet(ev / "per_entri.parquet")
    e0 = pe[pe.metode == pe.metode.iloc[0]]
    kontrol = pd.read_parquet(ev / "per_blok_kontrol.parquet")
    k0 = kontrol[kontrol.metode == kontrol.metode.iloc[0]]
    x1 = e0[e0.xi == 1]
    ep1 = x1.groupby("episode_id").agg(tipe=("tipe", "first"))
    cak = [("stasiun target dengan >= 1 entri episode", e0.site_id.nunique()),
           ("stasiun dengan blok kontrol", k0.site_id.nunique()),
           ("entri episode L/R (semua)", len(e0)), ("blok fisik unik", e0.block_id.nunique()),
           ("entri xi = 1", len(x1)), ("episode dengan >= 1 entri xi = 1", len(ep1)),
           ("  lokal", int((ep1.tipe == "lokal").sum())), ("  regional", int((ep1.tipe == "regional").sum())),
           ("  indeterminate (tidak masuk sampel L/R)", 0), ("blok kontrol", len(k0))]
    for L in (6, 12, 24):
        for pos in POSISI:
            cak.append((f"entri xi = 1, L = {L} h, {POSISI[pos]}", int(((x1.L == L) & (x1.posisi == pos)).sum())))
    q = x1.n_tetangga_min.quantile([.25, .5, .75])
    cak += [("tetangga valid minimum per blok (entri xi = 1): median", q[.5]),
            ("  kuartil bawah", q[.25]), ("  kuartil atas", q[.75])]
    pd.DataFrame(cak, columns=["besaran", "nilai"]).to_csv(out / "cakupan_data.csv", index=False)

    # ---------------- Gambar 4: contoh rekonstruksi ----------------
    pred = pd.read_parquet(fpred)
    algB = min([m for m in urut if m.endswith("B")], key=lambda m: ut.loc[m, "MAE_rata_blok"])
    maks_site = e0.groupby("site_id").n_tetangga_min.max()
    lengkap = x1[x1.n_tetangga_min == x1.site_id.map(maks_site)]
    ep_pk = x1.drop_duplicates("episode_id").set_index("episode_id")[["tipe", "y_puncak"]]
    pilihan = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, tipe in zip(axs, ("lokal", "regional")):
        kand = ep_pk[(ep_pk.tipe == tipe) & ep_pk.index.isin(lengkap.episode_id)]
        med = ep_pk[ep_pk.tipe == tipe].y_puncak.median()
        kand = kand.assign(jarak=(kand.y_puncak - med).abs()).reset_index().sort_values(["jarak", "episode_id"])
        e_id = kand.episode_id.iloc[0]
        en = lengkap[lengkap.episode_id == e_id]
        urut_en = en.assign(_p=(en.posisi != "puncak_tengah").astype(int)).sort_values(["_p", "L", "posisi"],
                                                                                       ascending=[True, False, True])
        blok = urut_en.block_id.iloc[0]
        b = pred[pred.block_id == blok].sort_values("k_jam")
        jam = b.k_jam.to_numpy()
        ax.plot(jam, b.y, "k-o", ms=3, label="observed")
        for m, st in (("LI", ":"), ("IDW", "-."), (f"{algB[:-1]}A", "--"), (algB, "-")):
            ax.plot(jam, b[f"yhat_{m}"], st, label=label_m(m))
        ax.axhline(35.5, color="grey", lw=0.6)
        ax.set_title(f"{'Local' if tipe == 'lokal' else 'Regional'} episode {e_id}\n"
                     f"peak {kand.y_puncak.iloc[0]:.1f} µg/m³ (type median {med:.1f}); L = {int(urut_en.L.iloc[0])} h, "
                     f"{POSISI[urut_en.posisi.iloc[0]]}", fontsize=8)
        ax.set_xlabel("hour within outage block")
        ax.set_ylabel("PM₂.₅ (µg/m³)")
        pilihan.append({"tipe": tipe, "episode_id": e_id, "block_id": blok, "y_puncak": kand.y_puncak.iloc[0],
                        "median_puncak_tipe": med, "n_kandidat_tetangga_lengkap": len(kand),
                        "L": int(urut_en.L.iloc[0]), "posisi": urut_en.posisi.iloc[0], "algoritma_ditampilkan": algB[:-1]})
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Fig. 4 – {label}, r = {r_km} km", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig4_contoh_rekonstruksi.png", dpi=300)
    plt.close(fig)
    aturan = __doc__.split("Aturan pemilihan contoh")[1].split("Kasus gagal")[0].strip()
    pd.DataFrame(pilihan).assign(aturan=aturan).to_csv(out / "fig4_contoh_terpilih.csv", index=False)

    pas = pd.read_parquet(ev / "berpasangan_AB_episode.parquet")
    gagal = []
    for a in algo:
        p_ = pas[pas.model == a]
        for arah, r in (("Δ terbesar positif", p_.loc[p_.d_E_mag.idxmax()]), ("Δ terbesar negatif", p_.loc[p_.d_E_mag.idxmin()])):
            gagal.append({"algoritma": NAMA[a], "kasus": arah, "episode_id": r.episode_id, "tipe": r.tipe,
                          "site_id": r.site_id, "delta_E_mag": r.d_E_mag, "E_mag_A": r.A_E_mag, "E_mag_B": r.B_E_mag})
    pd.DataFrame(gagal).to_csv(out / "kasus_gagal.csv", index=False)

    # ---------------- Gambar 5: distribusi galat episode ----------------
    epi = pd.read_parquet(ev / "per_episode.parquet")
    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for ax, (k, lab) in zip(axs, (("E_mag", "|peak magnitude error| (µg/m³)"), ("E_time", "peak timing error (h)"),
                                  ("E_dur", "duration error (h)"))):
        data = [epi[epi.metode == m][k].to_numpy() for m in urut]
        ax.boxplot(data, showfliers=False, whis=(5, 95))
        ax.plot(range(1, len(urut) + 1), [np.mean(d_) for d_ in data], "D", ms=3, color="C3", label="mean")
        ax.set_ylabel(lab, fontsize=8)
    axs[0].legend(fontsize=7)
    axs[-1].set_xticks(range(1, len(urut) + 1), [label_m(m) for m in urut], rotation=45, ha="right", fontsize=7)
    fig.suptitle(f"Fig. 5 – {label}, r = {r_km} km; boxes: quartiles, whiskers: 5th–95th percentiles; "
                 f"n = {n_ep:,} episodes", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig5_distribusi_galat.png", dpi=300)
    plt.close(fig)

    # ---------------- Gambar 6: Δ lokal vs regional ----------------
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(algo))
    for dx, tipe, n_ in ((-0.18, "lokal", n_lok), (0.18, "regional", n_reg)):
        v, lo, hi = [], [], []
        for a in algo:
            if bt is not None:
                b = bt[(bt.model == a) & (bt.nilai == tipe) & (bt.metrik == "E_mag")].iloc[0]
                v.append(b.selisih_A_min_B); lo.append(b.CI95_bawah); hi.append(b.CI95_atas)
            else:
                v.append(ab[(ab.model == a) & (ab.tipe == tipe) & (ab.metrik == "E_mag")].selisih_rata_A_min_B.iloc[0])
        ax.bar(x + dx, v, 0.36, label=f"{'local' if tipe == 'lokal' else 'regional'} ({n_:,} episodes)")
        if bt is not None:
            ax.errorbar(x + dx, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt="none", ecolor="k", capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [NAMA[a] for a in algo])
    ax.set_ylabel("Δ |peak magnitude error|, A − B (µg/m³)")
    ax.set_title(f"Fig. 6 – {label}, r = {r_km} km; 95% event-clustered CI ({'2,000 replicates' if bt is not None else 'n/a'})",
                 fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig6_delta_lokal_regional.png", dpi=300)
    plt.close(fig)

    # ---------------- Gambar 7: Δ menurut L, fase, jumlah tetangga ----------------
    fe = ev / "bootstrap_AB_klaster_entri.csv"
    if fe.exists():
        be = pd.read_csv(fe)
        be = be[(be.metrik == "E_mag") & be.tipe_episode.notna()]
        kat = [("L", ["6", "12", "24"], "block length L (h)"),
               ("posisi", list(POSISI), "peak position in block"),
               ("bin_tetangga", ["3-4", "5-9", ">=10"], "valid neighbors (min over block)")]
        fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharey="row")
        for i, tipe in enumerate(("lokal", "regional")):
            for j, (kol, nilai, lab) in enumerate(kat):
                ax = axs[i, j]
                for ia, a in enumerate(algo):
                    g = be[(be.model == a) & (be.tipe_episode == tipe) & (be.strata == kol)].copy()
                    g["nilai"] = g.nilai.astype(str)
                    g = g.set_index("nilai").reindex(nilai)
                    xs = np.arange(len(nilai)) + (ia - 2) * 0.12
                    ax.errorbar(xs, g.selisih_A_min_B, yerr=[g.selisih_A_min_B - g.CI95_bawah, g.CI95_atas - g.selisih_A_min_B],
                                fmt="o", ms=3, capsize=2, label=NAMA[a])
                ax.axhline(0, color="k", lw=0.5)
                ax.set_xticks(range(len(nilai)), [POSISI.get(v, v).split(" ")[0] for v in nilai], fontsize=8)
                if i == 1:
                    ax.set_xlabel(lab, fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"Δ |peak error| (µg/m³)\n{'local' if tipe == 'lokal' else 'regional'}", fontsize=8)
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"Fig. 7 – {label}, r = {r_km} km; entry-level Δ (eq. 21) with 95% event-clustered CI", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "fig7_delta_strata.png", dpi=300)
        plt.close(fig)
        be.to_csv(out / "tabel_delta_strata.csv", index=False)

    # ---------------- Gambar 8: MAE vs galat puncak (RQ4) ----------------
    kor = json.loads((ev / "korelasi_peringkat_RQ4.json").read_text())
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    for m in urut:
        ax.scatter(ut.loc[m, "MAE_rata_blok"], ut.loc[m, "E_mag_ep"], marker="s" if m.endswith("B") else "o",
                   color="C1" if m.endswith("B") else ("C0" if m.endswith("A") else "k"))
        ax.annotate(label_m(m), (ut.loc[m, "MAE_rata_blok"], ut.loc[m, "E_mag_ep"]), fontsize=6.5, xytext=(3, 2),
                    textcoords="offset points")
    ci = kor.get("CI95")
    ax.set_title(f"Fig. 8 – {label}, r = {r_km} km; Spearman ρ = {kor['spearman_rho']:.2f}"
                 + (f" [95% CI {ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""), fontsize=8.5)
    ax.set_xlabel(f"hourly MAE (µg/m³; {n_blok:,} blocks)")
    ax.set_ylabel(f"|peak magnitude error| (µg/m³; {n_ep:,} episodes)")
    fig.tight_layout()
    fig.savefig(out / "fig8_mae_vs_puncak.png", dpi=300)
    plt.close(fig)
    print((out / "tabel_III.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
