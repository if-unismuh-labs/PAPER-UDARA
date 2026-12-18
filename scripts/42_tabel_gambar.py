"""Tabel III, tabel Δ A-B, dan gambar hasil dari satu folder evaluasi (keluaran scripts/31).

Pemakaian: python scripts/42_tabel_gambar.py <folder_evaluasi> <folder_keluaran> <PERIODE_LABEL> <r_km> <berkas_prediksi>
Contoh kurva rekonstruksi dipilih dengan aturan tetap (bukan dipilih manual):
  untuk tiap tipe (lokal, regional): kandidat = episode dengan entri xi = 1 berposisi puncak_tengah dan L = 24;
  algoritma acuan = algoritma (A/B) dengan MAE per jam rata-rata blok terendah pada konfigurasi B;
  dipilih episode yang Δ E_mag (A - B) algoritma acuan paling dekat dengan median Δ tipe tersebut di antara kandidat;
  bila seri, episode_id terkecil (urutan leksikografis).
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

URUT = ["LI", "IDW", "RidgeA", "RidgeB", "LGBMA", "LGBMB", "XGBA", "XGBB", "RFA", "RFB", "MLPA", "MLPB"]
NAMA = {"LI": "LI", "IDW": "IDW", "Ridge": "Ridge", "LGBM": "LightGBM", "XGB": "XGBoost", "RF": "Random Forest",
        "MLP": "MLP"}


def nama(m: str) -> str:
    return m if m in ("LI", "IDW") else f"{NAMA[m[:-1]]} {m[-1]}"


def main(argv):
    ev, out, label, r_km, fpred = Path(argv[0]), Path(argv[1]), argv[2], int(argv[3]), Path(argv[4])
    out.mkdir(parents=True, exist_ok=True)
    ut = pd.read_csv(ev / "perbandingan_utama.csv").set_index("metode")
    urut = [m for m in URUT if m in ut.index]
    ut = ut.loc[urut]
    peny = pd.read_csv(ev / "penyebut.csv").set_index("metrik")
    info = json.loads((ev / "info_evaluasi.json").read_text())
    n_blok = int(peny.loc["MAE/RMSE per jam (utama)", "n_1"])
    n_ep = int(peny.loc["puncak per episode (utama)", "n_1"])
    n_ent = int(peny.loc["puncak per episode (utama)", "n_2"])
    n_lok = int(peny.loc["puncak per episode lokal", "n_1"])
    n_reg = int(peny.loc["puncak per episode regional", "n_1"])
    n_kon = int(peny.loc["alarm palsu (FAR)", "n_1"])
    status = info["status_metrik_bergantung_skrip_evaluasi"]

    t3 = pd.DataFrame({
        "Metode": [nama(m) for m in urut],
        "MAE (µg/m³)": ut.MAE_rata_blok.values, "RMSE (µg/m³)": ut.RMSE_rata_blok.values,
        "|galat besaran puncak| (µg/m³)": ut.E_mag_ep.values, "bias puncak (µg/m³)": ut.bias_ep.values,
        "galat waktu (jam)": ut.E_time_ep.values, "galat durasi (jam)": ut.E_dur_ep.values,
        "terlewat (%)": 100 * ut.MR_ep.values,
        "|galat puncak| lokal (µg/m³)": ut.E_mag_ep_lokal.values,
        "|galat puncak| regional (µg/m³)": ut.E_mag_ep_regional.values,
        "alarm palsu (n)": ut.n_alarm_palsu.astype(int).values, "alarm palsu (%)": ut.FAR_persen.values})
    t3.to_csv(out / "tabel_III.csv", index=False)
    cat = (f"Periode: {label}. Radius tetangga: {r_km} km. MAE/RMSE: rata-rata antarblok fisik (n = {n_blok:,} blok). "
           f"Metrik puncak: rata-rata skenario xi = 1 per episode, bobot setara antar-episode "
           f"(n = {n_ep:,} episode; {n_ent:,} entri; lokal {n_lok:,}, regional {n_reg:,}). "
           f"Alarm palsu: n = {n_kon:,} blok kontrol. Status metrik puncak dan alarm palsu: {status}.")
    md = ["| " + " | ".join(t3.columns) + " |", "|" + "---|" * len(t3.columns)]
    for _, r in t3.iterrows():
        md.append("| " + " | ".join([r.iloc[0]] + [f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.iloc[1:]]) + " |")
    (out / "tabel_III.md").write_text(f"**Tabel III ({label}, r = {r_km} km)**\n\n" + "\n".join(md) + f"\n\n{cat}\n")

    ab = pd.read_csv(ev / "selisih_AB.csv")
    far = pd.read_csv(ev / "bootstrap_far_stasiun.csv")
    bt = pd.read_csv(ev / "bootstrap_AB_klaster.csv") if (ev / "bootstrap_AB_klaster.csv").exists() else None
    rows = []
    for mdl in [m for m in ["Ridge", "LGBM", "XGB", "RF", "MLP"] if f"{m}A" in ut.index]:
        g = ab[ab.model == mdl]
        v = lambda tipe, k: g[(g.tipe == tipe) & (g.metrik == k)].selisih_rata_A_min_B.iloc[0]
        row = {"Algoritma": NAMA[mdl], "Δ|galat puncak| lokal": v("lokal", "E_mag"),
               "Δ|galat puncak| regional": v("regional", "E_mag"),
               "Δ regional − lokal": v("regional_min_lokal", "E_mag"),
               "Δ terlewat lokal (poin %)": 100 * v("lokal", "terlewat"),
               "Δ terlewat regional (poin %)": 100 * v("regional", "terlewat"),
               "Δ alarm palsu (blok)": int(far[(far.metode == mdl) & far.besaran.str.startswith("Δ")].selisih_alarm_A_min_B.iloc[0])}
        fr = far[(far.metode == mdl) & far.besaran.str.startswith("Δ")].iloc[0]
        row["Δ alarm palsu (%) [CI95 stasiun]"] = f"{100 * fr.nilai:.3f} [{100 * fr.CI95_bawah:.3f}; {100 * fr.CI95_atas:.3f}]"
        if bt is not None:
            for tipe in ("lokal", "regional", "regional_min_lokal"):
                b = bt[(bt.model == mdl) & (bt.tipe == tipe) & (bt.metrik == "E_mag")].iloc[0]
                row[f"CI95 klaster {tipe}"] = f"[{b.CI95_bawah:.2f}; {b.CI95_atas:.2f}]"
        else:
            row["CI95 klaster"] = "belum (peta klaster tidak tersedia)"
        rows.append(row)
    td = pd.DataFrame(rows)
    td.to_csv(out / "tabel_delta_AB.csv", index=False)

    # Gambar 1: Δ A-B lokal vs regional
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(td))
    ax.bar(x - 0.2, td["Δ|galat puncak| lokal"], 0.4, label=f"lokal (n = {n_lok:,} episode)")
    ax.bar(x + 0.2, td["Δ|galat puncak| regional"], 0.4, label=f"regional (n = {n_reg:,} episode)")
    if bt is not None:
        for i, mdl in enumerate([m for m in ["Ridge", "LGBM", "XGB", "RF", "MLP"] if f"{m}A" in ut.index]):
            for dx, tipe in ((-0.2, "lokal"), (0.2, "regional")):
                b = bt[(bt.model == mdl) & (bt.tipe == tipe) & (bt.metrik == "E_mag")].iloc[0]
                ax.errorbar(i + dx, b.selisih_A_min_B, yerr=[[b.selisih_A_min_B - b.CI95_bawah], [b.CI95_atas - b.selisih_A_min_B]],
                            fmt="none", ecolor="k", capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, td.Algoritma)
    ax.set_ylabel("Δ |galat besaran puncak| A − B (µg/m³)")
    ax.set_title(f"Manfaat fitur tetangga — {label}, r = {r_km} km", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gambar_delta_AB.png", dpi=200)
    plt.close(fig)

    # Gambar 2: MAE per jam vs galat puncak
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for m in urut:
        ax.scatter(ut.loc[m, "MAE_rata_blok"], ut.loc[m, "E_mag_ep"], marker="o" if m[-1] != "B" else "s")
        ax.annotate(nama(m), (ut.loc[m, "MAE_rata_blok"], ut.loc[m, "E_mag_ep"]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlabel(f"MAE per jam, rata-rata blok (µg/m³; n = {n_blok:,} blok)")
    ax.set_ylabel(f"|galat besaran puncak| (µg/m³; n = {n_ep:,} episode)")
    ax.set_title(f"{label}, r = {r_km} km", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "gambar_mae_vs_puncak.png", dpi=200)
    plt.close(fig)

    # Gambar 3: contoh kurva rekonstruksi (aturan pemilihan di docstring)
    epi = pd.read_parquet(ev / "per_entri.parquet")
    algB = min([m for m in urut if m.endswith("B") and m not in ("LI", "IDW")], key=lambda m: ut.loc[m, "MAE_rata_blok"])
    mdl = algB[:-1]
    pas = pd.read_parquet(ev / "berpasangan_AB_episode.parquet")
    pas = pas[pas.model == mdl]
    kand = epi[(epi.metode == algB) & (epi.xi == 1) & (epi.L == 24) & (epi.posisi == "puncak_tengah")]
    pred = pd.read_parquet(fpred)
    pilihan = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, tipe in zip(axs, ("lokal", "regional")):
        k = kand[kand.tipe == tipe]
        pp = pas[pas.episode_id.isin(k.episode_id)]
        med = pas[pas.tipe == tipe].d_E_mag.median()
        pp = pp.assign(jarak=(pp.d_E_mag - med).abs()).sort_values(["jarak", "episode_id"])
        e_id = pp.episode_id.iloc[0]
        blok = k[k.episode_id == e_id].block_id.iloc[0]
        b = pred[pred.block_id == blok].sort_values("k_jam")
        jam = b.k_jam.to_numpy()
        ax.plot(jam, b.y, "k-o", ms=3, label="observasi")
        for m, st in (("LI", ":"), ("IDW", "-."), (f"{mdl}A", "--"), (algB, "-")):
            ax.plot(jam, b[f"yhat_{m}"], st, label=nama(m))
        ax.axhline(35.5, color="grey", lw=0.6)
        ax.set_title(f"{tipe}: {e_id} (blok {blok}); Δ = {pp.d_E_mag.iloc[0]:.1f}, median Δ {tipe} = {med:.1f}", fontsize=7)
        ax.set_xlabel("jam di dalam blok (L = 24)")
        ax.set_ylabel("PM₂.₅ (µg/m³)")
        pilihan.append({"tipe": tipe, "episode_id": e_id, "block_id": blok, "algoritma_acuan": algB,
                        "delta_E_mag": pp.d_E_mag.iloc[0], "median_delta_tipe": med, "n_kandidat": len(pp)})
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Contoh rekonstruksi — {label}, r = {r_km} km (aturan pemilihan: lihat contoh_terpilih.csv)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "gambar_contoh_rekonstruksi.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(pilihan).assign(aturan=__doc__.split("Contoh kurva")[1].strip()).to_csv(out / "contoh_terpilih.csv",
                                                                                          index=False)
    print((out / "tabel_III.md").read_text())
    print(td.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
