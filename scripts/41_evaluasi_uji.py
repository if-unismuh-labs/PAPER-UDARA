"""Evaluasi set uji 2024-2025 dengan model TERKUNCI (langkah 6). Hanya dijalankan setelah scripts/40_kunci_model.py.

Urutan:
  1. Muat manifest kunci terkini; cocokkan SHA-256 semua artefak model -> berhenti bila berbeda.
  2. Cocokkan SHA-256 berkas results/dataset_v1/uji/*.parquet dengan manifest_dataset.csv (adendum v5 §8).
  3. Pemeriksaan integritas: batas split, L baris per entri, tepi valid, >=3 tetangga, dedup identik,
     penyebut = adendum v5 §8, hasil uji kebocoran U1-U8 (uji_kebocoran_uji.csv) semua lulus.
  4. Prediksi 12 metode per radius (LI, IDW, 5 algoritma x A/B) -> results/evaluasi_uji_v1/prediksi_gabungan_uji_r{r}.parquet
  5. Evaluasi dengan scripts/31 (--periode=uji) -> results/evaluasi_uji_v1/r{r}/
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eksperimen_umum as U  # noqa: E402
import model_terkunci as MT  # noqa: E402

R = U.ROOT / "results"
OUT = R / "evaluasi_uji_v1"


def main():
    kunci_dir = R / "kunci_model_v1"
    if not (kunci_dir / "TERKINI.txt").exists():
        sys.exit("TERHAMBAT: belum ada manifest kunci (jalankan scripts/40_kunci_model.py dulu)")
    nama, sha_m = (kunci_dir / "TERKINI.txt").read_text().split()
    fm = kunci_dir / nama
    assert U.sha(fm) == sha_m, "manifest kunci berubah"
    man = json.loads(fm.read_text())
    for b in man["model"]:
        for n, p in b["artefak"].items():
            assert U.sha(U.ROOT / p) == b["sha256"][n], f"artefak berubah setelah dikunci: {p}"
    print(f"manifest kunci {nama} cocok ({len(man['model'])} model)")

    md = pd.read_csv(R / "dataset_v1/manifest_dataset.csv")
    md = md[md.periode == "uji"]
    hilang = [b for b in md.berkas if not (U.ROOT / b).exists()]
    if hilang:
        sys.exit("TERHAMBAT: berkas set uji belum tersedia di Codespace: " + ", ".join(hilang))
    for b, h in zip(md.berkas, md.sha256):
        assert U.sha(U.ROOT / b) == h, f"hash berkas uji tidak cocok manifest: {b}"
    kb = pd.read_csv(R / "dataset_v1/uji_kebocoran_uji.csv")
    assert kb.lulus.astype(str).str.lower().eq("true").all(), "ada uji kebocoran set uji yang gagal"
    OUT.mkdir(parents=True, exist_ok=True)
    fa, fb = U.fitur_kamus()
    fitur = {"A": fa, "B": fb}
    integ = []
    for r in (50, 100):
        uji = U.muat_periode("uji", r)
        t = uji.t_gmt
        integ += [{"r_km": r, "uji": "batas split 2024-01-01..2025-12-31",
                   "lulus": bool(t.min() >= pd.Timestamp("2024-01-01") and t.max() < pd.Timestamp("2026-01-01")),
                   "detail": f"{t.min()} .. {t.max()}"},
                  {"r_km": r, "uji": "L baris per blok (k_jam 0..L-1)",
                   "lulus": bool((uji.groupby("block_id").agg(n=("k_jam", "size"), L=("L_jam", "first"))
                                  .eval("n == L")).all()), "detail": f"{uji.block_id.nunique():,} blok"},
                  {"r_km": r, "uji": "tepi blok valid", "lulus": bool(uji[["y_tepi_kiri", "y_tepi_kanan"]].notna().all().all()),
                   "detail": ""},
                  {"r_km": r, "uji": ">= 3 tetangga valid tiap jam", "lulus": bool((uji.tet_n_valid >= 3).all()),
                   "detail": f"min {uji.tet_n_valid.min()}"},
                  {"r_km": r, "uji": "residual = y - li", "lulus": bool(np.abs(uji.y - uji.li - uji.y_resid_li).max() < 1e-3),
                   "detail": ""}]
        assert all(i["lulus"] for i in integ if i["r_km"] == r), integ
        pred = U.kolom_prediksi(uji)
        li = uji.li.to_numpy(np.float64)
        pred["yhat_LI"], pred["yhat_IDW"] = li, uji.tet_idw.to_numpy(np.float64)
        for b in [b for b in man["model"] if b["r_km"] == r]:
            paths = {n: U.ROOT / p for n, p in b["artefak"].items()}
            res = MT.prediksi_resid(b["algoritma"], b["konfigurasi"], paths, uji, b["fitur"])
            pred[f"yhat_{b['algoritma']}{b['konfigurasi']}"] = li + res
        fp = OUT / f"prediksi_gabungan_uji_r{r}.parquet"
        pred.to_parquet(fp, index=False)
        print(f"r{r}: {len(pred):,} jam uji diprediksi, {len([c for c in pred if c.startswith('yhat_')])} metode")
        subprocess.run([sys.executable, str(U.ROOT / "scripts/31_evaluasi_prediksi.py"), str(fp), str(OUT / f"r{r}"),
                        f"--r={r}", "--periode=uji"], check=True, stdout=open(OUT / f"log_31_r{r}.txt", "w"))
    pd.DataFrame(integ).to_csv(OUT / "integritas_uji.csv", index=False)
    subprocess.run([sys.executable, str(U.ROOT / "scripts/39_banding_radius.py"), str(OUT / "r50"), str(OUT / "r100"),
                    str(OUT / "banding_radius")], check=True)
    (OUT / "manifest_kunci_dipakai.txt").write_text(f"{nama}\n{sha_m}\n")


if __name__ == "__main__":
    main()
