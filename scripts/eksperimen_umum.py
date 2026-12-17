"""Fungsi bersama eksperimen lanjutan (RF, MLP, sensitivitas 100 km, set uji).

Aturan pemilihan baris, deduplikasi, fitur, dan target identik dengan scripts/30_latih_ridge.py,
tetapi radius dan periode bisa dipilih. Hasil tiap kandidat ditulis ke JSONL agar bisa dilanjutkan.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/dataset_v1"
KUNCI = ["block_id", "t_gmt"]
META = ["site_id", "jenis_blok", "k_jam", "L_jam", "y", "y_resid_li"]
N_LATIH = {50: 2166300}
SUMBER_LATIH = ["episode_geser", "acak", "kontrol"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fitur_kamus() -> tuple[list[str], list[str]]:
    baris = [l.split(",", 3)[:3] for l in (DATA / "kamus_fitur.csv").read_text().splitlines()[1:]]
    fa = [n for n, p, k in baris if p == "fitur" and k == "A"]
    fb = fa + [n for n, p, k in baris if p == "fitur" and k == "B"]
    assert len(fa) == 21 and len(fb) == 39
    return fa, fb


def _dedup(df: pd.DataFrame, isi: list[str], nama: str) -> tuple[pd.DataFrame, int]:
    nk = int(df.duplicated(KUNCI).sum())
    ni = int(df.duplicated(KUNCI + isi).sum())
    if nk != ni:
        raise SystemExit(f"{nama}: {nk - ni} jam duplikat dengan isi berbeda")
    return df.drop_duplicates(KUNCI), nk


def muat_latih(r: int, log=print) -> pd.DataFrame:
    fa, fb = fitur_kamus()
    kol = list(dict.fromkeys(KUNCI + META + fb))
    bag = [pd.read_parquet(DATA / "latih" / f"r{r}_{s}.parquet", columns=kol).assign(sumber=s) for s in SUMBER_LATIH]
    d = pd.concat(bag, ignore_index=True)
    n0 = len(d)
    d, nd = _dedup(d, ["y", "y_resid_li"] + fb, f"latih r{r}")
    d = d.sort_values(KUNCI, kind="stable").reset_index(drop=True)
    log(f"latih r{r}: {n0:,} -> {len(d):,} baris ({nd:,} salinan identik dibuang)")
    if r in N_LATIH:
        assert len(d) == N_LATIH[r], len(d)
    return d


def muat_periode(periode: str, r: int, log=print) -> pd.DataFrame:
    """Jam fisik unik blok protokol + kontrol, urut (jenis_blok, block_id, t_gmt)."""
    fa, fb = fitur_kamus()
    kol = list(dict.fromkeys(KUNCI + META + fb))
    bag = []
    for s in ("protokol", "kontrol"):
        d = pd.read_parquet(DATA / periode / f"r{r}_{s}.parquet", columns=kol)
        n0 = len(d)
        d, nd = _dedup(d, ["y", "y_resid_li"] + fb, f"{periode} r{r} {s}")
        log(f"{periode} r{r} {s}: {n0:,} baris entri -> {len(d):,} jam fisik unik")
        bag.append(d)
    return pd.concat(bag).sort_values(["jenis_blok", *KUNCI], ascending=[False, True, True], kind="stable") \
        .reset_index(drop=True)


class SkorBlok:
    """MAE rata-rata per blok fisik pada blok episode (protokol); tiap blok berbobot setara."""

    def __init__(self, val: pd.DataFrame):
        self.ep = (val.jenis_blok == "protokol").to_numpy()
        self.kode, _ = pd.factorize(val.block_id[self.ep])
        self.n = np.bincount(self.kode)
        self.y_ep = val.y_resid_li.to_numpy(np.float64)[self.ep]

    def resid_ep(self, pred_ep: np.ndarray) -> float:
        return float(np.mean(np.bincount(self.kode, np.abs(pred_ep.astype(np.float64) - self.y_ep)) / self.n))

    def __call__(self, pred_semua: np.ndarray) -> float:
        return self.resid_ep(pred_semua[self.ep])


def jsonl_baca(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def jsonl_tambah(p: Path, row: dict):
    with open(p, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def rss_puncak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def kolom_prediksi(val: pd.DataFrame) -> pd.DataFrame:
    return val[KUNCI + ["site_id", "jenis_blok", "k_jam", "L_jam", "y", "li"]].copy()
