"""Modul bersama evaluasi (protokol kelayakan v4). Definisi di sini = persamaan Bab III rev08.

Isi:
  muat_periode()     : matriks nilai valid (jam x lokasi) per split, metadata lokasi, jarak, himpunan tetangga
  episode_satu()     : persamaan (2)-(3), sama persis dengan scripts/21
  argmax_awal()      : aturan maksimum seri = jam PALING AWAL (dipakai di kedua sisi: observasi dan rekonstruksi)
  xi_blok()          : persamaan (12) beserta alasan eksklusi A/B
  metrik_blok()      : MAE, RMSE, bias/galat besaran, galat waktu, galat durasi (persamaan 15-18)
  idw()              : persamaan (14), beta = 2
  episode_rekonstruksi_ada() : aturan alarm palsu (run >= d jam dengan jeda < g, sama dengan definisi episode)
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pyproj import Geod

ROOT = Path(__file__).resolve().parents[1]
GRID = (ROOT / "data/processed/pm25_grid_v1").as_posix()
THETA, D, G, M = 35.5, 3, 2, 3
BETA = 2.0
PERIODE = {"latih": (2016, 2022), "validasi": (2023, 2023), "uji": (2024, 2025)}


def periode_argv(argv) -> tuple[list, str]:
    """Periode dari argumen baris perintah; bawaan latih+validasi (perilaku lama). Sufiks berkas ringkasan bila bukan bawaan."""
    per = [a for a in argv if a in PERIODE] or ["latih", "validasi"]
    return per, "" if per == ["latih", "validasi"] else "_" + "_".join(per)


def muat_periode(periode: str):
    th0, th1 = PERIODE[periode]
    T0 = np.datetime64(f"{th0}-01-01T00", "h")
    njam = int((np.datetime64(f"{th1 + 1}-01-01T00", "h") - T0).astype(int))
    st = pd.read_csv(ROOT / "results/praproses/stasiun_metadata.csv", dtype={"site_id": str, "state_code": str})
    st = st.sort_values("site_id").reset_index(drop=True)
    idx = {s: i for i, s in enumerate(st.site_id)}
    X = np.full((njam, len(st)), np.nan, dtype=np.float32)
    c = duckdb.connect()
    c.sql("SET memory_limit='900MB'; SET threads=2")
    for th in range(th0, th1 + 1):
        df = c.sql(f"""SELECT site_id, timestamp_gmt, pm25 FROM read_parquet('{GRID}/tahun_gmt={th}/bagian-*.parquet')
                       WHERE status = 'observed_valid'""").df()
        X[(df.timestamp_gmt.to_numpy().astype("datetime64[h]") - T0).astype(int), df.site_id.map(idx).to_numpy()] = \
            df.pm25.to_numpy(np.float32)
        del df
    n = len(st)
    lat, lon = st.lat_wgs84.to_numpy(float), st.lon_wgs84.to_numpy(float)
    ii, jj = np.triu_indices(n, 1)
    _, _, dist = Geod(ellps="WGS84").inv(lon[ii], lat[ii], lon[jj], lat[jj])
    Dkm = np.zeros((n, n), np.float32)
    Dkm[ii, jj] = Dkm[jj, ii] = dist / 1000
    np.fill_diagonal(Dkm, np.inf)
    pas = pd.read_csv(ROOT / "results/kelayakan_v3/pasangan_dekat_keputusan.csv", dtype=str)
    for a, b in zip(pas[pas.hubungan == "putus"].a, pas[pas.hubungan == "putus"].b):
        Dkm[idx[a], idx[b]] = Dkm[idx[b], idx[a]] = np.inf
    return {"X": X, "valid": ~np.isnan(X), "st": st, "idx": idx, "T0": T0, "njam": njam, "Dkm": Dkm}


def episode_satu(v: np.ndarray, theta: float = THETA, d: int = D, g: int = G):
    atas = np.nan_to_num(v, nan=-np.inf) >= theta
    if not atas.any():
        return []
    x = np.diff(np.r_[0, atas.astype(np.int8), 0])
    awal, akhir = np.flatnonzero(x == 1), np.flatnonzero(x == -1) - 1
    gab = [[awal[0], akhir[0]]]
    for a, b in zip(awal[1:], akhir[1:]):
        if a - gab[-1][1] - 1 < g:
            gab[-1][1] = b
        else:
            gab.append([a, b])
    return [(a, b) for a, b in gab if b - a + 1 >= d]


def argmax_awal(v: np.ndarray) -> int:
    """Indeks jam paling awal bernilai maksimum (NaN diabaikan)."""
    return int(np.nanargmax(v))


def xi_blok(X: np.ndarray, s: int, a: int, b: int, tp: int, s0: int, L: int):
    """Persamaan (12). Kembalikan (xi, alasan_A, alasan_B_lebih, alasan_B_sama).
    A: jam episode di luar blok bernilai = puncak (aturan lama v3).
    B: jam blok di luar episode bernilai > / = puncak (episode lain di stasiun yang sama)."""
    yp = X[tp, s]
    ep = np.arange(a, b + 1)
    bl = np.arange(s0, s0 + L)
    luar_blok = X[ep[(ep < s0) | (ep > s0 + L - 1)], s]
    luar_ep = X[bl[(bl < a) | (bl > b)], s]
    A = bool(np.any(luar_blok == yp))
    Bl = bool(np.any(luar_ep > yp))
    Bs = bool(np.any(luar_ep == yp))
    return (not (A or Bl or Bs)), A, Bl, Bs


def metrik_blok(y: np.ndarray, yhat: np.ndarray, s0: int, tp: int, theta: float = THETA) -> dict:
    e = yhat - y
    tp_hat = s0 + argmax_awal(yhat)
    b = float(np.max(yhat) - y[tp - s0])
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "bias_mag": b, "E_mag": abs(b), "E_time": abs(tp_hat - tp),
            "E_dur": abs(int((yhat >= theta).sum()) - int((y >= theta).sum())),
            "terlewat": bool(np.max(yhat) < theta)}


def idw(Xblok_tetangga: np.ndarray, jarak_km: np.ndarray, beta: float = BETA) -> np.ndarray:
    """Persamaan (14): Xblok_tetangga (L x n_tetangga, NaN = tidak valid), jarak (n_tetangga,)."""
    w = np.where(np.isnan(Xblok_tetangga), 0.0, jarak_km[None, :] ** (-beta))
    return np.nansum(np.nan_to_num(Xblok_tetangga) * w, axis=1) / w.sum(axis=1)


def episode_rekonstruksi_ada(yhat: np.ndarray, theta: float = THETA, d: int = D, g: int = G) -> bool:
    """Alarm palsu (persamaan 20): rekonstruksi di dalam blok kontrol memuat episode menurut (2)-(3)."""
    return len(episode_satu(yhat, theta, d, g)) > 0
