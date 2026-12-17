"""Fitur dataset v1 (kamus: results/dataset_v1/kamus_fitur.csv). Satu fungsi untuk semua jenis blok dan semua periode,
dipakai juga oleh uji kebocoran (tahap 4), sehingga fitur yang diuji = fitur yang dibangun.

fitur_blok(X, s, s0, L, N, dN, offset_jam, T0) -> dict kolom (panjang L), hanya membaca:
  - target s pada jam [s0-6 .. s0-1] dan [s0+L .. s0+L+5] (dipotong pada batas split),
  - tetangga N pada jam [s0-1 .. s0+L] (tepi + blok).
Nilai target di dalam blok TIDAK pernah dibaca untuk fitur; hanya untuk kolom target y dan y_resid_li.
"""
from __future__ import annotations

import numpy as np

THETA = 35.5
K = 6
BETA = 2.0


def _kemiringan(v: np.ndarray) -> float:
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return np.nan
    x = np.arange(len(v), dtype=float)[ok]
    y = v[ok].astype(float)
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def _rata_berbobot(nilai: np.ndarray, w: np.ndarray) -> np.ndarray:
    """nilai: L x n (NaN = tidak dipakai), w: n. Rata-rata berbobot per baris; NaN bila tidak ada yang sah."""
    ok = ~np.isnan(nilai)
    ww = np.where(ok, w[None, :], 0.0)
    s = ww.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, np.nansum(np.where(ok, nilai, 0.0) * ww, axis=1) / s, np.nan)


def fitur_blok(X: np.ndarray, s: int, s0: int, L: int, N: np.ndarray, dN: np.ndarray, offset_jam: int,
               T0: np.datetime64) -> dict:
    njam = X.shape[0]
    k = np.arange(L)
    t = s0 + k
    yl, yr = float(X[s0 - 1, s]), float(X[s0 + L, s])
    li = yl + (k + 1) / (L + 1) * (yr - yl)
    pra = X[max(0, s0 - K):s0, s]
    pasca = X[s0 + L:min(njam, s0 + L + K), s]

    def ringkas(v):
        ok = ~np.isnan(v)
        return (float(np.nanmean(v)) if ok.any() else np.nan, float(np.nanmax(v)) if ok.any() else np.nan,
                _kemiringan(v), int(ok.sum()))

    pr, pm, pk, pn = ringkas(pra)
    sr, sm, sk, sn = ringkas(pasca)
    lokal = (T0 + t.astype("timedelta64[h]")) + np.timedelta64(int(offset_jam), "h")
    hari = lokal.astype("datetime64[D]")
    jam = (lokal - hari).astype(int)
    dow = (hari.astype(int) + 3) % 7                      # 1970-01-01 = Kamis -> Senin = 0
    doy = (hari - hari.astype("datetime64[Y]")).astype(int)
    out = {
        "y": X[t, s].astype(np.float32),
        "y_resid_li": (X[t, s] - li).astype(np.float32),
        "y_tepi_kiri": np.full(L, yl), "y_tepi_kanan": np.full(L, yr), "li": li,
        "pra_rata6": np.full(L, pr), "pra_maks6": np.full(L, pm), "pra_kemiringan6": np.full(L, pk),
        "pra_n_valid6": np.full(L, pn),
        "pasca_rata6": np.full(L, sr), "pasca_maks6": np.full(L, sm), "pasca_kemiringan6": np.full(L, sk),
        "pasca_n_valid6": np.full(L, sn),
        "k_jam": k, "sisa_jam": L - 1 - k, "L_jam": np.full(L, L), "posisi_rel": (k + 0.5) / L,
        "jam_lokal_sin": np.sin(2 * np.pi * jam / 24), "jam_lokal_cos": np.cos(2 * np.pi * jam / 24),
        "hari_minggu_sin": np.sin(2 * np.pi * dow / 7), "hari_minggu_cos": np.cos(2 * np.pi * dow / 7),
        "musim_sin": np.sin(2 * np.pi * doy / 365.25), "musim_cos": np.cos(2 * np.pi * doy / 365.25),
    }
    # ---- tetangga (konfigurasi B); N sudah terurut menurut jarak, relasi pasangan putus sudah dikecualikan
    V = X[s0:s0 + L][:, N].astype(float)                  # L x n
    vl, vr = X[s0 - 1, N].astype(float), X[s0 + L, N].astype(float)
    w = dN.astype(float) ** (-BETA)
    ok = ~np.isnan(V)
    nv = ok.sum(axis=1)
    out["tet_idw"] = _rata_berbobot(V, w)
    with np.errstate(all="ignore"):
        out["tet_median"] = np.nanmedian(np.where(ok, V, np.nan), axis=1) if V.shape[1] else np.full(L, np.nan)
        out["tet_maks"] = np.nanmax(np.where(ok, V, -np.inf), axis=1)
        out["tet_min"] = np.nanmin(np.where(ok, V, np.inf), axis=1)
        out["tet_sd"] = np.nanstd(V, axis=1)
        out["tet_porsi_ge_theta"] = (np.nan_to_num(V, nan=-np.inf) >= THETA).sum(axis=1) / nv
    out["tet_n_valid"] = nv
    out["tet_delta_kiri_idw"] = _rata_berbobot(V - vl[None, :], w)
    out["tet_delta_kanan_idw"] = _rata_berbobot(V - vr[None, :], w)
    lg = lambda a: np.log(np.maximum(a, 0) + 1)  # noqa: E731
    out["tet_lograsio_kiri_idw"] = _rata_berbobot(lg(V) - lg(vl)[None, :], w)
    out["tet_lograsio_kanan_idw"] = _rata_berbobot(lg(V) - lg(vr)[None, :], w)
    li_j = vl[None, :] + (k[:, None] + 1) / (L + 1) * (vr - vl)[None, :]
    out["tet_anomali_li_idw"] = _rata_berbobot(V - li_j, w)
    for q in (1, 2, 3):
        out[f"tet{q}_nilai"] = np.full(L, np.nan)
        out[f"tet{q}_jarak"] = np.full(L, np.nan)
    for r_ in range(L):
        idx = np.flatnonzero(ok[r_])[:3]
        for q, j in enumerate(idx, 1):
            out[f"tet{q}_nilai"][r_] = V[r_, j]
            out[f"tet{q}_jarak"][r_] = dN[j]
    return {c: np.asarray(v, dtype=np.float32) for c, v in out.items()}


FITUR_A = ["y_tepi_kiri", "y_tepi_kanan", "li", "pra_rata6", "pra_maks6", "pra_kemiringan6", "pra_n_valid6",
           "pasca_rata6", "pasca_maks6", "pasca_kemiringan6", "pasca_n_valid6", "k_jam", "sisa_jam", "L_jam",
           "posisi_rel", "jam_lokal_sin", "jam_lokal_cos", "hari_minggu_sin", "hari_minggu_cos", "musim_sin",
           "musim_cos"]
FITUR_B = ["tet_idw", "tet_median", "tet_maks", "tet_min", "tet_sd", "tet_n_valid", "tet_porsi_ge_theta",
           "tet_delta_kiri_idw", "tet_delta_kanan_idw", "tet_lograsio_kiri_idw", "tet_lograsio_kanan_idw",
           "tet_anomali_li_idw", "tet1_nilai", "tet1_jarak", "tet2_nilai", "tet2_jarak", "tet3_nilai", "tet3_jarak"]
