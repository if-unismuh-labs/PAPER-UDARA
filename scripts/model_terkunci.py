"""Model terkunci: pelatihan ulang dengan konfigurasi tetap dan prediksi residual dari artefak tersimpan.

Format artefak (sama untuk 50 km dan 100 km):
  Ridge : joblib {"pipeline", "fitur"}             -> pipeline.predict(X float64)
  LGBM  : teks LightGBM                            -> Booster.predict(X float64)
  XGB   : JSON XGBoost                             -> Booster.predict(DMatrix(X float32))
  RF    : joblib {"pipeline", "fitur"}             -> pipeline.predict(X float32)
  MLP   : state_dict .pt + praproses joblib {"praproses", "target_rata", "target_sd"} + arsitektur
y_hat = li + residual.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eksperimen_umum as U  # noqa: E402

M37 = importlib.import_module("37_latih_mlp")
R = U.ROOT / "results"
ALGO = ["Ridge", "LGBM", "XGB", "RF", "MLP"]


def konfigurasi_50km() -> dict:
    """Konfigurasi terpilih 50 km untuk setiap (algoritma, konfigurasi)."""
    out = {}
    lcfg = json.loads((R / "eksperimen_lightgbm_v1/konfigurasi.json").read_text())
    ltb = pd.read_csv(R / "eksperimen_lightgbm_v1/tuning.csv")
    xsel = json.loads((R / "eksperimen_xgboost_v1/konfigurasi_terpilih.json").read_text())
    rsel = json.loads((R / "eksperimen_rf_v1/konfigurasi_terpilih.json").read_text())
    msel = json.loads((R / "eksperimen_mlp_v1/konfigurasi_terpilih.json").read_text())
    for k in "AB":
        rj = joblib.load(R / f"eksperimen_ridge_v1/model_ridge_{k}.joblib")
        out[("Ridge", k)] = {"alpha": float(rj["pipeline"].named_steps["ridge"].alpha)}
        t = ltb[(ltb.konfigurasi == k) & ltb.terpilih].iloc[0]
        out[("LGBM", k)] = {**lcfg["parameter_tetap"], "objective": t.objective, "num_leaves": int(t.num_leaves),
                            "min_data_in_leaf": int(t.min_data_in_leaf), "iterasi": int(t.iterasi_terbaik)}
        out[("XGB", k)] = dict(xsel[k])
        out[("RF", k)] = {kk: v for kk, v in rsel[k].items() if kk != "kandidat"}
        out[("MLP", k)] = dict(msel[k])
    return out


def path_artefak_50km(algo: str, k: str) -> dict:
    return {"Ridge": {"model": R / f"eksperimen_ridge_v1/model_ridge_{k}.joblib"},
            "LGBM": {"model": R / f"eksperimen_lightgbm_v1/model_lgbm_{k}.txt"},
            "XGB": {"model": R / f"eksperimen_xgboost_v1/model_xgb_{k}.json"},
            "RF": {"model": R / f"eksperimen_rf_v1/model_rf_{k}.joblib"},
            "MLP": {"model": R / f"eksperimen_mlp_v1/model_mlp_{k}.pt",
                    "praproses": R / f"eksperimen_mlp_v1/praproses_{k}.joblib",
                    "konfigurasi": R / "eksperimen_mlp_v1/konfigurasi_terpilih.json"}}[algo]


def path_artefak_dir(d: Path, algo: str, k: str) -> dict:
    ext = {"Ridge": "joblib", "LGBM": "txt", "XGB": "json", "RF": "joblib", "MLP": "pt"}[algo]
    p = {"model": d / f"{algo}_{k}.{ext}"}
    if algo == "MLP":
        p.update(praproses=d / f"MLP_{k}_praproses.joblib", konfigurasi=d / "MLP_konfigurasi.json")
    return p


def prediksi_resid(algo: str, k: str, paths: dict, df: pd.DataFrame, fitur: list[str]) -> np.ndarray:
    if algo in ("Ridge", "RF"):
        m = joblib.load(paths["model"])
        assert m["fitur"] == fitur
        if algo == "RF":
            m["pipeline"].set_params(rf__n_jobs=1)  # urutan penjumlahan pohon tetap -> prediksi deterministik
        return m["pipeline"].predict(df[fitur].to_numpy(np.float64 if algo == "Ridge" else np.float32))
    if algo == "LGBM":
        b = lgb.Booster(model_file=str(paths["model"]))
        assert b.feature_name() == fitur
        return b.predict(df[fitur].to_numpy(np.float64))
    if algo == "XGB":
        b = xgb.Booster(model_file=str(paths["model"]))
        assert b.feature_names == fitur
        return b.predict(xgb.DMatrix(df[fitur].to_numpy(np.float32), feature_names=fitur)).astype(np.float64)
    if algo == "MLP":
        pp = joblib.load(paths["praproses"])
        assert pp["fitur"] == fitur
        arch = json.loads(Path(paths["konfigurasi"]).read_text())[k]["lapisan_tersembunyi"]
        m = M37.buat_mlp(len(fitur), arch)
        m.load_state_dict(torch.load(paths["model"]))
        X = torch.from_numpy(pp["praproses"].transform(df[fitur].to_numpy(np.float64)).astype(np.float32))
        return M37.prediksi(m, X, pp["target_rata"], pp["target_sd"])
    raise ValueError(algo)


def latih_tetap(algo: str, k: str, cfg: dict, latih: pd.DataFrame, fitur: list[str], tujuan: dict, log=print) -> float:
    """Latih ulang dengan konfigurasi tetap (tanpa tuning, tanpa early stopping); simpan ke `tujuan`. Kembalikan detik."""
    y = latih.y_resid_li.to_numpy(np.float64)
    t0 = time.perf_counter()
    if algo == "Ridge":
        pipe = Pipeline([("imputasi", SimpleImputer(strategy="median")), ("skala", StandardScaler()),
                         ("ridge", Ridge(alpha=cfg["alpha"], fit_intercept=True))])
        pipe.fit(latih[fitur].to_numpy(np.float64), y)
        joblib.dump({"pipeline": pipe, "fitur": fitur, "alpha": cfg["alpha"]}, tujuan["model"])
    elif algo == "LGBM":
        par = {kk: v for kk, v in cfg.items() if kk != "iterasi"}
        dtr = lgb.Dataset(latih[fitur].to_numpy(np.float64), y, feature_name=fitur, params={"max_bin": par["max_bin"]})
        lgb.train(par, dtr, num_boost_round=cfg["iterasi"]).save_model(str(tujuan["model"]))
    elif algo == "XGB":
        par = {kk: v for kk, v in cfg.items() if kk not in ("iterasi", "kandidat")}
        dtr = xgb.QuantileDMatrix(latih[fitur].to_numpy(np.float32), y.astype(np.float32), feature_names=fitur,
                                  max_bin=par["max_bin"])
        xgb.train(par, dtr, num_boost_round=cfg["iterasi"]).save_model(str(tujuan["model"]))
    elif algo == "RF":
        pipe = Pipeline([("imputasi", SimpleImputer(strategy="median")), ("rf", RandomForestRegressor(**cfg))])
        pipe.fit(latih[fitur].to_numpy(np.float32), y)
        joblib.dump({"pipeline": pipe, "fitur": fitur, "hp": cfg}, tujuan["model"], compress=3)
    elif algo == "MLP":
        M37.siapkan(cfg["seed"], cfg["threads"])
        prep = Pipeline([("imputasi", SimpleImputer(strategy="median")), ("skala", StandardScaler())])
        X = prep.fit_transform(latih[fitur].to_numpy(np.float64)).astype(np.float32)
        mu, sd = float(y.mean()), float(y.std())
        joblib.dump({"praproses": prep, "fitur": fitur, "target_rata": mu, "target_sd": sd}, tujuan["praproses"])
        torch.manual_seed(cfg["seed"])
        m = M37.buat_mlp(len(fitur), cfg["lapisan_tersembunyi"])
        opt = torch.optim.AdamW(m.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        Xt, yt = torch.from_numpy(X), torch.from_numpy(((y - mu) / sd).astype(np.float32))
        for e in range(1, cfg["epoch"] + 1):
            loss = M37.latih_satu(m, opt, Xt, yt, e, cfg["seed"], cfg["batch_size"])
            log(f"    MLP {k} epoch {e}/{cfg['epoch']} loss {loss:.4f}")
        torch.save(m.state_dict(), tujuan["model"])
    else:
        raise ValueError(algo)
    return time.perf_counter() - t0
