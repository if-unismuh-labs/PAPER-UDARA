"""MLP A/B (r = 50 km) menurut results/eksperimen_mlp_v1/konfigurasi.json. Dapat dilanjutkan per epoch.

Keluaran: kandidat.jsonl, riwayat/{konf}_k{i}.csv, ckpt/ (terbaik & terakhir per kandidat), prediksi_kandidat/,
praproses_{A,B}.joblib, model_mlp_{A,B}.pt, konfigurasi_terpilih.json, tuning.csv, prediksi_validasi_r50.parquet,
waktu_training.csv, versi_paket.json, log_37.txt
"""
from __future__ import annotations

import itertools
import json
import platform
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eksperimen_umum as U  # noqa: E402

OUT = U.ROOT / "results/eksperimen_mlp_v1"
LOGF = OUT / "log_37.txt"


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True)
    with open(LOGF, "a") as f:
        f.write(s + "\n")


def buat_mlp(n_in: int, hidden: list[int]) -> nn.Sequential:
    lap, prev = [], n_in
    for h in hidden:
        lap += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    return nn.Sequential(*lap, nn.Linear(prev, 1))


def prediksi(model, X: torch.Tensor, mu: float, sd: float, ukuran=65536) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(X[i:i + ukuran]).squeeze(1) for i in range(0, len(X), ukuran)])
    return out.double().numpy() * sd + mu


def latih_satu(model, opt, X, y, epoch: int, seed: int, bs: int):
    model.train()
    g = torch.Generator().manual_seed(seed + epoch)
    perm = torch.randperm(len(X), generator=g)
    lossf = nn.MSELoss()
    total = 0.0
    for i in range(0, len(X), bs):
        idx = perm[i:i + bs]
        opt.zero_grad(set_to_none=True)
        loss = lossf(model(X[idx]).squeeze(1), y[idx])
        loss.backward()
        opt.step()
        total += float(loss.detach()) * len(idx)
    return total / len(X)


def siapkan(seed: int, threads: int):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def main():
    cfg = json.loads((OUT / "konfigurasi.json").read_text())
    pt = cfg["parameter_tetap"]
    seed = cfg["seed"]
    siapkan(seed, pt["threads"])
    log("mulai; konfigurasi sha256", U.sha(OUT / "konfigurasi.json"), "torch", torch.__version__)
    for sub in ("riwayat", "ckpt", "prediksi_kandidat"):
        (OUT / sub).mkdir(exist_ok=True)
    fa, fb = U.fitur_kamus()
    fitur = {"A": fa, "B": fb}
    latih = U.muat_latih(50, log)
    val = U.muat_periode("validasi", 50, log)
    skor = U.SkorBlok(val)
    y_raw = latih.y_resid_li.to_numpy(np.float64)
    mu, sd = float(y_raw.mean()), float(y_raw.std())
    y_t = torch.from_numpy(((y_raw - mu) / sd).astype(np.float32))
    ruang = cfg["ruang_pencarian"]
    kandidat = [dict(zip(ruang, v)) for v in itertools.product(*ruang.values())]
    selesai = {(r["konfigurasi"], r["kandidat"]): r for r in U.jsonl_baca(OUT / "kandidat.jsonl")}

    for konf in ("A", "B"):
        fprep = OUT / f"praproses_{konf}.joblib"
        prep = Pipeline([("imputasi", SimpleImputer(strategy="median")), ("skala", StandardScaler())])
        prep.fit(latih[fitur[konf]].to_numpy(np.float64))
        joblib.dump({"praproses": prep, "fitur": fitur[konf], "target_rata": mu, "target_sd": sd}, fprep)
        X_tr = torch.from_numpy(prep.transform(latih[fitur[konf]].to_numpy(np.float64)).astype(np.float32))
        X_va = torch.from_numpy(prep.transform(val[fitur[konf]].to_numpy(np.float64)).astype(np.float32))
        for ki, hp in enumerate(kandidat):
            if (konf, ki) in selesai:
                log(f"{konf} k{ki} sudah selesai, dilewati")
                continue
            torch.manual_seed(seed)
            model = buat_mlp(X_tr.shape[1], hp["lapisan_tersembunyi"])
            opt = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=pt["weight_decay"])
            fterakhir, fterbaik = OUT / "ckpt" / f"{konf}_k{ki}_terakhir.pt", OUT / "ckpt" / f"{konf}_k{ki}_terbaik.pt"
            riw, e0, waktu0 = [], 0, 0.0
            if fterakhir.exists():
                c = torch.load(fterakhir, weights_only=False)
                model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
                riw, e0, waktu0 = c["riwayat"], c["epoch"], c["detik"]
                log(f"{konf} k{ki}: dilanjutkan dari epoch {e0}")
            t0 = time.perf_counter()
            for e in range(e0 + 1, pt["epoch_maksimum"] + 1):
                tl = time.perf_counter()
                loss = latih_satu(model, opt, X_tr, y_t, e, seed, pt["batch_size"])
                r = prediksi(model, X_va, mu, sd)
                s = skor(r)
                riw.append({"epoch": e, "loss_latih_std": loss, "skor": s, "skor_bulat4": round(s, 4),
                            "detik_epoch": time.perf_counter() - tl})
                terbaik_bulat = min(x["skor_bulat4"] for x in riw)
                if round(s, 4) == terbaik_bulat and min(x["epoch"] for x in riw if x["skor_bulat4"] == terbaik_bulat) == e:
                    torch.save(model.state_dict(), fterbaik)
                    pd.DataFrame({"resid": r}).to_parquet(OUT / "prediksi_kandidat" / f"{konf}_k{ki}.parquet", index=False)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": e, "riwayat": riw,
                            "detik": waktu0 + time.perf_counter() - t0}, fterakhir)
                log(f"  {konf} k{ki} epoch {e}: loss {loss:.4f}  MAE rata blok {s:.4f}  ({riw[-1]['detik_epoch']:.0f} s)")
                e_best = min(x["epoch"] for x in riw if x["skor_bulat4"] == terbaik_bulat)
                if e - e_best >= pt["kesabaran_epoch"]:
                    break
            pd.DataFrame(riw).to_csv(OUT / "riwayat" / f"{konf}_k{ki}.csv", index=False)
            sb = min(x["skor_bulat4"] for x in riw)
            best = min((x for x in riw if x["skor_bulat4"] == sb), key=lambda x: x["epoch"])
            row = {"konfigurasi": konf, "kandidat": ki, "lapisan_tersembunyi": hp["lapisan_tersembunyi"],
                   "learning_rate": hp["learning_rate"], "n_parameter": sum(p.numel() for p in model.parameters()),
                   "epoch_terbaik": best["epoch"], "epoch_dijalankan": len(riw), "skor": best["skor"],
                   "skor_bulat4": sb, "detik_fit": waktu0 + time.perf_counter() - t0, "rss_puncak_gb": U.rss_puncak_gb()}
            U.jsonl_tambah(OUT / "kandidat.jsonl", row)
            selesai[(konf, ki)] = row
            log(f"{konf} k{ki} {hp}: epoch terbaik {row['epoch_terbaik']}, MAE rata blok {row['skor']:.4f}")

    tb = pd.DataFrame(sorted(selesai.values(), key=lambda x: (x["konfigurasi"], x["kandidat"])))
    pred = U.kolom_prediksi(val)
    terpilih = {}
    for konf in ("A", "B"):
        g = tb[tb.konfigurasi == konf]
        g = g.assign(_u=list(zip(g.skor_bulat4, g.n_parameter, g.learning_rate, g.epoch_terbaik, g.kandidat))) \
            .sort_values("_u")
        row = g.iloc[0]
        ki = int(row.kandidat)
        shutil.copyfile(OUT / "ckpt" / f"{konf}_k{ki}_terbaik.pt", OUT / f"model_mlp_{konf}.pt")
        terpilih[konf] = {"kandidat": ki, **kandidat[ki], "epoch": int(row.epoch_terbaik), "n_parameter": int(row.n_parameter),
                          "n_masukan": len(fitur[konf]), **pt, "seed": seed}
        # muat ulang dari berkas dan bandingkan dengan prediksi yang disimpan saat training
        pp = joblib.load(OUT / f"praproses_{konf}.joblib")
        m = buat_mlp(len(fitur[konf]), kandidat[ki]["lapisan_tersembunyi"])
        m.load_state_dict(torch.load(OUT / f"model_mlp_{konf}.pt"))
        X = torch.from_numpy(pp["praproses"].transform(val[fitur[konf]].to_numpy(np.float64)).astype(np.float32))
        r = prediksi(m, X, pp["target_rata"], pp["target_sd"])
        r0 = pd.read_parquet(OUT / "prediksi_kandidat" / f"{konf}_k{ki}.parquet").resid.to_numpy()
        dmax = float(np.abs(r - r0).max())
        log(f"{konf}: terpilih k{ki} {kandidat[ki]} epoch {row.epoch_terbaik}; reproduksi model dimuat ulang, "
            f"selisih maksimum = {dmax}")
        assert dmax == 0.0
        pred[f"resid_mlp_{konf}"] = r
        pred[f"yhat_MLP{konf}"] = val.li.to_numpy(np.float64) + r
    tb["terpilih"] = [terpilih[k]["kandidat"] == i for k, i in zip(tb.konfigurasi, tb.kandidat)]
    tb.to_csv(OUT / "tuning.csv", index=False)
    tb[["konfigurasi", "kandidat", "epoch_dijalankan", "detik_fit", "rss_puncak_gb"]] \
        .assign(n_baris_latih=len(latih)).to_csv(OUT / "waktu_training.csv", index=False)
    (OUT / "konfigurasi_terpilih.json").write_text(json.dumps(terpilih, indent=2))
    pred.to_parquet(OUT / "prediksi_validasi_r50.parquet", index=False)
    paket = {p: version(p) for p in ("torch", "scikit-learn", "numpy", "pandas", "pyarrow")}
    paket.update({"python": sys.version, "platform": platform.platform(), "threads": torch.get_num_threads()})
    (OUT / "versi_paket.json").write_text(json.dumps(paket, indent=2))
    log("selesai")


if __name__ == "__main__":
    main()
