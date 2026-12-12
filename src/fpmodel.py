"""Modelo espectro -> fingerprint Morgan (2048 bits). MLP sobre bins de 0.1 Da (fragmentos + perdidas neutras).
Entrenar:  python fpmodel.py train [max_spectra] [epochs]   (usa artifacts/*.npz de prep.py y FPS_NPZ)
Etiquetas: fps.npz (build_fps.py). Excluye las moleculas de validacion (enveda-np-examples)."""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from common import ART

BIN, NF, NB = 0.1, 12000, 2048
ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
           "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
NS = 1 + 2 + len(ADDUCTS) + 1 + 1
DIM = 2 * NF + NS
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def scalar_feats(meta):
    n = len(meta)
    S = np.zeros((n, NS), np.float32)
    S[:, 0] = meta.precursor_mz.values / 1000.0
    ce = meta.ce.values.astype(np.float64)
    S[:, 1] = np.nan_to_num(ce) / 100.0
    S[:, 2] = np.isnan(ce)
    ad = meta.adduct.values
    for j, a in enumerate(ADDUCTS):
        S[:, 3 + j] = ad == a
    S[:, 3 + len(ADDUCTS)] = ~np.isin(ad, ADDUCTS)
    S[:, -1] = meta.ionization_mode.values == "positive"
    return S


def make_input(idx, off, mz, it, pre, scal):
    st = off[idx]; ln = off[idx + 1] - st
    rows = np.repeat(np.arange(len(idx)), ln)
    pos = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln) + np.repeat(st, ln)
    m = mz[pos]; v = it[pos]
    fb = np.clip(np.round(m / BIN), 0, NF - 1)
    lb = np.clip(np.round((pre[idx][rows] - m) / BIN), 0, NF - 1) + NF
    X = torch.zeros(len(idx), DIM, device=DEV)
    r = torch.from_numpy(rows).to(DEV); vv = torch.from_numpy(v).to(DEV)
    X.index_put_((r, torch.from_numpy(fb.astype(np.int64)).to(DEV)), vv, accumulate=True)
    X.index_put_((r, torch.from_numpy(lb.astype(np.int64)).to(DEV)), vv, accumulate=True)
    X[:, 2 * NF:] = torch.from_numpy(scal[idx]).to(DEV)
    return X


def make_target(rowsmol, ip, bits):
    st = ip[rowsmol]; ln = ip[rowsmol + 1] - st
    rows = np.repeat(np.arange(len(rowsmol)), ln)
    pos = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln) + np.repeat(st, ln)
    Y = torch.zeros(len(rowsmol), NB, device=DEV)
    Y[torch.from_numpy(rows).to(DEV), torch.from_numpy(bits[pos].astype(np.int64)).to(DEV)] = 1.0
    return Y


def build_model(h=2048, drop=0.2):
    return nn.Sequential(nn.Linear(DIM, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(),
                         nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, NB))


@torch.no_grad()
def predict(model, meta, mz, it, off, rows=None, bs=1024):
    """Probabilidades de bits para las filas `rows` de meta (por defecto todas)."""
    model.eval()
    scal = scalar_feats(meta); pre = meta.precursor_mz.values.astype(np.float32)
    rows = np.arange(len(meta)) if rows is None else np.asarray(rows)
    out = []
    for s in range(0, len(rows), bs):
        idx = rows[s:s + bs]
        out.append(torch.sigmoid(model(make_input(idx, off, mz, it, pre, scal))).float().cpu().numpy())
    return np.concatenate(out)


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    m = build_model(h=ck.get("cfg", {}).get("h", 2048)); m.load_state_dict({k: v.float() for k, v in ck["state"].items()}); return m.to(DEV)


def train(max_spectra=None, epochs=6, bs=512, lr=1e-3, out=None):
    out = out or os.environ.get("FP_OUT", "fpmodel.pt")
    meta = pd.read_parquet(ART / "train_meta.parquet")
    z = np.load(ART / "train_peaks.npz"); mz, it, off = z["mz"], z["it"], z["off"]
    f = np.load(os.environ.get("FPS_NPZ") or ART / "fps.npz")
    fkeys = {k: i for i, k in enumerate(f["keys"])}; ip, bits = f["indptr"], f["bits"]
    mol_row = np.array([fkeys.get(k, -1) for k in meta.inchikey14.values])
    held = set(meta.inchikey14[meta.ingest_lib == "enveda-np-examples"])
    if os.environ.get("FP_HOLDOUT"):  # moleculas de validacion tipo test (una InChIKey14 por linea): fuera del entrenamiento
        extra = {l.strip() for l in open(os.environ["FP_HOLDOUT"]) if l.strip()}
        held |= extra
        print("holdout extra:", len(extra), flush=True)
    ok = (mol_row >= 0) & (np.diff(off) >= 3) & np.isfinite(meta.nmass.values) \
        & (meta.precursor_error_ppm.abs().fillna(0).values < 20) & (meta.precursor_mz.values < 1300)
    is_held = meta.inchikey14.isin(held).values
    tr = np.where(ok & ~is_held)[0]; va = np.where(ok & is_held)[0]
    rng = np.random.default_rng(0)
    if max_spectra and len(tr) > max_spectra:
        tr = rng.choice(tr, max_spectra, replace=False)
    print("entrenamiento", len(tr), "validacion", len(va), "dispositivo", DEV, flush=True)
    scal = scalar_feats(meta); pre = meta.precursor_mz.values.astype(np.float32)
    H, DROP = int(os.environ.get("FP_H", 2048)), float(os.environ.get("FP_DROP", 0.2))
    NPW, seed = float(os.environ.get("FP_NPW", 1)), int(os.environ.get("FP_SEED", 0))
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    NP_LIBS = ["riken", "gnps", "massbank", "mona", "spectraverse", "msdial", "enveda-np-examples", "masaryk"]
    wts = np.where(meta.ingest_lib.isin(NP_LIBS).values[tr], NPW, 1.0); wts = wts / wts.sum()
    print("config h", H, "drop", DROP, "npw", NPW, "seed", seed, flush=True)
    model = build_model(H, DROP).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    lossf = nn.BCEWithLogitsLoss()
    t0 = time.time(); step = 0
    for ep in range(epochs):
        model.train(); run = 0.0
        perm = rng.choice(tr, len(tr), replace=True, p=wts) if NPW != 1 else rng.permutation(tr)
        for s in range(0, len(perm) - bs + 1, bs):
            idx = np.sort(perm[s:s + bs])
            X = make_input(idx, off, mz, it, pre, scal); Y = make_target(mol_row[idx], ip, bits)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                loss = lossf(model(X), Y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); step += 1
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{steps} loss {run / 200:.5f} {time.time() - t0:.0f}s", flush=True); run = 0.0
        # validacion: coseno medio entre fingerprint predicho y real en las moleculas retenidas
        sub = va[:2000]
        P = []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(sub), 256):
                idx = sub[s:s + 256]
                X = make_input(idx, off, mz, it, pre, scal)
                P.append(torch.sigmoid(model(X)).float().cpu().numpy())
        P = np.concatenate(P); Y = make_target(mol_row[sub], ip, bits).cpu().numpy()
        cos = (P * Y).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(Y, axis=1) + 1e-9)
        print(f"== epoca {ep + 1}: coseno medio validacion {cos.mean():.4f}", flush=True)
        torch.save({"state": {k: v.half() for k, v in model.state_dict().items()}, "cfg": {"h": H, "drop": DROP, "npw": NPW}}, out)
    print("guardado", out)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "0" else None,
              int(sys.argv[3]) if len(sys.argv) > 3 else 6)
