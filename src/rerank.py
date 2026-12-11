"""Clase 2: candidatos por masa (COCONUT + train) reordenados con un fingerprint predicho por kNN espectral.
Validacion: se quitan de la libreria todos los espectros de las moleculas consulta (enveda-np-examples)."""
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from common import ART, ROOT, COCONUT_CSV, formula_mass
from retrieval import load, to_csr, mrr25

try:  # rdkit es opcional: sin el, se usa la tabla precalculada (FPS_NPZ, ver build_fps.py)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    NB = 2048
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NB)
    HAVE_RDKIT = True
except ImportError:
    NB, HAVE_RDKIT = 2048, False
_cache = {}
_table = None
_fps_path = os.environ.get("FPS_NPZ")
if _fps_path and Path(_fps_path).exists():
    _z = np.load(_fps_path, allow_pickle=False)
    _ip, _bits = _z["indptr"], _z["bits"]
    _table = {k: i for i, k in enumerate(_z["keys"])}


def morgan_bits(smi):
    m = Chem.MolFromSmiles(smi)
    return np.array(gen.GetFingerprint(m).GetOnBits(), dtype=np.int32) if m is not None else np.zeros(0, np.int32)


def fp_bits(key, smi):
    b = _cache.get(key)
    if b is None:
        if _table is not None and key in _table:
            i = _table[key]; b = _bits[_ip[i]:_ip[i + 1]]
        elif HAVE_RDKIT:
            b = morgan_bits(smi)
        else:
            b = np.zeros(0, np.int32)
        _cache[key] = b
    return b


def build_pool(train_meta):
    t = train_meta.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles", "fmass"]]
    t.columns = ["key", "smiles", "mass"]
    c = pd.read_csv(COCONUT_CSV,
                    usecols=["canonical_smiles", "standard_inchi_key", "molecular_formula"])
    c = c.dropna()
    c["key"] = c.standard_inchi_key.str[:14]
    c = c.drop_duplicates("key")
    c["mass"] = c.molecular_formula.map(formula_mass)
    c = c.rename(columns={"canonical_smiles": "smiles"})[["key", "smiles", "mass"]]
    pool = pd.concat([t, c[~c.key.isin(set(t.key))]], ignore_index=True)
    pool = pool[np.isfinite(pool.mass)].sort_values("mass").reset_index(drop=True)
    return pool


def neighbor_fps(Xl, lib_mol, lib_smiles, Qc, K=20, power=4):
    """Para cada fila de Qc: vector predicho (NB) = promedio ponderado de fingerprints de las K moleculas mas parecidas."""
    S = (Xl @ Qc.T).toarray()  # (n_lib, n_q)
    out = []
    for j in range(S.shape[1]):
        col = S[:, j]
        top = np.argpartition(-col, 400)[:400]
        best = {}
        for i in top:
            m = lib_mol[i]
            if col[i] > best.get(m, (0, 0))[0]:
                best[m] = (col[i], i)
        sel = sorted(best.items(), key=lambda kv: -kv[1][0])[:K]
        p = np.zeros(NB, np.float32); wsum = 0.0
        for m, (s, i) in sel:
            w = s ** power
            p[fp_bits(m, lib_smiles[i])] += w; wsum += w
        out.append((p / max(wsum, 1e-9), sel[0][1][0] if sel else 0.0))
    return out


def rank_candidates(p, pool, a, b, topk=25):
    cand = pool.iloc[a:b]
    pn = np.linalg.norm(p) or 1.0
    sc = np.empty(len(cand), np.float32)
    for n, (k, s) in enumerate(zip(cand.key.values, cand.smiles.values)):
        bits = fp_bits(k, s)
        sc[n] = p[bits].sum() / (pn * np.sqrt(max(len(bits), 1)))
    o = np.argsort(-sc)[:topk]
    return cand.key.values[o], sc[o]


if __name__ == "__main__":
    nmol = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    meta, mz, it, off = load("train")
    pool = build_pool(meta)
    pmass = pool.mass.values
    print("pool", len(pool), file=sys.stderr)
    qsel = (meta.ingest_lib == "enveda-np-examples").values
    held = set(meta.inchikey14[qsel])
    ok = np.isfinite(meta.fmass.values) & (meta.precursor_error_ppm.abs().fillna(0) < 20).values
    lib_rows = np.where(~meta.inchikey14.isin(held).values & ok)[0]
    q_rows = np.where(qsel & np.isfinite(meta.nmass.values))[0]
    mols = sorted(held)[:nmol]
    q_rows = q_rows[meta.inchikey14.values[q_rows].searchsorted(mols[0]) * 0:]  # no-op, mantiene orden
    q_rows = np.array([r for r in q_rows if meta.inchikey14.values[r] in set(mols)])
    Xl = to_csr(mz, it, off)[lib_rows]
    Xq = to_csr(mz, it, off, spread=True)[q_rows]
    lib_mol = meta.inchikey14.values[lib_rows]; lib_smiles = meta.normalized_smiles.values[lib_rows]
    qm = meta.iloc[q_rows]
    t0 = time.time()
    preds = []
    for s in range(0, len(q_rows), 32):
        preds += neighbor_fps(Xl, lib_mol, lib_smiles, Xq[s:s + 32].T.T if False else Xq[s:s + 32])
        print(f"{s + 32}/{len(q_rows)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    res, truth, nc = {}, [], []
    for m in mols:
        idx = np.where(qm.inchikey14.values == m)[0]
        if not len(idx):
            continue
        p = np.mean([preds[i][0] for i in idx], axis=0)
        nm = np.median(qm.nmass.values[idx]); tol = nm * 10e-6
        a, b = np.searchsorted(pmass, [nm - tol, nm + tol])
        keys, _ = rank_candidates(p, pool, a, b)
        res[m] = list(keys); truth.append(m); nc.append(b - a)
    r = [res[t] for t in truth]
    print("moleculas", len(truth), "candidatos/ventana mediana", int(np.median(nc)))
    print("MRR@25", round(mrr25(r, truth), 4), "top1", np.mean([x[:1] == [t] for x, t in zip(r, truth)]).round(3),
          "in25", np.mean([t in x for x, t in zip(r, truth)]).round(3))
    # referencia: orden al azar dentro de la ventana
    rng = np.random.default_rng(0)
    print("azar in25 aprox", np.mean([min(25 / n, 1) for n in nc]).round(3))
