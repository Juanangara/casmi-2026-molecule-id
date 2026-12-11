"""Busqueda en libreria (clase 1): coseno espectral dentro de la ventana de masa, agregado por molecula.
Validacion: consultas = enveda-np-examples, libreria = el resto de train (sin esos espectros)."""
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from common import ART

BIN = 0.01


def load(name):
    meta = pd.read_parquet(ART / f"{name}_meta.parquet")
    z = np.load(ART / f"{name}_peaks.npz")
    return meta, z["mz"], z["it"], z["off"]


def to_csr(mz, it, off, spread=False):
    n = len(off) - 1
    rows = np.repeat(np.arange(n), np.diff(off))
    cols = np.clip(np.round(mz / BIN).astype(np.int64), 1, 399990)
    w = it.astype(np.float32)
    norm = np.sqrt(np.bincount(rows, weights=w.astype(np.float64) ** 2, minlength=n)).astype(np.float32)
    norm[norm == 0] = 1
    w = w / norm[rows]
    if spread:
        rows = np.concatenate([rows] * 3); w = np.concatenate([w] * 3)
        cols = np.concatenate([cols - 1, cols, cols + 1])
    M = sp.csr_matrix((w, (rows, cols)), shape=(n, 400000))
    M.sum_duplicates()
    if spread:
        M.data = np.minimum(M.data, w.max())
    return M


def mrr25(ranked, truth):
    s = 0.0
    for r, t in zip(ranked, truth):
        for i, c in enumerate(r[:25]):
            if c == t:
                s += 1 / (i + 1); break
    return s / len(truth)


def search(qmeta, Q, lib_meta, L, ppm=10, topk=25, agg="max"):
    """Devuelve, por molecula de consulta, lista ordenada de inchikey14 y puntajes."""
    lmass = lib_meta.fmass.values
    order = np.argsort(lmass)
    L = L[order]; lmass = lmass[order]
    lmol = lib_meta.inchikey14.values[order]
    out = {}
    for mid, idx in qmeta.groupby("molecule_id").indices.items():
        scores = {}
        for i in idx:
            nm = qmeta.nmass.values[i]
            if not np.isfinite(nm):
                continue
            tol = nm * ppm * 1e-6
            a, b = np.searchsorted(lmass, [nm - tol, nm + tol])
            if b == a:
                continue
            s = (L[a:b] @ Q[i].T).toarray().ravel()
            best = {}
            for m, v in zip(lmol[a:b], s):
                if v > best.get(m, 0.0):
                    best[m] = v
            for m, v in best.items():
                scores[m] = scores.get(m, 0.0) + v
        n = len(idx)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:topk]
        out[mid] = [(m, v / n) for m, v in ranked]
    return out


if __name__ == "__main__":
    meta, mz, it, off = load("train")
    meta["row"] = np.arange(len(meta))
    qsel = (meta.ingest_lib == "enveda-np-examples").values
    ok = np.isfinite(meta.fmass.values) & (meta.precursor_error_ppm.abs().fillna(0) < 20).values
    lib_rows = np.where(~qsel & ok)[0]
    q_rows = np.where(qsel)[0]
    print("lib spectra", len(lib_rows), "queries", len(q_rows), file=sys.stderr)
    Xq = to_csr(mz, it, off, spread=True)
    Xl = to_csr(mz, it, off, spread=False)
    qmeta = meta.iloc[q_rows].copy()
    qmeta["molecule_id"] = qmeta.inchikey14
    res = search(qmeta.reset_index(drop=True), Xq[q_rows], meta.iloc[lib_rows], Xl[lib_rows])
    truth = list(res.keys())
    ranked = [[m for m, _ in res[t]] for t in truth]
    print("moleculas", len(truth), " MRR@25", round(mrr25(ranked, truth), 4),
          " top1", np.mean([r[:1] == [t] for r, t in zip(ranked, truth)]).round(3),
          " in25", np.mean([t in r for r, t in zip(ranked, truth)]).round(3))
    lib_mols = set(meta.inchikey14.values[lib_rows])
    print("en libreria", np.mean([t in lib_mols for t in truth]).round(3))
