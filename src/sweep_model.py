"""Barrido (w, lam, pw) con el modelo; escenarios A (en libreria) y B (molecula oculta). Imprime las mejores por suma y por B."""
import pickle, sys, itertools
import numpy as np
from common import ART
from retrieval import load, mrr25
from rerank import build_pool
from pipeline import final_rank
import fpmodel

meta, mz, it, off = load("train"); pool = build_pool(meta)
qsel = (meta.ingest_lib == "enveda-np-examples").values
q_rows = np.where(qsel & np.isfinite(meta.nmass.values))[0]
P = fpmodel.predict(fpmodel.load_model(sys.argv[1]), meta, mz, it, off, rows=q_rows)
mol = meta.inchikey14.values[q_rows]; pm = {m: P[mol == m].mean(0) for m in np.unique(mol)}
comps = {n: pickle.load(open(ART / f"comp_{n}.pkl", "rb")) for n in "AB"}
res = []
for w, lam, pw in itertools.product([0.5, 0.75, 1.0], [1, 2, 4, 8], [3, 6, 10]):
    sc = {}
    for n, comp in comps.items():
        truth = sorted(comp)
        r = [final_rank((comp[t][0], w * pm[t] + (1 - w) * comp[t][1], comp[t][2]), pool, lam, pw=pw) for t in truth]
        sc[n] = mrr25(r, truth)
    res.append((w, lam, pw, sc["A"], sc["B"]))
    print(*res[-1], flush=True)
print("\nTOP por suma A+B")
for x in sorted(res, key=lambda x: -(x[3] + x[4]))[:6]: print("w=%.2f lam=%g pw=%g  A %.4f  B %.4f  suma %.4f" % (*x, x[3] + x[4]))
print("TOP por B")
for x in sorted(res, key=lambda x: -x[4])[:4]: print("w=%.2f lam=%g pw=%g  A %.4f  B %.4f" % x)
