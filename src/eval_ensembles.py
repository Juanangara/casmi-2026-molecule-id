"""MRR@25 (escenarios A y B) de cada modelo solo y de promedios de modelos. Uso: python eval_ensembles.py base.pt a.pt b.pt ..."""
import pickle, sys, itertools
import numpy as np
from common import ART
from retrieval import load, mrr25
from rerank import build_pool
from pipeline import final_rank
import fpmodel

paths = sys.argv[1:]
names = [p.replace("\\", "/").split("/")[-1].replace(".pt", "").replace("fpmodel_", "") for p in paths]
meta, mz, it, off = load("train"); pool = build_pool(meta)
q_rows = np.where((meta.ingest_lib == "enveda-np-examples").values & np.isfinite(meta.nmass.values))[0]
mol = meta.inchikey14.values[q_rows]
P = {n: fpmodel.predict(fpmodel.load_model(p), meta, mz, it, off, rows=q_rows) for n, p in zip(names, paths)}
comps = {s: pickle.load(open(ART / f"comp_{s}.pkl", "rb")) for s in "AB"}


def score(names_):
    Pm = np.mean([P[n] for n in names_], axis=0); pm = {m: Pm[mol == m].mean(0) for m in np.unique(mol)}
    out = {}
    for s, comp in comps.items():
        truth = sorted(comp)
        r = [final_rank((comp[t][0], 0.5 * pm[t] + 0.5 * comp[t][1], comp[t][2]), pool, 2, pw=6) for t in truth]
        out[s] = mrr25(r, truth)
    return out


combos = [(n,) for n in names]
for k in (2, 3, len(names)):
    combos += [c for c in itertools.combinations(names, k)] if k < len(names) else [tuple(names)]
seen = set(); rows = []
for c in combos:
    if c in seen: continue
    seen.add(c); sc = score(c); rows.append((c, sc["A"], sc["B"]))
    print("+".join(c), "A %.4f  B %.4f  suma %.4f" % (sc["A"], sc["B"], sc["A"] + sc["B"]), flush=True)
print("\nTOP por suma")
for c, a, b in sorted(rows, key=lambda x: -(x[1] + x[2]))[:6]: print("+".join(c), "A %.4f B %.4f suma %.4f" % (a, b, a + b))
