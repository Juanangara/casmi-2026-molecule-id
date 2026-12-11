"""Mide si mezclar el modelo de fingerprint con el kNN mejora el MRR (escenarios A y B, ver pipeline.py).
Uso: python eval_model.py fpmodel.pt[,otro.pt,...] (varios modelos se promedian)   (necesita artifacts/comp_A.pkl y comp_B.pkl de `pipeline.py eval`)"""
import pickle, sys
import numpy as np
from common import ART
from retrieval import load, mrr25
from rerank import build_pool
from pipeline import final_rank
import fpmodel

meta, mz, it, off = load("train")
pool = build_pool(meta)
qsel = (meta.ingest_lib == "enveda-np-examples").values
q_rows = np.where(qsel & np.isfinite(meta.nmass.values))[0]
P = np.mean([fpmodel.predict(fpmodel.load_model(p), meta, mz, it, off, rows=q_rows) for p in sys.argv[1].split(",")], axis=0)
mol = meta.inchikey14.values[q_rows]
pm = {m: P[mol == m].mean(0) for m in np.unique(mol)}
for name in "AB":
    comp = pickle.load(open(ART / f"comp_{name}.pkl", "rb")); truth = sorted(comp)
    for w in [0.0, 0.5, 1.0]:
        for lam, pw in [(2, 6), (4, 10)]:
            r = []
            for t in truth:
                ret, pk, win = comp[t]
                r.append(final_rank((ret, w * pm[t] + (1 - w) * pk, win), pool, lam, pw=pw))
            print(f"escenario {name} w_modelo={w} lam={lam} pw={pw}  MRR@25 {mrr25(r, truth):.4f}", flush=True)
