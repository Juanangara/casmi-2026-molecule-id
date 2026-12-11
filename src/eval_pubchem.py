"""Escenario C: pool de PubChem (ventanas +-10 ppm) para las moleculas de np-examples con la molecula oculta.
V1 'solo PubChem': la verdad NO recibe bono (no esta en COCONUT/train).  V2 'conocida': la verdad si recibe bono.
score = r^6 + 2 f + bono*[candidato en COCONUT/train]. Uso: python eval_pubchem.py modelo.pt"""
import pickle, sys
import numpy as np
from common import ART
from retrieval import load, mrr25
from rerank import build_pool
import fpmodel

meta, mz, it, off = load("train"); pool = build_pool(meta)
known = set(pool.key.values)
q_rows = np.where((meta.ingest_lib == "enveda-np-examples").values & np.isfinite(meta.nmass.values))[0]
mol = meta.inchikey14.values[q_rows]
P = np.mean([fpmodel.predict(fpmodel.load_model(p), meta, mz, it, off, rows=q_rows) for p in sys.argv[1].split(",")], axis=0)
pm = {m: P[mol == m].mean(0) for m in np.unique(mol)}
SCEN = sys.argv[2] if len(sys.argv) > 2 else "B"
BON = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 0.1, 0.2, 0.4, 0.8]
comp = pickle.load(open(ART / f"comp_{SCEN}.pkl", "rb"))
pv = pickle.load(open(ART / "pubchem_val.pkl", "rb")); win, info = pv["win"], pv["info"]
truth = sorted(comp)
cand = {}
cover = 0; sizes = []
for t in truth:
    d = {}
    for c in win[t]:
        s, k, b = info[int(c)]
        if k is not None and k not in d: d[k] = b
    cand[t] = d; cover += t in d; sizes.append(len(d))
print("moleculas", len(truth), "| verdad dentro de la ventana de PubChem: %.3f" % (cover / len(truth)), "| candidatos unicos/molecula (mediana):", int(np.median(sizes)))


def rank(t, bonus, truth_known):
    ret, pk, _ = comp[t]
    p = 0.5 * pm[t] + 0.5 * pk; pn = np.linalg.norm(p) or 1.0
    keys = list(cand[t]); bl = [cand[t][k] for k in keys]
    ln = np.array([len(b) for b in bl]); flat = np.concatenate(bl) if len(bl) else np.zeros(0, np.int16)
    sums = np.add.reduceat(p[flat], np.cumsum(ln) - ln) if len(flat) else np.zeros(0)
    f = np.where(ln > 0, sums / (pn * np.sqrt(np.maximum(ln, 1))), 0.0)
    sc = 2 * f + np.array([ret.get(k, 0.0) ** 6 for k in keys])
    kn = np.array([(k in known) and (truth_known or k != t) for k in keys])
    sc = sc + bonus * kn
    o = np.argsort(-sc)[:25]
    return [keys[i] for i in o]


for name, tk in [("V1 solo-PubChem (verdad sin bono)", False), ("V2 conocida (verdad con bono)", True)]:
    for bonus in BON:
        r = [rank(t, bonus, tk) for t in truth]
        print(f"{SCEN} {name:34s} bono {bonus:<4}  MRR@25 {mrr25(r, truth):.4f}  en25 {np.mean([t in x for t, x in zip(truth, r)]):.3f}", flush=True)
