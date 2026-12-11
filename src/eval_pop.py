"""Escenario C con popularidad de PubChem (numero de sinonimos por CID) y 'slots protegidos'.
score = 2 f + r^6 + bono*[conocido] + w * log1p(pop)/log1p(255)
slots protegidos: las primeras m posiciones salen del ranking solo-conocidos; el resto del ranking combinado.
Uso: python eval_pop.py modelo.pt [B]   (salida: tabla MRR@25 por variante, tambien a artifacts/eval_pop.log)"""
import pickle, sys
import numpy as np
from common import ART
from retrieval import load, mrr25
from rerank import build_pool
import fpmodel

meta, mz, it, off = load("train"); pool = build_pool(meta)
known = set(pool.key.values)
import os
if os.environ.get("KNOWN_MODE") == "strict":  # bono solo a COCONUT y a librerias distintas de enveda-180 (sinteticas)
    tk = set(meta.inchikey14.values); non180 = set(meta.inchikey14.values[(meta.ingest_lib != "enveda-180").values])
    known = {k for k in known if (k not in tk) or (k in non180)}
    print("known estricto:", len(known), "de", len(pool), flush=True)
q_rows = np.where((meta.ingest_lib == "enveda-np-examples").values & np.isfinite(meta.nmass.values))[0]
mol = meta.inchikey14.values[q_rows]
P = np.mean([fpmodel.predict(fpmodel.load_model(p), meta, mz, it, off, rows=q_rows) for p in sys.argv[1].split(",")], axis=0)
pm = {m: P[mol == m].mean(0) for m in np.unique(mol)}
SCEN = sys.argv[2] if len(sys.argv) > 2 else "B"
comp = pickle.load(open(ART / f"comp_{SCEN}.pkl", "rb"))
pv = pickle.load(open(ART / "pubchem_val.pkl", "rb")); win, info = pv["win"], pv["info"]
z = np.load(ART / "pubchem_pop.npz"); pcid, ppop = z["cid"], z["pop"]
truth = sorted(comp)
WS = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '0,0.1,0.2,0.4,0.8').split(',')]
MS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '0,1,2,3').split(',')]
BS = [float(x) for x in (sys.argv[5] if len(sys.argv) > 5 else '0,0.05,0.2').split(',')]


def popof(c):
    i = np.searchsorted(pcid, c)
    return int(ppop[i]) if i < len(pcid) and pcid[i] == c else 0


cand, pop = {}, {}
for t in truth:
    d, pp = {}, {}
    for c in win[t]:
        s, k, b = info[int(c)]
        if k is None: continue
        if k not in d: d[k] = b
        pp[k] = max(pp.get(k, 0), popof(int(c)))
    cand[t], pop[t] = d, pp
print("moleculas", len(truth), "| con popularidad>0 (mediana por molecula): %.3f" %
      np.median([np.mean([v > 0 for v in pop[t].values()]) for t in truth]), flush=True)

NORM = np.log1p(255)
tp = np.array([pop[t].get(t, -1) for t in truth]); allp = np.concatenate([list(pop[t].values()) for t in truth if pop[t]])
print("verdad en ventana:", int((tp >= 0).sum()), "| pop verdad: mediana", np.median(tp[tp >= 0]), "p25", np.percentile(tp[tp >= 0], 25), "| pop=0:", round(float((tp == 0).mean()), 3),
      "| candidatos: mediana", np.median(allp), "p90", np.percentile(allp, 90), "pop=0:", round(float((allp == 0).mean()), 3), flush=True)


def base(t):
    ret, pk, _ = comp[t]
    p = 0.5 * pm[t] + 0.5 * pk; pn = np.linalg.norm(p) or 1.0
    keys = list(cand[t]); bl = [cand[t][k] for k in keys]
    ln = np.array([len(b) for b in bl]); flat = np.concatenate(bl) if len(bl) else np.zeros(0, np.int16)
    sums = np.add.reduceat(p[flat], np.cumsum(ln) - ln) if len(flat) else np.zeros(0)
    f = np.where(ln > 0, sums / (pn * np.sqrt(np.maximum(ln, 1))), 0.0)
    sc = 2 * f + np.array([ret.get(k, 0.0) ** 6 for k in keys])
    pw = np.array([np.log1p(pop[t][k]) / NORM for k in keys])
    return keys, sc, pw


B = {t: base(t) for t in truth}


def rank(t, bonus, w, m, truth_known):
    keys, sc, pw = B[t]
    kn = np.array([(k in known) and (truth_known or k != t) for k in keys])
    s = sc + bonus * kn + w * pw
    o = np.argsort(-s)
    if m > 0:
        ok = np.where(kn)[0]
        ok = ok[np.argsort(-(sc + w * pw)[ok])][:m]
        head = list(ok); rest = [i for i in o if i not in set(head)]
        o = np.array(head + rest)
    return [keys[i] for i in o[:25]]


for name, tk in [("V1 solo-PubChem", False), ("V2 conocida", True)]:
    for m in MS:
        for bonus in BS:
            for w in WS:
                r = [rank(t, bonus, w, m, tk) for t in truth]
                print(f"{SCEN} {name:16s} slots {m} bono {bonus:<4} w {w:<3}  MRR@25 {mrr25(r, truth):.4f}  "
                      f"top1 {np.mean([x[:1] == [t] for t, x in zip(truth, r)]):.3f}  en25 {np.mean([t in x for t, x in zip(truth, r)]):.3f}", flush=True)
