"""Validacion tipo test: moleculas de enveda-180 (mismo timsTOF que el test) SIN espectros publicos, como la clase 2.
  python eval_testlike.py pick [n]            -> artifacts/val_testlike.txt (InChIKey14, semilla fija)
  python eval_testlike.py eval modelo.pt[,..] -> metricas del modelo espectro->huella contra la ventana de PubChem (+-10 ppm)
Se miden: verdad en ventana, rango de la verdad por nuestro modelo (MRR@25, R@1/3/22/25), azar y popularidad como referencia.
El modelo evaluado debe haberse entrenado con FP_HOLDOUT=artifacts/val_testlike.txt (si no, hay fuga)."""
import os, sys, time
import numpy as np
from common import ART
from retrieval import load

N_SPEC = 3  # espectros por molecula, como el test (~3 por molecula)


def pick(n=300, seed=0):
    meta = load("train")[0]
    e = meta.ingest_lib.values == "enveda-180"
    pub = set(meta.inchikey14.values[~e])
    cnt = meta[e].groupby("inchikey14").size()
    ok = meta[e & np.isfinite(meta.nmass.values)].inchikey14.unique()
    cand = sorted(k for k in ok if k not in pub and cnt.get(k, 0) >= N_SPEC)
    rng = np.random.default_rng(seed)
    keys = sorted(rng.choice(cand, n, replace=False))
    (ART / "val_testlike.txt").write_text("\n".join(keys) + "\n")
    print("candidatas", len(cand), "elegidas", len(keys))


def evaluate(models, folder):
    import fpmodel
    from pubchem import PubchemPool
    from candfp import work
    from multiprocessing import Pool
    meta, mz, it, off = load("train")
    keys = [l.strip() for l in open(ART / "val_testlike.txt") if l.strip()][:int(os.environ.get("EVAL_N", 10 ** 9))]
    ks = set(keys)
    rng = np.random.default_rng(1)
    rows, mol = [], []
    sel = np.where((meta.ingest_lib.values == "enveda-180") & meta.inchikey14.isin(ks).values & np.isfinite(meta.nmass.values))[0]
    by = {}
    for r in sel: by.setdefault(meta.inchikey14.values[r], []).append(r)
    for k in keys:
        rr = by.get(k, [])
        if len(rr) >= N_SPEC:
            for r in rng.choice(rr, N_SPEC, replace=False): rows.append(int(r)); mol.append(k)
    rows, mol = np.array(rows), np.array(mol)
    nm = {k: float(np.median(meta.nmass.values[rows[mol == k]])) for k in np.unique(mol)}
    preds = {}
    for mp in models:
        P = fpmodel.predict(fpmodel.load_model(mp), meta, mz, it, off, rows=rows)
        preds[os.path.basename(mp)] = {k: P[mol == k].mean(0) for k in nm}
    t0 = time.time(); pp = PubchemPool(folder)
    win = {k: pp.window(v) for k, v in nm.items()}
    allsmi = sorted({s for v in win.values() for _, s, _q in v})
    print("ventanas listas", f"{time.time() - t0:.0f}s", "| candidatos unicos", len(allsmi),
          "| mediana por molecula", int(np.median([len(v) for v in win.values()])), flush=True)
    chunks = [allsmi[i:i + 5000] for i in range(0, len(allsmi), 5000)]
    res = {}
    with Pool(os.cpu_count()) as p:
        for n, r in enumerate(p.imap(work, chunks)):
            for s, kb in zip(chunks[n], r): res[s] = kb
            if n % 100 == 0: print(f"rdkit {n}/{len(chunks)} {time.time() - t0:.0f}s", flush=True)
    cand = {}
    for k, v in win.items():
        d = {}
        for _, s, q in v:
            kk, b = res[s]
            if kk is None: continue
            if kk not in d: d[kk] = (b, q)
            elif q > d[kk][1]: d[kk] = (d[kk][0], q)
        cand[k] = d
    inwin = [k for k in nm if k in cand[k]]
    sizes = [len(cand[k]) for k in inwin]
    print(f"\nmoleculas {len(nm)} | verdad en ventana PubChem {len(inwin)} ({len(inwin) / len(nm):.1%}) | "
          f"candidatos por ventana: mediana {int(np.median(sizes))}, p90 {int(np.percentile(sizes, 90))}", flush=True)

    def report(name, rank_of):
        r = np.array([rank_of(k) for k in inwin])
        mrr = np.mean(np.where(r <= 25, 1.0 / r, 0.0))
        print(f"{name:28s} MRR@25 {mrr:.4f} | R@1 {np.mean(r <= 1):.3f} R@3 {np.mean(r <= 3):.3f} "
              f"R@22 {np.mean(r <= 22):.3f} R@25 {np.mean(r <= 25):.3f} | rango mediano {int(np.median(r))}", flush=True)
        return r

    report("azar (esperado)", lambda k: (len(cand[k]) + 1) / 2)
    report("popularidad PubChem", lambda k: 1 + sum(q > cand[k][k][1] for b, q in cand[k].values()))
    out = {}
    for name, pm in preds.items():
        def rk(k, pm=pm):
            p = pm[k]; pn = np.linalg.norm(p) or 1.0
            bl = [b for b, _ in cand[k].values()]; kk = list(cand[k])
            ln = np.array([len(b) for b in bl]); flat = np.concatenate(bl).astype(np.int64)
            f = np.add.reduceat(p[flat], np.cumsum(ln) - ln) / (pn * np.sqrt(np.maximum(ln, 1)))
            return 1 + int((f > f[kk.index(k)]).sum())
        out[name] = report("modelo " + name, rk)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    else:
        evaluate(sys.argv[2].split(","), os.environ.get("PUBCHEM_DIR", str(ART / "pubchem_pool2")))
