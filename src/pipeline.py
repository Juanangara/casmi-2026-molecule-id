"""Union clase 1 + clase 2.  score(c) = r(c) + lam * f(c)
r = coseno espectral contra la libreria (promedio por espectro de consulta), f = coseno del fingerprint kNN.
Modos:  python pipeline.py eval        -> calibra lam en dos escenarios (en libreria / molecula oculta)
        python pipeline.py predict     -> escribe submission.csv a partir de test.parquet"""
import os, sys, time
import numpy as np
import pandas as pd
from common import ART, ROOT, OUT
from retrieval import load, to_csr, search, mrr25
from rerank import build_pool, neighbor_fps, fp_bits

LAMS = [0.5, 1, 2, 4]
PWS = [1, 3, 6, 10]


def components(qmeta, Xq, lib_meta, Xl, pool, bs=32, extra_p=None, w=0.5):
    """qmeta con columna molecule_id; Xq/Xl matrices; devuelve {mol: (ret dict, fp vector, ventana)}."""
    qmeta = qmeta.reset_index(drop=True)
    ret = search(qmeta, Xq, lib_meta, Xl, topk=100000)
    lib_mol = lib_meta.inchikey14.values; lib_smiles = lib_meta.normalized_smiles.values
    preds = []
    t0 = time.time()
    for s in range(0, Xq.shape[0], bs):
        preds += neighbor_fps(Xl, lib_mol, lib_smiles, Xq[s:s + bs])
        print(f"fp {s + bs}/{Xq.shape[0]} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    if extra_p is not None:  # mezcla con el modelo espectro->fingerprint
        preds = [(w * extra_p[i] + (1 - w) * p, s) for i, (p, s) in enumerate(preds)]
    pmass = pool.mass.values
    out = {}
    for mid, idx in qmeta.groupby("molecule_id").indices.items():
        p = np.mean([preds[i][0] for i in idx], axis=0)
        nm = np.nanmedian(qmeta.nmass.values[idx])
        tol = nm * 10e-6
        a, b = np.searchsorted(pmass, [nm - tol, nm + tol])
        out[mid] = (dict(ret.get(mid, [])), p, (a, b))
    return out


def final_rank(comp, pool, lam, topk=25, pw=1.0, lib_only=False, pub=None, bonus=0.05, popw=0.0):
    """pub: {key14: (smiles, bits, pop)} de PubChem; los candidatos del pool (COCONUT/train) reciben `bonus`.
    popw: peso del prior de popularidad log1p(pop)/log1p(255) (pop = sinonimos del CID); 0 = apagado."""
    ret, p, (a, b) = comp
    if lib_only:  # diagnostico: solo moleculas con espectro de referencia, por coseno
        return [k for k, v in sorted(ret.items(), key=lambda kv: -kv[1])[:topk] if v > 0]
    cand = pool.iloc[a:b]
    pn = np.linalg.norm(p) or 1.0
    keys = list(cand.key.values)
    f = np.array([p[fp_bits(k, s)].sum() / (pn * np.sqrt(max(len(fp_bits(k, s)), 1)))
                  for k, s in zip(keys, cand.smiles.values)], dtype=np.float32)
    sc = f * lam
    sc = sc + np.array([ret.get(k, 0.0) ** pw for k in keys])
    # candidatos de libreria fuera de la ventana de la pool (no deberia pasar): se anaden con su puntaje r
    extra = [(k, v) for k, v in ret.items() if k not in set(keys)]
    allk = keys + [k for k, _ in extra]
    alls = np.concatenate([sc, np.array([v ** pw for _, v in extra], dtype=np.float32)]) if extra else sc
    def popterm(k):  # prior de popularidad (formato viejo de cache sin pop -> 0)
        v = pub.get(k) if pub else None
        return popw * np.log1p(v[2]) / np.log1p(255) if (popw and v is not None and len(v) > 2) else 0.0
    if pub and popw:
        alls = alls + np.array([popterm(k) for k in allk], dtype=np.float32)
    if pub:
        sc_known = alls + bonus  # lo conocido (COCONUT/train/libreria) recibe el bono
        have = set(allk)
        pk = [k for k in pub if k not in have]
        fp = np.array([p[pub[k][1]].sum() / (pn * np.sqrt(max(len(pub[k][1]), 1))) for k in pk], dtype=np.float32)
        allk = allk + pk
        alls = np.concatenate([sc_known, fp * lam + np.array([popterm(k) for k in pk], dtype=np.float32)])
    o = np.argsort(-alls)[:topk]
    return [allk[i] for i in o]


def pubchem_candidates(folder, nmass, ncpu=None):
    """{molecula: {key14: (smiles, bits)}} a partir del pool de PubChem en bloques (ventana +-10 ppm)."""
    import pickle
    from multiprocessing import Pool
    from pubchem import PubchemPool
    cache = os.environ.get("PUB_CACHE")  # opcional: evita repetir ~horas de rdkit si hay que relanzar
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    from candfp import work
    pp = PubchemPool(folder)
    win = {m: pp.window(nm) for m, nm in nmass.items()}
    popof = {}
    for v in win.values():
        for _, s, q in v: popof[s] = q
    smis = {m: sorted({s for _, s, _q in v}) for m, v in win.items()}
    allsmi = sorted({s for v in smis.values() for s in v})
    print("PubChem: candidatos unicos", len(allsmi), "mediana por molecula", int(np.median([len(v) for v in smis.values()])), file=sys.stderr, flush=True)
    chunks = [allsmi[i:i + 5000] for i in range(0, len(allsmi), 5000)]
    res = {}
    t0 = time.time()
    with Pool(ncpu or os.cpu_count()) as p:
        for n, r in enumerate(p.imap(work, chunks)):
            for s, kb in zip(chunks[n], r): res[s] = kb
            if n % 50 == 0: print(f"rdkit {n}/{len(chunks)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    out = {}
    for m, v in smis.items():
        d = {}
        for s in v:
            k, b = res[s]
            if k is None: continue
            if k not in d: d[k] = (s, b, popof[s])
            elif popof[s] > d[k][2]: d[k] = (d[k][0], d[k][1], popof[s])
        out[m] = d
    if cache:
        pickle.dump(out, open(cache, "wb"))
    return out


def evaluate():
    meta, mz, it, off = load("train")
    pool = build_pool(meta)
    qsel = (meta.ingest_lib == "enveda-np-examples").values
    held = set(meta.inchikey14[qsel])
    ok = np.isfinite(meta.fmass.values) & (meta.precursor_error_ppm.abs().fillna(0) < 20).values
    q_rows = np.where(qsel & np.isfinite(meta.nmass.values))[0]
    Xall_l, Xall_q = to_csr(mz, it, off), to_csr(mz, it, off, spread=True)
    qmeta = meta.iloc[q_rows].copy(); qmeta["molecule_id"] = qmeta.inchikey14
    truth = sorted(qmeta.molecule_id.unique())
    scen = {"A en libreria": np.where(~qsel & ok)[0],
            "B molecula oculta": np.where(~meta.inchikey14.isin(held).values & ok)[0]}
    table = {}
    for name, lib_rows in scen.items():
        import pickle
        cf = ART / ("comp_" + name[0] + ".pkl")
        if cf.exists():
            comp = pickle.load(open(cf, "rb"))
        else:
            comp = components(qmeta, Xall_q[q_rows], meta.iloc[lib_rows], Xall_l[lib_rows], pool)
            pickle.dump(comp, open(cf, "wb"))
        for pw in PWS:
            for lam in LAMS:
                r = [final_rank(comp[t], pool, lam, pw=pw) for t in truth]
                table[(name, lam, pw)] = (mrr25(r, truth), np.mean([t in x for t, x in zip(truth, r)]))
                print(name, "pw", pw, "lam", lam, "MRR@25 %.4f in25 %.3f" % table[(name, lam, pw)], flush=True)


def predict():
    meta, mz, it, off = load("train")
    pool = build_pool(meta)
    ok = np.isfinite(meta.fmass.values) & (meta.precursor_error_ppm.abs().fillna(0) < 20).values
    lib_rows = np.where(ok)[0]
    tmeta, tmz, tit, toff = load("test")
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    extra = None
    if os.environ.get("MODEL_PT"):
        import fpmodel
        paths = [p for p in os.environ["MODEL_PT"].split(",") if p]  # varios modelos separados por coma
        extra = np.mean([fpmodel.predict(fpmodel.load_model(p), tmeta, tmz, tit, toff) for p in paths], axis=0)  # promedio de modelos
        print("modelos cargados:", len(paths), "w =", os.environ.get("MODEL_W", "0.5"), file=sys.stderr)
    comp = components(tmeta, to_csr(tmz, tit, toff, spread=True), meta.iloc[lib_rows],
                      to_csr(mz, it, off)[lib_rows], pool, extra_p=extra, w=float(os.environ.get("MODEL_W", 0.5)))
    smi = dict(zip(pool.key, pool.smiles))
    pubc, bonus = None, float(os.environ.get("PUB_BONUS", 0.05))
    popw = float(os.environ.get("PUB_POPW", 0.0))  # 0 = como antes; validado en eval_pop.py (1.0-2.4 con bono 0.05)
    if os.environ.get("PUBCHEM_DIR"):
        tm = tmeta.reset_index(drop=True)
        nmass = {mid: float(np.nanmedian(tm.nmass.values[idx])) for mid, idx in tm.groupby("molecule_id").indices.items()}
        pubc = pubchem_candidates(os.environ["PUBCHEM_DIR"], nmass)
        for d in pubc.values():
            for k, v in d.items(): smi.setdefault(k, v[0])  # v = (smiles, bits[, pop])
        print("PubChem listo, bono", bonus, file=sys.stderr)
    sub = pd.read_csv(ROOT / "sample_submission.csv")
    rows = []
    for mid in sub.molecule_id:
        keys = final_rank(comp[mid], pool, lam, pw=6.0, lib_only=os.environ.get("LIB_ONLY") == "1", pub=(pubc or {}).get(mid), bonus=bonus, popw=popw) if mid in comp else []
        guesses = [smi[k] for k in keys] or ["CCO"]
        rows.append((mid, ";".join(guesses)))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(OUT / "submission.csv", index=False)
    print("escrito submission.csv", len(rows))


if __name__ == "__main__":
    {"eval": evaluate, "predict": predict}[sys.argv[1]]()
