"""Validacion de PubChem como pool (escenario C): solo para las ventanas de masa de las 250 moleculas de np-examples.
Etapa 1: CIDs en cada ventana +-10 ppm y sus SMILES (un paso por CID-SMILES.gz).
Etapa 2: InChIKey14 y fingerprint Morgan de cada candidato (rdkit, multiproceso). Salida: artifacts/pubchem_val.pkl"""
import gzip, pickle, sys, time
import numpy as np
from multiprocessing import Pool
from common import ART, ROOT

PUB = ROOT / "external/pubchem"


def work(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None: out.append((None, None)); continue
        try: k = Chem.MolToInchiKey(m)[:14]
        except Exception: k = None
        out.append((k, np.array(gen.GetFingerprint(m).GetOnBits(), dtype=np.int16)))
    return out


def stage1():
    """Ventanas de masa de las moleculas de validacion y SMILES de esos CIDs (con cache en disco)."""
    import pandas as pd
    cache = ART / "pubchem_val_smiles.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    meta = pd.read_parquet(ART / "train_meta.parquet", columns=["ingest_lib", "inchikey14", "nmass"])
    q = meta[(meta.ingest_lib == "enveda-np-examples") & np.isfinite(meta.nmass)]
    qm = q.groupby("inchikey14").nmass.median(); del meta
    z = np.load(ART / "pubchem_cidmass.npz"); cid, mass = z["cid"], z["mass"]
    order = np.argsort(mass); mass, cid = mass[order], cid[order]; del order
    win = {}
    for k, nm in qm.items():
        a, b = np.searchsorted(mass, [nm * (1 - 1e-5), nm * (1 + 1e-5)])
        win[k] = cid[a:b].copy()
    del mass, cid, z
    want = set(np.concatenate(list(win.values())).tolist())
    print("moleculas", len(win), "ventana mediana", int(np.median([len(v) for v in win.values()])), "CIDs unicos", len(want), flush=True)
    smi = {}; t0 = time.time()
    with gzip.open(PUB / "CID-SMILES.gz", "rt") as f:
        for i, line in enumerate(f):
            c, s_ = line.rstrip(chr(10)).split(chr(9))[:2]
            c = int(c)
            if c in want: smi[c] = s_
            if i % 20_000_000 == 0: print("smiles", i, len(smi), f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump((win, smi), open(cache, "wb"))
    return win, smi


if __name__ == "__main__":
    win, smi = stage1()
    t0 = time.time()
    cids = sorted(smi); smis = [smi[c] for c in cids]
    chunks = [smis[i:i + 5000] for i in range(0, len(smis), 5000)]
    res = []
    with Pool(6) as p:
        for n, r in enumerate(p.imap(work, chunks)):
            res += r
            if n % 20 == 0: print("fp", n, "/", len(chunks), f"{time.time() - t0:.0f}s", flush=True)
    info = {c: (smi[c], r[0], r[1]) for c, r in zip(cids, res)}
    pickle.dump({"win": win, "info": info}, open(ART / "pubchem_val.pkl", "wb"))
    print("guardado", len(info), f"{time.time() - t0:.0f}s")
