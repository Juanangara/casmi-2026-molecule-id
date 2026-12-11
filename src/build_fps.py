"""Precalcula los fingerprints Morgan (r=2, 2048) de todo el pool -> artifacts/fps.npz (para Kaggle sin rdkit)."""
import numpy as np
from multiprocessing import Pool
from common import ART
from retrieval import load
from rerank import build_pool, morgan_bits


def work(smis):
    return [morgan_bits(s) for s in smis]


if __name__ == "__main__":
    pool = build_pool(load("train")[0])
    smis = pool.smiles.tolist()
    chunks = [smis[i:i + 5000] for i in range(0, len(smis), 5000)]
    with Pool(10) as p:
        res = [b for c in p.imap(work, chunks) for b in c]
    ip = np.zeros(len(res) + 1, np.int64); ip[1:] = np.cumsum([len(b) for b in res])
    np.savez(ART / "fps.npz", keys=pool.key.values.astype("U14"), indptr=ip, bits=np.concatenate(res).astype(np.int16))
    print("moleculas", len(res), "bits", ip[-1])
