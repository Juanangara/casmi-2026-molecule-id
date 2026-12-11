"""Popularidad en PubChem: numero de sinonimos por CID (CID-Synonym-filtered.gz) + MeSH. Salida artifacts/pubchem_pop.npz (cid ordenado, pop uint8)."""
import time
import numpy as np
import pandas as pd
from common import ART, ROOT

PUB = ROOT / "external/pubchem"


def main():
    t0 = time.time(); cids, cnts = [], []
    rd = pd.read_csv(PUB / "CID-Synonym-filtered.gz", sep="	", header=None, usecols=[0], names=["cid"], dtype=np.int64,
                     quoting=3, chunksize=5_000_000, compression="gzip", on_bad_lines="skip")
    for n, ch in enumerate(rd):
        u, c = np.unique(ch.cid.values, return_counts=True)
        cids.append(u); cnts.append(c.astype(np.int64))
        if n % 10 == 0: print(f"chunk {n} {time.time() - t0:.0f}s", flush=True)
    cid_all = np.concatenate(cids); cnt_all = np.concatenate(cnts); del cids, cnts
    o = np.argsort(cid_all, kind="stable"); cid_all = cid_all[o]; cnt_all = cnt_all[o]
    first = np.r_[0, np.flatnonzero(np.diff(cid_all)) + 1]
    cid = cid_all[first]; tot = np.add.reduceat(cnt_all, first)
    pop = np.minimum(tot, 255).astype(np.uint8)
    np.savez(ART / "pubchem_pop.npz", cid=cid, pop=pop)
    print("listo", len(cid), "mediana", int(np.median(pop)), "max", int(pop.max()), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
