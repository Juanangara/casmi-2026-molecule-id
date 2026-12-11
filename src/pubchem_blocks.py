"""Construye el pool de PubChem en bloques comprimidos ordenados por masa (para subirlo a Kaggle, ~GB).
Entradas: artifacts/pubchem_cidmass.npz (pubchem_filter.py) + external/pubchem/CID-SMILES.gz
Salida:   artifacts/pubchem_pool2/blocks.bin + index.npz  (bloques de 4096 lineas 'masa<TAB>popularidad<TAB>smiles', zlib)
Requiere artifacts/pubchem_pop.npz (pubchem_pop.py)"""
import os, shutil, sys, time, zlib
import numpy as np
import pandas as pd
from common import ART, ROOT

PUB = ROOT / "external/pubchem"
OUT = ART / "pubchem_pool2"; TMP = OUT / "buckets"
BUCKET, BLOCK = 0.5, 4096


def pass1():
    z = np.load(ART / "pubchem_cidmass.npz"); cid, mass = z["cid"], z["mass"]
    assert np.all(np.diff(cid) > 0), "cid no ordenado"
    zp = np.load(ART / "pubchem_pop.npz"); j = np.searchsorted(zp["cid"], cid); j[j >= len(zp["cid"])] = 0
    popfull = np.where(zp["cid"][j] == cid, zp["pop"][j], 0).astype(np.int64)
    TMP.mkdir(parents=True, exist_ok=True)
    buf, nbuf, t0, kept = {}, 0, time.time(), 0

    def flush():
        nonlocal buf, nbuf
        for b, lines in buf.items():
            with open(TMP / f"{b:05d}.txt", "a", encoding="utf-8") as f:
                f.write("".join(lines))
        buf, nbuf = {}, 0

    rd = pd.read_csv(PUB / "CID-SMILES.gz", sep="\t", header=None, names=["cid", "smi"], dtype={"cid": np.int64, "smi": str},
                     quoting=3, chunksize=2_000_000, compression="gzip")
    for n, ch in enumerate(rd):
        c = ch.cid.values
        idx = np.searchsorted(cid, c); idx[idx >= len(cid)] = len(cid) - 1
        ok = cid[idx] == c
        m = mass[idx[ok]]; s = ch.smi.values[ok]; pp = popfull[idx[ok]]
        bk = (m / BUCKET).astype(np.int64)
        kept += ok.sum()
        for b in np.unique(bk):
            sel = np.where(bk == b)[0]
            buf.setdefault(int(b), []).extend(f"{m[i]:.6f}\t{pp[i]}\t{s[i]}\n" for i in sel)
        nbuf += ok.sum()
        if nbuf > 8_000_000: flush()
        if n % 5 == 0: print(f"pase1 chunk {n} conservadas {kept} {time.time() - t0:.0f}s", flush=True)
    flush()
    print("pase1 listo", kept, f"{time.time() - t0:.0f}s", flush=True)


def pass2():
    t0 = time.time()
    first, last, off, ln, cnt = [], [], [], [], []
    pos = 0
    with open(OUT / "blocks.bin", "wb") as out:
        for fn in sorted(os.listdir(TMP)):
            df = pd.read_csv(TMP / fn, sep="\t", header=None, names=["m", "p", "s"], dtype={"m": np.float64, "p": np.int64, "s": str}, quoting=3, keep_default_na=False)
            df = df.sort_values("m", kind="stable")
            for i in range(0, len(df), BLOCK):
                part = df.iloc[i:i + BLOCK]
                payload = zlib.compress(("\n".join(f"{m:.6f}\t{q}\t{s}" for m, q, s in zip(part.m.values, part.p.values, part.s.values))).encode(), 6)
                out.write(payload)
                first.append(part.m.values[0]); last.append(part.m.values[-1]); off.append(pos); ln.append(len(payload)); cnt.append(len(part))
                pos += len(payload)
    np.savez(OUT / "index.npz", first=np.array(first), last=np.array(last), off=np.array(off, np.int64),
             ln=np.array(ln, np.int64), cnt=np.array(cnt, np.int32))
    print("bloques", len(first), "moleculas", sum(cnt), "tamano GB", round(pos / 1e9, 2), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "pass2" not in sys.argv:
        if TMP.exists(): shutil.rmtree(TMP)
        pass1()
    pass2()
    shutil.rmtree(TMP, ignore_errors=True)
