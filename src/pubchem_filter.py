"""PubChem -> pool de candidatos: CID-Mass.gz filtrado por masa, neutralidad y elementos; une SMILES de CID-SMILES.gz.
Salida: artifacts/pubchem_pool.npz (mass ordenada, cid) y artifacts/pubchem_smiles.txt (SMILES en el mismo orden)."""
import gzip, re, sys, time
import numpy as np
from common import ART, ROOT

PUB = ROOT / "external/pubchem"
OK = re.compile(r"^(?:C|H|N|O|P|S|F|Cl|Br|I)(?:\d+)?(?:(?:C|H|N|O|P|S|F|Cl|Br|I)(?:\d+)?)*$|^$")
ELS = re.compile(r"([A-Z][a-z]?)(\d*)")
GOOD = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
MIN, MAX = 150.0, 1200.0

if __name__ == "__main__":
    t0 = time.time(); cid, mass = [], []; n = 0
    with gzip.open(PUB / "CID-Mass.gz", "rt") as f:
        for line in f:
            n += 1
            p = line.split("\t")
            if len(p) < 3: continue
            fm = p[1]
            if "+" in fm or "-" in fm or "." in fm: continue
            m = float(p[3] if len(p) > 3 else p[2])
            if not (MIN <= m <= MAX): continue
            if any(e not in GOOD for e, _ in ELS.findall(fm)): continue
            cid.append(int(p[0])); mass.append(m)
            if n % 10_000_000 == 0: print(n, len(cid), f"{time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    cid = np.array(cid, np.int64); mass = np.array(mass, np.float64)
    print("lineas", n, "pool", len(cid), f"{time.time() - t0:.0f}s")
    np.savez(ART / "pubchem_cidmass.npz", cid=cid, mass=mass)
