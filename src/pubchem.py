"""Lector del pool de PubChem en bloques (ver pubchem_blocks.py): candidatos por ventana de masa."""
import zlib
from pathlib import Path
import numpy as np


class PubchemPool:
    def __init__(self, folder):
        folder = Path(folder)
        z = np.load(folder / "index.npz")
        self.first, self.last, self.off, self.ln = z["first"], z["last"], z["off"], z["ln"]
        self.f = open(folder / "blocks.bin", "rb")

    def window(self, nmass, ppm=10):
        """[(masa, smiles, popularidad)] con |masa - nmass| <= ppm."""
        lo, hi = nmass * (1 - ppm * 1e-6), nmass * (1 + ppm * 1e-6)
        a = int(np.searchsorted(self.last, lo, side="left")); b = int(np.searchsorted(self.first, hi, side="right"))
        out = []
        for i in range(a, b):
            self.f.seek(int(self.off[i])); raw = zlib.decompress(self.f.read(int(self.ln[i]))).decode()
            for line in raw.split("\n"):
                f = line.split("\t", 2)
                m, pop, s = (f[0], int(f[1]), f[2]) if len(f) == 3 else (f[0], 0, f[1])
                if lo <= float(m) <= hi: out.append((float(m), s, pop))
        return out
