"""Trabajador ligero (sin pandas/scipy) para calcular InChIKey14 y fingerprint Morgan de candidatos en paralelo."""
import numpy as np


def work(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, None)); continue
        try:
            k = Chem.MolToInchiKey(m)[:14]
        except Exception:
            k = None
        out.append((k, np.array(gen.GetFingerprint(m).GetOnBits(), dtype=np.int16)))
    return out
