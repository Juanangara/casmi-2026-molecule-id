"""Convierte train.parquet / test.parquet en arrays compactos (artifacts/*.npz).
Curacion: pico <= precursor+2, intensidad relativa >= 0.5 %, top-100, raiz cuadrada."""
import sys
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
from common import ROOT, ART, formula_mass, neutral_mass

TOPN, FLOOR = 100, 0.005


def process(path, is_train):
    pf = pq.ParquetFile(path)
    mzs, ints, offs, meta = [], [], [0], []
    cols = None
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g).to_pandas()
        for r in t.itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            pre = r.precursor_mz
            keep = (mz <= pre + 2) & (it >= FLOOR)
            mz, it = mz[keep], it[keep]
            if len(mz) > TOPN:
                idx = np.sort(np.argsort(-it)[:TOPN])
                mz, it = mz[idx], it[idx]
            if len(mz):
                it = np.sqrt(it / it.max())
            mzs.append(mz.astype(np.float32)); ints.append(it.astype(np.float32))
            offs.append(offs[-1] + len(mz))
        t = t.drop(columns=["ms2_mzs", "ms2_normalized_intensities"])
        ce = t["collision_energy_ev"].map(lambda x: float(np.mean(x)) if x is not None and len(x) else np.nan)
        t = t.drop(columns=["collision_energy_ev"]); t["ce"] = ce
        meta.append(t)
        print(f"{path.name} rg {g + 1}/{pf.num_row_groups}", file=sys.stderr, flush=True)
    meta = pd.concat(meta, ignore_index=True)
    meta["nmass"] = [neutral_mass(m, a) for m, a in zip(meta.precursor_mz, meta.adduct)]
    # respaldo: adducto desconocido -> [M+H]+ / [M-H]- segun el modo de ionizacion
    bad = ~np.isfinite(meta.nmass.values)
    if bad.any():
        fb = np.where(meta.ionization_mode.values == "negative", "[M-H]-", "[M+H]+")
        meta.loc[bad, "nmass"] = [neutral_mass(m, a) for m, a in zip(meta.precursor_mz[bad], fb[bad])]
    return meta, np.concatenate(mzs), np.concatenate(ints), np.asarray(offs, dtype=np.int64)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    for name in ["test", "train"]:
        meta, mz, it, off = process(ROOT / f"{name}.parquet", name == "train")
        if name == "train":
            meta["fmass"] = meta.molecular_formula.map(formula_mass)
        meta.to_parquet(ART / f"{name}_meta.parquet")
        np.savez(ART / f"{name}_peaks.npz", mz=mz, it=it, off=off)
        print(name, len(meta), len(mz))
