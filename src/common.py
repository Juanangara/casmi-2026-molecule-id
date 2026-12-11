"""Utilidades compartidas: masas, adductos, rutas."""
import os
import re
from pathlib import Path

# Rutas configurables (en Kaggle: DATA_DIR=/kaggle/input/<competencia>, ART_DIR/OUT_DIR=/kaggle/working/...)
ROOT = Path(os.environ.get("DATA_DIR") or Path(__file__).resolve().parents[1])
ART = Path(os.environ.get("ART_DIR") or Path(__file__).resolve().parents[1] / "artifacts")
OUT = Path(os.environ.get("OUT_DIR") or Path(__file__).resolve().parents[1])
COCONUT_CSV = Path(os.environ.get("COCONUT_CSV") or Path(__file__).resolve().parents[1] / "external/coconut/coconut-10-2024.csv")

ELEM = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956,
        "S": 31.972071, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268,
        "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
        "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213, "As": 74.9215965,
        "Fe": 55.9349375, "Cu": 62.9295975, "Zn": 63.929142, "Mg": 23.985041699,
        "Ca": 39.96259098, "Sn": 119.9022016, "Hg": 201.970643, "Pt": 194.964791,
        "Co": 58.933195, "Ni": 57.935343, "Mn": 54.938045, "Al": 26.98153853,
        "Li": 7.01600455, "Ge": 73.9211778, "Sb": 120.903812, "Te": 129.906222,
        "Ti": 47.947946, "Cr": 51.940507, "Mo": 97.905404, "Ag": 106.905093,
        "Au": 196.966552, "Pb": 207.976652, "Ba": 137.905247, "Gd": 157.924101,
        "Bi": 208.980399, "Rb": 84.911789, "Sr": 87.905612, "Cs": 132.905452}
H, E = 1.00782503207, 0.00054857990946
PROTON = H - E
# masa que se SUMA a la neutra M (por unidad de M) para obtener el m/z del ion
ADDUCT_DELTA = {
    "[M+H]+": PROTON, "[M-H]-": -PROTON, "[M+Na]+": 22.9897692809 - E,
    "[M+K]+": 38.96370668 - E, "[M+NH4]+": 14.0030740048 + 4 * H - E,
    "[M-H2O+H]+": PROTON - 18.0105646863, "[M-2H2O+H]+": PROTON - 2 * 18.0105646863,
    "[M-H2O-H]-": -PROTON - 18.0105646863, "[M+CH2O2-H]-": 46.0054793036 - PROTON,
    "[M+Cl]-": 34.96885268 + E, "[M+CH3COO]-": 59.0138 + E - 0.0,
    "[M+Hac-H]-": 60.0211 - PROTON,
}

_tok = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_mass(f):
    m = 0.0
    for el, n in _tok.findall(f):
        if el not in ELEM:
            return float("nan")
        m += ELEM[el] * (int(n) if n else 1)
    return m


def neutral_mass(mz, adduct):
    """Masa neutra M a partir del m/z del precursor. NaN si el adducto no se conoce."""
    mult = 1
    a = adduct
    mm = re.match(r"\[(\d)M", a)
    if mm:
        mult = int(mm.group(1))
        a = "[M" + a[len(mm.group(0)):]
    d = ADDUCT_DELTA.get(a)
    if d is None:
        return float("nan")
    return (mz - d) / mult
