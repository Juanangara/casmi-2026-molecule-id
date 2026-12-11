"""Genera casmi_submission.ipynb embebiendo los archivos de src/ (un solo codigo para local y Kaggle).
Uso: python notebooks/build_notebook.py"""
import json
import os
import sys
from pathlib import Path

DIAG = "diag" in sys.argv
POPW = os.environ.get("BUILD_POPW", "0")  # peso del prior de popularidad de PubChem (0 = apagado)
DIAG_LINE = (chr(10) + 'ENV["LIB_ONLY"] = "1"  # DIAGNOSTICO: solo libreria') if DIAG else ""

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
FILES = ["common.py", "prep.py", "retrieval.py", "rerank.py", "pipeline.py", "fpmodel.py", "pubchem.py", "candfp.py"]


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}


cells = [md("""# CASMI 2026 - SMILES desde MS/MS (library search + candidatos COCONUT + fingerprint kNN)
Entradas (Add Input): la competencia, el pool de PubChem en bloques (`blocks.bin`, `index.npz`), los wheels de rdkit y un dataset con `coconut-10-2024.csv` (COCONUT 2.0, Zenodo 13897048) y `fps.npz` (fingerprints precalculados; no hace falta rdkit).
Sin internet. Salida: `/kaggle/working/submission.csv`.""")]

src_dict = {f: (SRC / f).read_text(encoding="utf-8") for f in FILES}
cells.append(code("""import os, pathlib
WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
SRC = WORK / "src"; SRC.mkdir(parents=True, exist_ok=True)
FILES = %s
for name, text in FILES.items():
    (SRC / name).write_text(text, encoding="utf-8")
print(sorted(FILES))""" % repr(src_dict)))

cells.append(code("""import glob
INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
train = glob.glob(f"{INPUT}/**/train.parquet", recursive=True)
coco = glob.glob(f"{INPUT}/**/coconut*.csv", recursive=True)
assert train, "No encuentro train.parquet: agrega la competencia como Input"
assert coco, "No encuentro coconut*.csv: agrega el dataset de COCONUT como Input"
fps = glob.glob(f"{INPUT}/**/fps.npz", recursive=True)
assert fps, "No encuentro fps.npz: agrega el dataset de fingerprints como Input"
model = sorted(glob.glob(f"{INPUT}/**/fpmodel*.pt", recursive=True))  # todos los modelos se promedian
assert model, "No encuentro fpmodel*.pt: agrega el dataset de modelos como Input"
print("modelos:", model)
pub = glob.glob(f"{INPUT}/**/blocks.bin", recursive=True)
assert pub, "No encuentro blocks.bin: agrega el dataset del pool de PubChem como Input"
try:
    import rdkit
except ImportError:  # Kaggle no trae rdkit y no hay internet: se instala desde los wheels del dataset
    import subprocess, sys
    whl = glob.glob(f"{INPUT}/**/rdkit-*-cp{sys.version_info.major}{sys.version_info.minor}-*.whl", recursive=True)
    assert whl, f"No hay wheel de rdkit para Python {sys.version_info.major}.{sys.version_info.minor}: agrega el dataset de wheels"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", whl[0]], check=True)
import rdkit; print("rdkit", rdkit.__version__)
ENV = dict(os.environ, DATA_DIR=os.path.dirname(train[0]), COCONUT_CSV=coco[0], FPS_NPZ=fps[0], MODEL_PT=",".join(model), PUBCHEM_DIR=os.path.dirname(pub[0]), PUB_BONUS="0.05", PUB_POPW="%s", MODEL_W="0.5",
           ART_DIR=str(WORK / "artifacts"), OUT_DIR=str(WORK))
print(ENV["DATA_DIR"], ENV["COCONUT_CSV"])""" % POPW + DIAG_LINE))

cells.append(code("""import subprocess, sys, time
def run(*args):
    t0 = time.time()
    p = subprocess.run([sys.executable, *args], cwd=SRC, env=ENV)
    print(args, "exit", p.returncode, f"{time.time() - t0:.0f}s")
    assert p.returncode == 0
run("prep.py")      # curacion de picos de train y test (~ decenas de minutos)"""))

cells.append(code("""run("pipeline.py", "predict")   # escribe submission.csv"""))

cells.append(code("""import pandas as pd
s = pd.read_csv(WORK / "submission.csv")
ref = pd.read_csv(f"{ENV['DATA_DIR']}/sample_submission.csv")
n = s.smiles.str.split(";").str.len()
assert set(s.molecule_id) == set(ref.molecule_id) and s.molecule_id.is_unique
assert s.isna().sum().sum() == 0 and n.max() <= 25 and n.min() >= 1
print("OK", len(s), "moleculas; candidatos min/med/max", n.min(), int(n.median()), n.max())"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / ("casmi_diag_lib_only.ipynb" if DIAG else "casmi_submission.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("escrito", out)
