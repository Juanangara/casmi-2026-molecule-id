"""Genera casmi_train_fpmodel.ipynb (y casmi_train_variants.ipynb con `python build_train_notebook.py variants`)
Genera casmi_train_fpmodel.ipynb (entrenamiento del modelo espectro->fingerprint en Kaggle con GPU).
Inputs: la competencia + dataset con fps.npz.  Salida: /kaggle/working/fpmodel.pt (subirlo luego como dataset)."""
import json
import sys
from pathlib import Path

VARIANTS = "variants" in sys.argv

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
FILES = ["common.py", "prep.py", "fpmodel.py"]


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}


files = {f: (SRC / f).read_text(encoding="utf-8") for f in FILES}
cells = [md("# CASMI 2026 - entrenamiento del modelo espectro -> fingerprint (GPU)\nInputs: la competencia y el dataset con `fps.npz`. Accelerator: GPU T4. Internet: off."),
         code("""import os, pathlib, glob, subprocess, sys, time
WORK = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
SRC = WORK / "src"; SRC.mkdir(parents=True, exist_ok=True)
for name, text in %s.items():
    (SRC / name).write_text(text, encoding="utf-8")
INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
train = glob.glob(f"{INPUT}/**/train.parquet", recursive=True)
fps = glob.glob(f"{INPUT}/**/fps.npz", recursive=True)
assert train and fps, "faltan train.parquet o fps.npz como Input"
ENV = dict(os.environ, DATA_DIR=os.path.dirname(train[0]), FPS_NPZ=fps[0],
           ART_DIR=str(WORK / "artifacts"), FP_OUT=str(WORK / "fpmodel.pt"))
import torch; print("GPU:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
def run(*args):
    t0 = time.time(); p = subprocess.run([sys.executable, *args], cwd=SRC, env=ENV)
    print(args, "exit", p.returncode, f"{time.time() - t0:.0f}s"); assert p.returncode == 0""" % repr(files)),
         code("run('prep.py')"),
         ] + ([
         code("""# Variantes contra el sobreajuste (la validacion se estanco en la epoca 2). 3 epocas cada una.
VARS = {"a_h4096_d3": dict(FP_H="4096", FP_DROP="0.3"),
        "b_h2048_d5": dict(FP_H="2048", FP_DROP="0.5"),
        "c_np3":      dict(FP_H="2048", FP_DROP="0.2", FP_NPW="3"),
        "d_h4096_d5_np3": dict(FP_H="4096", FP_DROP="0.5", FP_NPW="3", FP_SEED="1")}
for name, cfg in VARS.items():
    ENV.update(cfg); ENV["FP_OUT"] = str(WORK / f"fpmodel_{name}.pt")
    print("=====", name, cfg, flush=True)
    run('fpmodel.py', 'train', '0', '3')"""),
         code("""import glob, os
for f in sorted(glob.glob(str(WORK / 'fpmodel_*.pt'))): print(os.path.basename(f), round(os.path.getsize(f) / 1e6), 'MB')""")]
         if VARIANTS else [
         code("""# argumentos: train <max_spectra, 0 = todos> <epocas>. Un checkpoint se guarda al final de cada epoca.
EPOCHS = 5
run('fpmodel.py', 'train', '0', str(EPOCHS))"""),
         code("""import os; print(os.path.getsize(WORK / 'fpmodel.pt') / 1e6, 'MB')""")])
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / ("casmi_train_variants.ipynb" if VARIANTS else "casmi_train_fpmodel.ipynb")).write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("escrito notebook de entrenamiento", "(variantes)" if VARIANTS else "")
