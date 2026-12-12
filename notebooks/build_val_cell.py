"""Genera notebooks/val_testlike_cell.py: UNA celda autocontenida para Kaggle (GPU) que
1) escribe src/ y la lista de validacion, 2) instala rdkit desde wheels, 3) prep.py, 4) reentrena el modelo
espectro->huella SIN las moleculas de validacion (FP_HOLDOUT), 5) evalua contra la ventana de PubChem.
Inputs: competencia, fps.npz, pool de PubChem (blocks.bin/index.npz), wheels de rdkit, (opcional) fpmodel.pt de referencia."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; SRC = HERE.parent / "src"
FILES = ["common.py", "prep.py", "retrieval.py", "fpmodel.py", "pubchem.py", "candfp.py", "eval_testlike.py"]
files = {f: (SRC / f).read_text(encoding="utf-8") for f in FILES}
val = (HERE.parent / "artifacts" / "val_testlike.txt").read_text()
cell = '''# CASMI26 - validacion tipo test (enveda-180 sin espectros publicos): reentrena nuestro modelo sin esas moleculas y lo mide.
import os, pathlib, glob, subprocess, sys, time
WORK = pathlib.Path("/kaggle/working"); SRC = WORK / "src"; ART = WORK / "artifacts"
SRC.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True)
for name, text in %s.items():
    (SRC / name).write_text(text, encoding="utf-8")
(ART / "val_testlike.txt").write_text(%r)
INPUT = "/kaggle/input"
g = lambda pat: sorted(glob.glob(f"{INPUT}/**/{pat}", recursive=True))
train, fps, pub = g("train.parquet"), g("fps.npz"), g("blocks.bin")
assert train and fps and pub, ("faltan inputs", train, fps, pub)
ref = [p for p in g("fpmodel.pt")][:1]
try:
    import rdkit
except ImportError:
    whl = g(f"rdkit-*-cp{sys.version_info.major}{sys.version_info.minor}-*.whl")
    assert whl, "agrega el dataset de wheels de rdkit"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", whl[0]], check=True)
import torch; print("GPU:", torch.cuda.is_available(), "| referencia:", ref, flush=True)
ENV = dict(os.environ, DATA_DIR=os.path.dirname(train[0]), FPS_NPZ=fps[0], ART_DIR=str(ART), PUBCHEM_DIR=os.path.dirname(pub[0]),
           FP_HOLDOUT=str(ART / "val_testlike.txt"), FP_OUT=str(WORK / "fpmodel_val.pt"))
def run(*args):
    t0 = time.time(); p = subprocess.run([sys.executable, *args], cwd=SRC, env=ENV)
    print(args[:2], "exit", p.returncode, f"{time.time() - t0:.0f}s", flush=True); assert p.returncode == 0
run("prep.py")
run("fpmodel.py", "train", "0", "3")
run("eval_testlike.py", "eval", ",".join([str(WORK / "fpmodel_val.pt")] + ref))
''' % (repr(files), val)
out = HERE / "val_testlike_cell.py"
out.write_text(cell, encoding="utf-8", newline="\n")
compile(cell, "cell", "exec")
print(out.name, len(cell.encode()), "bytes")
