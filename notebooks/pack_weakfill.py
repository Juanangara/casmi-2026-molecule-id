"""Empaqueta weakfill_cell.py (LZMA+base85+SHA256) para pegarlo en el fork sin pasar el limite de 1 MB de Kaggle.
Uso: python notebooks/pack_weakfill.py <nombre> [VAR=valor ...]   ->  notebooks/packed/weakfill_<nombre>.py
Ejemplo: python notebooks/pack_weakfill.py k1 WF_KEEP=1"""
import base64, hashlib, io, lzma, sys, tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / 'weakfill_cell.py').read_text(encoding='utf-8')
toks = [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type != tokenize.COMMENT]
code = '\n'.join(l.rstrip() for l in tokenize.untokenize(toks).splitlines() if l.strip()) + '\n'
compile(code, 'wf', 'exec')
sha = hashlib.sha256(code.encode()).hexdigest()
z = base64.b85encode(lzma.compress(code.encode(), preset=9 | lzma.PRESET_EXTREME)).decode()
name, cfg = sys.argv[1], sys.argv[2:]
cfg_lines = ''.join(f'{c.split("=", 1)[0]} = {c.split("=", 1)[1]}\n' for c in cfg)
cell = (f"# Ours (WEAKFILL, variant {name}): re-orders the tail of the weak lists with our spectrum->fingerprint MLP (fpmodel.pt input).\n"
        "# Protected ranks and non-target lists never change; any error keeps submission.csv. Readable source: weakfill_cell.py.\n"
        + cfg_lines +
        "import base64 as _wf_b, lzma as _wf_l, hashlib as _wf_h\n"
        f"_wf_src = _wf_l.decompress(_wf_b.b85decode('{z}')).decode()\n"
        f"assert _wf_h.sha256(_wf_src.encode()).hexdigest() == '{sha}'\n"
        "exec(compile(_wf_src, 'weakfill', 'exec'))\n")
out = HERE / 'packed' / f'weakfill_{name}.py'
out.parent.mkdir(exist_ok=True)
out.write_text(cell, encoding='utf-8', newline='\n')
print(out.name, len(cell.encode()), 'bytes', cfg)
