# Celdas de diagnostico de SOLO LECTURA para pegar AL FINAL del notebook (despues de "Final checks").
# Pega cada bloque "CELDA n" en una celda de codigo nueva, en orden. No modifican submission.csv:
# la CELDA 6 comprueba que su hash sigue igual. Si algo falla, solo imprimen el error.
# Para probarlas fuera de Kaggle: DIAG_DIR=<carpeta con submission*.csv>

# ===================================== CELDA 1 =====================================
import hashlib, json, os, time
from pathlib import Path
_DW = Path(os.environ.get('DIAG_DIR', '/kaggle/working'))
_DIAG_T0 = time.time()
try:
    _DIAG_SHA0 = hashlib.sha256((_DW / 'submission.csv').read_bytes()).hexdigest()
    print('[diag] submission.csv sha256:', _DIAG_SHA0[:16])
except Exception as _e:
    _DIAG_SHA0 = None
    print('[diag] no se pudo leer submission.csv:', repr(_e))

# ===================================== CELDA 2 =====================================
# Inventario de archivos y tiempo entre etapas (a partir de la hora de escritura de cada copia intermedia).
try:
    _snaps = sorted(_DW.glob('submission*.csv'), key=lambda p: p.stat().st_mtime)
    _prev = None
    print(f"{'archivo':44s} {'tamano KB':>10s} {'segundos desde el anterior':>28s}")
    for _p in _snaps:
        _t = _p.stat().st_mtime
        print(f"{_p.name:44s} {_p.stat().st_size / 1024:10.1f} {('' if _prev is None else f'{_t - _prev:.0f}'):>28s}")
        _prev = _t
    _other = [p for p in _DW.iterdir() if p.is_file() and not p.name.startswith('submission')]
    print(f'[diag] otros archivos en {_DW}: {len(_other)}')
    for _p in sorted(_other, key=lambda p: -p.stat().st_size)[:15]:
        print(f'   {_p.name:50s} {_p.stat().st_size / 1e6:9.2f} MB')
except Exception as _e:
    print('[diag] inventario fallo:', repr(_e))

# ===================================== CELDA 3 =====================================
# Trayectoria de cada molecula por las capas: donde estaba la respuesta final de rango 1 en cada copia intermedia.
try:
    import pandas as pd
    _lists = {}
    for _p in sorted(_DW.glob('submission*.csv'), key=lambda p: p.stat().st_mtime):
        _d = pd.read_csv(_p, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        _lists[_p.stem] = {m: s.split(';') for m, s in _d.items()}
    _final = _lists['submission']
    _names = [n for n in _lists if n != 'submission'] + ['submission']
    _rows = []
    for _m, _fl in _final.items():
        _top = _fl[0]
        _r = {'molecule_id': _m, 'final_top1': _top}
        for _n in _names:
            _l = _lists[_n].get(_m, [])
            _r['pos_' + _n] = (_l.index(_top) + 1) if _top in _l else 0   # 0 = no estaba
        _rows.append(_r)
    _tr = pd.DataFrame(_rows)
    _tr.to_csv(_DW / 'diag_layers.csv', index=False)
    print(f'{"copia intermedia":40s} {"top1 final ya en rango 1":>26s} {"top1 final presente":>20s} {"rango 1 cambia vs anterior":>28s}')
    _prevn = None
    for _n in _names:
        _c = _tr['pos_' + _n]
        _chg = '' if _prevn is None else str(sum(_lists[_n][m][0] != _lists[_prevn][m][0] for m in _final if m in _lists[_prevn] and _lists[_n].get(m)))
        print(f'{_n:40s} {int((_c == 1).sum()):>26d} {int((_c > 0).sum()):>20d} {_chg:>28s}')
        _prevn = _n
    print(f'[diag] {len(_tr)} moleculas; tabla completa en diag_layers.csv')
except Exception as _e:
    print('[diag] trayectoria fallo:', repr(_e))

# ===================================== CELDA 4 =====================================
# Informes de auditoria que escribe cada etapa (si existen), resumidos en un solo archivo.
try:
    _aud = {}
    for _p in sorted(list(_DW.glob('*_audit.json')) + list(_DW.glob('*_report.json'))):
        try:
            _aud[_p.name] = json.loads(_p.read_text())
        except Exception as _e:
            _aud[_p.name] = {'ilegible': repr(_e)}
    (_DW / 'diag_audits.json').write_text(json.dumps(_aud)[:2_000_000])
    print(f'[diag] {len(_aud)} informes de etapa')
    for _k, _v in _aud.items():
        print(f'  {_k}: {json.dumps(_v)[:260]}')
except Exception as _e:
    print('[diag] auditorias fallo:', repr(_e))

# ===================================== CELDA 5 =====================================
# Calidad de las listas finales: longitud, repetidos exactos y repetidos "de metrica" (mismo InChIKey de 14 caracteres).
try:
    import collections
    import pandas as pd
    _f = pd.read_csv(_DW / 'submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    _ls = [s.split(';') for s in _f.values]
    print('[diag] longitud de lista:', dict(sorted(collections.Counter(len(x) for x in _ls).items())))
    print('[diag] listas con SMILES repetido exacto:', sum(len(set(x)) < len(x) for x in _ls))
    print('[diag] rangos 1 distintos entre moleculas:', len({x[0] for x in _ls}), 'de', len(_ls))
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        def _k14(s):
            m = Chem.MolFromSmiles(s)
            return Chem.MolToInchiKey(m)[:14] if m is not None else None
        _inval, _dup, _slots = 0, 0, 0
        for _x in _ls:
            _k = [_k14(s) for s in _x]
            _inval += sum(k is None for k in _k)
            _kk = [k for k in _k if k]
            if len(set(_kk)) < len(_kk):
                _dup += 1; _slots += len(_kk) - len(set(_kk))
        print(f'[diag] SMILES invalidos: {_inval}; listas con repetidos de metrica: {_dup}; puestos desperdiciados: {_slots}')
    except Exception as _e:
        print('[diag] rdkit no disponible o fallo:', repr(_e))
except Exception as _e:
    print('[diag] calidad fallo:', repr(_e))

# ===================================== CELDA 6 =====================================
try:
    _sha1 = hashlib.sha256((_DW / 'submission.csv').read_bytes()).hexdigest()
    print('[diag] submission.csv', 'SIN CAMBIOS' if _sha1 == _DIAG_SHA0 else 'CAMBIO (revisar!)', f'| diagnosticos: {time.time() - _DIAG_T0:.1f} s')
except Exception as _e:
    print('[diag] comprobacion final fallo:', repr(_e))
