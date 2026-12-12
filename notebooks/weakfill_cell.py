# ===== Ours (WEAKFILL): ranks 4-25 of the weak lists, re-ordered by an independent spectrum->fingerprint model =====
# Pegar como ULTIMA celda del fork de 0.532 (despues de "Final checks"). No edita ninguna celda existente.
# Por que: en el grupo debil (sin libreria >= 0.825, rank 1 no tocado por ExtLib, solo positivo) los sondeos del tablero
# indican que la respuesta esta en rank 1 o ausente; los puestos 2-25 valen ~0.001. Esos puestos casi no tienen costo.
# Que hace: en las listas debiles conserva los puestos 1..WF_KEEP y re-ordena el resto con candidatos de TODO lo que el stack
# considero (listas actuales, snapshots, e004_candidate_inputs.json, analogos), puntuados por nuestro MLP espectro->huella
# Morgan (entrenado solo con train.parquet). Nunca toca el rank 1 ni las listas no debiles.
# Seguridad: cualquier error, falta de tiempo o falta del modelo -> submission.csv queda exactamente igual.
# Configuracion: si la celda visible ya definio alguna variable (p. ej. WF_KEEP = 1), se respeta.
for _k, _v in dict(WF_ON=True,
                   WF_KEEP=3,          # puestos del stack que se conservan tal cual (incluye el rank 1)
                   WF_GROUP='weak',    # 'weak' = grupo debil del stack | 'nolib' = toda lista sin libreria >= WF_LIB_TAU
                   WF_LIB_TAU=0.825,   # umbral de libreria para WF_GROUP='nolib'
                   WF_MODE='mlp',      # 'mlp' = orden por nuestro modelo | 'fuse' = promedio de posiciones stack + modelo
                   WF_MAX_CANDS=400,   # candidatos maximos por molecula a puntuar
                   WF_PPM=15.0,        # tolerancia de masa para candidatos NUEVOS
                   WF_DEADLINE_H=8.90, # no empezar ni continuar pasada esta hora de sesion
                   WF_MIN_LEFT_S=240,
                   WF_PUBCHEM=False,   # anadir los mejores candidatos de la ventana COMPLETA de PubChem (+-10 ppm) segun el MLP
                   WF_PC_TOP=40,       # candidatos de PubChem que entran a competir por molecula
                   WF_PC_PPM=10.0,
                   WF_PC_DEADLINE_H=8.75,  # no abrir ventanas de PubChem pasada esta hora de sesion
                   WF_PC_DIR='').items():  # carpeta con blocks.bin/index.npz (vacio = buscar en /kaggle/input)
    globals().setdefault(_k, _v)


def _weakfill(work='/kaggle/working'):
    import glob, json, os, time
    import numpy as np
    import pandas as pd
    t0 = time.time()
    nb_t0 = globals().get('NB_T0', t0)
    deadline = nb_t0 + WF_DEADLINE_H * 3600
    if deadline - time.time() < WF_MIN_LEFT_S:
        print(f'[weakfill] skipped: only {deadline - time.time():.0f}s left before the deadline', flush=True)
        return
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    comp = str(globals().get('COMP', '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'))

    # --- 1. grupo debil (funcion de la celda STRAT del stack; si no existe, no se hace nada) ---
    wg = globals().get('_weak_group')
    if wg is None:
        print('[weakfill] skipped: _weak_group not defined', flush=True)
        return
    weak = set(map(str, wg(work)))
    if WF_GROUP == 'nolib':  # todas las listas sin coincidencia de libreria (incluye modo negativo)
        try:
            ev = pd.read_parquet(os.path.join(work, 'frozen_candidate_evidence.parquet'), columns=['molecule_id', 'library_max'])
            lm = ev.groupby(ev.molecule_id.astype(str)).library_max.max().to_dict()
            weak = weak | {str(m) for m in sub.molecule_id.astype(str) if not lm.get(str(m), 0.0) >= WF_LIB_TAU}
        except Exception:
            print('[weakfill] nolib group unavailable: using the weak group', flush=True)
    ids = [str(m) for m in sub.molecule_id]
    todo = [m for m in ids if m in weak]
    dry = not globals().get('IS_RERUN', True)
    if dry:  # commit (12 moleculas visibles): ensayo en seco sobre las listas completas para probar todo el camino; no escribe nada
        todo = [m for m, x in zip(ids, sub.smiles) if len(x.split(';')) > WF_KEEP]
    if not todo:
        print('[weakfill] no weak molecules: submission.csv kept', flush=True)
        return

    # --- 2. modelo espectro -> huella (dataset propio adjunto; si falta, salir) ---
    paths = sorted(glob.glob('/kaggle/input/**/fpmodel.pt', recursive=True)) + sorted(glob.glob(os.environ.get('WF_MODEL', '') or '/nonexistent'))
    if not paths:
        print('[weakfill] skipped: fpmodel.pt not found in inputs', flush=True)
        return
    import torch
    import torch.nn as nn
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    BIN, NF, NB = 0.1, 12000, 2048
    ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
               '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
    NS = 1 + 2 + len(ADDUCTS) + 1 + 1
    DIM = 2 * NF + NS
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(paths[0], map_location='cpu')
    h = ck.get('cfg', {}).get('h', 2048)
    model = nn.Sequential(nn.Linear(DIM, h), nn.ReLU(), nn.Dropout(0.0), nn.Linear(h, h), nn.ReLU(),
                          nn.Dropout(0.0), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.0), nn.Linear(h, NB))
    model.load_state_dict({k: v.float() for k, v in ck['state'].items()})
    model = model.to(dev).eval()

    # --- 3. espectros de las moleculas debiles -> probabilidad de bits por molecula (promedio de espectros) ---
    PROTON = 1.00782503207 - 0.00054857990946
    DELTA = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.9897692809 - 0.00054857990946,
             '[M+K]+': 38.96370668 - 0.00054857990946, '[M+NH4]+': 14.0030740048 + 4 * 1.00782503207 - 0.00054857990946,
             '[M-H2O+H]+': PROTON - 18.0105646863, '[M-2H2O+H]+': PROTON - 2 * 18.0105646863,
             '[M-H2O-H]-': -PROTON - 18.0105646863, '[M+CH2O2-H]-': 46.0054793036 - PROTON,
             '[M+Cl]-': 34.96885268 + 0.00054857990946}
    te = pd.read_parquet(os.path.join(comp, 'test.parquet'))
    te = te[te.molecule_id.astype(str).isin(set(todo))].reset_index(drop=True)
    probs, nmass = {}, {}
    with torch.no_grad():
        for mid, g in te.groupby(te.molecule_id.astype(str)):
            X = torch.zeros(len(g), DIM)
            masses = []
            for i, r in enumerate(g.itertuples(index=False)):
                mz = np.asarray(r.ms2_mzs, dtype=np.float64); it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
                pre = float(r.precursor_mz)
                keep = (mz <= pre + 2) & (it >= 0.005); mz, it = mz[keep], it[keep]
                if len(mz) > 100:
                    idx = np.sort(np.argsort(-it)[:100]); mz, it = mz[idx], it[idx]
                if len(mz):
                    it = np.sqrt(it / it.max())
                    fb = np.clip(np.round(mz / BIN), 0, NF - 1).astype(np.int64)
                    lb = (np.clip(np.round((pre - mz) / BIN), 0, NF - 1) + NF).astype(np.int64)
                    X[i].index_add_(0, torch.from_numpy(fb), torch.from_numpy(it.astype(np.float32)))
                    X[i].index_add_(0, torch.from_numpy(lb), torch.from_numpy(it.astype(np.float32)))
                ce = r.collision_energy_ev
                ce = float(np.mean(ce)) if ce is not None and len(ce) else float('nan')
                s = X[i, 2 * NF:]
                s[0] = pre / 1000.0
                s[1] = 0.0 if np.isnan(ce) else ce / 100.0
                s[2] = float(np.isnan(ce))
                ad = str(r.adduct)
                if ad in ADDUCTS:
                    s[3 + ADDUCTS.index(ad)] = 1.0
                else:
                    s[3 + len(ADDUCTS)] = 1.0
                s[-1] = float(str(r.ionization_mode) == 'positive')
                d = DELTA.get(ad, DELTA['[M-H]-'] if str(r.ionization_mode) == 'negative' else DELTA['[M+H]+'])
                masses.append(pre - d)
            p = torch.sigmoid(model(X.to(dev))).float().cpu().numpy().mean(0)
            probs[mid] = p; nmass[mid] = masses

    # --- 4. candidatos de todo lo que el stack considero ---
    def lists_from_csv(p):
        try:
            d = pd.read_csv(p, dtype=str, keep_default_na=False)
            return {str(a): [x for x in b.split(';') if x] for a, b in zip(d.iloc[:, 0], d.iloc[:, 1])}
        except Exception:
            return {}
    snaps = sorted(set(glob.glob(os.path.join(work, 'submission*.csv')) + glob.glob(os.path.join(work, 'variants', '*.csv'))))
    snaps = [p for p in snaps if os.path.abspath(p) != os.path.abspath(sub_path)]
    snap_lists = [lists_from_csv(p) for p in snaps]
    e004 = {}
    for p in glob.glob(os.path.join(work, '**', 'e004_candidate_inputs.json'), recursive=True)[:1]:
        try:
            e004 = json.loads(open(p, encoding='utf-8').read())
        except Exception:
            e004 = {}
    analog = {}
    try:
        analog = json.loads(open(os.path.join(work, 'analog_cands.json'), encoding='utf-8').read())
    except Exception:
        pass

    def deep_lists(mid):
        out = [sl.get(mid, []) for sl in snap_lists]
        eng = (e004.get('engine2', {}) or {}).get(mid) or {}
        pc = (e004.get('pubchem', {}) or {}).get(mid) or {}
        out += [list((e004.get('fusion_overflow', {}) or {}).get(mid) or []), list(eng.get('smiles') or []),
                list((e004.get('base_tail', {}) or {}).get(mid) or []), list(pc.get('pc') or []),
                list((e004.get('prefusion', {}) or {}).get(mid) or [])]
        out.append(list(((analog.get(mid) or {}).get('smiles') or {}).values()))
        return out

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NB)
    pc = None
    if WF_PUBCHEM:
        try:
            import zlib, sys as _sys, multiprocessing as _mp
            from pathlib import Path as _P
            blk = [WF_PC_DIR + '/blocks.bin'] if WF_PC_DIR else sorted(glob.glob('/kaggle/input/**/blocks.bin', recursive=True))
            assert blk and os.path.exists(blk[0]), 'PubChem pool (blocks.bin) not found'
            folder = os.path.dirname(blk[0])
            z = np.load(os.path.join(folder, 'index.npz'))
            pc = dict(first=z['first'], last=z['last'], off=z['off'], ln=z['ln'], f=open(blk[0], 'rb'))
            wdir = os.path.join(work, '_wf_pc'); os.makedirs(wdir, exist_ok=True)
            open(os.path.join(wdir, '_wf_pcworker.py'), 'w').write(
                "import numpy as np\n"
                "def work(smis):\n"
                "    from rdkit import Chem, RDLogger\n"
                "    from rdkit.Chem import rdFingerprintGenerator\n"
                "    RDLogger.DisableLog('rdApp.*')\n"
                "    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)\n"
                "    out = []\n"
                "    for s in smis:\n"
                "        m = Chem.MolFromSmiles(s)\n"
                "        if m is None:\n"
                "            out.append(None); continue\n"
                "        try:\n"
                "            out.append((Chem.MolToInchiKey(m)[:14], np.array(gen.GetFingerprint(m).GetOnBits(), dtype=np.int16)))\n"
                "        except Exception:\n"
                "            out.append(None)\n"
                "    return out\n")
            if wdir not in _sys.path: _sys.path.insert(0, wdir)
            import _wf_pcworker
            try:
                pc['pool'] = _mp.get_context('fork').Pool(max(1, os.cpu_count() or 1))
            except ValueError:  # Windows (sin fork): en el mismo proceso, solo para pruebas locales
                pc['pool'] = type('_P', (), {'map': staticmethod(lambda f, xs: [f(x) for x in xs]), 'close': staticmethod(lambda: None)})()
            pc['work'] = _wf_pcworker.work
            audit_pc = dict(pc_windows=0, pc_added=0, pc_seconds=0.0)
        except Exception as exc:
            print('[weakfill] PubChem window unavailable:', repr(exc), flush=True)
            pc = None

    def pc_window(nm):  # [(smiles)] de PubChem con |masa - nm| <= WF_PC_PPM
        lo, hi = nm * (1 - WF_PC_PPM * 1e-6), nm * (1 + WF_PC_PPM * 1e-6)
        a = int(np.searchsorted(pc['last'], lo, side='left')); b = int(np.searchsorted(pc['first'], hi, side='right'))
        out = []
        for i in range(a, b):
            pc['f'].seek(int(pc['off'][i])); raw = zlib.decompress(pc['f'].read(int(pc['ln'][i]))).decode()
            for line in raw.split('\n'):
                f = line.split('\t', 2)
                m, smi = (f[0], f[2]) if len(f) == 3 else (f[0], f[-1])
                if lo <= float(m) <= hi: out.append(smi)
        return out
    cache = {}

    def info(s):  # (inchikey14, bits, exact mass) o None
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            if m is None:
                cache[s] = None
            else:
                try:
                    cache[s] = (Chem.MolToInchiKey(m)[:14], np.array(gen.GetFingerprint(m).GetOnBits(), dtype=np.int64), ExactMolWt(m))
                except Exception:
                    cache[s] = None
        return cache[s]

    # --- 5. re-orden de los puestos WF_KEEP+1..25 ---
    cur = dict(zip(ids, sub.smiles))
    new_lists, audit = {}, dict(keep=WF_KEEP, group=WF_GROUP, mode=WF_MODE, weak=len(todo), changed=0, new_entries=0, kept_entries=0, timeout=False, errors=0)
    for mid in todo:
        if time.time() > deadline:
            audit['timeout'] = True
            break
        try:
            lst = [x for x in cur[mid].split(';') if x]
            p = probs.get(mid)
            if p is None or len(lst) <= WF_KEEP:
                continue
            head = lst[:WF_KEEP]
            seen_k = set()
            for s in head:
                v = info(s); seen_k.add(v[0] if v else s)
            pn = float(np.linalg.norm(p)) or 1.0
            cands, order = {}, 0
            pools = [lst[WF_KEEP:]] + deep_lists(mid)
            depth = max(len(x) for x in pools)
            for r in range(depth):          # round-robin por fuente: ninguna fuente acapara el cupo
                for src_i, src in enumerate(pools):
                    if r >= len(src) or len(cands) >= WF_MAX_CANDS:
                        continue
                    s = str(src[r]).strip()
                    if not s or s in cands:
                        continue
                    v = info(s)
                    if v is None or v[0] in seen_k:
                        continue
                    was_listed = s in lst
                    if not was_listed and not any(abs(v[2] - m) / m * 1e6 <= WF_PPM for m in nmass[mid]):
                        continue
                    seen_k.add(v[0])
                    f = float(p[v[1]].sum() / (pn * np.sqrt(max(len(v[1]), 1))))
                    cands[s] = (f, was_listed, order); order += 1
            if pc is not None and time.time() < nb_t0 + WF_PC_DEADLINE_H * 3600:
                t1 = time.time()
                smis = [x for x in pc_window(float(np.median(nmass[mid]))) if x not in cands]
                chunks = [smis[i:i + 500] for i in range(0, len(smis), 500)]
                res = [r for part in pc['pool'].map(pc['work'], chunks) for r in part]
                sc, seen_pc = [], set()
                for smi, r in zip(smis, res):
                    if r is None or r[0] in seen_k or r[0] in seen_pc:
                        continue
                    seen_pc.add(r[0])
                    sc.append((float(p[r[1].astype(np.int64)].sum() / (pn * np.sqrt(max(len(r[1]), 1)))), smi, r[0]))
                sc.sort(key=lambda t: -t[0])
                for f, smi, k in sc[:WF_PC_TOP]:
                    seen_k.add(k); cands[smi] = (f, False, 100000 + order); order += 1
                audit_pc['pc_windows'] += 1; audit_pc['pc_added'] += min(len(sc), WF_PC_TOP)
                audit_pc['pc_seconds'] += time.time() - t1
            ranked = sorted(cands.items(), key=lambda kv: (-kv[1][0], kv[1][2]))
            if WF_MODE == 'fuse':  # promedio de la posicion en el orden del stack (lista y luego fuentes) y en nuestro orden
                pm = {s: i for i, (s, _) in enumerate(ranked)}
                ranked = sorted(cands.items(), key=lambda kv: (kv[1][2] + pm[kv[0]], kv[1][2]))
            tail = [s for s, _ in ranked[:25 - WF_KEEP]]
            out = head + tail
            if len(out) < len(lst):          # nunca acortar una lista
                continue
            new_lists[mid] = out
            audit['new_entries'] += sum(1 for s in tail if not cands[s][1])
            audit['kept_entries'] += sum(1 for s in tail if cands[s][1])
        except Exception:
            audit['errors'] += 1

    if pc is not None:
        pc['pool'].close(); audit.update({k: round(v, 1) if isinstance(v, float) else v for k, v in audit_pc.items()})
    if dry:
        audit['would_change'] = sum(1 for m, l in new_lists.items() if ';'.join(l) != cur[m])
        audit['seconds'] = round(time.time() - t0, 1)
        print('[weakfill] dry-run on the visible lists (commit only, nothing written):', json.dumps(audit), flush=True)
        return
    vals = []
    for m, x in zip(ids, sub.smiles):
        y = ';'.join(new_lists[m]) if m in new_lists else x
        vals.append(y); audit['changed'] += y != x
    res = sub.assign(smiles=vals)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 and all(v.split(';')) for v in res.smiles)
    assert all(a.split(';')[:WF_KEEP] == b.split(';')[:WF_KEEP] for a, b in zip(res.smiles, sub.smiles)), 'protected ranks moved'
    sub.to_csv(os.path.join(work, 'submission_pre_weakfill.csv'), index=False)
    res.to_csv(sub_path + '.wf_tmp', index=False); os.replace(sub_path + '.wf_tmp', sub_path)
    audit['seconds'] = round(time.time() - t0, 1)
    json.dump(audit, open(os.path.join(work, 'weakfill_audit.json'), 'w'), indent=1)
    print('[weakfill] applied:', json.dumps(audit), flush=True)


if WF_ON:
    try:
        _weakfill()
    except Exception:
        import traceback
        traceback.print_exc()
        print('[weakfill] failed: submission.csv kept', flush=True)
