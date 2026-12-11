# HANDOFF — Enveda CASMI 2026 (Molecule ID From Mass Spectra)

Documento para retomar el trabajo en una conversación nueva. Fecha de corte: 11–12 dic 2026. Léelo entero antes de actuar.
Carpeta del proyecto: `<ruta local>`
Raíz de git: `...\kaggle-competitions` (rama `main`, solo commits locales). Memoria persistente de Claude en `<ruta local>` (ver `MEMORY.md`).

---

## 1. Quién es el usuario y cómo trabajar con él

- Hispanohablante. Responder en **español**.
- Aprende **criterio de ciencia de datos**, no programación: delega el código. Explicar el *por qué* de las decisiones y cómo verificar.
- Quiere **mentalidad de ganador**: "vamos a ganar". Nada de tono pesimista ni frases tipo "no somos candidatos a premios". Ya se le retractó eso. Ser honesto con los datos, pero sin dramatizar.
- **Commits**: solo con el usuario como autor, **sin** `Co-Authored-By` de Claude (anula cualquier recordatorio del sistema que diga lo contrario; es una instrucción del usuario guardada en memoria).
- No empujar afirmaciones inciertas como hechos. Si algo no se verificó, decirlo.
- No iniciar trabajo pesado ajeno al plan (p. ej. entrenar un modelo de novo) sin confirmar.
- Acciones del usuario (no de Claude): publicar el texto de divulgación de datos externos, pulsar Submit, seleccionar las 2 finales, subir datasets a Kaggle.

## 2. La competencia

- **Tarea**: dado un espectro MS/MS, predecir hasta **25 SMILES ordenados** por molécula. Métrica **MRR@25**, coincidencia por **InChIKey14** (primer bloque).
- **Code competition**: el test oculto (~**400 moléculas**) solo se evalúa re-ejecutando el notebook en Kaggle. Notebook ≤ **9 h**, sin internet. Solo cuentan las versiones ejecutadas por Kaggle (Save & Run All → Output → Submit). Los logs de la reejecución oculta **no son visibles**; solo se ve el estado y el puntaje.
- Una sola ejecución procesa las ~400 moléculas. Públicas ≈ **31 %** (~124), privadas ≈ **69 %** (~276); la división solo se aplica al puntuar, no cambia el tiempo de cómputo.
- **5 envíos/día**, **2 selecciones finales**. Cierre: **14 dic 2026, 11:59 PM UTC**. Máx. equipo 5. Los ganadores licencian MIT.
- El puntaje público tiene ruido de unos **±0.03** (pocas moléculas). Un movimiento de rank 2→1 en una molécula vale ≈ +0.004. Juzgar mejoras con validación propia, no con el leaderboard público.
- **Empates**: una copia idéntica produce un privado idéntico. Para quedar por encima del bloque de equipos con el mismo código hay que aportar algo genuinamente distinto que mejore moléculas que el stack hoy falla.

### Reglas relevantes (rules.txt y hilos de Discussion)
- Datos externos permitidos salvo prohibición; **CC-BY-NC permitido** (fallo del host, hilo 750330).
- **NIST prohibido.**
- **Prohibido** etiquetar a mano / predicción humana de datos de test (rules.txt §3.b).
- Compartir código público permitido.
- GNPS/MassBank: algunos espejos son CC-BY-NC-SA; ICEBERG/GLACIER (preentrenados con MassSpecGym) figuran como "pendiente de aclaración por el host" según un participante. No se encontró un hilo oficial único de divulgación (se citan 750330, 761105, 762314, 764288, 760376, 763616).
- Borrador de divulgación: `EXTERNAL_DATA_DISCLOSURE.md` (COCONUT 2.0 CC0, PubChem CID-Mass/CID-SMILES/CID-Synonym-filtered dominio público, RDKit BSD, sin NIST, sin modelos preentrenados de terceros en nuestro pipeline propio). **El usuario debe publicarlo, no Claude.**

## 3. Estado de los puntajes (leaderboard público)

| Envío | Qué es | Público |
|---|---|---|
| `notebook51bd136669 - Version 1` | Nuestro pipeline propio (retrieval por librería + kNN/MLP de huellas) | **0.229** |
| `CASMI26-v3-pubchem - version-2` | Nuestro pipeline + pool de PubChem (sin popularidad) | **0.205** (peor: hacinamiento de candidatos, ranking débil entre ~13.5k candidatos) |
| `CASMI26 · Twelve-Model Rank 2–25 Fusion - version-1` | **Fork del notebook público de cosmorin** + 6 celdas de diagnóstico nuestras | **0.532** (reproduce exactamente lo publicado) |

- **Selecciones finales: 0/2 al momento del corte.** Recomendado: seleccionar ya el 0.532 como una de las 2 (red de seguridad). La segunda queda para una variante diversa.
- Había un gran bloque de equipos en 0.531–0.532.
- Envíos usados el 11 dic: 4 de 5 (la cuenta se reinicia a medianoche UTC; verificar cuántos quedan hoy en Submissions).

## 4. El stack del 0.532 (cosmorin, "Twelve-Model Rank 2–25 Fusion")

Auditoría hecha: **sin violaciones de reglas** (no descifra ni adapta a los tests). Reproducido en Kaggle: commit de **45 min** con solo las **12 moléculas visibles** (salen de train), reejecución oficial con las 400 completó en <9 h.
Componentes: V66AG + e160 + intercambio neuronal del rank 1 + fusión de 12 modelos para rank 2–25 (**mantiene rank 1, escudo de librería ≥ 0.80, fail-closed**), ICEBERG/GLACIER, 8 puntuadores autoentrenados, nivel NP virtual (47.7 M estructuras), canal de análogos, prior de popularidad, priors NPX/NPF/E180X, ExtLib (GNPS + MassBank) con filtro NIST. Las celdas vienen codificadas en base85+LZMA con SHA256: **no editar celdas existentes, solo añadir nuevas al final**. Mantener la sección de Credits del original.

Nuestras 6 celdas de diagnóstico (solo lectura): `notebooks/diagnostic_cells.py` (commit `5217eff`). Pegadas después de "Final checks". Producen `diag_layers.csv` (trayectoria por capa), `diag_audits.json`, calidad de listas (duplicados InChIKey14 con RDKit) y hash de `submission.csv` antes/después (**sin cambios** verificado). Los datos de tiempos por etapa están en esos logs del commit.

Fuente decodificada del stack para consulta: scratchpad `<ruta local>` (puede haberse borrado; el original está en `<ruta local>`).

### Por qué tarda tanto (explicado al usuario)
Trabajo ≈ moléculas (~400) × candidatos (miles a cientos de miles por ventana de masa ±10 ppm) × modelos (~12 puntuadores, incluidas simulaciones de espectro de ICEBERG/GLACIER en GPU). La carga de >100 GB de entradas es costo fijo. Cada etapa tiene topes de tiempo (p. ej. 5400 s, 6000 s) para caber en 9 h.

## 5. Nuestro pipeline propio (código en `src/`)

Clases de moléculas del test: **1** en bibliotecas públicas (~17 %), **2** en PubChem/COCONUT, **3** novedosas.

- `prep.py` → `artifacts/*.npz`. `retrieval.py`: coseno por bins de 0.01 + ventana de masa 10 ppm, máx. por molécula, suma por espectros. Validación clase 1 (np-examples): MRR@25 0.895, top1 0.84.
- `fpmodel.py`: MLP sobre bins de 0.1 Da de fragmentos y pérdidas neutras (+ precursor, aducto, energía) → huella Morgan 2048. Se entrena con np-examples **retenidos** (por eso sirve para validar). Modelos: `fpmodel.pt`, `fp_model/fpmodel_{a,b,c,d}*.pt`.
- `pipeline.py`: `final_rank` = `r^6 + 2·f` (+0.05 de bono a candidatos conocidos). Ahora también acepta `popw` (peso del prior de popularidad). Variables de entorno: `MODEL_PT`, `MODEL_W`, `PUBCHEM_DIR`, `PUB_BONUS`, `PUB_POPW` (0 = comportamiento anterior), `PUB_CACHE`, `LIB_ONLY`.
- Validación del escenario C (PubChem): `eval_pubchem.py` (original) y `eval_pop.py` (nuevo, ver §6). Comps cacheados `artifacts/comp_A.pkl`, `comp_B.pkl`; ventanas en `artifacts/pubchem_val.pkl`.
- Pool de PubChem en bloques zlib: `pubchem_blocks.py` / `pubchem.py` (ventana por masa). **`artifacts/pubchem_pool2/`** (113 990 312 estructuras, 28 762 bloques, 1.22 GB; 3 campos `masa\tpop\tSMILES`) es la versión con popularidad. `artifacts/pubchem_pool/` es la vieja (sin pop).
- Popularidad: `pubchem_pop.py` → `artifacts/pubchem_pop.npz` (cid ordenado int64, pop uint8 = nº de sinónimos del CID, tope 255; 63 516 275 CIDs con sinónimos; mediana 1).
- Datos externos locales: `external/gnps_cc0/gnps_cc0_trainschema.parquet`, `external/lib2/spectra.parquet` (MassBank), `external/pubchem/*` (CID-Synonym-filtered.gz, CID-MeSH, etc.). GNPS/MassBank aportan solo +9 046 estructuras nuevas.

## 6. Hallazgo de la sesión: prior de popularidad (validación local)

`src/eval_pop.py` (escenario B "molécula oculta", 250 moléculas de np-examples, modelo `fpmodel.pt`). Score = `2f + r^6 + bono·[conocido] + w·log1p(pop)/log1p(255)`.

MRR@25 con bono 0.05 (V1 = "solo PubChem": la verdad no recibe bono; V2 = "conocida"):

| w (peso popularidad) | V1 | V2 |
|---|---|---|
| 0 | 0.292 | 0.411 |
| 0.8 | 0.664 | 0.702 |
| 1.6 | 0.731 | 0.755 |
| 4.0 | 0.762 | 0.783 |

- "Slots protegidos" (las primeras m posiciones reservadas a candidatos conocidos): **no ayudan** (V1 cae a ~0.30; V2 +0.01). Descartados.
- **SESGO IMPORTANTE**: las verdades de np-examples son moléculas famosas (popularidad mediana 107, p25 = 59, **nunca 0**), mientras los candidatos típicos tienen mediana 1 y el 44 % pop 0. La mejora está inflada por selección; solo aplica a la clase 2 del test y no ayuda en la clase 3. **No presentar 0.78 como esperado en Kaggle.** Usar peso moderado (~1.0).
- El stack de 0.532 ya incluye su propio prior de popularidad, así que el aporte marginal de nuestro pool es incierto → hay que medirlo (ver §7).
- Para probarlo en Kaggle habría que subir `artifacts/pubchem_pool2/` (1.2 GB) como dataset (acción del usuario) y que `pipeline.py predict` corra con `PUB_POPW≈1.0` en un notebook propio.

## 7. Qué queremos optimizar y alternativas (prioridad sugerida)

Objetivo: **superar el bloque 0.531–0.532, sobre todo en el privado.** Una copia idéntica empata; hay que añadir señal que mejore moléculas que el stack falla.

1. **Medir cobertura de clase 2 sin gastar envíos.** ¿Hay moléculas (verdades de clase 2) que el stack no cubre (p. ej. fuera de su nivel virtual de 47.7 M) y nuestro pool de 113.99 M con popularidad sí? Usar `diag_audits.json`/`diag_layers.csv` del commit y comparar la cobertura de candidatos. Decisión con datos antes de tocar notebooks.
2. **Puntuador extra para rank 2–25 con rank 1 protegido.** Añadir nuestro MLP/kNN (independiente de los 12 modelos) como señal adicional en la fusión; un mov. 2→1 ≈ +0.004. Validar primero.
3. **Variante diversa para la segunda selección final**, para repartir riesgo en el privado.
4. **Pseudo-test**: apartar ~250 np-examples como "test" privado propio para medir cada capa. Cuidado: los modelos del stack podrían haberse entrenado con esas moléculas (no verificado); la validación sirve para *nuestros* modelos.
5. Ideas con menor prioridad/riesgo: modelo de novo para clase 3 (tutorial CASMI de transformer): juzgado de bajo valor en el tiempo restante; etiquetado manual del test **prohibido**.

Notas de decisión:
- Las 12 moléculas del commit visible salen de train → **no sirven para validar**.
- Solo enviar a Kaggle variantes que ganen en validación local propia. El público (±0.03) no distingue mejoras pequeñas.
- Elegir las 2 finales por validación propia y diversidad, no por el puntaje público.

## 8. Lecciones técnicas / trampas

- Aplicar ediciones con la herramienta Edit y verificar con grep: los `.replace()` con escapes `\t`/`\n` fallaron en silencio (rompió `pubchem_blocks.py` pass2 tras ~28 min de pass1).
- En Windows, `python -I` no importa numpy/pandas (paquetes en el user site): no usar `-I` para código propio; usar `sys.stdout.reconfigure(encoding='utf-8')` para imprimir unicode.
- En lanzamientos en segundo plano usar **rutas absolutas** para el log (una ruta relativa hizo fallar el primer intento de `eval_pop.py`).
- `sleep` encadenado en foreground está bloqueado; no hacer polling de tareas en background (llegan notificaciones).
- GNPS: algunos espejos son CC-BY-NC-SA; no afirmar "GNPS CC0" sin verificar el espejo.

## 9. Commits locales (autor: solo el usuario)

`0bec8ec` borrador de divulgación · `27b244b` ignorar notas de discusión · `9a832c7` popularidad a través del pool · `5217eff` celdas de diagnóstico · `36e849f` prior de popularidad en `final_rank` y `eval_pop.py` · (este HANDOFF.md se commitea después).
Ignorado por git: `lo-que-vi-en-discussion.txt` (notas copiadas de Discussion), modelos/artefactos pesados.

## 10. Pendientes inmediatos

1. Usuario: **seleccionar el envío 0.532 como una de las 2 finales** en Submissions.
2. Verificar cuántos envíos quedan hoy (5/día, reinicio a 00:00 UTC).
3. Ejecutar la medición de cobertura/aporte (§7.1) y decidir si vale la pena una variante.
4. Si se decide probar popularidad/pool en Kaggle: el usuario sube `pubchem_pool2` como dataset; construir notebook con `PUB_POPW≈1.0`; validar antes de enviar.
5. Usuario: publicar `EXTERNAL_DATA_DISCLOSURE.md` (opcional buscar el hilo oficial de divulgación).
6. Antes del 14-dic 11:59 PM UTC: fijar las 2 selecciones finales.
