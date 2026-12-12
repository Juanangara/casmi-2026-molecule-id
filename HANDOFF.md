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

---

## 11. Pregunta del usuario: ¿por qué no seguir subiendo desde NUESTRO notebook (0.229) en vez del fork de 0.532?

Contexto: según el usuario, nuestro propio camino pasó de **0.141 a 0.229** (el detalle de esa mejora no está en este documento; mirar la tabla de métodos de `README.md` y el historial de git). La pregunta legítima es si se puede seguir mejorando ese notebook propio, o con otra vía distinta, en lugar de depender del fork.

**Respuesta corta: sí se puede, y conviene hacer una parte de ese camino. Pero no alcanza por sí solo para llegar a ~0.53 en 2–3 días.** Por eso el plan es **híbrido**: usar el fork como base y meter en él lo que nuestro camino propio demuestre que funciona.

### Dónde está la brecha (estimación aproximada, no medida)
- Clase 1 (en bibliotecas) ≈ 17 % del test. Nuestro retrieval rinde ≈ 0.895 MRR ahí (validación np-examples) → aporta ≈ 0.15 al total.
- Nuestro 0.229 implica ≈ 0.08–0.09 de MRR en el 83 % restante (clases 2 y 3).
- El 0.532 del stack, si también rinde ≈ 0.9 en clase 1, implica ≈ 0.45 en el 83 % restante.
- Conclusión: **la brecha entera (0.229 → 0.532) está en las clases 2 y 3**, es decir, en elegir bien entre miles de candidatos de PubChem/COCONUT y en generar candidatos. En clase 1 ya estamos al nivel.
- Supuestos frágiles: la proporción 17 % viene del análisis del test; el stack podría rendir distinto en clase 1.

### Por qué el notebook propio se queda corto hoy
- Rerank por huella (MLP/kNN) + coseno de librería, con pesos fijados a mano (`r^6 + 2f`). Hace falta algo más fino para discriminar entre miles de candidatos de la misma masa.
- Con PubChem **sin** popularidad el puntaje bajó (0.205): los candidatos nuevos desplazaron respuestas buenas de COCONUT/train y el ranking no distinguía.
- El stack público añade lo que a nosotros nos falta: simuladores neuronales de espectro por candidato (ICEBERG/GLACIER), 8 puntuadores autoentrenados, nivel virtual de 47.7 M estructuras, canal de análogos, priors de popularidad. Replicar todo eso desde cero en 2–3 días con ~15–20 h de GPU es poco realista.

### Qué SÍ podemos hacer desde nuestro notebook propio (y es barato)

**Experimento controlado recomendado (1 envío, ~35 min de CPU, sin GPU):**
Re-ejecutar nuestro pipeline con el pool nuevo y popularidad: `PUBCHEM_DIR=pubchem_pool2`, `PUB_POPW≈1.0`, `PUB_BONUS=0.05`.
- Se compara **solo contra el 0.205** (mismo pipeline sin popularidad). La diferencia aísla el efecto real de la popularidad **en el test verdadero**.
- Resuelve la duda clave: la validación local (0.36 → 0.70) está inflada por selección (verdades famosas, pop mediana 107). El test real dirá cuánto de eso transfiere.
- Requiere que el usuario suba `artifacts/pubchem_pool2` (1.2 GB) como dataset de Kaggle (ya se hizo algo equivalente con el pool anterior). El notebook previo de PubChem tardó ≈ 32 min.
- Interpretación: si 0.205 → ≥ 0.30, la popularidad es una señal fuerte y vale la pena llevarla al stack; si se queda ≈ 0.2, el aporte real es pequeño y no gastamos más tiempo ahí.

**Otras mejoras del camino propio (por orden de valor esperado):**
1. Ensamblar los 4 modelos `fp_model/fpmodel_{a,b,c,d}*.pt` (hoy se usa uno) y ajustar `MODEL_W`.
2. **Learning-to-rank** en vez de pesos a mano: entrenar un ranker pequeño (regresión logística / árboles) sobre rasgos por candidato (coseno de librería, similitud de huella, popularidad, error de masa, origen del candidato: train/COCONUT/PubChem). Ojo: entrenarlo con np-examples hereda el sesgo de popularidad; usar regularización y no confiar en el nivel absoluto.
3. Calibrar el bono de lo conocido excluyendo las sintéticas `enveda-180` (hoy el bono las trata como conocidas).
4. Más cobertura de candidatos (COCONUT completo + PubChem filtrado) con control de hacinamiento.

### Cómo se conectan los dos caminos (plan híbrido)
1. Lanzar el experimento controlado (arriba). Cuesta 1 envío y da información real.
2. En paralelo, medir cobertura de clase 2 del stack con `diag_audits.json` (§7.1).
3. Lo que gane en cualquiera de los dos se inyecta en el fork como **celdas añadidas al final**, con el rank 1 protegido, sin editar celdas existentes.
4. **Nunca** dejar nuestro notebook propio como selección final salvo que supere al fork en una medición real: hoy 0.229 frente a 0.532.
5. Límites de tiempo: cierre 14-dic 11:59 PM UTC; ≈ 15–20 h de GPU de Kaggle disponibles según el usuario; 5 envíos/día.

---

## 12. Resultados de las validaciones del 11/12-dic y plan listo para mañana

### Validaciones hechas (np-examples ocultas, escenario B, `src/eval_pop.py`)
- **Ensamble de los 4 modelos `fp_model/*` frente al modelo único `fpmodel.pt`**: sin mejora (con bono 0.05, V1: w=0.8 0.668 vs 0.664; w=1.6 0.729 vs 0.731; w=2.4 0.742 vs 0.743). Con la popularidad dominando el ranking, afinar el modelo de huellas pesa poco. **Descartado.** Logs: `artifacts/eval_pop_ens4.log`.
- **Bono "estricto"** (`KNOWN_MODE=strict`: solo COCONUT y librerías distintas de `enveda-180`; 543 059 de 723 712 conocidos): con popularidad, el bono a lo conocido **perjudica** si la verdad no es conocida (V1, w=1.0: bono 0 → 0.707, bono 0.05 → 0.682, bono 0.2 → 0.566) y casi no ayuda si lo es (V2: 0.707 → 0.715 → 0.733). Conclusión: con popularidad activa, un bono pequeño o cero es lo robusto. El modo estricto **no está implementado en `pipeline.py`** (solo en `eval_pop.py`); no vale la pena por ahora. Log: `artifacts/eval_pop_strict.log`.
- Recordatorio del sesgo: estas cifras están infladas porque las verdades de np-examples son famosas (§6).

### Notebook listo para el experimento controlado de mañana
- `notebooks/casmi_submission.ipynb` ya regenerado con `BUILD_POPW=1.0` (`python notebooks/build_notebook.py` con esa variable de entorno). Incrusta `src/*.py` actuales (incluido `pipeline.py` con `popw`), usa `PUB_BONUS=0.05` (**igual que el 0.205**, para que la única diferencia sea la popularidad) y `PUB_POPW=1.0`.
- Entradas que necesita en Kaggle: la competencia; dataset COCONUT (`coconut*.csv`); dataset con `fps.npz`; dataset de modelos `fpmodel*.pt` (todos los que haya ahí se promedian); wheels de rdkit; y **el pool nuevo**: subir la carpeta `artifacts/pubchem_pool2/` (`blocks.bin` + `index.npz`, 1.22 GB) como dataset nuevo. **Quitar el dataset del pool viejo** de las entradas: el notebook busca `blocks.bin` con glob y tomaría el primero que encuentre.
- Solo CPU (no hace falta GPU); la versión anterior tardó ~32 min.
- Lectura del resultado: comparar con **0.205** (mismo pipeline sin popularidad). ≥ 0.30 → la popularidad transfiere al test real; ≈ 0.2 → aporte pequeño.
- Antes de enviar, ver el log del commit: debe decir "PubChem listo, bono 0.05" y no mostrar errores; el chequeo final del notebook valida el formato.

### Orden sugerido de los 5 envíos de mañana (ajustar según resultados)
1. Experimento controlado de popularidad (arriba).
2. Según (1): si transfiere, variante propia con `PUB_BONUS=0.0` y/o `PUB_POPW` mayor; si no, no gastar más envíos del camino propio.
3. Reservar los demás para variantes del fork (celdas añadidas al final, rank 1 protegido, ver §7 y §11). Seleccionar finales por validación y diversidad, no por el público.

---

## 13. RESULTADO del experimento controlado de popularidad (11-dic): NO transfiere

- `casmi-pubchem-pool2 - version-2` (nuestro pipeline + pool2 + `PUB_POPW=1.0`, `PUB_BONUS=0.05`): **0.194 público**, frente a **0.205** del mismo pipeline sin popularidad. Diferencia dentro del ruido (±0.03): efecto **neutro o ligeramente negativo**. No se acerca al ≥0.30 que habría confirmado la idea.
- **Conclusión**: el prior de popularidad de PubChem (sinónimos por CID) **no sirve en nuestro pipeline propio**. Las verdades del test no se parecen a las de np-examples en popularidad (allí mediana 107 y nunca 0).
- **Lección general (importante)**: **np-examples NO es representativo de las clases 2 y 3 del test.** Cualquier validación local de candidatos de PubChem sobre np-examples (`eval_pubchem.py`, `eval_pop.py`, y los resultados de §6 y §12) está sesgada hacia moléculas famosas y **sobreestima** mucho. Sirve para clase 1 (bibliotecas) y para comparar variantes de forma relativa, no para estimar el puntaje.
- **Camino propio cerrado**: no gastar más envíos en variantes del pipeline propio con PubChem (bono/peso de popularidad, slots protegidos, ensamble de modelos): todo se validó con ese sesgo. Quedó descartado el ensamble de 4 modelos (sin mejora) y el bono "estricto" (no implementado).
- Otro aprendizaje de la ejecución: la corrida oficial del pipeline propio con PubChem tarda ~31 min en el commit (la mayor parte, rdkit sobre ~5 M de candidatos únicos).
- Bug corregido durante el proceso (commit `8aeb77d`): `predict` esperaba tuplas de 2 campos tras pasar a 3 `(smiles, bits, pop)`. Ya corregido y probado de punta a punta en local.

### Estado actual de los envíos (11-dic)
| Envío | Público |
|---|---|
| Fork cosmorin (Twelve-Model Rank 2–25 Fusion) | **0.532** (mejor; seleccionar como final) |
| Pipeline propio sin PubChem | 0.229 |
| Pipeline propio + PubChem | 0.205 |
| Pipeline propio + PubChem + popularidad (w=1.0) | 0.194 |

### Qué queda por hacer (plan revisado)
1. **El 0.532 es el activo principal.** Seleccionarlo como una de las 2 finales (si no está ya).
2. **Buscar mejoras en el propio stack público**, no en el pipeline propio. Opciones: (a) vigilar la pestaña Code por notebooks públicos con puntaje > 0.532 (las reglas permiten compartir y bifurcar código); (b) variantes del fork con cambios pequeños y justificados (p. ej. umbrales del escudo de librería, número de candidatos por capa), evaluadas con cuidado: el público de ~124 moléculas mueve +0.004 por cada 2→1, y el ruido hacia el privado es mayor.
3. **Segunda selección final**: una variante diversa del stack (no una copia idéntica, que empata) o el mismo 0.532 si no hay una variante con respaldo.
4. Los activos locales (`pubchem_pool2`, `pubchem_pop.npz`, `eval_pop.py`) quedan como material de referencia; su valor en el test real resultó nulo para el pipeline propio.

---

## 14. Sesión del 11-dic (tarde): leaderboard real y celda WEAKFILL

### Leaderboard público (visto el 11-dic)
- 1.º **0.591**, 2.º–4.º 0.578–0.575, 10.º 0.560, ~50.º 0.545. Nuestro 0.532 ≈ puesto 300 (hay ~7 285 equipos).
- **No hay notebooks públicos por encima de 0.532** (solo copias del mismo stack en 0.531–0.532). El tutorial de novo de los hosts puntúa 0.000 → de novo descartado.
- Empates: Kaggle ordena por fecha de envío → una copia idéntica queda debajo de las copias anteriores. Hace falta una variante distinta.
- Hilo 745715 (IDs que "filtraban" respuestas): staff dice que no hay solapamiento de IDs. No tocar.
- El usuario ya seleccionó el 0.532 como final y publicó la divulgación de datos externos.

### Celda WEAKFILL (`notebooks/weakfill_cell.py`)
- Se pega como **última celda** del fork (después de "Final checks"). No edita celdas existentes.
- Idea: según los sondeos citados en la celda STRAT del stack, en el grupo débil la respuesta está en rank 1 o ausente; los puestos 2–25 valen ≈0.001. La celda conserva los puestos 1..3 y re-ordena 4..25 con candidatos de todo lo que el stack consideró (lista actual, snapshots `submission*.csv`, `e004_candidate_inputs.json`, `analog_cands.json`), filtrados a ±15 ppm (solo los nuevos) y puntuados con nuestro MLP espectro→huella (`fpmodel.pt`).
- Seguridad: no toca rank 1 ni listas no débiles (asserts); ante error, falta de tiempo (corte 8.90 h) o falta del modelo, deja `submission.csv` intacto.
- Probado en local (simulación): 0 cambios en rank 1/top-3/listas no débiles; control positivo readmite candidatos válidos; ~1 min en CPU para 200 moléculas.
- Requiere añadir como Input el dataset propio que contiene `fpmodel.pt`.
- Lectura del envío: solo cambian puestos 4–25 de listas débiles, así que la diferencia contra 0.532 se debe solo a eso. Igual a 0.532 es ambiguo (sin aciertos en el público o la celda no corrió por tiempo; los logs de la reejecución no son visibles).
- **Límite de Kaggle: el código fuente del notebook debe pesar < 1 MB.** El stack ya ocupa ~1 011 700 bytes. Con las 6 celdas de diagnóstico + WEAKFILL sin comprimir se pasó. Solución aplicada: se quitaron las 6 celdas de diagnóstico y WEAKFILL se pega comprimida (`notebooks/weakfill_cell_packed.py`, 4 945 bytes, LZMA+base85 con SHA256; mismo resultado que la versión legible en la simulación).
- Version 2 del fork ("v2 weakfill ranks 4-25") lanzada el 11-dic con el input `juanangarita17/fpmodel-pt`. Pendiente: revisar en el log la línea `[weakfill] applied` y hacer Submit.
- El aviso de nuevos Términos de Servicio de Kaggle no se aceptó (decisión del usuario).

### Ronda 1 de variantes (preparada el 11-dic, envíos el 12-dic desde las 00:00 UTC)
Hallazgos que la motivan: el stack ya busca en 105.9 M estructuras de PubChem (dataset dmitriigluzdov "CASMI26 Public Models and Candidate Sets", `pubchem_tier__pc_*.npy`) → nuestro pool de 114 M no añade cobertura (palanca descartada). Las listas procesadas ya tienen 25 entradas y 0 duplicados de métrica → no hay huecos gratis fuera del grupo débil.
Todas comparan contra 0.532 y cambian UNA cosa (celdas en `notebooks/packed/`, generadas con `notebooks/pack_weakfill.py`):

| Versión | Celda | Cambio | Riesgo |
|---|---|---|---|
| v2 | WEAKFILL (k3) | grupo débil, conserva 1-3, re-ordena 4-25 con nuestro MLP | mínimo (≈0.001 máx.) |
| v3 | `weakfill_k1` | igual pero conserva solo rank 1 (re-ordena 2-25) | bajo |
| v4 | `weakfill_nolib` | k3 sobre TODA lista sin librería ≥0.825 (incluye modo negativo) | bajo-medio |
| v5 | `weakfill_fuse` | k3, orden = promedio de posiciones stack + MLP | mínimo |

- Kaggle permite solo **2 commits de GPU simultáneos** (GPU session cap). Lanzarlos de dos en dos.
- Lectura: si alguna sube sobre 0.532, la siguiente ronda combina lo mejor (p. ej. k1 + nolib). Si todas dan 0.532, la palanca es nula en el público y se cambia de enfoque.
- **Commits de la ronda 1 (11-dic): v2, v3, v4 y v5 terminaron con éxito.** En el commit, v2-v4 marcan `changed: 0` (esperado: las 12 listas visibles tienen librería y las demás miden 1). El **ensayo en seco de v5** (mismo código para todas) probó el camino completo con los archivos reales del stack: `errors: 0`, 12/12 listas habrían cambiado, 143 candidatos nuevos de las fuentes profundas + 121 que ya estaban, 3.4 s. Las cuatro quedan listas para Submit el 12-dic desde las 00:00 UTC.

### Validación tipo test (lanzada el 11-dic)
- Idea (hilos 748068 y el notebook "casmi26-validation-that-behaves-like-the-test" de Aryan Awasthi): `enveda-180` = 182 941 moléculas en el mismo timsTOF del test; 180 653 **sin espectros públicos** → se parecen a la clase 2 del test. Allí la popularidad no sirve (coincide con nuestro 0.194).
- `src/eval_testlike.py pick` → `artifacts/val_testlike.txt` (300 InChIKey14, semilla 0, ≥3 espectros). `eval` mide, contra la ventana de PubChem ±10 ppm (pool2), el rango de la verdad según nuestro modelo (MRR@25, R@1/3/22/25), azar y popularidad.
- `src/fpmodel.py` acepta `FP_HOLDOUT` (archivo de InChIKey14 excluidas del entrenamiento).
- Prueba local con 20 moléculas y el modelo viejo (CON fuga, solo para verificar el código): verdad en ventana 100 %, ~11.8k candidatos, popularidad rango mediano 816 (inútil), modelo viejo MRR 0.445 (inflado por fuga).
- Kaggle: copia "Fork of casmi-pubchem-pool2" (mismos inputs) con UNA celda (`notebooks/val_testlike_cell.py`, generada por `build_val_cell.py`): prep → reentrena 3 épocas sin las 300 → evalúa. GPU T4 x2.
- Para qué sirve: medir honestamente si nuestro MLP ordena bien candidatos de clase 2 (si R@22 es alto, WEAKFILL tiene recorrido real; si es ~0, sus variantes son lotería y se eligen finales en consecuencia).
- **RESULTADO (11-dic, 1714 s en Kaggle)**: 300 moléculas, verdad en la ventana de PubChem 300/300, mediana 11 391 candidatos por ventana.

| Ordenador | MRR@25 | R@1 | R@3 | R@22 | R@25 | rango mediano |
|---|---|---|---|---|---|---|
| azar | 0.000 | 0 | 0 | 0 | 0 | 5696 |
| popularidad PubChem | 0.001 | 0 | 0 | 0.010 | 0.010 | 741 |
| **nuestro MLP sin fuga (`fpmodel_val.pt`)** | **0.171** | **0.097** | **0.220** | **0.393** | **0.423** | **51** |
| MLP viejo `fpmodel.pt` (CON fuga, referencia) | 0.383 | 0.283 | 0.437 | 0.677 | 0.683 | 5 |

  Lecturas: (1) nuestro MLP sí es informativo en moléculas tipo clase 2: pone la verdad entre los 22 primeros de ~11 k candidatos el 39 % de las veces. (2) La fuga duplica la métrica (0.17 → 0.38): todas nuestras validaciones anteriores sobre moléculas de train estaban infladas. (3) La popularidad es inútil aquí, igual que en el test real.
  Consecuencia: la palanca grande no es reordenar las listas profundas del stack sino **rellenar los puestos 4–25 de las listas débiles con la ventana COMPLETA de PubChem ordenada por nuestro MLP** (candidata para ronda 2 / envío de reserva). Coste: RDKit sobre ~1.8 M candidatos (~7 min con 2 CPU) dentro del tiempo que deje el stack.
- **v6 "weakfill pubchem window"** (11-dic): celda `notebooks/packed/weakfill_pc.py` (`WF_PUBCHEM=True`, k3, grupo débil, modo mlp). Para cada lista débil abre la ventana de PubChem ±10 ppm (dataset `casmi26-pubchem-pool-2`, añadido como input al notebook del stack), calcula huellas en paralelo, suma los 40 mejores según el MLP y re-ordena 4–25. No abre ventanas pasadas 8.75 h de sesión. Prueba local: 8 ventanas, 320 añadidos, 0 cambios en rank 1/top-3/no débiles, ~7 s por ventana en un proceso. Pensada para el 5.º envío del 12-dic.
- **v6 terminó con éxito (2815 s).** Ensayo en seco con los archivos reales: 12 ventanas de PubChem en 48 s (~4 s por ventana con las CPU de Kaggle), 480 candidatos añadidos, 221 entradas nuevas en las colas, 0 errores, 12/12 listas cambiarían. En la reejecución (~100-150 listas débiles) costaría ~7-10 min si el stack deja tiempo (no abre ventanas pasadas 8.75 h).
- **Orden de envío del 12-dic (00:00 UTC):** v6 (PubChem), v2 (k3), v3 (k1), v4 (nolib), v5 (fuse). Anotar la hora a la que termina cada uno para saber si Kaggle los corre en paralelo o en fila.

### Envíos del 12-dic (ronda 1) — hechos por Claude a pedido del usuario
- Enviados entre ~04:50 y ~04:54 UTC (23:50 hora Colombia del 11-dic): v6 (PubChem), v2 (k3), v3 (k1), v4 (nolib), v5 (fuse). 0 envíos restantes hasta el reinicio de las 00:00 UTC del 13-dic (19:00 Colombia).
- **Los 5 aparecen "Notebook Running" a la vez → Kaggle ejecuta los envíos en paralelo, no en fila.** Resultados esperados hacia ~13:00 UTC (≈08:00 Colombia) si tardan ~8 h.
- Ojo con la zona horaria: el usuario está en UTC−5; el contador de Kaggle se reinicia a las 19:00 hora local.

> Registro consolidado de versiones, celdas, iniciativas y puntajes: ver `REGISTRO_ENVIOS.md`.
