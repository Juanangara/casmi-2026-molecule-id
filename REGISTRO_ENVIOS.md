# Registro de versiones y envíos — CASMI 2026

Una fila por versión de notebook en Kaggle (cuenta `juanangarita17`). Actualizar la columna **Público** cuando llegue el puntaje.
Horas en UTC (Colombia = UTC−5; el contador de 5 envíos/día se reinicia a las 00:00 UTC = 19:00 Colombia).

## Notebook principal: `casmi26-twelve-model-rank-2-25-fusion` (fork del stack público de 0.532)
URL: https://www.kaggle.com/code/juanangarita17/casmi26-twelve-model-rank-2-25-fusion

| Versión Kaggle | Nombre de la versión | Celda añadida al final (repo) | Iniciativa / hipótesis | Inputs extra | Commit | Enviado | Público |
|---|---|---|---|---|---|---|---|
| Version 1 | version-1 | 6 celdas de diagnóstico (`notebooks/diagnostic_cells.py`, solo lectura) | Reproducir el 0.532 público | — | OK (45 min) | 11-dic | **0.532** |
| Version 2 | v2 weakfill ranks 4-25 | WEAKFILL sin empaquetar → luego `notebooks/weakfill_cell_packed.py` (equivale a `packed/weakfill_k3.py`) | **k3**: en el grupo débil conserva rangos 1-3 y re-ordena 4-25 con nuestro MLP usando los candidatos profundos del stack | `fpmodel-pt` | OK (47 min) | 12-dic ~04:49 | 0.531 (−0.001) |
| Version 3 | v3 weakfill k1 | `notebooks/packed/weakfill_k1.py` (`WF_KEEP = 1`) | **k1**: igual pero solo protege el rank 1 (re-ordena 2-25) | `fpmodel-pt` | OK (51 min) | 12-dic ~04:50 | 0.523 (−0.009) |
| Version 4 | v4 weakfill nolib | `notebooks/packed/weakfill_nolib.py` (`WF_GROUP = 'nolib'`) | **nolib**: k3 sobre TODA lista sin librería ≥ 0.825 (incluye modo negativo) | `fpmodel-pt` | OK | 12-dic ~04:50 | 0.527 (−0.005) |
| Version 5 | v5 weakfill fuse dryrun | `notebooks/packed/weakfill_fuse.py` (`WF_MODE = 'fuse'`) | **fuse**: k3, orden = promedio de la posición del stack y la de nuestro MLP. Primer ensayo en seco: valida el código con los archivos reales (0 errores) | `fpmodel-pt` | OK (44 min) | 12-dic ~04:51 | 0.531 (−0.001) |
| Version 6 | v6 weakfill pubchem window | `notebooks/packed/weakfill_pc.py` (`WF_PUBCHEM = True`) | **pc**: k3 + los 40 mejores candidatos de la ventana COMPLETA de PubChem ±10 ppm según el MLP (motivado por la validación tipo test: R@22 = 0.39) | `fpmodel-pt`, `casmi26-pubchem-pool-2` | OK (47 min) | 12-dic ~04:48 (1.º) | 0.530 (−0.002) |
| Version 7 | v7 ENSAYO 400 tiempos (no enviar) | celda inicial temporal `os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'` (ya borrada del borrador) + celda pc al final | **Ensayo de tiempos**: fuerza el modo puntuación en el commit para correr la pila completa con las 400 moléculas visibles y ver en los logs qué etapas se saltan por tiempo (guardias 7.5-8.8 h). No da puntaje; no se envía | `fpmodel-pt`, `casmi26-pubchem-pool-2` | OK (**4 h 17 min**, 15,410 s) | — | no aplica |
| Version 8 | v8 A extlib cross-adduct | celda tras la configuración: `EXTLIB_CROSS_ADDUCT = True` (sin celda WEAKFILL) | **A**: ExtLib busca coincidencias por masa neutra entre aductos compatibles (p. ej. [M+Na]+ contra [M+H]+) en vez de por m/z del precursor. Puede tocar el rank 1 (impacto alto si acierta) | — | OK (46 min) | 13-dic ~00:03 UTC | **0.532** (=) |
| Version 9 | v9 B tail rescue 3 | celda tras la configuración: `CUSTOM = dict(CUSTOM, rescue=3)` | **B**: rescate de cola: candidatos de fuera de la lista pueden ocupar los puestos 23-25 por puntaje neuronal | — | OK (48 min) | 13-dic ~00:04 UTC | 0.531 (−0.001) |
| Version 10 | v10 C cross-adduct + rescue 3 | celda con ambos cambios | **C**: combinación de A y B | — | OK (49 min) | 13-dic ~00:02 UTC (1.º) | 0.531 (−0.001) |
| Version 11 | D swap arm a cap 25 | celda de la ruta C2 (swap del rango 1): `C2_CAP` del brazo a de 15 a 25 (la celda tras la configuración queda solo como comentario; sin cambios de ExtLib ni de rescate) | **D**: el swap del rango 1 (el paso que llevó la pila de 0.527 a 0.531) puede tocar hasta 25 moléculas en vez de 15. En el commit solo corre en seco (12 moléculas, no mide la mejora) | — | OK (48 min; en seco brazo a dispara 0 de 12) | 13-dic ~14:39 UTC | **0.532** (=) |
| Version 12 | E swap arm b cap 15 | celda C2: `C2_ARM = 'b'` (tope 15) | **E**: el swap usa el brazo b (listas con ICE, ordenadas por el margen fusionado e160) en vez del a | — | OK (47 min; en seco brazo b dispararía 5 de 12 sin la guarda de biblioteca. Contra la verdad de train: los 5 líderes eran incorrectos; 1 intercambio pone la respuesta correcta en el 1.º (estaba en el 7.º), 4 no tienen la respuesta ni en el 1.º ni en el desafiante) | 13-dic ~14:38 UTC | 0.528 (−0.004) |
| Version 13 | F swap arms a+b cap 15 | celda C2: `C2_ARM = 'a'` y `sel = fires[C2_ARM] + fires['b']` (tope 15 por brazo) | **F (idea propia)**: aplica los brazos a y b a la vez; actúan sobre listas disjuntas (a: sin ICE, b: con ICE; solapamiento 0 en el commit), así que no se pisan. Si un brazo falla en la puntuación, el otro sigue | — | OK (en seco: brazo b dispara los mismos 5 de 12 que E, brazo a 0, solapamiento 0) | **no se envía** (incluye el brazo b, que bajó a 0.528) | no aplica |
| Version 14 | (sin nombre; subida por CLI) G1 NPX rank-1 0.10 | celda tras la configuración: `NPX_LEAD_MAX = 0.10`; celda C2 vuelta a la del 0.532 (solo brazo a, tope 15) | **G1 (idea propia)**: el test oculto son productos naturales; NPX solo cambia el líder si su probabilidad de ser natural es < 0.02 (casi nunca). Con 0.10 cambia más líderes de aspecto sintético por una alternativa natural de su tabla entre los 5 primeros | — | OK (~48 min; arrancó ~00:40 por la cola; en seco NPX cambia 1 líder de 400, igual que la base: las visibles no traen líderes sintéticos dudosos) | 14-dic ~01:45 UTC (ref 59839562) | **0.532** (=) |
| Version 15 | (sin nombre; CLI) G3 NPX peso 0.70 | `NPX_LAM = 0.70` (C2 igual que el 0.532) | **G3 (idea propia)**: dobla el peso de NPX al ordenar los puestos 2-25 | — | OK (48 min; auditoría NPX: `lam` 0.7 aplicado, 9 listas cambiadas de 400) | 14-dic ~01:10 UTC (ref 59838046) | **0.532** (=) |
| Version 16 | (CLI) G2 NPX rank-1 0.25 | `NPX_LEAD_MAX = 0.25`, `NPX_ALT_MIN = 0.50` | **G2**: G1 más agresivo | — | OK (48 min; en seco NPX cambia 1 líder de 400, igual que la base) | 14-dic ~02:53 UTC (ref 59841920) | **0.532** (=) |
| Version 17 | (CLI) H = A + D | `EXTLIB_CROSS_ADDUCT = True` y C2 brazo a tope 25 | **H**: combinación de los dos cambios neutros (cobertura para el privado) | — | OK (estado COMPLETE; auditorías: swap brazo a tope 25, ExtLib aplicado) | 14-dic ~05:20 UTC (tarea nocturna) | **0.532** (=) |
| Version 18 | (CLI) X ExtLib Source C | `ENABLE_EXTLIB2 = True` + dataset `nakhun/casmi26-extlib2` añadido (C2 igual que el 0.532) | **X (idea propia)**: la pila trae apagada la tercera librería espectral externa (GNPS2 + MassBank + MSnLib, ~490 mil espectros). Su evaluación fuera de línea (offline_eval.json del dataset) da más aciertos seguros de librería que la fuente actual (186/202 vs 131/141 en el tramo ≥0.80). Más cobertura de espectros públicos = más aciertos en el puesto 1 para las moléculas conocidas (clase 1) | `nakhun/casmi26-extlib2` | OK (Source C cargada: 813,464 espectros; en seco 6 coincidencias de librería y 6 cambios del puesto 1, la base tenía 0) | **NO enviada**: la Source C se construyó con TODO GNPS (`ALL_GNPS_NO_PROPOGATED`), que normalmente incluye la sublibrería GNPS-NIST14-MATCHES, y el código no le aplica el filtro de NIST (regla 750330) que sí aplica a la Source A | no aplica |
| Version 19 | (CLI) J todo junto | `EXTLIB_CROSS_ADDUCT = True`, `NPX_LEAD_MAX = 0.25`, `NPX_ALT_MIN = 0.50`, `NPX_LAM = 0.70` y C2 brazo a tope 25 (sin la librería extra) | **J**: todos los cambios que salieron neutros en el público (H + G2 + G3) en una sola versión, para diferenciarse de la base en el privado | — | lanzado 14-dic ~15:37 UTC; en cola de Kaggle más de 4 h (último día) | no enviada (sin tiempo para puntuarse antes del cierre; se canceló el envío automático a las 14:50 Colombia) | no aplica |

Notas:
- Todas las variantes v2-v6 **nunca tocan el rank 1** ni (salvo v4) las listas fuera del grupo débil; ante cualquier error dejan `submission.csv` igual. Comparar cada una contra 0.532: la diferencia se debe solo a su cambio.
- Desde la v2 se **quitaron** las 6 celdas de diagnóstico (límite de 1 MB del código fuente).
- Desde la v8 se quitó del borrador la celda WEAKFILL (pc); las variantes A/B/C son el 0.532 + una celda de interruptores tras la configuración.
- **Resultado del ensayo v7 (12-dic):** la pila completa con las 400 moléculas visibles tardó 4 h 17 min y **ninguna etapa se saltó por tiempo** (todas `applied` sobre 400). Tiempos: Engine 2 45 min, PubChem 48 min, Engine 1 16 min, GLACIER+ICEBERG 34 min (pila base 2 h 35 min); P5 tail 19 min (presupuesto 90); nivel virtual (VT) 34 min (logits en CPU); ICE/GL del STRAT 13 min. Las celdas finales (STRAT, swap c2a, fusión de 12 modelos, weakfill) no actuaron porque todas las moléculas visibles tienen librería ≥ 0.80; la fusión de 12 modelos tarda ~10 s con 4 moléculas, así que en el oculto suma minutos. Conclusión: la hipótesis de "etapas saltadas por tiempo" es casi seguro falsa; la puntuación oculta debería durar ~4.5-5.5 h, o sea que sobran ~3-4 h de las 9.
- **Resultado ronda 1 (12-dic):** las 5 variantes quedaron POR DEBAJO de 0.532. Cuanto más del stack se reemplaza, más se pierde (k1 −0.009 > nolib −0.005 > pc −0.002 > k3/fuse −0.001). Conclusión: en el grupo débil los rangos 2-25 del stack sí aciertan a veces, y nuestro MLP (MRR 0.17 en validación tipo test) ordena peor que el stack. Reordenar con el MLP queda descartado.

- **Resultado ronda 3 (13-dic):** D (brazo a con tope 25) = 0.532, igual que la base: subir el tope no cambia nada en el público. E (brazo b) = 0.528 (−0.004 ≈ una molécula pública que perdió su acierto en el 1.º). En las moléculas visibles (tipo train) el brazo b parecía útil (1 acierto, 0 daños de 5), pero en el oculto (productos naturales) perdió: la validación con moléculas de train no representa al test oculto. Por eso F (a+b) no se envía.

- **Resultado ronda 4 (14-dic, NPX):** G1 0.532, G2 0.532, G3 0.532: reforzar el prior de producto natural (umbral del puesto 1 hasta 0.25, peso de los puestos 2-25 hasta 0.70) no cambia el público ni para bien ni para mal. Ninguna mejora, así que según la regla fijada de antemano no se lanza la combinación y queda 1 envío sin usar (el último de la competencia). H (v17) = 0.532 (=).

## Notebook de validación: `fork-of-casmi-pubchem-pool2` (copia de `casmi-pubchem-pool2`)
URL: https://www.kaggle.com/code/juanangarita17/fork-of-casmi-pubchem-pool2

| Versión | Nombre | Celda (repo) | Iniciativa | Resultado |
|---|---|---|---|---|
| Version 1 | validacion tipo test enveda-180 | `notebooks/val_testlike_cell.py` (generada con `notebooks/build_val_cell.py`; código en `src/eval_testlike.py`) | Reentrenar el MLP sin 300 moléculas de enveda-180 sin espectros públicos y medirlo contra la ventana de PubChem | MLP sin fuga: MRR@25 **0.171**, R@1 0.097, R@22 **0.393**; popularidad 0.001; MLP viejo con fuga 0.383. No se envía (no es submission) |

## Envíos anteriores (pipeline propio, camino cerrado)

| Notebook | Versión | Iniciativa | Público |
|---|---|---|---|
| CASMI26-baseline-v1 | Version 2 | Búsqueda en librería (baseline) | 0.173 |
| CASMI26-diag-lib-only | Version 2 / version7 | Diagnóstico: solo librería | 0.141 |
| notebook51bd136669 | Version 1 | Pipeline propio: librería + kNN/MLP de huellas | 0.229 |
| CASMI26-v3-pubchem | version-2 | Pipeline propio + pool de PubChem (sin popularidad) | 0.205 |
| casmi-pubchem-pool2 | version-2 | Pipeline propio + pool2 + prior de popularidad (w=1.0) | 0.194 |
| casmi_train_fpmodel / CASMI26-train-fpmodel | varias | Entrenamiento del MLP (no generan submission) | error esperado |

## Selecciones finales
- **2/2 seleccionadas el 14-dic ~13:40 Colombia (decisión del usuario):**
  1. **Version 17 — H** (ExtLib cross-adduct + swap del puesto 1 brazo a tope 25), público 0.532: la más robusta y diferenciada; dos cambios de mecanismos ya validados por la pila.
  2. **Version 16 — G2** (prior NPX de producto natural en el puesto 1, umbral 0.25), público 0.532: mecanismo distinto, apuesta por que el test oculto son productos naturales.
- Descartadas: la base v1 (igual que muchos equipos), X v18 (posibles filas NIST en la Source C), J v19 (en cola de Kaggle desde las 10:37; sin puntaje antes del cierre).

## Resultado final (privado, 69 % del test; consultado el 14-dic ~20:00 COL)
**Puesto privado ~1166 de 7425** (0.370; empatados 871 equipos en 0.370, casi todos con el mismo stack). Público: 0.532, puesto 1426 de 4860 con puntaje (1249 equipos empatados en 0.532). Sin medalla. Ganador privado: MarvinTMB 0.509 (puesto 2453 en el público).

| Envío | Público | Privado | Cambio |
|---|---|---|---|
| CASMI26-baseline-v1 | 0.173 | 0.208 | +0.035 |
| CASMI26-diag-lib-only | 0.141 | 0.162 | +0.021 |
| notebook51bd136669 (propio + MLP) | 0.229 | **0.251** | +0.022 |
| CASMI26-v3-pubchem | 0.205 | 0.240 | +0.035 |
| casmi-pubchem-pool2 (popularidad) | 0.194 | 0.231 | +0.037 |
| Stack v1 (fork 0.532) | 0.532 | 0.370 | −0.162 |
| v2 weakfill k3 | 0.531 | 0.367 | −0.164 |
| v3 weakfill k1 | 0.523 | 0.358 | −0.165 |
| v4 weakfill nolib | 0.527 | 0.361 | −0.166 |
| v5 weakfill fuse | 0.531 | 0.369 | −0.162 |
| v6 weakfill pubchem | 0.530 | 0.366 | −0.164 |
| v8 A cross-adduct | 0.532 | 0.370 | −0.162 |
| v9 B tail rescue | 0.531 | 0.370 | −0.161 |
| v10 C = A + B | 0.531 | 0.370 | −0.161 |
| v11 D swap a tope 25 | 0.532 | 0.370 | −0.162 |
| v12 E swap brazo b | 0.528 | **0.373** | −0.155 |
| v14 G1 NPX 0.10 | 0.532 | 0.366 | −0.166 |
| v15 G3 NPX peso 0.70 | 0.532 | 0.369 | −0.163 |
| v16 G2 NPX 0.25 (**final**) | 0.532 | 0.366 | −0.166 |
| v17 H = A + D (**final**) | 0.532 | **0.370** | −0.162 |

Análisis:
- **Stack público:** −30 % del público al privado. Lo afinaron contra un público de ~124 moléculas. **Pipeline propio:** +10 % a +20 %, porque nunca se ajustó al público. Aun así quedó 0.12 por debajo del stack en el privado.
- **Entre variantes del stack, el público no predijo nada:** E fue la peor en el público (0.528) y la mejor en el privado (0.373). Todas las diferencias entre variantes (≤ 0.015) caen dentro del ruido (~0.0036 por molécula en el privado).
- **Las finales** (0.370 y 0.366) estuvieron a 0.003-0.007 de la mejor posible (0.373): no hubo pérdida material por la elección, pero tampoco diversificación (ambas eran variantes del mismo stack).
- **Lo que nos faltó** (ver `VIGIA.md`, writeups del foro): una validación limpia usada como juez de todo, incluida la base pública. El puesto 79 usó el mismo stack, aprendió los pesos de mezcla sobre 800 moléculas limpias y sacó 0.405 (+0.041 en el privado frente a +0.007 en el público).
