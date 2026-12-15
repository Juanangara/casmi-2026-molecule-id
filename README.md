# Enveda CASMI 2026 - Molecule ID From Mass Spectra

Predecir la estructura (SMILES) de una molécula a partir de sus espectros MS/MS. Por molécula se envían hasta
25 candidatos ordenados; la métrica es **MRR@25** (1/posición del primer acierto, 0 si no está en los 25) y
el acierto se define por el InChIKey14 (conectividad 2D, sin estereoquímica ni tautómeros).

Es una **code competition**: el notebook se re-ejecuta sobre un test oculto (~400 moléculas, ~1500 espectros,
todos timsTOF), sin internet y con 9 h como máximo. Los datos externos deben subirse como datasets de Kaggle.

## Datos

Los datos de Kaggle **no se incluyen** (licencia CC BY-NC, solo para participantes) y tampoco los datasets
derivados (`fps.npz`, `fpmodel.pt`), que deben mantenerse privados. Ver `.gitignore`.

| Fuente | Uso |
|---|---|
| `train.parquet` (2.5 M espectros, 275 810 moléculas) | librería de búsqueda y entrenamiento |
| COCONUT 2.0 (Zenodo 13897048, oct-2024, ~474 k estructuras) | candidatos de clase 2 |
| PubChem (CID-Mass, CID-SMILES, 114 M estructuras neutras 150-1200 Da) | pool ampliado en bloques comprimidos de 1.17 GB (`src/pubchem_blocks.py`) |

El test tiene tres clases de moléculas (ocultas): **1** en librerías públicas, **2** en PubChem/COCONUT sin
espectros, **3** novedosas.

## Método

```
espectros de una molécula
   ├─ r(c): coseno espectral contra train (ventana de masa ±10 ppm, máx por molécula, media por espectro)   [clase 1]
   └─ f(c): coseno entre el fingerprint predicho y el de cada candidato del pool (COCONUT ∪ train, ±10 ppm)  [clase 2]
        fingerprint predicho = 0.5·kNN espectral + 0.5·MLP espectro→Morgan(2048)
   score(c) = r(c)^6 + 2·f(c)   →  top 25
```

- `src/prep.py`: curación de picos (≤ precursor+2, ≥0.5 %, top 100, raíz cuadrada) y masa neutra por adducto.
- `src/retrieval.py`: búsqueda en librería con matrices dispersas (bins de 0.01 Da, tolerancia ±1 bin).
- `src/rerank.py`: pool de candidatos y fingerprint kNN.
- `src/fpmodel.py`: MLP sobre bins de 0.1 Da de fragmentos y pérdidas neutras (+ precursor, adducto, energía).
- `src/build_fps.py`: fingerprints Morgan precalculados de todo el pool, porque Kaggle no trae `rdkit`.
- `src/pipeline.py`: unión, evaluación (`eval`) y envío (`predict`).
- `notebooks/build_*.py`: generan los notebooks de Kaggle a partir de `src/` (un solo código para local y Kaggle).

## Validación local

Consultas = las 250 moléculas de `enveda-np-examples` (productos naturales en el mismo timsTOF).
**A**: la molécula sí está en la librería (solo se quitan sus espectros de consulta). **B**: se quitan todos
los espectros de la molécula (simula clase 2).

| Método (MRR@25) | A: en librería | B: molécula oculta |
|---|---|---|
| Solo librería | 0.897 | 0.060 |
| Fingerprint kNN solo (reordenador) | n/d | 0.435 |
| Unión kNN, `r^6 + 2f` | 0.848 | 0.386 |
| **Unión kNN + MLP 50/50, `r^6 + 2f`** | **0.846** | **0.487** |

## Resultados en Kaggle (leaderboard público)

| Envío | Puntaje |
|---|---|
| Baseline: librería + COCONUT + kNN | 0.173 |
| Solo librería (diagnóstico) | 0.141 |
| **+ MLP espectro→fingerprint al 50 %** | **0.229** |

Diagnóstico: `0.141 / 0.85 ≈ 17 %` del test es clase 1. El resto no está en las librerías, así que el techo
lo marca el pool de candidatos, no el reordenamiento.

## Pool ampliado con PubChem (validación local, escenario C)

Ventana de masa ±10 ppm sobre las 250 moléculas de validación (mediana ~6 000 candidatos únicos; la verdad está
dentro de la ventana en el 98 % de los casos). `score = r^6 + 2f + bono·[en COCONUT/train]`.

| MRR@25 | sin bono | bono 0.05 | bono 0.2 |
|---|---|---|---|
| Molécula solo en PubChem (hoy valdría 0) | 0.366 | 0.309 | 0.167 |
| Molécula en COCONUT/train | 0.366 | 0.416 | 0.476 |
| Molécula en librería (clase 1) | 0.810 | 0.820 | 0.840 |

Se eligió bono 0.05: cuesta poco en lo ya acertado y pasa de 0 a ~0.3 en lo que solo está en PubChem.
En Kaggle hacen falta `rdkit` (wheels como dataset) y el pool en bloques (`blocks.bin`, `index.npz`).

## Lecciones

- **Validar por molécula, no por espectro.** Las moléculas se repiten en varias librerías; dejar fuera
  solo espectros infla el resultado.
- **Un envío de diagnóstico vale más que ajustar pesos.** El barrido de `w, λ, pw` mejoraba ~0.01 en
  validación (ruido), mientras que `solo librería` reveló la mezcla de clases.
- **La validación del MLP se estanca en la época 2** (coseno 0.670) aunque la pérdida de entrenamiento
  siga bajando: sobreajuste a las moléculas de train, no falta de épocas.
- **Mi validación subestimó la mejora real** del MLP (+0.056 en Kaggle frente a lo que se esperaba).
- Kaggle no trae `rdkit` y el notebook no tiene internet: lo que se calcule con `rdkit` debe precalcularse
  y subirse como dataset.

## Reproducir

```bash
python src/prep.py                    # artifacts/*.npz
python src/build_fps.py               # artifacts/fps.npz
python src/pipeline.py eval           # escenarios A/B (cachea artifacts/comp_*.pkl)
python notebooks/build_train_notebook.py           # entrenamiento en Kaggle (GPU T4, ~14 min)
python notebooks/build_train_notebook.py variants  # 4 variantes contra el sobreajuste
python notebooks/build_notebook.py                 # notebook de envío (CPU, ~5 min)
python src/eval_model.py fpmodel.pt   # MRR mezclando el modelo con el kNN
```

## Fase 2: el stack público (11 al 14 de diciembre)

A cuatro días del cierre se adoptó como base el notebook público "Twelve-Model Rank 2–25 Fusion" (cosmorin, sobre el linaje de sanpier, jnliang, ahmedberatozer y otros), que daba 0.532 en el público. Sobre él se enviaron 13 variantes de una sola variable: reordenar con nuestro MLP, búsqueda en librería entre aductos, rescate de cola, swaps del puesto 1 y un prior de producto natural. Detalle en `REGISTRO_ENVIOS.md`.

## Resultado final

| | Público (31 %) | Privado (69 %) |
|---|---|---|
| Mejor pipeline propio (librería + MLP) | 0.229 | 0.251 |
| Stack público (y nuestras variantes) | 0.532 | 0.358-0.373 |
| **Final seleccionada (v17 H)** | 0.532 | **0.370**, puesto ~1166 de 7425 |
| Ganador (MarvinTMB) | 0.529 | 0.509 |

## Qué aprendimos (retrospectiva)

- **El stack público estaba inflado:** perdió el 30 % del público al privado porque se afinó, versión tras versión, contra ~124 moléculas públicas. Unos 1000 equipos lo copiaron y cayeron juntos.
- **Lo propio no cayó (+10 %), pero era débil.** Empezar de cero no habría sido mejor. Lo que faltó fue **una validación limpia usada como juez de todo**: sin fuga respecto de los modelos preentrenados, ponderada a la mezcla de clases del test y con bootstrap. Quien la tuvo sacó +0.041 en el privado con el mismo stack.
- **El público no distinguía variantes:** la peor en el público (0.528) fue la mejor en el privado (0.373).
- **Lo que aguantó el privado en otros equipos** fue evidencia nueva (más candidatos correctos, modelos independientes, generadores para moléculas novedosas), no reordenar señales existentes.
- Lecciones generales: `kaggle-agente/LECCIONES.md` y `kaggle-competitions/CLAUDE.md`. Notas del foro: `VIGIA.md`.

## Créditos

La fase 2 usa el notebook público de cosmorin y el trabajo en el que se apoya (sanpier, jnliang, ahmedberatozer, omerfarukmerey, ishankarnick y otros autores citados en ese notebook), además de datasets públicos de Kaggle con sus licencias. Los datos de la competencia son CC BY-NC y no se incluyen.

## Pendiente (al 11-dic, sin hacer)

- Variantes del MLP (ancho, dropout, sobremuestreo de librerías de productos naturales) y promedio de modelos.
- Ampliar el pool con PubChem (filtrado por masa, bono para estructuras de COCONUT/train).
- Licencia del ganador: MIT; hay que dejar el código de entrenamiento e inferencia reproducible.

## Licencia

Código bajo licencia MIT (ver `LICENSE`). No incluye los datos de la competencia (CC BY-NC) ni artefactos derivados de ellos.
