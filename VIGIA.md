# Vigía — CASMI 2026

## 2026-12-14 20:15 COL (2026-12-15 01:15 UTC) — post-competencia
Competencia cerrada. Revisión para extraer lecciones, no para enviar.

### Leaderboard
- Privado: nosotros 0.370, puesto ~1166 de 7425 (871 equipos empatados en 0.370, casi todos con el stack de 0.532). Público: 0.532, puesto 1426.
- Ganador privado MarvinTMB 0.509 (puesto 2453 en el público). Primero del público: 0.595.
- El stack público cayó de 0.532 a ~0.370 (−30 %). Nuestro pipeline propio subió de 0.229 a 0.251.

### Writeups y hilos leídos (participantes; ninguno es del organizador)
| Id | Título | Qué aporta |
|---|---|---|
| 768083 | 79th Solution (0.405) GNPS-Learned Blend | Mismo stack que nosotros. Con 800 moléculas GNPS limpias aprendió los pesos de las ~11 puntuaciones (logit condicional, anclado al rango base). Ganancia: +0.007 en el público y +0.041 en el privado |
| 768071 | 472nd place (88th public) | De 15 cambios que tocaban el puesto 1, 2 subieron en el público y 13 en el privado. Rho público-privado 0.56. El juez limpio acertó y lo descartaron por hacerle caso al público. Clasificador adversarial: sus validaciones Orbitrap tenían AUC 1.00 contra el test |
| 768075 | Public #4, private #58 | Lo que aguantó fue la evidencia nueva: mejores pools de candidatos, un segundo pipeline independiente (LightGBM lambdarank) y un generador de candidatos de clase 3. Las pequeñas reordenaciones medidas en el público no aguantaron. Sondas baratas: un kernel CPU con solo una fuente, para ver si contiene respuestas. Cambiar solo la semilla movía el público entre 0.557 y 0.569 |
| 768066 | Finding missing isomers | Privado 0.421 (su mejor no elegido: 0.438). El 75 % de su ganancia local vino de meter la respuesta en la lista de 25, no de reordenarla. Una final debe usar una estrategia de búsqueda distinta |
| 748068 | The public notebooks' 0.43+ LB has never been validated by CV (oct-2026) | Advirtió en octubre exactamente lo que pasó: el linaje público eligió cada mejora con ~130 moléculas, sin validación cruzada |
| 748524 | Validation strategy (oct-2026) | Receta de validación: retener 1250 estructuras, simular las clases 1, 2 y 3 quitando espectros o vecinos (Tanimoto ≥ 0.7), estimar la mezcla de clases desde el LB y comparar con bootstrap por estructura. Evaluar modelos preentrenados solo en estructuras que no vieron |
| 755039 | A meta-level reading of the private test set | Hipótesis (acertada) de que el privado concentraba más clase 3. Precedente: Bengali.AI |
| 767364 | What's the probability of a massive shakeup? | MarvinTMB (1.º) esperaba que los públicos cayeran algo menos |
| 755319 | So tired of fork.. | Los forks suben y caen juntos en el privado y ante las reglas (procedencia de pesos y librerías). "Confía en tu CV" |
| 743974 | All you need is a good ranker | En su CV, la mayoría de las respuestas ya estaban en sus 25 candidatos: el cuello de botella era el ranker (salvo la clase 3) |
| 745029 | Understanding the actual task | Leer los papers del organizador (MS2Mol, EnvedaDark): su interés son productos naturales ausentes de las bases de datos |
| 744470 | Chasing medals with prize ineligible sources | Organizador: NIST prohibido, incluidos los pesos entrenados con NIST. Debate sobre cómo se verifica en equipos sin premio |
| 767339 | Stuck at 0.532 | Varios equipos estancados en 0.532 con los mismos cambios que probamos nosotros. Un equipo con holdout de 300 moléculas y bootstrap: un componente con +0.090 en el split visible daba −0.040 en limpio |
| 768070 | Auto select killed me | Kaggle eligió solo la final de menor privado entre empates: hay que elegir las finales a mano |

### Qué aplicar (en próximas competencias; pasado a `kaggle-competitions/CLAUDE.md`)
- Validación limpia el primer día, con estimación de la mezcla de clases y bootstrap. Se verifica comparando lo que predijo con el LB en los primeros envíos.
- Invertir en evidencia nueva (candidatos, modelos independientes) más que en reordenar.
- Una final con una estrategia distinta, validada fuera del público.
