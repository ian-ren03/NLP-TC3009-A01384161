# PROYECTO FINAL INTEGRADOR: De Cero a Preentrenado: Evaluación Comparativa de Arquitecturas Sequence-to-Sequence en Machine Translation Neuronal

**Integrante 1: Ian Roberto Rendón Berlanga - A01384161**
**Integrante 2: Gustavo Axel Huerta García - A00574308**

## Objetivo
El objetivo del proyecto es construir cuatro arquitecturas de aprendizaje profundo para la tarea de **Traducción Automática Neuronal (NMT)** del inglés al español (EN to ES). A través de este estudio empírico, el equipo analizará el impacto del sesgo inductivo secuencial frente a los mecanismos de autoatención pura desde cero y la ganancia obtenida mediante Transfer Learning y ajuste fino (*Fine-Tuning*) a partir de los modelos preentrenados a gran escala.

## Resumen ejecutivo

- **Protocolo:** partición 80/10/10 determinista (Train 29,130 / Val 3,641 / Test 3,642), verificada con el SHA-256 Test Audit ID `dbac04ac5648`; vocabularios solo con train y `test_pairs` usado únicamente en la evaluación final.
- **Resultado principal:** el modelo preentrenado ajustado (D-2) alcanza **57.83 BLEU** en test, frente a 36.52 del Transformer compacto (B), 34.31 del BiLSTM con atención (A) y 18.89 del Transformer base (C): el transfer learning aporta más de 21 puntos sobre el mejor modelo entrenado desde cero.
- **Desde cero:** el Transformer compacto supera al BiLSTM con la mitad de parámetros (3.7 M frente a 7.7 M). El Transformer base, con 55 M de parámetros, queda muy por debajo porque su optimización (lr 1e-4 constante, 20 épocas) es lenta, no por un límite de la arquitectura; B y C además difieren en optimizador.
- **Sobreajuste:** A y B sobreajustan (mejores épocas 18 y 16); en D, congelar el encoder y los embeddings (D-2) regulariza mejor que el ajuste completo (D-1) con un tercio de los parámetros entrenables.
- **Costo:** A es el más rápido en inferencia (9.6 ms/oración) y D el más lento (123 ms); entre los modelos desde cero, C es ≈ 10 veces más lento que A.
- **Cautelas:** el 15.5 % de las fuentes de test aparece en train; solo 31 oraciones de test superan las 18 palabras (BLEU ruidoso); el modelo base de D pudo haber visto Tatoeba durante su preentrenamiento; cada modelo se entrenó una vez (diferencias pequeñas no son concluyentes).

## Auditoría de datos

**Corpus:** pares paralelos Inglés–Español de Tatoeba/ManyThings (`spa.txt`).
**Protocolo:** se usó sin modificaciones el bloque oficial de carga, filtrado y partición del enunciado.

| Parámetro | Valor |
|---|---|
| Filtro | ≥ 8 palabras en inglés, ≤ 120 palabras en ambos idiomas |
| Mezcla | determinista, `random.Random(23)` |
| Partición | 80 % Train / 10 % Validation / 10 % Test |
| Pares tras el filtro | 36 413 |

| Partición | Muestras |
|---|---|
| Train | 29 130 |
| Validation | 3 641 |
| Test | 3 642 |

**SHA-256 Test Audit ID:** `dbac04ac5648`
Cada notebook repite el bloque de partición y verifica este ID con un `assert`, así que cualquier cambio en el filtro, la semilla o el archivo hace fallar la ejecución.

### Prevención de fuga de datos

- Los vocabularios (`eng_word2idx`, `spa_word2idx`) se construyen **solo con `train_pairs`**.
- Las palabras de validación y test que no están en el vocabulario de entrenamiento se mapean a `<unk>`.
- `test_pairs` no se usa para entrenar, ajustar hiperparámetros, elegir épocas ni hacer early stopping; solo se usa en la evaluación final.
- La normalización (minúsculas, sin acentos, sin puntuación) usa una única función, `clean_text`, aplicada igual al entrenamiento y al cálculo de BLEU de los cuatro modelos.

### Vocabularios y palabras desconocidas

Vocabularios con frecuencia mínima de 2 (incluyen `<pad>`, `<unk>`, `<sos>`, `<eos>`):

| | Inglés | Español |
|---|---|---|
| Tamaño del vocabulario | 5 453 | 8 027 |
| `<unk>` en train | 1.17 % | 2.71 % |
| `<unk>` en validation | 1.96 % | 4.39 % |
| `<unk>` en test | 2.07 % | 4.37 % |

Las tasas de `<unk>` son mayores en validation y test porque el vocabulario se construye solo con train.

### Limitación conocida: oraciones repetidas entre train y test

Tatoeba contiene varias traducciones al español para una misma oración en inglés. Como resultado, **564 de 3 642 oraciones de test (15.5 %)** tienen una fuente en inglés que también aparece en train (con otra traducción posible al español). La partición no se modificó, por requerimiento del protocolo. Esto puede favorecer a los modelos con mayor capacidad de memorización, por lo que en la evaluación se reporta, además de la tabla oficial, el BLEU sobre el subconjunto de test cuya fuente no aparece en train.


## Modelo A: BiLSTM Encoder–Decoder con atención (desde cero)

**Implementación:** PyTorch, en `src/models_a.py`. Notebook: `notebooks/01_modelo_A_bilstm_atencion.ipynb`.

### Arquitectura

- **Encoder:** embedding (`padding_idx=0`) + `nn.LSTM` bidireccional de 1 capa, con `pack_padded_sequence` / `pad_packed_sequence` para ignorar el padding.
- **Puente:** los estados finales forward y backward (2H) se concatenan y se proyectan a H (capa lineal + `tanh`) para inicializar el decoder.
- **Atención de producto punto (estilo Luong):** las salidas del encoder se proyectan a la dimensión del decoder; los scores se enmascaran en las posiciones de padding antes del softmax. El contexto se calcula como `c_i = Σ_j α_ij h_j^e`.
- **Decoder:** LSTM autorregresivo de 1 capa; se combinan `[c_i ; h_i]` con una capa lineal + `tanh`, y una capa final produce los logits sobre el vocabulario en español.
- **Entrenamiento:** teacher forcing, con el target desplazado un paso (`tgt_in` / `tgt_out`).

### Hiperparámetros

| Parámetro | Valor |
|---|---|
| Embedding / hidden | 256 / 256 |
| Dropout | 0.3 |
| Optimizador | Adam, lr = 1e-3 |
| Gradient clipping | 1.0 |
| Batch | 64 (agrupado por longitud) |
| Precisión | mixed precision (fp16) |
| Pérdida | CrossEntropy, `ignore_index=0`, promediada por token |
| Early stopping | paciencia 5 sobre `val_loss` (máx. 30 épocas) |
| Semilla | 23 |
| **Parámetros entrenables** | **7,683,419** |

### Resultados de entrenamiento

| Métrica | Valor |
|---|---|
| Mejor época | 18 |
| Train loss en la mejor época | 1.2022 |
| Val loss (mejor) | 1.8355 (perplejidad ≈ 6.3) |
| Parada por early stopping | época 23 |
| Tiempo por época (GPU) | ≈ 8 s |

![Curvas de aprendizaje del Modelo A](figures/curvas_modeloA.png)

**Diagnóstico:** la validación converge hacia la época 18 y se mantiene plana (≈ 1.83–1.85) hasta el final, mientras la pérdida de entrenamiento sigue bajando hasta 1.06. La brecha entre ambas crece de casi 0 (época 7) a ≈ 0.8 (época 23), señal de sobreajuste moderado. Para la evaluación se usa el checkpoint de la mejor época (`modeloA_best`). La pérdida de train se mide con dropout activo y la de validación sin él.

### Verificación preliminar en validación

Evaluación rápida con decodificación greedy (`max_len = 60`) sobre las primeras 500 oraciones de **validación** (el conjunto de test no se usó):

| Conjunto | BLEU (sacrebleu) |
|---|---|
| 500 oraciones de validación | 35.94 |
| Solo oraciones cuya fuente no aparece en train (432/500) | 34.54 |

- Las oraciones con fuente repetida en train inflan ligeramente el BLEU (≈ 1.4 puntos).
- 159 tokens `<unk>` aparecen en las salidas (3.3 % de las palabras generadas). Para el BLEU, `<unk>` se cuenta como un solo token (`unk`); sin esa regla, `sacrebleu` lo divide en tres tokens (`<`, `unk`, `>`), lo que infla la longitud de la hipótesis y penaliza el BLEU (33.77 sin la regla). En la evaluación final la regla se aplica a través de `clean_text`, que elimina los signos `<` y `>` en las predicciones de los cuatro modelos.

Ejemplos (validación, texto normalizado):

| | Texto |
|---|---|
| EN | Tom told me he was able to speak three languages. |
| Referencia | tom me dijo que era capaz de hablar tres idiomas |
| Modelo A | tom me dijo que estaba capaz de hablar tres idiomas |
| EN | I looked for the key under the welcome mat and in the nearby flower pot. |
| Referencia | busque la llave bajo la alfombra de bienvenida y en la maceta de al lado |
| Modelo A | busque por la llave debajo del rio `<unk>` y en el cruce `<unk>` |

El primer ejemplo muestra una confusión ser/estar; el segundo, el efecto de las palabras raras (`welcome mat`, `flower pot`) en un vocabulario a nivel de palabra, que caen en `<unk>` y llevan al decoder a generar texto incorrecto.

> Estos resultados son preliminares y de validación. La evaluación oficial en test (Tabla 1) se hizo una sola vez, tras entrenar los cuatro modelos (ver *Resultados en test*).

**Atención (test):** el mapa de calor del Modelo A muestra una alineación casi diagonal y muy concentrada (pesos ≈ 1.0 en un solo token de entrada por palabra generada). Permite ver un error típico: *"knew how to"* se alinea de forma literal con *"conocia a"*, en lugar de *"sabía"*.

![Atención del Modelo A](figures/modelo_a_atencion.png)

## Modelo B: Transformer compacto (desde cero)

**Implementación:** PyTorch, en `src/transformer.py`. Notebook: `notebooks/02_modelo_b_transformer_compacto.ipynb`.

| Parámetro | Valor |
|---|---|
| `d_model` / `num_heads` / `d_ff` / capas | 128 / 4 / 512 / 2 |
| Dropout | 0.1 |
| `PositionalEmbedding` | matriz de forma `(1, 256, 128)`, sumada a lo largo de `x.size(1)` (`batch_first=True`) |
| Optimizador | Adam, lr = 1e-3, betas (0.9, 0.98), eps 1e-9 |
| Scheduler | `ReduceLROnPlateau` (factor 0.5, paciencia 2) sobre `val_loss` |
| Épocas | 25, sin early stopping (se guarda el mejor checkpoint por `val_loss`) |
| Otros | gradient clipping 1.0, mixed precision |
| **Parámetros entrenables** | **3,686,619** |

**Entrenamiento:** la validación mejora hasta la época 16 (val loss 1.8109, perplejidad 6.12) y después sube hasta 1.9088 en la época 25, mientras la pérdida de entrenamiento baja a 0.54. Es sobreajuste claro; el modelo evaluado en test es el checkpoint de la época 16. Tiempo por época ≈ 14 s (Tesla T4).
![Curvas del Modelo B](figures/modelo_b_curvas.png)

![Atención del Modelo B](figures/modelo_b_atencion.png)

## Modelo C: Transformer base (desde cero)

**Implementación:** misma clase que el Modelo B (`src/transformer.py`), escalada. Notebook: `notebooks/03_modelo_c_transformer_base.ipynb`.

| Parámetro | Valor |
|---|---|
| `d_model` / `num_heads` / `d_ff` / capas | 512 / 8 / 2048 / 6 |
| Dropout | 0.1 |
| `PositionalEmbedding` | matriz de forma `(1, 256, 512)` |
| Optimizador | Adam, lr = 1e-4, betas (0.9, 0.98), eps 1e-9, sin scheduler |
| Épocas | 20 |
| Otros | gradient clipping 1.0, mixed precision |
| **Parámetros entrenables** | **55,158,107** |

**Entrenamiento:** la validación baja de forma sostenida hasta la época 19 (val loss 2.5008, perplejidad 12.19) y se aplana en la 20 (2.5052), con el train en 1.62 (brecha ≈ 0.88). La mejora por época se vuelve muy lenta, pero el modelo queda lejos de B (1.81): con lr 1e-4 constante y sin warmup, el Transformer base optimiza despacio. Tiempo por época ≈ 57 s (Tesla T4).

![Curvas del Modelo C](figures/modelo_c_curvas.png)

![Atención del Modelo C](figures/modelo_c_atencion.png)

> **Nota de comparación B vs C:** además de la capacidad, difieren en el learning rate (1e-3 con scheduler frente a 1e-4 constante) y en las épocas (25 frente a 20), así que la diferencia entre ambos no se puede atribuir solo al tamaño del modelo.


## Modelo D: Transfer Learning y Fine-Tuning (preentrenado)

**Modelo base:** `Helsinki-NLP/opus-mt-en-es` (MarianMT, Transformer encoder–decoder con tokenizador SentencePiece propio, ≈ 78 M de parámetros). Notebook: `notebooks/04_ModeloD_TransferLearning.ipynb`.

**Datos:** las mismas particiones del protocolo. Para entrenar se usa el texto original (sin `clean_text`), con un máximo de 128 subpalabras (0 muestras truncadas en train). Batch de 32 en train y 64 en validación. La regla de vocabularios solo-train aplica a los modelos desde cero; el Modelo D hereda el vocabulario preentrenado del modelo base.

### Configuraciones exploradas

Se probaron dos configuraciones con la misma base de optimización: AdamW, warmup lineal del 10 % con decaimiento lineal, weight decay 0.01 (sin aplicarlo a biases ni LayerNorm), gradient clipping 1.0, precisión mixta fp16, 3 épocas y semilla 23.

| Config. | Learning rate | Capas entrenables | Parámetros entrenables | Tiempo/época |
|---|---|---|---|---|
| D-1 | 5e-5 | Todo el modelo | 77,943,296 | ≈ 105 s |
| D-2 | 2e-5 | Solo el decoder (embeddings y encoder congelados) | 25,486,336 | ≈ 64 s |

Al congelar los embeddings compartidos también queda fija la capa de salida, porque están atados.

### Resultados en validación

| Modelo | Mejor época | Val loss | BLEU val (500 oraciones) |
|---|---|---|---|
| Zero-shot (sin entrenar) | n/a | 0.6997 | 54.64 |
| D-1 | 2 | 0.5718 | 56.55 |
| **D-2 (seleccionada)** | 3 | **0.5613** | **57.13** |

Pérdida por época:

| Config. | Época | Train loss | Val loss |
|---|---|---|---|
| D-1 | 1 / 2 / 3 | 0.6107 / 0.4508 / 0.3497 | 0.5756 / 0.5718 / 0.5787 |
| D-2 | 1 / 2 / 3 | 0.6087 / 0.5474 / 0.5193 | 0.5687 / 0.5614 / 0.5613 |

![Curvas de aprendizaje del Modelo D](figures/curvas_modeloD.png)

**Diagnóstico:**
- **D-1** empieza a sobreajustar desde la época 3: la pérdida de entrenamiento sigue bajando (brecha train–val ≈ 0.23) y la de validación sube. Su mejor checkpoint es el de la época 2.
- **D-2** converge de forma estable: la validación se aplana en la época 3 y la brecha es mucho menor (≈ 0.04). Congelar el encoder y los embeddings actúa como regularización y reduce a un tercio los parámetros entrenables y cerca de un 40 % el tiempo por época.
- Respecto al zero-shot, el fine-tuning aporta +1.9 BLEU (D-1) y +2.5 BLEU (D-2), con una reducción de la pérdida de validación de ≈ 18–20 %.
- Un bootstrap pareado sobre las 500 oraciones de validación (1000 remuestreos) muestra que D-2 supera a D-1 en el 81.2 % de los casos: es una ventaja consistente, pero no concluyente.

**Selección:** se eligió D-2 usando únicamente validación (pérdida y BLEU); `test_pairs` no se utilizó. Su checkpoint (`modeloD_D2_best`) es el que se evaluó en test (ver *Resultados en test*).

### Limitaciones

- Los modelos `opus-mt` se entrenaron con datos de OPUS, que incluyen Tatoeba, por lo que el modelo base podría haber visto oraciones de nuestras particiones (incluida la de test). No se puede descartar y se tiene en cuenta al interpretar su ventaja.
- La pérdida de D está medida en subpalabras y la de A en palabras, así que no son directamente comparables entre modelos; solo se comparan las curvas dentro de cada modelo.
- El BLEU de validación es preliminar (500 oraciones, decodificación greedy). La pérdida zero-shot se calculó en fp32 en CPU, mientras las demás pérdidas usaron fp16 en GPU.

## Resultados en test

Evaluación única sobre `test_pairs` (3,642 pares) con el checkpoint elegido por validación en cada modelo, usando la misma función (`src/eval_utils.py`, notebook `notebooks/05_Evaluacion_A_D.ipynb`): decodificación greedy con `max_len = 64`, `clean_text` aplicada a predicciones y referencias, y BLEU con `sacrebleu`. Los cuatro modelos se entrenaron y midieron en la misma GPU (Tesla T4, Google Colab).

| Métrica | Mod. A (BiLSTM+Attn) | Mod. B (Transf. Comp.) | Mod. C (Transf. Base) | Mod. D (Fine-Tuning, D-2) |
|---|---|---|---|---|
| Corpus BLEU global | 34.31 | 36.52 | 18.89 | **57.83** |
| BLEU oraciones medias, 8–18 pal. (n = 3,611) | 34.56 | 36.76 | 19.16 | **57.78** |
| BLEU oraciones largas, > 18 pal. (n = 31) | 24.05 | 25.05 | 6.38 | **58.78** |
| BLEU en fuentes no vistas en train (n = 3,078) | 33.77 | 35.69 | 17.37 | **58.96** |
| Loss en test | 1.8359 | 1.7970 | 2.5134 | 0.5363 * |
| Perplejidad en test | 6.27 | 6.03 | 12.35 | 1.71 * |
| Parámetros entrenables | 7,683,419 | 3,686,619 | 55,158,107 | 25,486,336 ** |
| Tiempo / época (s, T4) | 8.3 | 14.0 | 57.4 | 64.0 *** |
| Latencia (ms/oración, T4) | 9.63 | 40.14 | 97.65 | 123.32 |

\* La pérdida y perplejidad de D son por subpalabra (vocabulario SentencePiece); las de A, B y C son por palabra, por lo que no son comparables entre sí.
\*\* D-2 entrena solo el decoder; el modelo completo tiene ≈ 77.9 M de parámetros.
\*\*\* D usa batch de 32 (A, B y C usan 64).

**Lectura de los resultados**

- **Transfer learning:** el modelo preentrenado supera por más de 21 puntos de BLEU al mejor modelo entrenado desde cero (57.83 contra 36.52), con solo 3 épocas de ajuste fino.
- **Sesgo inductivo y capacidad:** el Transformer compacto (B) supera al BiLSTM con atención (A) en BLEU (+2.2) y en pérdida, con la mitad de parámetros. El Transformer base (C), a pesar de tener 7 veces más parámetros que A y 15 veces más que B, queda muy por debajo: con lr 1e-4 constante y 20 épocas su validación converge muy lentamente (mejor época 19, val loss 2.5008), así que su resultado refleja un modelo no optimizado, no el límite de la arquitectura. B y C además difieren en optimizador (lr 1e-3 con scheduler frente a 1e-4 constante).
- **Fuentes repetidas en train (15.5 % de test):** quitarlas baja el BLEU en 0.54 (A), 0.83 (B) y 1.52 (C), y no lo baja en D. Es consistente con cierta memorización en los modelos desde cero, pero cada modelo se entrenó una sola vez.
- **Oraciones largas:** solo 31 oraciones de test superan las 18 palabras, por lo que el BLEU de esa fila es muy ruidoso y no permite conclusiones firmes.
- **Costo:** A es el más rápido en inferencia (9.6 ms/oración) y D el más lento (123 ms, al incluir tokenización y el `generate` de HuggingFace); entre los modelos desde cero, C es unas 10 veces más lento que A.
- **Variabilidad:** B y C se entrenaron más de una vez y el BLEU de C varió en ≈ 0.7 puntos entre corridas, por lo que diferencias pequeñas no son concluyentes.

## Análisis cualitativo de errores

Se compararon los cuatro modelos en 5 oraciones de test, elegidas con una regla fija antes de ver resultados (`get_qualitative_indices`): 2 de longitud media (10–15 palabras, índices 3 y 32) y 3 largas (> 20 palabras, índices 172, 2375 y 3360). Las salidas de A, B y C aparecen normalizadas (minúsculas, sin acentos ni puntuación), porque se entrenaron con texto limpio; D genera texto original. Para el BLEU, ambas se normalizan con `clean_text`.

<details>
<summary>Ver las 5 oraciones con la salida de los 4 modelos</summary>

**[1]** (idx 3, 14 palabras)
- EN: Tom asked Mary if she knew how to play that song on the flute.
- REF: Tom le preguntó a Mary si sabía cómo tocar esa canción en flauta.
- Mod. A: tom le pregunto a mary si conocia a tocar esa cancion sobre la flauta
- Mod. B: tom le pregunto a mary si sabia tocar esa cancion en la flauta
- Mod. C: tom le pregunto a mary si sabia tocar la flauta en la flauta
- Mod. D: Tom le preguntó a Mary si sabía tocar esa canción en la flauta.

**[2]** (idx 32, 10 palabras)
- EN: I was asked to show my passport at the border.
- REF: Me pidieron que enseñara mi pasaporte en la frontera.
- Mod. A: me dijeron que <unk> mi pasaporte en la frontera
- Mod. B: me pidio que <unk> mi pasaporte en la frontera
- Mod. C: le pedi a mi pasaporte delante de la estacion
- Mod. D: Me pidieron que mostrara mi pasaporte en la frontera.

**[3]** (idx 172, 22 palabras)
- EN: I've heard that it's impossible to sound like a native speaker unless one starts speaking the language before the age of twelve.
- REF: Oí que es imposible sonar como un hablante nativo a menos que uno empiece a hablar la lengua antes de los doce años.
- Mod. A: he oido que es imposible sonar como un hablante nativo a menos un sitio hablando antes de doce doce
- Mod. B: he oido que es imposible sonar como un hablante nativo que come a la edad menos una edad antes de una vez a la nuestra edad
- Mod. C: he oido ser una forma de aprender como un hablante nativo como a la lengua de como a los nativo
- Mod. D: He oído que es imposible sonar como un hablante nativo a menos que uno empiece a hablar el idioma antes de los doce años.

**[4]** (idx 2375, 21 palabras)
- EN: As soon as I can get my son to scan our family photos, I'll upload some of them to our website.
- REF: Tan pronto como pueda hacer que mi hijo escanee nuestras fotos familiares, subiré algunas a nuestro sitio web.
- Mod. A: tan pronto como pueda llegar a <unk> a nuestra familia <unk> a nuestra familia
- Mod. B: tan pronto como pueda llegar a mi hijo a nuestra familia <unk> nuestras fotos a nuestro sitio web y espero que te <unk>
- Mod. C: como yo tan <unk> como mi hijo pueda hacer mis <unk> en nuestra casa de mis hijos en nuestra casa
- Mod. D: Tan pronto como consiga que mi hijo escanee las fotos de nuestra familia, subiré algunas de ellas a nuestro sitio web.

**[5]** (idx 3360, 25 palabras)
- EN: The Australian Prime Minister has said that he does not intend to engage in megaphone diplomacy with Egypt over the jailing of an Australian journalist.
- REF: El primer ministro australiano ha dicho que no va a iniciar una escaramuza diplomática por el encarcelamiento de un periodista australiano.
- Mod. A: el primer primer ministro ha dicho que no quiere estar de <unk> en <unk> con egipto sobre un <unk> de una <unk> <unk> con egipto sobre un <unk> de una <unk> <unk> con egipto sobre un <unk> de una <unk> <unk> con egipto sobre un <unk> de una <unk> <unk> con egipto sobre un <unk> de una <unk> <unk> con egipto sobre un <unk>
- Mod. B: el primer ministro ha dicho que no quiere pensar en <unk> en <unk> con un <unk> de egipto
- Mod. C: el <unk> <unk> <unk> <unk> ha <unk> a tom en una <unk> que no ha <unk> en un <unk>
- Mod. D: El Primer Ministro australiano ha dicho que no tiene intención de participar en la diplomacia de megáfonos con Egipto por el encarcelamiento de un periodista australiano.


</details>

### Resumen

| # | Palabras | Modelo A | Modelo B | Modelo C | Modelo D |
|---|---|---|---|---|---|
| 1 | 14 | error de significado | correcta | repite y omite | correcta |
| 2 | 10 | `<unk>` + cambio de sentido | `<unk>` en el verbo | alucinación | correcta |
| 3 | 22 | se degrada tras la 1.ª cláusula | se degrada tras la 1.ª cláusula | colapsa | fiel |
| 4 | 21 | `<unk>`, omite y repite | `<unk>`, error y añade texto | colapsa | fiel (parafrasea) |
| 5 | 25 | bucle hasta `max_len` | trunca, `<unk>` | casi todo `<unk>` | fiel (literal) |

### Hallazgos

**1. Vocabulario a nivel de palabra (A, B, C).** En las oraciones 2, 4 y 5, A y B generan `<unk>` en tramos donde la traducción correcta requiere palabras raras. Se verificó contra el vocabulario de entrenamiento (frecuencia mínima de 2): *escanee* (0 apariciones en train), *megáfonos* (0), *encarcelamiento* (1) y *mostrara* (1) quedaron fuera del vocabulario, por lo que A, B y C no pueden producirlas. En la oración 2, la forma que D genera (*mostrara*) es una de ellas; la de la referencia (*enseñara*, 3 apariciones) sí está en el vocabulario, pero ningún modelo desde cero la elige. La correspondencia exacta entre cada `<unk>` de la salida y cada palabra concreta es una inferencia, no un alineamiento verificado. La tasa de `<unk>` en test es de ≈ 4.4 % en español. D usa subpalabras (SentencePiece), puede componer *mostrara* o *escanee* aunque sean raras, y no genera `<unk>` en ninguna de las 5.

**2. Degradación en oraciones largas (A y B).** En las oraciones 3 y 4, A y B traducen bien el primer tramo (*"he oído que es imposible sonar como un hablante nativo"*, *"tan pronto como pueda…"*) y se desvían después: A deja la condición final en *"a menos un sitio hablando antes de doce doce"*, y B inventa *"que come a la edad menos una edad…"* y añade *"y espero que te <unk>"*, un texto que no está en la fuente. Es coherente con la acumulación de errores de la generación autorregresiva con teacher forcing: tras un token equivocado, el decoder condiciona en su propia salida errónea (exposure bias). Los modelos pequeños, entrenados con solo 29 mil pares, tienen poca capacidad para recuperarse.

**3. Repeticiones y bucles (A y C).** En la oración 5, A cae en un bucle (*"con egipto sobre un <unk> de una <unk> <unk>"* repetido) y solo se detiene al llegar a `max_len = 64`: la decodificación greedy no incluye ningún mecanismo contra repeticiones y la atención vuelve a las mismas posiciones de la fuente sin cobertura. C repite *"la flauta en la flauta"* en la oración 1 y *"como"* en la 3.

**4. El Modelo C está poco optimizado.** Sus salidas son fluidas a tramos pero poco ancladas a la fuente: *"le pedí a mi pasaporte delante de la estación"* (oración 2), o la aparición de *"tom"* en la oración 5, que no está en la frase. Es consistente con su pérdida de validación (2.50 frente a 1.81 de B) y con que, tras 20 épocas con lr 1e-4, la atención cruzada aún no se alinea bien con la entrada. Con 55 M de parámetros y el presupuesto de entrenamiento usado, su desempeño refleja falta de convergencia, no solo el límite de la arquitectura.

**5. Errores de A y B en oraciones medias.** En la oración 1, A traduce *"knew how to"* como *"conocía a"*; el mapa de atención de A (ver arriba) muestra la alineación literal de *knew→conocia* y *how→a*, que explica el error. B resuelve bien la misma estructura (*"sabía tocar"*), señal de que la autoatención capta mejor la dependencia entre *knew how to* y el verbo siguiente en esta oración, aunque una sola oración no basta para generalizarlo. En la oración 2, A cambia el sentido (*"me dijeron que…"* en vez de *"me pidieron que…"*) y B conserva el sentido, con una conjugación incorrecta (*"pidió"*).

**6. D acierta por el preentrenamiento, y sus diferencias con la referencia son paráfrasis válidas.** D es fiel en las cinco: resuelve el subjuntivo (*mostrara*), las cláusulas largas y el modismo *megaphone diplomacy* (*"diplomacia de megáfonos"*, traducción literal). Sus discrepancias con la referencia son sinónimos o reformulaciones (*idioma* en vez de *lengua*, *consiga que* en vez de *pueda hacer que*, la oración 5 contra la traducción libre *"escaramuza diplomática"*). Como el BLEU mide solapamiento de n-gramas, subestima la calidad real de D en estos casos.

### Cautelas

- Cinco oraciones ilustran patrones, no los miden; los números de la tabla de resultados son la evidencia cuantitativa.
- Los modelos `opus-mt` se entrenaron con datos de OPUS, que incluyen Tatoeba. Que D reproduzca casi literalmente la referencia en la oración 3 no se puede distinguir de una posible memorización.
- Las explicaciones de los errores son hipótesis coherentes con lo observado (y con los mapas de atención en el caso de A), no experimentos controlados.

## Reproducción

1. **Entorno:** Google Colab con GPU (los resultados se obtuvieron en una Tesla T4). Clonar el repositorio e instalar dependencias: `pip install -r requirements.txt`.
2. **Datos:** cada notebook descarga `spa.txt` (ManyThings) y ejecuta el bloque oficial de partición; un `assert` verifica el SHA-256 `dbac04ac5648`, por lo que no hace falta compartir los datos.
3. **Persistencia:** los notebooks montan Google Drive y guardan checkpoints e historiales (`*_best.pt`, `*_last.pt`) en la carpeta `PROYECTO FINAL NLP - ntm-en-es`. Los pesos no se versionan en GitHub (superan el límite de tamaño); están disponibles en: **[COMPLETAR: enlace a la carpeta compartida de Drive]**.
4. **Orden de ejecución:** `01_modelo_A_bilstm_atencion` → `02_modelo_b_transformer_compacto` → `03_modelo_c_transformer_base` → `04_ModeloD_TransferLearning` → `05_Evaluacion_A_D` (carga los checkpoints, evalúa los cuatro modelos en test una sola vez y genera `results/tabla_1.csv` y los `*_metrics.json`).
5. **Sin reentrenar:** con los checkpoints en Drive basta ejecutar el notebook 05 para reproducir la Tabla 1 y las figuras.

## Estado del proyecto

| Componente | Estado |
|---|---|
| Datos, protocolo y auditoría (SHA-256) | Completado |
| Modelo A: BiLSTM + atención | Entrenado |
| Modelo B: Transformer compacto | Entrenado |
| Modelo C: Transformer base | Entrenado |
| Modelo D: fine-tuning | Entrenado |
| Evaluación en test y Tabla 1 | Completado |
