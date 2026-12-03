# PROYECTO FINAL INTEGRADOR: De Cero a Preentrenado: Evaluación Comparativa de Arquitecturas Sequence-to-Sequence en Machine Translation Neuronal

**Integrantes 1: Ian Roberto Rendón Berlanga - A01384161**
**Integrante 2: Gustavo Axel Huerta García - A00574308**

## Objetivo
El objetivo del proyecto es construir cuatro arquitecturas de aprendizaje profundo para la tarea de **Traducción Automática Neuronal (NMT)** del inglés al español (EN \rightarrow ES). A través de este estudio empírico, el equipo analizará el impacto del sesgo inductivo secuencial frente a los mecanismos de autoatención pura desde cero y la ganancia obtenida mediante Transfer Learning y ajuste fino (*Fine-Tuning*) a partir de los modelos preentrenados a gran escala.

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

Evaluación rápida con decodificación greedy (`max_len = 60`) sobre las primeras 500 oraciones de **validación** (el conjunto de test no se ha usado):
- Las oraciones con fuente repetida en train inflan ligeramente el BLEU (≈ 1.4 puntos: 35.94 vs 34.54).
- 
| Conjunto | BLEU (sacrebleu) |
|---|---|
| 500 oraciones de validación | 35.94 |
| Solo oraciones cuya fuente no aparece en train (432/500) | 34.54 |

- 159 tokens `<unk>` aparecen en las salidas (3.3 % de las palabras generadas). Para el BLEU, `<unk>` se reemplaza por `unk` antes de evaluar, de modo que cada token desconocido cuente como un solo error. Sin esa regla, `sacrebleu` lo divide en tres tokens (`<`, `unk`, `>`), lo que infla la longitud de la hipótesis y penaliza el BLEU (33.77 sin la regla). La misma regla se aplica a los modelos A, B y C.

- Las oraciones con fuente repetida en train inflan ligeramente el BLEU (≈ 1.3 puntos).
- 159 tokens `<unk>` aparecen en las salidas (3.3 % de las palabras generadas). La regla de conteo de `<unk>` para el BLEU final se fijará en la evaluación del Día 5.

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

> Estos resultados son preliminares y de validación. La evaluación oficial en test (Tabla 1) se hará una sola vez, tras entrenar los cuatro modelos.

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

**Entrenamiento:** la validación mejora hasta la época 16 (val loss 1.8293, perplejidad 6.23) y después sube hasta 1.9131 en la época 25, mientras la pérdida de entrenamiento baja de 0.86 a 0.55. Es sobreajuste claro; el modelo evaluado en test es el checkpoint de la época 16. Tiempo por época ≈ 8.8 s (RTX 4050 laptop).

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

**Entrenamiento:** la validación baja de 5.14 a 2.4990 (perplejidad 12.17) y todavía sigue bajando en la época 20, con el train en 1.60. **El modelo no llegó a converger** con este presupuesto (lr 1e-4 constante, 20 épocas); no se observa sobreajuste. Su rendimiento en test debe leerse como el de un modelo sin entrenar por completo, no como el límite de la arquitectura. Tiempo por época ≈ 44 s (RTX 4050 laptop).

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

**Selección:** se eligió D-2 usando únicamente validación (pérdida y BLEU); `test_pairs` no se utilizó. Su checkpoint (`modeloD_D2_best`) es el que se evaluará en test.

### Limitaciones

- Los modelos `opus-mt` se entrenaron con datos de OPUS, que incluyen Tatoeba, por lo que el modelo base podría haber visto oraciones de nuestras particiones (incluida la de test). No se puede descartar y se tiene en cuenta al interpretar su ventaja.
- La pérdida de D está medida en subpalabras y la de A en palabras, así que no son directamente comparables entre modelos; solo se comparan las curvas dentro de cada modelo.
- El BLEU de validación es preliminar (500 oraciones, decodificación greedy). La pérdida zero-shot se calculó en fp32 en CPU, mientras las demás pérdidas usaron fp16 en GPU.

## Resultados en test (parciales)

Evaluación única sobre `test_pairs` con el checkpoint elegido por validación. Los modelos A y D se evaluarán con la misma función.

| Métrica | Mod. A | Mod. B | Mod. C | Mod. D |
|---|---|---|---|---|
| Corpus BLEU global | pendiente | 36.41 | 19.57 | pendiente |
| BLEU oraciones medias (8–18 pal.) | pendiente | 36.66 | 19.79 | pendiente |
| BLEU oraciones largas (> 18 pal.) | pendiente | 25.14 | 7.32 | pendiente |
| BLEU en fuentes no vistas en train | pendiente | 35.67 | 17.94 | pendiente |
| Loss en test | pendiente | 1.8233 | 2.4958 | pendiente |
| Perplejidad en test | pendiente | 6.19 | 12.13 | pendiente |
| Parámetros entrenables | 7,683,419 | 3,686,619 | 55,158,107 | 25,486,336 (D-2) |
| Tiempo / época | ≈ 8 s (Colab) | ≈ 8.8 s (local) | ≈ 44 s (local) | ≈ 64 s (Colab) |
| Latencia (ms/oración) | pendiente | 25.61 | 88.12 | pendiente |

Los tiempos de A y D se midieron en Colab y los de B y C en una GPU local, así que no son directamente comparables; la latencia de los cuatro modelos se medirá en la misma máquina.

La brecha entre el BLEU global y el de fuentes no vistas es de 0.74 puntos en B y de 1.63 en C.

**Observaciones cualitativas (test):** el Modelo B pierde información en oraciones largas y repite palabras (por ejemplo, "pasaporte" varias veces); el Modelo C genera bucles de repetición y muchos `<unk>`, coherente con un modelo sin converger.

## Estado del proyecto

| Componente | Estado |
|---|---|
| Datos, protocolo y auditoría (SHA-256) | Completado |
| Modelo A: BiLSTM + atención | Entrenado |
| Modelo B: Transformer compacto | Pendiente |
| Modelo C: Transformer base | Pendiente |
| Modelo D: fine-tuning | Entrenado |
| Evaluación en test y Tabla 1 | Pendiente |
