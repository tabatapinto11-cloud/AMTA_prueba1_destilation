# Destilación de ReID (Nivel 3): `facebook/dinov2-small` → `MobileNetV3-Small` — Reporte Técnico

**Fecha:** 2026-12-11  
**Objetivo:** Comprimir el extractor de apariencia del Nivel 3 (`ReIdentificador`) para ejecución en tiempo real sobre hardware edge en CPU (cámaras IP / entornos sin GPU), eliminando la dependencia de `transformers` y minimizando el consumo de RAM y la latencia por recorte.

---

## 1. Inventario exacto de cambios en el código

La implementación de la Fase 1 de destilación del Nivel 3 involucró la creación del pipeline de entrenamiento/exportación y la adaptación del módulo de inferencia en producción:

| Archivo | Estado | Rol en la Fase 1 |
|---|---|---|
| `v-jepa-2/core/loop/distill_reid.py` | **Creado** (436 líneas) | Pipeline completo de extracción de recortes, generación de embeddings objetivo con el Teacher, entrenamiento de `StudentReID`, exportación TorchScript CPU (`results/student_reid_ts.pt`) y benchmark. |
| `v-jepa-2/core/perception/reid.py` | **Modificado** (`+66/-8` líneas vs `HEAD`) | Soporte nativo para cargar checkpoints `.pt` locales mediante `torch.jit.load` con preprocesamiento `torchvision`, sin importar `transformers`. |
| `v-jepa-2/results/student_reid_ts.pt` | **Generado** (`4,605,563` bytes) | Artefacto TorchScript trazado y congelado del modelo alumno listo para CPU. |

> **Nota sobre el workspace:** `v-jepa-2/core/cascade/config.py` ya tenía configurado `AMTA_DEVICE` con valor por defecto `"cpu"` antes de esta fase; el resto de archivos modificados en `git status` corresponden a corridas previas de evaluación del corpus y notebooks ajenos al módulo de destilación.

### 1.1 Funciones y clases clave agregadas en `v-jepa-2/core/loop/distill_reid.py`

* **`StudentReID(nn.Module)`**: backbone `torchvision.models.mobilenet_v3_small` con `classifier = nn.Identity()`, cabeza de proyección `nn.Linear(576, 384)` y normalización L2 (`F.normalize(emb, p=2, dim=1)`).
* **`_RecorteDataset(Dataset)`**: almacena los recortes crudos en `uint8` en memoria y aplica `Resize((224, 224), antialias=True)` + normalización ImageNet por ítem en `__getitem__` para evitar materializar tensores `float32` completos en RAM.
* **`extraer_recortes(...)`**: lee los videos de `corpus/` (`cargar_indice` con fallback a `raw/*.mp4`), ejecuta `Yolo11Detector` (`yolo11n-seg.pt`), recorta personas con `ReIdentificador._recorte` (`min_lado_px=24`), libera el detector y aplica submuestreo uniforme (`np.linspace`) si se superan los `--max-recortes`.
* **`calcular_embeddings_teacher(...)`**: instancia `ReIdentificador(ReIdConfig(modelo="facebook/dinov2-small"))`, calcula los embeddings objetivo `(N, 384)` en lotes y libera al Teacher junto con `gc.collect()`.
* **`_split_indices(...)`**: divide el dataset por `clip_id` cuando hay $\ge 2$ clips (evitando fuga temporal entre frames adyacentes de un mismo video), o de forma aleatoria si solo existe un clip.
* **`entrenar_student(...)`**: entrena `StudentReID` minimizando pérdida coseno con `DataLoader(..., batch_size=32, num_workers=0, pin_memory=False)` y conserva los pesos con mayor similitud coseno en validación.
* **`exportar_torchscript(...)`**: traza el mejor modelo en CPU con `torch.jit.trace(..., torch.randn(1, 3, 224, 224))`, aplica `torch.jit.freeze` (plegado de `BatchNorm2d` en convoluciones) y serializa a `results/student_reid_ts.pt`.
* **`benchmark_student(...)`**: carga el artefacto exportado directamente mediante `ReIdentificador(ReIdConfig(modelo=str(ruta_ts)), device="cpu")` y reporta peso en MB, latencia promedio por recorte en CPU (ms) y similitud coseno media contra el Teacher.

### 1.2 Integración de TorchScript en producción (`v-jepa-2/core/perception/reid.py`)

El cambio mantiene intacta la API pública de `ReIdentificador` (`procesar`, `reset`, `n_personas`) y la lógica de galería/reenganche:

1. **Lectura dinámica de `AMTA_REID_MODELO`:** `ReIdConfig.modelo` usa `field(default_factory=lambda: os.environ.get("AMTA_REID_MODELO", MODELO_POR_DEFECTO))`, permitiendo conmutar entre HuggingFace y un `.pt` local vía variable de entorno o configuración.
2. **Detección de formato y carga sin `transformers`:** `es_modelo_torchscript(modelo)` verifica si la ruta termina en `.pt`. En `ReIdentificador._cargar()`, cuando es `.pt`, valida la existencia del archivo, ejecuta `torch.jit.load(str(ruta), map_location=self.device).eval()`, asigna `self._proc = preprocesar_recortes` y **retorna antes de importar `transformers`**.
3. **Preprocesamiento e inferencia uniforme:** `preprocesar_recortes(recortes, imgsz=224)` convierte cada recorte `HxWx3 uint8` a tensor `CHW float32` en `[0, 1]`, redimensiona a `224x224` con `torchvision.transforms.Resize((224, 224), antialias=True)` y normaliza con `IMAGENET_MEAN = (0.485, 0.456, 0.406)` e `IMAGENET_STD = (0.229, 0.224, 0.225)`. En `_embeber()`, si `self._es_ts` es verdadero, ejecuta el grafo compilado y aplica `F.normalize(salida.float(), dim=1)`.
4. **Normalización segura de `device`:** `ReIdentificador.__init__` acepta `"cpu"`, `""`, `"0"` o `"cuda:0"` sin construir prefijos duplicados (`cuda:cuda:0`).

---

## 2. Arquitectura y método de destilación aplicado

### 2.1 Esquema Teacher–Student

| Componente | Teacher (`facebook/dinov2-small`) | Student (`StudentReID`) |
|---|---|---|
| **Familia / Arquitectura** | Vision Transformer (`ViT-S/14`, autoatención global sobre parches $14\times14$) | CNN depthwise-separable (`MobileNetV3-Small` + `Hardswish` + bloques Squeeze-and-Excitation) |
| **Parámetros / Peso en disco** | ~22M parámetros (~85 MB en `float32`) | ~1.1M parámetros efectivos (**4.39 MB** congelado en TorchScript) |
| **Entrada del modelo** | `[N, 3, 224, 224]` (`AutoImageProcessor`) | `[N, 3, 224, 224]` (`Resize` + `Normalize` ImageNet en `torchvision`) |
| **Extracción de vector** | Token `[CLS]` (`last_hidden_state[:, 0]`, dim `384`) | `avgpool` + `flatten` (`576`) $\rightarrow$ `nn.Linear(576, 384)` |
| **Salida final** | Embedding `float32` `(N, 384)` L2-normalizado | Embedding `float32` `(N, 384)` L2-normalizado |
| **Dependencias en runtime** | `torch` + `transformers` + caché HF | `torch` + `torchvision` (solo TorchScript) |

### 2.2 Función de pérdida y alineación geométrica

La transferencia de conocimiento se realiza mediante **destilación directa de embeddings (feature matching angular)** sobre el espacio unitario $\mathbb{S}^{383}$:

$$\mathcal{L}_{\text{cos}}(\hat{e}, e^{\text{T}}) = \frac{1}{B} \sum_{i=1}^{B} \left(1 - \frac{\hat{e}_i \cdot e_i^{\text{T}}}{\|\hat{e}_i\|_2 \, \|e_i^{\text{T}}\|_2}\right)$$

Implementado como `(1.0 - F.cosine_similarity(pred, yb, dim=1)).mean()`. Dado que tanto la salida del Student ($\hat{e}_i$) como la del Teacher ($e_i^{\text{T}}$) están L2-normalizadas, minimizar $1 - \cos(\theta_i)$ equivale a minimizar $\frac{1}{2}\|\hat{e}_i - e_i^{\text{T}}\|_2^2$ y optimiza exactamente la misma métrica de producto punto que usa `ReIdentificador._mejor_candidato` para reenganchar identidades tras una oclusión.

### 2.3 Protocolo e hiperparámetros de entrenamiento

* **Fuente de datos:** clips presentes en `v-jepa-2/corpus/raw/` (`clip_tienda_1.mp4`, `clip_tienda_2.mp4`, `clip_tienda_3.mp4`), muestreados a `stride=5` frames con detección mediante `Yolo11Detector` (`yolo11n-seg.pt`, `imgsz=640`, `conf=0.35`, `iou=0.70`, `prompts=("person",)`).
* **Control de RAM y tamaño del dataset:** tope `--max-recortes 1500` con submuestreo uniforme entre todos los recortes extraídos, `batch_size=32`, `num_workers=0`, `pin_memory=False` y recolección explícita (`gc.collect()`) tras descargar el detector y el Teacher.
* **Partición Train/Val:** split por `clip_id` (`val_frac=0.15`), dejando 2 clips en entrenamiento y 1 clip completo sin ver en validación.
* **Optimización offline:** `pretrained=False` (`weights=None`, inicialización aleatoria sin descarga desde PyTorch Hub), `epochs=35`, `AdamW(lr=1e-3, weight_decay=1e-4)` y `CosineAnnealingLR(T_max=35)`.

---

## 3. Análisis técnico de los resultados del benchmark

Resultados reportados por `python -m core.loop.distill_reid` sobre CPU en el contenedor Docker:

| Métrica | Teacher (`dinov2-small`) | Student (`student_reid_ts.pt`) | Observación |
|---|---|---|---|
| **Peso del artefacto en disco** | ~85 MB (pesos HF) | **4.39 MB** | Reducción de ~19× en disco y eliminación de `transformers` en memoria |
| **Latencia CPU por recorte** | — *(medida previa en cascada: `92.02 ms/frame` promedio de etapa)* | **64.23 ms/recorte** (`n=100`, batch=1) | Latencia acotada y determinista por recorte nuevo/refrescado |
| **Similitud coseno media vs Teacher** | `1.0000` (referencia) | **0.5568** (en `val`) | Insuficiente aún para igualar la separación del Teacher en cámara nueva |

### 3.1 Compresión de memoria (`4.39 MB` vs ~85 MB)

El paso de ViT-S/14 a `MobileNetV3-Small` congelado con `torch.jit.freeze` reduce el tamaño del modelo en disco en ~19× (`4.39 MB` verificados en `v-jepa-2/results/student_reid_ts.pt`). Más importante aún en edge CPU es la reducción de **huella de RAM en runtime**: al prescindir de `transformers`, de su tokenizer/processor y de los tensores intermedios de autoatención de 12 bloques ViT, el proceso de inferencia requiere únicamente `torch` + `torchvision` y un grafo estático de convoluciones `depthwise` muy liviano.

### 3.2 Latencia en CPU (`64.23 ms/recorte`)

En el reporte previo de cascada (`v-jepa-2/results/stage2_person_report.md`, `device=cpu`), el Nivel 3 con `dinov2-small` consumió `457,697.4 ms` sobre `4,974` frames (`92.018 ms/frame` amortizado entre frames sin re-embedding), mientras que el benchmark del Student mide la llamada **unitaria por recorte** (`batch=1`, que es el caso real cuando entra 1 track nuevo en escena) en **64.23 ms** incluyendo preprocesamiento + inferencia.

Aun así, `64.23 ms` para una `MobileNetV3-Small` a `224x224` indica margen claro de optimización en CPU:
* El cuello de botella no suele estar solo en los FLOPs del backbone (~56M MACs), sino en el **preprocesamiento por cada recorte** (`transforms.Resize((224, 224), antialias=True)` ejecutado en `float32` en PyTorch dentro de un bucle Python) y en la **falta de cuantización INT8** o configuración subóptima de hilos (`torch.get_num_threads()`) en el contenedor.

### 3.3 Diagnóstico de la similitud coseno (`0.5568`)

Un alineamiento coseno de **0.5568** frente al Teacher se explica por la combinación de tres factores del protocolo actual:

1. **Entrenamiento desde cero (`weights=None` / `pretrained=False`):** Aprender filtros visuales invariantes a iluminación, postura y ropa en 35 épocas a partir de pesos aleatorios sobre ~1,000–1,250 recortes efectivos de `train` es muy difícil para una CNN de ~1.1M parámetros. Sin representación visual previa de ImageNet, el modelo sobreajusta rápidamente a los colores/fondos específicos de los 2 clips de entrenamiento.
2. **Escasez y baja diversidad de escenas (`3` clips, split por `clip_id`):** Con solo 3 clips en `corpus/raw/`, el conjunto de entrenamiento contiene únicamente **2 cámaras/fondos**, mientras que la validación evalúa generalización **zero-shot** sobre la 3.ª cámara. Además, con `stride=5` muchos de los 1,500 recortes son cuadros casi consecutivos de las mismas pocas personas.
3. **Objetivo puramente punto-a-punto sin término relacional:** Minimizar solo `1 - cos_sim(student, teacher)` sobre embeddings absolutos en un espacio de 384 dimensiones con pocos ejemplos no fuerza explícitamente a preservar las distancias relativas entre pares de personas dentro del batch.

**Impacto directo en el umbral de ReID:** Según la calibración del Teacher en `v-jepa-2/results/reid_calibracion.json`, `dinov2-small` logra `pos_media = 0.676` (misma persona) vs `neg_media = 0.378` (personas distintas), con colas cruzándose entre `pos_p10 = 0.451` y `neg_p90 = 0.531` (umbral óptimo `0.50`). Con una alineación Student–Teacher de apenas `0.5568`, las proyecciones del Student aún presentan dispersión angular excesiva respecto al Teacher y el umbral `0.50` no es transferible directamente sin degradar el equilibrio entre reenganches y fusiones erróneas.

---

## 4. Recomendaciones accionables de mejora

### 4.1 Para superar `0.80` de similitud coseno frente al Teacher

1. **Precargar los pesos de `MobileNetV3-Small` en la imagen Docker (o entrenar con `--pretrained` en Colab):**
   * Replicar en `v-jepa-2/docker/Dockerfile` el patrón ya usado para `yolo11n-seg.pt` y `dinov2-small`: descargar `MobileNet_V3_Small_Weights.DEFAULT` en tiempo de `docker build` dentro de `TORCH_HOME=/opt/amta/torch` y exponer `ENV TORCH_HOME=/opt/amta/torch` (con `chmod -R a+rX`). De ese modo `--pretrained` funciona **100 % offline** en ejecución.
   * Alternativamente, correr `python -m core.loop.distill_reid --pretrained --epochs 50` en Colab T4 y copiar `results/student_reid_ts.pt` al entorno local/Docker. Partir de pesos ImageNet es la palanca de mayor impacto para llevar la similitud coseno por encima de `0.80`.

2. **Aumentar diversidad de datos sin disparar la RAM:**
   * Ingestar más clips variados en `corpus/raw/` (distintas cámaras, alturas e iluminación).
   * Aumentar `stride` de `5` a `12–15` frames para reducir recortes casi idénticos y aprovechar mejor el presupuesto de `--max-recortes`.
   * Para entrenar con `4,000–10,000` recortes en CPU/Docker sin OOM, serializar los recortes extraídos a disco temporal (archivos `.jpg` o `.npy` / `memmap`) durante `[1/4]` para que `_RecorteDataset` lea bajo demanda en lugar de retener miles de arrays en RAM.

3. **Agregar pérdida relacional intra-batch + proyección con cuello MLP:**
   * Añadir una pérdida de destilación relacional (RKD / matriz de Gram) al loss actual:
     $$\mathcal{L} = (1 - \cos(\hat{e}, e^{\text{T}})) + \lambda \, \|\hat{E}\hat{E}^\top - E^{\text{T}}(E^{\text{T}})^\top\|_F^2$$
     Esto fuerza al Student a reproducir las similitudes entre pares de personas dentro de cada batch, que es exactamente lo que determina el éxito del ReID.
   * Evaluar una cabeza ligeramente más expresiva durante entrenamiento (`Linear(576, 576) -> Hardswish -> Linear(576, 384)`), o entrenar `60–80` épocas si se parte de `weights=None`.

4. **Recalibrar y parametrizar el umbral en `config.py` / `reid.py`:**
   * Antes de desplegar `student_reid_ts.pt` en cascada, ejecutar la calibración propia sobre el alumno:
     ```bash
     AMTA_REID_MODELO=results/student_reid_ts.pt python -m core.cascade.eval.calibrar_reid
     ```
   * Actualmente `ReIdConfig.umbral` está fijo en `0.50` en `v-jepa-2/core/perception/reid.py` y `ReidCascadeConfig` en `v-jepa-2/core/cascade/config.py` no lo expone. Conviene añadir `AMTA_REID_UMBRAL` (default `"0.50"`) en `ReidCascadeConfig` / `ReIdConfig` y propagarlo al instanciar `ReIdentificador` en `runner.py` para poder ajustar el punto de corte sin editar código.

### 4.2 Para reducir la latencia en hardware edge CPU (`64.23 ms` $\rightarrow$ `< 20 ms/recorte`)

1. **Optimizar `preprocesar_recortes` en `v-jepa-2/core/perception/reid.py`:**
   * Reemplazar el resize por ítem en `float32` (`transforms.Resize` + `torch.stack`) por `cv2.resize(r, (224, 224), interpolation=cv2.INTER_LINEAR)` en `uint8` antes de construir un único tensor batch `(N, 3, 224, 224)`, convirtiendo a `float32` y normalizando de forma vectorizada en el batch completo.
2. **Evaluar resolución rectangular `128x256` (o `112x224`) para ReID de personas:**
   * Los recortes peatonales tienen relación de aspecto vertical (~1:2). Pasar de `224x224` (`50,176` px) a `128x256` (`32,768` px) o `96x192` (`18,432` px) reduce entre **35 % y 63 %** los MACs de la MobileNetV3 sin deformar en exceso la silueta de la persona (requiere re-trazar el Student con ese tamaño de entrada).
3. **Aplicar cuantización INT8 / `optimize_for_inference` para CPU:**
   * Probar `torch.jit.optimize_for_inference(frozen)` tras `torch.jit.freeze` (validando compatibilidad con `torch.jit.save` en `torch==2.4.1`) y cuantización estática INT8 (`qnnpack` en ARM / `fbgemm` en x86) para acelerar las capas convolucionales y la proyección `Linear(576, 384)` en CPU edge.
4. **Ajustar hilos de PyTorch CPU:**
   * Medir `torch.set_num_threads(...)` acorde a los núcleos físicos del dispositivo edge (en contenedores con límites de CPU, un número excesivo de hilos de OpenMP empeora la latencia por contención de caché).
