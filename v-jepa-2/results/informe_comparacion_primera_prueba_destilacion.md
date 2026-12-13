# Informe comparativo — Primera prueba de destilación ReID (Nivel 3)

**Fecha:** 2026-12-12  
**Evaluación:** Barrido completo del cascade (`run_stage2`) en CPU sobre los 3 clips de tienda (`clip_tienda_1`, `clip_tienda_2`, `clip_tienda_3`) comparando el **Maestro** (`facebook/dinov2-small`) contra el **Estudiante destilado** (`results/student_reid_ts.pt`).

---

## 1. Protocolo común de ambas corridas

* **Detector (Nivel 2):** `yolo11` (`yolo11n-seg.pt`), `imgsz=640`, `conf=0.35`, `iou=0.70`, `device=cpu`, `prompts=['person']`.
* **Gate de movimiento (Nivel 1):** MOG2 (`min_area_frac=0.0016`, `warmup=30`, `flicker_fg_ratio=0.5`, `cv_threads=1`).
* **Tracking y conteo:** `bytetrack.yaml` (`min_hits=3`, `max_age=30`), línea normalizada `[(0.35, 0.0), (0.35, 1.0)]`.
* **ReID (Nivel 3):** `umbral=0.50`, `ventana_s=30.0`, `usar_mascara=False`.
* **Cobertura idéntica de detección:** `5,838` frames totales (`5,748` útiles), `4,974` frames analizados por el Nivel 2 (`86.53 %`) y **`19,754` cajas** detectadas (`conf_media = 0.661`) en ambas corridas.

> **Nota sobre la etiqueta de recurso en los reportes:** `CostTracker` registra los tiempos del detector y del ReID bajo el campo `gpu_ms_*` por diseño del esquema, pero en las dos corridas `protocolo.device = "cpu"`; todos los tiempos reportados aquí corresponden a ejecución en **CPU**.

---

## 2. Tabla comparativa de rendimiento

### 2.1 Resumen global (3 clips de tienda)

| Métrica | Maestro (`facebook/dinov2-small`) | Estudiante (`results/student_reid_ts.pt`) | Diferencia / Mejora |
|---|---|---|---|
| **Peso del modelo ReID en disco** | ~85 MB (pesos HF `fp32`) | **4.39 MB** (`4,605,563` B) | **−94.8 %** (~19.4× menor) |
| **Dependencias ReID en runtime** | `torch` + `transformers` | `torch` + `torchvision` (TorchScript) | Sin `transformers` ni caché HF |
| **Latencia Nivel 3 (ms totales CPU)** | `457,697.39 ms` (`457.70 s`) | **`32,626.99 ms`** (`32.63 s`) | **−425.07 s (−92.87 %)** |
| **Latencia Nivel 3 (ms/frame analizado)** | `92.018 ms/frame` | **`6.560 ms/frame`** | **−92.87 % (14.03× más rápido)** |
| **Peso del ReID sobre el wall time total** | `11.60 %` (`457.7 s / 3,946.7 s`) | **`0.90 %`** (`32.6 s / 3,618.9 s`) | **−10.70 pp** |
| **Tiempo total de pared (`t_total_s`)** | `3,946.67 s` | **`3,618.93 s`** | **−327.74 s (−8.30 %)** |
| **Identidades únicas (`clip_tienda_1 / 2 / 3`)** | `10 / 23 / 11` | `4 / 11 / 6` | Subconteo respecto al Maestro |
| **Identidades únicas totales** | **`44`** *(ref. sin ReID: `218`)* | **`21`** | **−23 (−52.3 %)** *(sobrefusión)* |
| **Cajas por persona** | `449.0` | `940.7` | +109.5 % (tracks más largos/fusionados) |
| **Cruces de línea (entradas / salidas)** | **`11 / 19`** (`30` cruzaron) | **`7 / 11`** (`18` cruzaron) | **−4 entradas / −8 salidas** |
| **Identidades recuperadas por ReID** | **`211`** | **`236`** | **+25 (+11.8 %)** reenganches |

### 2.2 Desglose por clip

| Clip | Frames (N2) | Identidades Maestro | Identidades Estudiante | Entradas / Salidas (Maestro) | Entradas / Salidas (Estudiante) | Reenganches (Maestro → Estudiante) | Tiempo ReID CPU (Maestro → Estudiante) |
|---|---|---|---|---|---|---|---|
| `clip_tienda_1` | `2,576` (`2,339`) | `10` | `4` | `2 / 3` (`5` cruzaron) | `1 / 3` (`4` cruzaron) | `40` → **`46`** | `92,189.3 ms` → **`14,637.5 ms`** |
| `clip_tienda_2` | `1,452` (`1,267`) | `23` | `11` | `7 / 11` (`18` cruzaron) | `4 / 5` (`9` cruzaron) | `129` → **`141`** | `289,713.0 ms` → **`13,339.2 ms`** |
| `clip_tienda_3` | `1,810` (`1,368`) | `11` | `6` | `2 / 5` (`7` cruzaron) | `2 / 3` (`5` cruzaron) | `42` → **`49`** | `75,795.1 ms` → **`4,650.2 ms`** |
| **Total** | **`5,838` (`4,974`)** | **`44`** | **`21`** | **`11 / 19` (`30`)** | **`7 / 11` (`18`)** | **`211` → `236`** | **`457,697.4 ms` → `32,627.0 ms`** |

*(Fuentes: `v-jepa-2/results/reID=1/stage2_person_stats.json` y `stage2_person_report_1.md` para el Maestro; `v-jepa-2/results/stage2_person_stats.json` y `stage2_person_report.md` para el Estudiante; `v-jepa-2/results/reID=0/stage2_person_report_0.md` para la referencia sin ReID.)*

---

## 3. Análisis técnico de resultados

### 3.1 Ganancia computacional: reducción del `92.87 %` en latencia del ReID (`14×` más rápido)

* El Nivel 3 bajó de **`92.018 ms/frame`** (`457.70 s` acumulados) con `facebook/dinov2-small` a **`6.560 ms/frame`** (`32.63 s` acumulados) con `student_reid_ts.pt`, lo que representa una **reducción del 92.87 %** y una aceleración de **14.03×** en CPU.
* En el clip más denso (`clip_tienda_2`, con hasta `13` personas simultáneas y >120 reenganches), el costo del ReID cayó de `289.71 s` a `13.34 s` (**21.7×** más rápido).
* Con el modelo destilado en TorchScript (`4.39 MB`), el ReID deja de ser un cuello de botella relevante: pasa a consumir menos del **1 %** (`0.90 %`) del tiempo total del pipeline en CPU, dejando el presupuesto de cómputo concentrado casi por completo en el detector YOLO11 (`2,973 s` / `597.71 ms/frame`).

### 3.2 Diagnóstico del subconteo (`21` vs `44` identidades) y caída en cruces de línea (`18` vs `30`)

Aunque la detección fue exactamente la misma (`19,754` cajas), el Estudiante produjo menos de la mitad de identidades únicas que el Maestro (`21` vs `44`) y redujo el conteo por cruce de línea de `30` a `18`. Este comportamiento se debe a **sobrefusión de identidades** por tres causas acopladas:

1. **Baja separabilidad angular del alumno entrenado desde cero (`0.5568`):**
   Al entrenarse 100 % offline con `weights=None` (`pretrained=False`) sobre `1,500` recortes en `35` épocas, `StudentReID` alcanzó una similitud coseno media de **`0.5568`** frente a los embeddings del Teacher (`reporte_destilacion_reid.md`). Sin filtros visuales preentrenados (ImageNet) ni pérdida contrastiva/relacional, el espacio de embeddings colapsa parcialmente hacia características globales compartidas (fondo de góndola, silueta genérica), elevando la similitud coseno entre personas **distintas**.
2. **Umbral fijo en `0.50` calibrado para el Maestro:**
   En `v-jepa-2/results/reid_calibracion.json`, `umbral = 0.50` se eligió específicamente para la distribución de `dinov2-small` (`pos_media = 0.676`, `neg_media = 0.378`, `neg_p90 = 0.531`). Al usar ese mismo corte `0.50` sobre un Student cuya distribución de similitudes negativas está desplazada hacia arriba, muchos tracks nuevos superan `0.50` al compararse contra la galería de personas perdidas en los últimos `30 s`.
3. **Efecto cascada en `reenganches` y `ObjectCounter`:**
   El Estudiante ejecutó **`236` reenganches** (25 más que los `211` del Maestro). Cada falso reenganche asigna a una persona nueva un `track_id` viejo de alguien que salió de cuadro. Como `ContadorPersonas` (`core/perception/conteo.py`) contabiliza cada `track_id` una sola vez (`counted_ids`), cuando dos personas distintas quedan fusionadas bajo el mismo `track_id`, el cruce de línea de la segunda persona queda ignorado, reduciendo los cruces registrados (`18` vs `30`).

---

## 4. Próximos pasos recomendados

1. **Calibrar el umbral del Student sin reentrenar (`~0.70–0.75`):**
   * Correr la calibración automática sobre el artefacto actual para obtener su curva real de pares positivos vs negativos (`pos_p10` / `neg_p90`):
     ```bash
     AMTA_REID_MODELO=results/student_reid_ts.pt AMTA_DEVICE=cpu \
       python -m core.cascade.eval.calibrar_reid --clips clip_tienda_
     ```
   * Exponer `AMTA_REID_UMBRAL` en `core/cascade/config.py` / `core/perception/reid.py` y re-evaluar `run_stage2` con un umbral estimado en **`0.70–0.75`** para verificar cuánto se recupera el conteo (`44` identidades / `30` cruces) sin perder el `92.87 %` de ganancia de velocidad.
2. **Reentrenar el Student con pesos base preentrenados (objetivo $\cos \ge 0.80$):**
   * Precachear `MobileNet_V3_Small_Weights.DEFAULT` en `Dockerfile` (`TORCH_HOME=/opt/amta/torch`) o entrenar en Colab con `--pretrained`, aumentando `stride=12–15`, más clips diversos y añadiendo pérdida relacional intra-batch.
3. **Auditoría visual de las fusiones:**
   * Generar los 3 clips anotados con `visualizar.py` (en carpeta separada) para inspeccionar cuadro a cuadro en qué oclusiones exactas el Student está fusionando IDs distintos.
