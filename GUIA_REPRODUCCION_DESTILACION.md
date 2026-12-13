
# Guía de Reproducción y Avances: Destilación de ReID (Nivel 3)

## 1. Objetivo del Experimento
Reducir el consumo de memoria RAM y la latencia en CPU del módulo de Re-identificación (**Nivel 3**) para acercar el pipeline de tracking (`v-jepa-2`) a ejecución en tiempo real sobre hardware de borde / cámaras IP sin GPU dedicada.

- **Modelo Maestro (Teacher):** `facebook/dinov2-small` (~85 MB + dependencia de `transformers`, ~92.02 ms/frame en CPU).
- **Modelo Estudiante (Student):** `MobileNetV3-Small` + capa lineal proyectada a 384 dimensiones con normalización L2, exportado a **TorchScript** (`student_reid_ts.pt`, **4.39 MB**, **6.56 ms/frame** en CPU).

---

## 2. Cambios Realizados Respecto al Repositorio Original

1. **Nuevo script de entrenamiento y benchmark (`v-jepa-2/core/loop/distill_reid.py`):**
   - Extrae recortes de personas (`min_lado_px=24`, máximo 1,500 muestras por defecto para evitar saturar RAM en Docker) usando `Yolo11Detector`.
   - Calcula embeddings objetivo `(N, 384)` L2-normalizados en `float32` con `facebook/dinov2-small` y libera el maestro de memoria (`gc.collect()`).
   - Entrena `StudentReID` (`mobilenet_v3_small` offline con `weights=None`, `epochs=35`, `lr=1e-3`, `batch_size=32`, `num_workers=0`) minimizando la pérdida coseno `1 - F.cosine_similarity`.
   - Exporta el modelo compilado con `torch.jit.trace` + `torch.jit.freeze` a `v-jepa-2/results/student_reid_ts.pt` y ejecuta un benchmark de peso, latencia en CPU y similitud coseno.

2. **Soporte de inferencia TorchScript ligera (`v-jepa-2/core/perception/reid.py`):**
   - Cuando `AMTA_REID_MODELO` apunta a un archivo `.pt` local, omite la importación de `transformers` y carga directamente el modelo compilado mediante `torch.jit.load(..., map_location=self.device).eval()`, aplicando resize `224x224` y normalización ImageNet estándar con `torchvision`.

---

## 3. Ubicación de Entregables y Resultados

- **Modelo destilado compilado:** `v-jepa-2/results/student_reid_ts.pt` (4.39 MB).
- **Reporte de evaluación del Estudiante:** `v-jepa-2/results/stage2_person_report_student.md` y `v-jepa-2/results/resumen_clips_student.csv`.
- **Reporte comparativo (si fue generado) / Reporte actual:** `v-jepa-2/results/stage2_person_report.md`.
- **Videos anotados con el Maestro (`DINOv2`):** `v-jepa-2/results/videos_teacher_reid/` (`vis_clip_tienda_1.mp4`, `vis_clip_tienda_2.mp4`, `vis_clip_tienda_3.mp4`).
- **Videos anotados con el Estudiante (`MobileNetV3`):** `v-jepa-2/results/videos_student_reid/` (`vis_clip_tienda_1.mp4`, `vis_clip_tienda_2.mp4`, `vis_clip_tienda_3.mp4`).

---

## 4. Resumen de Resultados Medidos (CPU Intel i3 · 3 Clips de Tienda)

| Métrica | Maestro (`facebook/dinov2-small`) | Estudiante (`student_reid_ts.pt`) | Variación |
|---|---|---|---|
| **Peso en disco** | ~85 MB (+ `transformers`) | **4.39 MB** (autónomo) | **-94.8 %** |
| **Latencia Nivel 3 (ReID)** | 92.02 ms/frame (457.7 s total) | **6.56 ms/frame** (32.6 s total) | **-92.87 % (14x más rápido)** |
| **Similitud coseno vs Teacher** | 1.0000 (referencia) | **0.5568** | Margen de mejora |
| **Personas únicas (`clip 1 / 2 / 3`)** | 10 / 23 / 11 (**44 total**) | 4 / 11 / 6 (**21 total**) | Subconteo por umbral `0.5` |
| **Reenganches Nivel 3** | 211 | 236 | Fusión excesiva con umbral `0.5` |

### Diagnóstico y Cómo Mejorar los Resultados
1. **Calibración rápida (sin reentrenar):** Con el umbral fijo en `0.5`, el alumno fusiona identidades distintas (contando 21 personas en lugar de ~44). Probar subir el umbral de similitud del ReID a `0.70` o `0.75` en `core/cascade/config.py` (o vía variable de entorno si está expuesta).
2. **Mejorar el entrenamiento del alumno:** Entrenar con pesos iniciales preentrenados de MobileNetV3 (`--pretrained` si hay acceso a internet o montando el archivo `.pth` localmente), aumentar los recortes de entrenamiento (`--max-recortes 3000` si hay más RAM disponible) y/o exportar a **ONNX + cuantización INT8** para bajar aún más la latencia en CPU.

---

## 5. Comandos Exactos para Reproducir las Pruebas

Ubícate en la carpeta `v-jepa-2/docker` con Docker Desktop iniciado:

### A. Reentrenar la destilación (100 % offline en CPU)
```bash
docker compose run --rm -e AMTA_DEVICE=cpu cascade python -m core.loop.distill_reid