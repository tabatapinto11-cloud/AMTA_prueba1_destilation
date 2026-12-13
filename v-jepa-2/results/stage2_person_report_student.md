# Cascade Nivel 2 (deteccion de personas + seguimiento) — reporte

protocolo: yolo11 pesos=(default) imgsz=640 conf=0.35 iou=0.7 device=cpu prompts=['person'] | seguimiento bytetrack.yaml min_hits=3 max_age=30

conteo: linea=[(0.35, 0.0), (0.35, 1.0)] (normalizada)

Nivel 3 (ReID): results/student_reid_ts.pt umbral=0.5 ventana=30.0s mascara=False

gate Nivel 1: MOG2 min_area_frac=0.0016 warmup=30 flicker_fg_ratio=0.5 | cv_threads=1

> El detector y el tracker NO son de este modulo: son `core/perception/`, los mismos que corren los notebooks de `yolo_seg/` y `yolo_world/`. El cascade los cablea al filtro de movimiento y les mide el costo.

## Por clip

| clip_id | frames | % al Nivel 2 | personas | entra | sale | conf media | ms gpu/frame |
|---|---|---|---|---|---|---|---|
| clip_tienda_1 | 2576 | 91.87 | 4 | 1 | 3 | 0.748 | 670.8 |
| clip_tienda_2 | 1452 | 89.10 | 11 | 4 | 5 | 0.593 | 529.7 |
| clip_tienda_3 | 1810 | 76.85 | 6 | 2 | 3 | 0.677 | 535.7 |

## Deteccion

- frames analizados por el Nivel 2: **4974** de 5748 utiles (86.53 %)
- frames con al menos una persona: **4971** (99.94 % de los analizados)
- cajas totales: **19754** | confianza media **0.661**

## Seguimiento

- personas unicas (tracks confirmados): **21** sumando los 3 clips
  - El tracker se reinicia en cada clip, que es lo correcto: son grabaciones distintas. Asi que este total son personas-por-clip, no humanos distintos; el mismo actor reaparece en muchos clips.
- cajas por persona: **940.7** — sin seguimiento esas 19754 cajas se contarian como 19754 personas
- la asociacion la hace **bytetrack.yaml** adentro de ultralytics; un track cuenta como persona a partir de 3 detecciones
- el Nivel 3 recupero **236 identidades** que la oclusion habia partido. Sin el, cada vez que alguien se tapa detras de una gondola y reaparece cuenta como una persona nueva.

> **Cuanto vale este numero.** El conteo no esta validado contra etiquetas: no hay ground truth de cuantas personas hay en cada clip del corpus. Los ms/frame de este reporte son mediciones; el conteo de personas es una salida del sistema sin verificar. Validarlo pide etiquetar a mano una muestra de clips.

## Conteo de personas

Las tres reglas, para que el numero se pueda auditar:

- **entra**: el centroide del track cruza la linea de conteo hacia la derecha (o hacia abajo si la linea fuera horizontal)
- **sale**: el mismo cruce en sentido contrario
- **se contabiliza**: una sola vez por `track_id`, y solo si el registro lo confirmo con 3 detecciones. Ir y venir sobre la linea no infla el numero

- entradas: **7** | salidas: **11**
- personas distintas que cruzaron la linea: **18**
- personas distintas vistas en el cuadro (crucen o no): **21**

Los dos ultimos numeros miden cosas distintas y conviene no confundirlos: el primero es trafico por un punto y el segundo es presencia. La diferencia entre ambos es gente que se movio en el cuadro sin llegar a cruzar la linea.

## Costo por etapa

- **conteo**: 3 eventos | cpu 20957.7 ms | gpu 0.0 ms | costo USD 0.00000000
- **motion_detection**: 3 eventos | cpu 520868.1 ms | gpu 0.0 ms | costo USD 0.00000000
- **person_detection**: 3 eventos | cpu 0.0 ms | gpu 2973003.0 ms | costo USD 0.00000000
- **reid**: 3 eventos | cpu 0.0 ms | gpu 32627.0 ms | costo USD 0.00000000
- **tracking**: 3 eventos | cpu 1792.2 ms | gpu 0.0 ms | costo USD 0.00000000

| etapa | recurso | corre sobre | ms totales | ms/frame |
|---|---|---|---|---|
| Nivel 1 · MOG2 | CPU | los 5838 frames | 520868 | 89.22 |
| Nivel 2 · yolo11 | GPU | los 4974 con movimiento | 2973003 | 597.71 |
| registro de tracks | CPU | los 4974 con movimiento | 1792 | 0.360 |
| conteo por linea | CPU | los 4974 con movimiento | 20958 | 4.213 |
| Nivel 3 · ReID | GPU | solo cuando aparece un ID nuevo | 32627 | 6.560 |

> `AMTA_GPU_USD_PER_HOUR` esta en 0.0, asi que **el costo en dolares del Nivel 2 es 0 por construccion**. Los milisegundos de GPU si son reales. Fijar una tarifa verificada antes de citar dolares.

## Economia de la cascada

- C1 (Nivel 1, CPU) = **89.22 ms/frame**, sobre el 100 % de los frames
- C2 (Nivel 2, GPU) = **597.71 ms/frame**, solo sobre los que pasan
- tasa de paso medida p = **0.8653**

- GPU si el detector corriera sobre todo: 3489 s
- GPU en cascada: 2973 s
- **ahorro de GPU: 14.8 %**

Con las etapas en recursos distintos, la cascada ya no es un intercambio de ms contra ms: el Nivel 1 gasta CPU, que sobra, para no gastar GPU, que es el recurso caro y el que limita cuantas camaras entran por maquina. El ahorro de GPU es directamente proporcional a los frames que el Nivel 1 descarta.

## Cuantas camaras entran por GPU

- escena vacia : n=0 clips, p_v = 0.0000
- escena activa: n=3 clips, p_a = 0.8653

| actividad del dia | tasa de paso | ms gpu/frame | ahorro de GPU | camaras por GPU a 25 fps |
|---|---|---|---|---|
| 5 % | 0.0433 | 25.86 | 95.7 % | 1.5 |
| 10 % | 0.0865 | 51.72 | 91.3 % | 0.8 |
| 15 % | 0.1298 | 77.58 | 87.0 % | 0.5 |
| 25 % | 0.2163 | 129.31 | 78.4 % | 0.3 |
| 50 % | 0.4327 | 258.61 | 56.7 % | 0.2 |

Sin cascada entran **0.1 camaras** por GPU, sin importar si hay alguien o no. Esa es la fila contra la que hay que comparar.

## Veredicto

El Nivel 2 corre sobre el **86.53 %** de los frames (el resto lo descarta el Nivel 1) y encuentra **21 personas unicas** en 19754 cajas, con confianza media 0.661. La cascada ahorra **14.8 %** de GPU contra correr el detector siempre. Cruzaron la linea de conteo **18** personas (7 entradas, 11 salidas).

> **ALCANCE.** 0 de los 3 clips estan indexados como `location_type=other`: NO son interiores comerciales. Las cifras describen el corpus disponible, no un comercio. Los ms/frame de cada etapa si son transferibles —dependen del hardware y de la resolucion, no del contenido—; lo que no transfiere es la tasa de paso p, y para eso esta la tabla por ciclo de actividad.