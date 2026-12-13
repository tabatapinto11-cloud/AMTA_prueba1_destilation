# Evaluacion contra ground truth — reporte

protocolo: yolo11 imgsz=640 device=cpu | emparejamiento IoU>=0.5 | 0 frames, 50 personas etiquetadas (13 dificiles)

> El ground truth se etiqueto **a mano mirando los frames**, no con el modelo: si saliera del detector la evaluacion seria circular. Un solo anotador y sin segunda pasada, asi que los valores absolutos tienen el error del anotador adentro; lo que si es solido es la COMPARACION entre umbrales, que usa las mismas etiquetas para todos.

## El detector solo

Sobre los 0 frames que el Nivel 1 dejo pasar. Es lo que normalmente se reporta como precision del modelo.

### IoU >= 0.5, ignorando las cajas dificiles

| conf | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| 0.10 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 **<-- mejor F1** |
| 0.20 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.25 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.30 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.35 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.40 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.50 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.60 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.70 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.80 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |

## La cascada entera

Sobre los 0 frames etiquetados, incluyendo los 0 que **el Nivel 1 descarto**. Ahi el sistema no predice nada, por definicion: el detector nunca llega a correr.

### IoU >= 0.5, ignorando las cajas dificiles

| conf | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| 0.10 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 **<-- mejor F1** |
| 0.20 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.25 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.30 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.35 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.40 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.50 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.60 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.70 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.80 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |

El detector llega a F1 **0.000** (recall 0.000) y el sistema completo a F1 **0.000** (recall 0.000). **Toda esa diferencia es el gate**, no el modelo.

### Ojo con esta recall: la muestra esta sesgada a proposito

El muestreo pidio frames descartados por el gate para poder medirlo, asi que en la muestra pasa el **0.0 %** de los frames, contra el **63.3 %** que pasa en los 182 clips. La recall de 0.000 describe la muestra, no el corpus.

Reponderando con la tasa real —y asumiendo que la gente se reparte igual entre frames que pasan y frames que no— la recall del sistema sobre el corpus seria del orden de **0.000** (0.6331 x 0.000).

En los dos casos la lectura es la misma y es la que importa: **el techo de recall del sistema es la tasa de paso del Nivel 1**. Por bueno que sea el detector, no puede encontrar a nadie en un frame que nunca vio. El ahorro de GPU del Nivel 1 se paga en recall, y hasta ahora ese precio no estaba medido.

## Sensibilidad de la medicion

### Contando tambien las cajas dificiles (detector solo)

| conf | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| 0.10 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 **<-- mejor F1** |
| 0.20 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.25 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.30 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.35 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.40 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.50 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.60 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.70 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.80 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |

### Aflojando el emparejamiento a IoU >= 0.3 (detector solo)

| conf | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| 0.10 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 **<-- mejor F1** |
| 0.20 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.25 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.30 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.35 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.40 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.50 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.60 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.70 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 0.80 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |

La segunda tabla dice cuanto de lo que se ve depende de la precision con que estan dibujadas las cajas a mano. Si F1 sube mucho al aflojar el IoU, el detector encuentra a la gente pero el anotador la encuadro distinto.

## Veredicto

Con el umbral que usa el pipeline (`conf=0.35`) el detector da precision **0.000**, recall **0.000**, F1 **0.000**; el sistema completo, F1 **0.000**.

> **31 frames no alcanzan para fijar un umbral de produccion.** Son de 16 clips de la misma oficina, con las mismas personas y la misma camara. Sirven para ver la forma de la curva y para detectar un error grueso, no para elegir un valor definitivo.