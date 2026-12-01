# Resultados de evaluación

Ventanas evaluadas: 15549 · Conductores: 10

## Detección por ventana (riesgo vs normal)

| Método | AUC-ROC | AUC-PR |
|---|---|---|
| Reglas umbral fijo | 0.777 | 0.683 |
| Reglas personalizadas | 0.854 | 0.850 |
| Isolation Forest | 0.809 | 0.786 |
| Autoencoder | 0.794 | 0.691 |
| Supervisado (RF) | 0.962 | 0.957 |
| Fusión IA | 0.950 | 0.948 |

## Sistema completo de alertas

| Sistema | FP/hora | Precisión de alertas | Episodios detectados | Detectados en ≤45 s | Latencia mediana (s) |
|---|---|---|---|---|---|
| Umbral fijo (sin IA) | 17.59 | 89.0% | 37/37 (100%) | 78% | 21.3 |
| IA personalizada | 1.68 | 99.7% | 37/37 (100%) | 97% | 11.6 |

## Falsos positivos por causa (FP/hora en esa condición)

| Causa | Umbral fijo (sin IA) | IA personalizada |
|---|---|---|
| ninguno | 0.0 | 0.0 |
| espejos | 3.0 | 9.0 |
| hablar_reir | 0.0 | 0.0 |
| iluminacion | 3.0 | 3.0 |
| lentes | 120.0 | 0.0 |

## Falsos positivos por fuente (conteo)

| Fuente | Umbral fijo (sin IA) | IA personalizada |
|---|---|---|
| microsueno | 40 | 0 |
| bostezo | 0 | 0 |
| cabeza_caida | 0 | 0 |
| distraccion | 1 | 1 |
| rostro_perdido | 1 | 1 |
| modelo_IA | 0 | 2 |

## Clasificador supervisado (deja-un-conductor-fuera)

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| normal | 0.93 | 0.96 | 0.95 |
| somnolencia | 0.97 | 0.95 | 0.96 |
| distraccion | 0.90 | 0.84 | 0.87 |
