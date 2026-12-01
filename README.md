# Detección de fatiga y distracción en conductores

Prototipo de tablero que detecta **ojos cerrados (microsueños), bostezos, cabeza caída y mirada fuera de la vía**, aprende el **patrón normal de cada conductor** y emite **alertas sonoras** con un buzzer.

| Componente | Implementación |
|---|---|
| Landmarks faciales | MediaPipe Face Mesh (478 puntos) |
| Indicadores | EAR (ojos), MAR (boca), pose de cabeza (pitch/yaw/roll con `solvePnP`) |
| IA supervisada | Random Forest: normal / somnolencia / distracción |
| IA no supervisada (por conductor) | Isolation Forest + Autoencoder (MLP 16‑4‑16) entrenados solo con su conducción normal |
| Reglas instantáneas | microsueño ≥1.2 s, bostezo ≥1.5 s, cabeza caída ≥2 s, mirada lateral ≥2 s, rostro perdido ≥2.5 s |
| Hardware | Raspberry Pi 4/5 + cámara, o ESP32‑CAM en el tablero + Pi/laptop; buzzer activo 5 V |

---

## 1. Arquitectura

```
 ┌──────────────┐  MJPEG :81/stream   ┌──────────────────────────────────────────────┐
 │  ESP32-CAM   │ ──────────────────▶ │ Raspberry Pi / laptop                        │
 │  (tablero)   │                     │  MediaPipe → EAR, MAR, pitch, yaw            │
 │  + buzzer    │ ◀── GET /buzz?p=…── │   ├─ Reglas instantáneas (temporizadores)    │
 └──────────────┘                     │   └─ Ventana 30 s → 19 características       │
        ó                             │        ├─ Perfil del conductor: IF + AE      │
 ┌──────────────┐                     │        ├─ Random Forest (supervisado)        │
 │ Pi + cámara  │── buzzer en GPIO18  │        └─ Fusión → riesgo [0–1] → alerta     │
 └──────────────┘                     └──────────────────────────────────────────────┘
```

**¿Por qué no todo en la ESP32?** MediaPipe no corre en un ESP32 (240 MHz, 4 MB PSRAM). La ESP32‑CAM actúa como cámara inalámbrica + actuador del buzzer; el procesamiento va en la Raspberry Pi. La opción más robusta para el prototipo final es **Raspberry Pi 4/5 + cámara IR (NoIR) + LEDs IR de 850 nm**, todo en el tablero.

### Riesgo fusionado
```
riesgo = 0.6·P(riesgo | Random Forest) + 0.2·IF_norm + 0.2·AE_norm
alerta si riesgo ≥ 0.70 durante 3 evaluaciones seguidas (≈3 s), con enfriamiento de 6 s
```
`IF_norm`/`AE_norm` valen 0.5 justo en el percentil 99 de la calibración del conductor. Las reglas instantáneas (microsueño, cabeza caída) suenan **de inmediato**, sin esperar a la ventana.

### Cómo "aprende el patrón normal de cada conductor"
1. **Umbrales personalizados**: `umbral_EAR = 0.72 × EAR_abierto` del conductor; `umbral_MAR = max(0.5, 1.35 × p99 MAR)`; postura neutra de cabeza (pitch/yaw base) = mediana.
2. **Características relativas**: EAR medio / EAR abierto, desvío de pitch/yaw respecto a su postura neutra, etc. Así el Random Forest generaliza a conductores nuevos.
3. **Detectores de anomalía por conductor**: Isolation Forest y Autoencoder entrenados solo con sus 4–5 minutos de conducción normal.

### Características por ventana (30 s, cada 1 s)
`perclos, blink_rate, blink_dur_mean, max_closure_s, long_closures, ear_mean_rel, ear_std_rel, yawn_count, mar_p95_rel, pitch_dev_mean, pitch_drop_frac, pitch_std, yaw_absdev_mean, yaw_off_frac, yaw_std, max_yaw_off_s, max_pitch_drop_s, face_lost_frac, max_face_lost_s`

---

## 2. Estructura

```
fatiga_conductor/
├── src/
│   ├── config.py             # todos los umbrales y parámetros
│   ├── landmarks.py          # MediaPipe, EAR, MAR, pose de cabeza
│   ├── features.py           # reglas con temporizador + características por ventana
│   ├── models.py             # DriverProfile (IF + AE), SupervisedModel (RF), fusión
│   ├── alerts.py             # buzzer: GPIO / ESP32 / consola (en hilo aparte)
│   ├── capture.py            # webcam, picamera2, stream ESP32-CAM o archivo
│   ├── calibrate_driver.py   # aprende el patrón normal del conductor
│   ├── train_supervised.py   # entrena el Random Forest con logs etiquetados
│   ├── run_detector.py       # detector en tiempo real + log CSV + etiquetado con teclas
│   ├── synthetic_data.py     # datos sintéticos para probar todo sin cámara
│   └── evaluate.py           # curvas, ROC/PR, FP/hora, análisis de falsos positivos
├── firmware/esp32cam_stream_buzzer/esp32cam_stream_buzzer.ino
├── results/                  # gráficas y reporte de la evaluación (datos sintéticos)
└── requirements.txt
```

---

## 3. Instalación

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# Raspberry Pi:
sudo apt install python3-picamera2 && pip install gpiozero
```
Si tu versión de MediaPipe ya no trae `mp.solutions` (≥ 0.10.30 aprox.), descarga el modelo a `src/models/face_landmarker.task`:
```bash
mkdir -p src/models && wget -O src/models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```
El código detecta automáticamente qué API usar.

---

## 4. Uso (ejecutar desde `src/`)

**Paso 0 — Probar todo sin hardware (datos sintéticos):**
```bash
python evaluate.py --synthetic          # genera results/*.png y reporte_resultados.md
```

**Paso 1 — Calibrar a cada conductor (4–5 min de conducción normal, hablando y revisando espejos):**
```bash
python calibrate_driver.py --driver juan --seconds 240 --source picam
```

**Paso 2 — Recolectar datos etiquetados** (simulación segura: estacionado o en simulador). En la ventana de video pulsa `n` normal, `s` somnolencia (actuada: parpadeo lento, bostezos, cabeceo), `d` distracción (mirar el celular, al copiloto), `c` marca factor de confusión (hablar, reír, espejos):
```bash
python run_detector.py --driver juan --source picam --buzzer console
```

**Paso 3 — Entrenar el supervisado con los logs de todos los conductores:**
```bash
python train_supervised.py --data "logs/*.csv"
```

**Paso 4 — Prototipo en el tablero:**
```bash
# Pi + cámara + buzzer GPIO18, sin monitor
python run_detector.py --driver juan --source picam --buzzer gpio --headless
# ESP32-CAM (video + buzzer en la ESP32)
python run_detector.py --driver juan --source http://192.168.1.50:81/stream --buzzer esp32 --esp32 http://192.168.1.50
```

**Paso 5 — Evaluar con datos reales:**
```bash
python evaluate.py --calib "profiles/*/calibration_frames.csv" --test "logs/*.csv" --out ../results_reales
```

---

## 5. Conexiones

**Buzzer en Raspberry Pi** (buzzer activo 5 V a través de transistor; el GPIO solo entrega 3.3 V / ~16 mA):
```
GPIO18 (pin 12) ── R 1 kΩ ── Base 2N2222
5V (pin 2) ── (+) Buzzer (–) ── Colector 2N2222
GND (pin 6) ── Emisor 2N2222
Diodo 1N4148 en paralelo al buzzer (cátodo a 5V)
```
**Buzzer en ESP32‑CAM**: igual, usando **GPIO13** (no uses GPIO12: es pin de arranque). Programa con adaptador FTDI (IO0 a GND al cargar), placa "AI Thinker ESP32‑CAM", PSRAM habilitada. Al encender, 2 pitidos = listo; 1 pitido corto = la Pi dejó de comunicarse > 10 s.

**Montaje**: cámara a la altura del volante, centrada, 50–70 cm del rostro, ligeramente por debajo de los ojos. Para noche: OV2640 sin filtro IR / Pi NoIR + LEDs IR 850 nm. Alimentación desde 12 V del auto con regulador step‑down 5 V/3 A.

Si al bajar la cabeza el valor `PITCH` mostrado **sube**, cambia `pitch_sign = -1` en `config.py`.

---

## 6. Evaluación y evidencias que genera `evaluate.py`

| Archivo | Qué muestra |
|---|---|
| `01_curvas_deteccion_<conductor>.png` | EAR, MAR, pitch/yaw y riesgo en el tiempo, con episodios reales sombreados y alertas emitidas |
| `02_roc_pr.png` | ROC y Precisión‑Recall de 6 métodos (reglas fijas, reglas personalizadas, IF, AE, RF, fusión) |
| `03_curva_operacion_fp_hora.png` | Falsos positivos por hora vs. % de episodios detectados en ≤45 s (para elegir `risk_thr`) |
| `04_falsos_positivos_causa_fuente.png` | FP por causa (espejos, hablar/reír, iluminación, lentes) y por regla que disparó |
| `05_personalizacion_por_conductor.png` | FP/hora por conductor: umbral fijo vs. IA personalizada |
| `06_matriz_confusion.png` | Random Forest, validación deja‑un‑conductor‑fuera |
| `07_importancia_caracteristicas.png` | Qué características usa más el modelo |
| `reporte_resultados.md`, `metrics.json` | Tablas de métricas |

### Resultados de la demo (10 conductores sintéticos, ~4.3 h)

| Sistema | FP/hora | Precisión de alertas | Episodios detectados en ≤45 s | Latencia mediana |
|---|---|---|---|---|
| Umbral fijo (EAR 0.21, sin IA) | 17.6 | 89 % | 78 % | 21 s |
| IA personalizada (reglas personalizadas + fusión) | 1.7 | 99.7 % | 97 % | 12 s |

Hallazgos del análisis de falsos positivos:
- **El umbral fijo falla con conductores de ojos naturalmente más cerrados o con lentes**: 40 de sus 42 FP son "microsueños" falsos en esos casos. Personalizar el umbral los elimina.
- **Lo que queda en la IA son revisiones de espejos e iluminación** (giros cortos y pérdidas breves del rostro). Mitigación: exigir ≥2 s de mirada fuera (regla NHTSA), incluir espejos en la calibración, iluminación IR.
- **La distracción es la clase más difícil** (recall 84 %): las miradas cortas se parecen a revisar espejos.

> ⚠️ Estas cifras son con **datos sintéticos** y validan el código y la metodología. El umbral `risk_thr = 0.70` se eligió con la curva de operación sobre esos mismos datos, así que es optimista. Para el reporte final, graba sesiones reales (mín. 5–8 personas), elige el umbral en un subconjunto de validación y reporta las métricas en conductores no vistos.

---

## 7. Protocolo de pruebas sugerido (seguridad primero)
- **Nunca** pruebes somnolencia real al volante. Usa auto estacionado, simulador o videos (p. ej. datasets públicos tipo NTHU‑DDD, UTA‑RLDD, YawDD) pasando la ruta del video como `--source`.
- Por persona: 5 min calibración + 3 × (2 min normal, 2 min somnolencia actuada, 2 min distracción, 2 min factores de confusión: hablar, reír, espejos, lentes, sol de frente).
- Reporta: FP/hora, % de episodios detectados, latencia, matriz de confusión y FP por causa, comparando "umbral fijo" contra "IA personalizada".

## 8. Limitaciones
- Lentes de sol oscuros ocultan los ojos → el sistema se apoya en pose de cabeza y bostezos.
- La pose con `solvePnP` y un modelo 3D genérico es aproximada; por eso se usa relativa a la postura base del conductor.
- La ESP32‑CAM sobre Wi‑Fi añade 100–300 ms de latencia y FPS variable (8–15 fps en VGA); por eso todas las reglas usan segundos, no frames.
