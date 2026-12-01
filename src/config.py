"""
Configuración central del sistema de detección de fatiga y distracción.
Todos los umbrales "por defecto" se reemplazan por valores personalizados
cuando existe un perfil de calibración del conductor (profiles/<id>/profile.json).
"""
from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    # ---------------- Fuente de video ----------------
    # 0 = webcam / cámara USB, "picam" = Raspberry Pi Camera (picamera2),
    # "http://<ip-esp32>:81/stream" = ESP32-CAM (MJPEG)
    source: str = "0"
    frame_width: int = 640
    frame_height: int = 480

    # ---------------- Umbrales por defecto (sin calibrar) ----------------
    ear_thr_default: float = 0.21     # EAR < umbral => ojo cerrado
    mar_thr_default: float = 0.60     # MAR > umbral => boca muy abierta (bostezo)
    ear_ratio: float = 0.72           # umbral personalizado = ear_ratio * EAR_abierto_mediano
    mar_min: float = 0.50             # el umbral de bostezo nunca baja de aquí
    mar_k: float = 1.35               # umbral personalizado = max(mar_min, mar_k * p99 MAR calibración)

    # ---------------- Reglas instantáneas (en segundos) ----------------
    microsleep_s: float = 1.2         # ojos cerrados continuos => alerta inmediata
    yawn_s: float = 1.5               # boca abierta sostenida => bostezo
    pitch_sign: int = 1              # cambia a -1 si al bajar la cabeza el PITCH sube en pantalla
    head_drop_deg: float = 15.0       # pitch por debajo de la línea base
    head_drop_s: float = 2.0
    distraction_yaw_deg: float = 28.0 # giro lateral respecto a la línea base
    distraction_s: float = 2.0
    face_lost_s: float = 2.5          # sin rostro => posible distracción / cabeza caída

    # ---------------- Ventanas de características ----------------
    win_s: float = 30.0               # ventana deslizante para PERCLOS, parpadeos, etc.
    step_s: float = 1.0               # cada cuánto se evalúan los modelos
    blink_min_s: float = 0.05
    blink_max_s: float = 0.50         # > blink_max_s se cuenta como "cierre largo"

    # ---------------- Modelos ----------------
    iforest_contamination: float = 0.02
    ae_hidden: tuple = (16, 4, 16)    # autoencoder: cuello de botella de 4 neuronas
    anomaly_pct: float = 99.0         # percentil de calibración usado como umbral de anomalía
    # Fusión: riesgo = w_sup * P(riesgo) + w_if * IF_norm + w_ae * AE_norm
    w_sup: float = 0.6
    w_if: float = 0.2
    w_ae: float = 0.2
    risk_thr: float = 0.70            # riesgo fusionado que dispara alerta (elegido con la curva de operación; re-ajustar con datos reales)
    risk_consecutive: int = 3         # nº de evaluaciones seguidas sobre el umbral

    # ---------------- Alertas ----------------
    alert_cooldown_s: float = 6.0
    siren_release_s: float = 0.5      # ojos abiertos y cabeza arriba este tiempo => apaga la sirena
    buzzer_backend: str = "auto"      # auto | gpio | esp32 | pc | console
    buzzer_gpio_pin: int = 18
    esp32_url: str = ""               # p. ej. "http://192.168.1.50"

    def to_dict(self):
        return asdict(self)


CFG = Config()

# Etiquetas de estado
NORMAL, DROWSY, DISTRACTED = 0, 1, 2
LABEL_NAMES = {NORMAL: "normal", DROWSY: "somnolencia", DISTRACTED: "distraccion"}
