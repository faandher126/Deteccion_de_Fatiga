"""
Generador de datos SINTÉTICOS por frame (EAR, MAR, pitch, yaw, rostro) para
probar todo el pipeline y la evaluación ANTES de tener grabaciones reales.

Cada conductor virtual tiene su propia fisiología (apertura de ojos, tasa de
parpadeo, postura), lo que permite demostrar por qué conviene aprender el
patrón normal de cada uno. Incluye factores de confusión que provocan falsos
positivos en sistemas de umbral fijo:
  espejos      -> giros cortos de cabeza (revisar espejos/tablero)
  hablar_reir  -> boca abierta sin bostezo
  iluminacion  -> ruido en EAR y pérdidas breves del rostro (sol, túneles)
  lentes       -> EAR medido más bajo por reflejos/montura

IMPORTANTE: los resultados con datos sintéticos validan el código y la
metodología; las cifras finales del proyecto deben salir de grabaciones reales.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

FS = 15  # fps típico de ESP32-CAM / Raspberry Pi con MediaPipe


@dataclass
class Driver:
    id: str
    ear_open: float
    blink_rate: float
    mar_base: float
    pitch_base: float
    yaw_base: float


def make_driver(i, rng):
    return Driver(f"cond_{i:02d}", ear_open=rng.uniform(0.20, 0.36), blink_rate=rng.uniform(10, 20),
                  mar_base=rng.uniform(0.05, 0.15), pitch_base=rng.uniform(-6, 6),
                  yaw_base=rng.uniform(-6, 6))


def _ar1(n, sd, rho, rng):
    x = np.zeros(n)
    e = rng.normal(0, sd * np.sqrt(1 - rho ** 2), n)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def _events(dur, rate_per_min, rng):
    """Tiempos de inicio de eventos (proceso de Poisson)."""
    k = rng.poisson(rate_per_min * dur / 60.0)
    return np.sort(rng.uniform(0, dur, k))


def _apply(arr, t, start, length, fn):
    sel = (t >= start) & (t < start + length)
    arr[sel] = fn(arr[sel])


def segment(kind, dur, d: Driver, rng):
    n = int(dur * FS)
    t = np.arange(n) / FS
    ear_open = d.ear_open
    ear_sd = 0.012
    blink_rate, blink_dur = d.blink_rate, (0.10, 0.30)
    sev = np.linspace(0.3, 1.0, n)                        # severidad creciente (somnolencia)

    if kind == "lentes":
        ear_open *= 0.85; ear_sd = 0.02
    if kind == "iluminacion":
        ear_sd = 0.035
    if kind == "hablar_reir":
        blink_rate *= 1.3
    if kind == "somnolencia":
        ear_open = ear_open * (1 - 0.12 * sev)            # párpados más caídos
        blink_rate *= 0.8; blink_dur = (0.20, 0.65)

    ear = (ear_open if np.isscalar(ear_open) else ear_open) + _ar1(n, ear_sd, 0.6, rng)
    mar = d.mar_base + np.abs(_ar1(n, 0.02, 0.8, rng))
    pitch = d.pitch_base + _ar1(n, 2.0, 0.98, rng)
    yaw = d.yaw_base + _ar1(n, 3.0, 0.98, rng)
    face = np.ones(n, int)

    for s in _events(dur, blink_rate, rng):
        L = rng.uniform(*blink_dur)
        _apply(ear, t, s, L, lambda x: x * rng.uniform(0.15, 0.35))

    if kind == "espejos":
        for s in _events(dur, 5, rng):
            sign = rng.choice([-1, 1])
            _apply(yaw, t, s, rng.uniform(0.5, 1.6), lambda x: x + sign * rng.uniform(30, 45))
        for s in _events(dur, 2, rng):
            _apply(pitch, t, s, rng.uniform(0.5, 1.2), lambda x: x - rng.uniform(10, 18))
    elif kind == "hablar_reir":
        talk = (np.sin(2 * np.pi * 3.5 * t) > 0) * rng.uniform(0.1, 0.35, n)
        bursts = np.zeros(n, bool)
        for s in _events(dur, 4, rng):
            bursts |= (t >= s) & (t < s + rng.uniform(3, 10))
        mar += talk * bursts
        for s in _events(dur, 2.5, rng):                  # risas: boca muy abierta, corta
            _apply(mar, t, s, rng.uniform(0.5, 1.6), lambda x: np.maximum(x, rng.uniform(0.5, 0.75)))
    elif kind == "iluminacion":
        for s in _events(dur, 4, rng):
            _apply(face, t, s, rng.uniform(0.2, 1.0), lambda x: x * 0)
        for s in _events(dur, 0.3, rng):                  # túnel / contraluz
            _apply(face, t, s, rng.uniform(2.0, 3.5), lambda x: x * 0)
    elif kind == "somnolencia":
        for s in _events(dur, 1.2, rng):                  # microsueños
            if rng.random() < sev[int(s * FS)]:
                _apply(ear, t, s, rng.uniform(0.8, 3.0), lambda x: x * 0.25)
        for s in _events(dur, 0.8, rng):                  # bostezos
            if rng.random() < sev[int(s * FS)]:
                _apply(mar, t, s, rng.uniform(2.5, 5.0), lambda x: np.maximum(x, rng.uniform(0.7, 1.0)))
        for s in _events(dur, 0.8, rng):                  # cabeceo
            if rng.random() < sev[int(s * FS)]:
                _apply(pitch, t, s, rng.uniform(1.0, 3.0), lambda x: x - rng.uniform(18, 32))
    elif kind == "distraccion":
        for s in _events(dur, 3, rng):                    # mirar a un lado / pasajero
            sign = rng.choice([-1, 1])
            _apply(yaw, t, s, rng.uniform(2.0, 6.0), lambda x: x + sign * rng.uniform(30, 55))
        for s in _events(dur, 1.2, rng):                  # mirar el celular en las piernas
            _apply(pitch, t, s, rng.uniform(2.0, 5.0), lambda x: x - rng.uniform(20, 35))
        for s in _events(dur, 0.4, rng):
            _apply(face, t, s, rng.uniform(1.0, 3.0), lambda x: x * 0)

    nan = face == 0
    ear[nan] = mar[nan] = pitch[nan] = yaw[nan] = np.nan
    label = {"somnolencia": 1, "distraccion": 2}.get(kind, 0)
    conf = kind if label == 0 and kind != "normal" else "ninguno"
    return pd.DataFrame({"t": t, "ear": np.clip(ear, 0, 0.6), "mar": np.clip(mar, 0, 1.2),
                         "pitch": pitch, "yaw": yaw, "roll": 0.0, "face": face,
                         "label": label, "confounder": conf})


def session(d: Driver, plan, rng, session_id):
    parts, t0 = [], 0.0
    for kind, dur in plan:
        s = segment(kind, dur, d, rng)
        s["t"] += t0
        t0 = s["t"].iloc[-1] + 1.0 / FS
        parts.append(s)
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "session_id", session_id)
    df.insert(0, "driver_id", d.id)
    return df


def generate(n_drivers=10, seed=7):
    """Devuelve (calibración, prueba): DataFrames de frames para todos los conductores."""
    rng = np.random.default_rng(seed)
    calib, test = [], []
    for i in range(n_drivers):
        d = make_driver(i, rng)
        calib.append(session(d, [("normal", 120), ("espejos", 60), ("hablar_reir", 60), ("normal", 60)],
                             rng, "calib"))
        plan = ([("normal", rng.uniform(90, 150)) for _ in range(3)] +
                [("espejos", 120), ("hablar_reir", 120), ("iluminacion", 120), ("lentes", 120)] +
                [("somnolencia", rng.uniform(180, 240)) for _ in range(2)] +
                [("distraccion", rng.uniform(120, 180)) for _ in range(2)])
        order = rng.permutation(len(plan))
        test.append(session(d, [plan[j] for j in order], rng, "test"))
    return pd.concat(calib, ignore_index=True), pd.concat(test, ignore_index=True)


if __name__ == "__main__":
    import os
    os.makedirs("../data", exist_ok=True)
    c, t = generate()
    c.to_csv("../data/synthetic_calibration.csv", index=False)
    t.to_csv("../data/synthetic_test.csv", index=False)
    print(c.shape, t.shape)
