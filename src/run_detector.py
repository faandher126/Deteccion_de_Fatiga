"""
Detector en tiempo real (Raspberry Pi / PC).

Ejemplos:
  # Raspberry Pi con cámara oficial y buzzer en GPIO18
  python run_detector.py --driver juan --source picam --buzzer gpio

  # ESP32-CAM en el tablero (video y buzzer en la ESP32), procesando en Pi/laptop
  python run_detector.py --driver juan --source http://192.168.1.50:81/stream \
                         --buzzer esp32 --esp32 http://192.168.1.50

Teclas (ventana de video):  n = etiqueta NORMAL, s = SOMNOLENCIA, d = DISTRACCIÓN,
                            c = marcar factor de confusión (hablar/reír/espejos), q = salir
Las etiquetas quedan en el CSV de log => sirven para entrenar el supervisado y
para medir falsos positivos con evaluate.py.
"""
import argparse
import collections
import csv
import os
import time

import cv2
import numpy as np
import pandas as pd

from alerts import Buzzer
from capture import FrameStream
from config import CFG, LABEL_NAMES
from features import RuleEngine, SirenLatch, default_thresholds, window_features
from landmarks import FaceAnalyzer, draw_overlay
from models import DriverProfile, SupervisedModel, fuse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--source", default=CFG.source)
    ap.add_argument("--buzzer", default=CFG.buzzer_backend, choices=["auto", "gpio", "esp32", "pc", "console"])
    ap.add_argument("--esp32", default=CFG.esp32_url)
    ap.add_argument("--supervised", default="models/supervised.joblib")
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--headless", action="store_true", help="sin ventana (Raspberry Pi sin monitor)")
    a = ap.parse_args()
    CFG.buzzer_backend, CFG.esp32_url = a.buzzer, a.esp32

    # ---------- perfil del conductor (patrón normal aprendido) ----------
    profile = None
    try:
        profile = DriverProfile.load(a.driver)
        th = profile.th
        print(f"[ok] Perfil cargado para '{a.driver}': {th}")
    except FileNotFoundError:
        th = default_thresholds()
        print(f"[!] '{a.driver}' sin calibrar -> umbrales genéricos. Ejecuta calibrate_driver.py")
    sup = SupervisedModel.load(a.supervised) if os.path.exists(a.supervised) else None
    if sup is None:
        print("[!] Sin modelo supervisado -> riesgo solo con IsolationForest + Autoencoder")

    analyzer = FaceAnalyzer(pitch_sign=CFG.pitch_sign)
    stream = FrameStream(a.source, CFG.frame_width, CFG.frame_height)
    buzzer = Buzzer(CFG)
    rules = RuleEngine(th, CFG)
    latch = SirenLatch(rules)

    os.makedirs(a.logdir, exist_ok=True)
    session = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(a.logdir, f"{a.driver}_{session}.csv")
    logf = open(log_path, "w", newline="")
    log = csv.writer(logf)
    log.writerow(["driver_id", "session_id", "t", "ear", "mar", "pitch", "yaw", "roll", "face",
                  "label", "confounder", "risk", "if_norm", "ae_norm", "p_drowsy", "p_distr", "alert"])

    buf = collections.deque()
    label, confounder = 0, "ninguno"
    risk = if_n = ae_n = 0.0
    p = np.array([1.0, 0.0, 0.0])
    over_count, next_eval, t0 = 0, 0.0, None
    fps_t, fps_n, fps = time.time(), 0, 0.0

    while True:
        ok, frame, ts = stream.read()
        if not ok:
            break
        t0 = ts if t0 is None else t0
        t = ts - t0
        m = analyzer.analyze(frame)
        buf.append((t, m["ear"], m["mar"], m["pitch"], m["yaw"], m["face"]))
        while buf and buf[0][0] < t - CFG.win_s:
            buf.popleft()

        # ---- 1) reglas instantáneas (respuesta inmediata) ----
        alert_now = ""
        events = rules.update(t, m)
        for ev in events:
            if ev not in latch.CRITICAL:
                buzzer.alert(ev)
            alert_now = ev
        siren = latch.update(t, m, events)   # suena hasta abrir ojos y levantar cabeza
        buzzer.set_siren(siren)

        # ---- 2) modelos IA cada step_s ----
        if t >= next_eval and len(buf) > 10 and buf[-1][0] - buf[0][0] >= CFG.win_s * 0.5:
            next_eval = t + CFG.step_s
            arr = np.array(buf, dtype=float)
            feats = pd.DataFrame([window_features(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3],
                                                  arr[:, 4], arr[:, 5].astype(int), th, CFG)])
            if profile is not None:
                if_v, ae_v = profile.scores(feats)
                if_n, ae_n = float(if_v[0]), float(ae_v[0])
            if sup is not None:
                p = sup.predict_proba(feats)[0]
            r, kind = fuse(p[None, :] if sup is not None else None, np.array([if_n]), np.array([ae_n]), CFG)
            risk = float(r[0])
            over_count = over_count + 1 if risk >= CFG.risk_thr else 0
            if over_count >= CFG.risk_consecutive:
                k = "somnolencia" if kind[0] == 1 else "distraccion"
                if buzzer.alert(k):
                    alert_now = k

        log.writerow([a.driver, session, f"{t:.3f}", m["ear"], m["mar"], m["pitch"], m["yaw"],
                      m["roll"], m["face"], label, confounder, f"{risk:.3f}", f"{if_n:.3f}",
                      f"{ae_n:.3f}", f"{p[1]:.3f}", f"{p[2]:.3f}", alert_now])

        fps_n += 1
        if time.time() - fps_t >= 1:
            fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()

        if not a.headless:
            color = (0, 0, 255) if risk >= CFG.risk_thr else (0, 200, 0)
            txt = f"Riesgo {risk:.2f} | {LABEL_NAMES[label]} | {fps:.0f} fps"
            draw_overlay(frame, m, txt, color)
            cv2.rectangle(frame, (frame.shape[1] - 30, 10), (frame.shape[1] - 10, 210), (80, 80, 80), 1)
            cv2.rectangle(frame, (frame.shape[1] - 30, int(210 - 200 * risk)),
                          (frame.shape[1] - 10, 210), color, -1)
            if siren or alert_now:
                cv2.putText(frame, f"ALERTA: {(siren or alert_now).upper()}", (10, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            cv2.imshow("Deteccion de fatiga", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            label = {ord("n"): 0, ord("s"): 1, ord("d"): 2}.get(k, label)
            if k == ord("c"):
                confounder = "ninguno" if confounder != "ninguno" else "hablar_reir_espejos"

    buzzer.stop()
    stream.release()
    logf.close()
    cv2.destroyAllWindows()
    print("Log guardado en", log_path)


if __name__ == "__main__":
    main()
