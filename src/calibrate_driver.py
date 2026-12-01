"""
Calibración: aprende el PATRÓN NORMAL de un conductor.

El conductor maneja (o simula manejar) de forma atenta durante 3-5 minutos,
hablando y revisando espejos con normalidad. Con esos datos se calculan:
  - umbrales personalizados de EAR, MAR y la postura neutra de la cabeza;
  - Isolation Forest + Autoencoder entrenados solo con su conducción normal.

  python calibrate_driver.py --driver juan --seconds 240 --source picam
  python calibrate_driver.py --driver juan --from-csv logs/juan_20261126.csv   # offline
"""
import argparse
import time

import cv2
import pandas as pd

from capture import FrameStream
from config import CFG
from features import frames_to_windows, thresholds_from_calibration
from landmarks import FaceAnalyzer, draw_overlay
from models import DriverProfile


def record(source, seconds, show=True):
    an = FaceAnalyzer(pitch_sign=CFG.pitch_sign)
    st = FrameStream(source, CFG.frame_width, CFG.frame_height)
    rows, t0 = [], None
    print(f"Calibrando {seconds}s: conduce normal, mira al frente, parpadea y habla con naturalidad.")
    while True:
        ok, f, ts = st.read()
        if not ok:
            break
        t0 = ts if t0 is None else t0
        t = ts - t0
        if t > seconds:
            break
        m = an.analyze(f)
        rows.append({"t": t, **{k: m[k] for k in ("ear", "mar", "pitch", "yaw", "roll", "face")}})
        if show:
            draw_overlay(f, m, f"CALIBRANDO {seconds - t:4.0f}s")
            cv2.imshow("Calibracion", f)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    st.release()
    cv2.destroyAllWindows()
    return pd.DataFrame(rows)


def calibrate(driver, frames: pd.DataFrame, save=True, seed=0):
    th = thresholds_from_calibration(frames, CFG)
    wins = frames_to_windows(frames, th, CFG)
    if len(wins) < 30:
        print(f"[!] Solo {len(wins)} ventanas; se recomiendan >= 120 (calibración más larga).")
    prof = DriverProfile(driver, th, CFG).fit(wins, seed=seed)
    if save:
        d = prof.save()
        out = frames.copy()
        out.insert(0, "session_id", "calib")
        out.insert(0, "driver_id", driver)
        if "label" not in out:
            out["label"] = 0
        out.to_csv(f"{d}/calibration_frames.csv", index=False)
        print(f"[ok] Perfil guardado en {d}\n     Umbrales: {th}")
    return prof, wins


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--source", default=CFG.source)
    ap.add_argument("--from-csv")
    ap.add_argument("--headless", action="store_true")
    a = ap.parse_args()
    if a.from_csv:
        df = pd.read_csv(a.from_csv)
        if "label" in df:
            df = df[df["label"] == 0]
        df = df[["t", "ear", "mar", "pitch", "yaw", "roll", "face"]]
    else:
        df = record(a.source, a.seconds, show=not a.headless)
    calibrate(a.driver, df)
