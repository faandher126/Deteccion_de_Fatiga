"""
Entrena el clasificador SUPERVISADO (normal / somnolencia / distracción)
con logs etiquetados de varios conductores (salida de run_detector.py con
teclas n/s/d, o de synthetic_data.py).

  python train_supervised.py --data "logs/*.csv"

Para cada conductor, los umbrales/línea base se toman de su perfil calibrado
si existe; si no, de sus propios frames etiquetados como normales.
Reporta validación "deja-un-conductor-fuera" (LODO): mide qué tan bien
generaliza a un conductor que el modelo nunca vio.
"""
import argparse
import glob

import pandas as pd
from sklearn.metrics import classification_report

from config import CFG, LABEL_NAMES
from features import frames_to_windows, thresholds_from_calibration
from models import DriverProfile, SupervisedModel


def build_windows(frames: pd.DataFrame, calib: dict = None):
    """frames: DataFrame con driver_id, session_id, t, ear, mar, pitch, yaw, face, label."""
    out = []
    for drv, g in frames.groupby("driver_id"):
        if calib and drv in calib:
            th = calib[drv]
        else:
            try:
                th = DriverProfile.load(drv).th
            except FileNotFoundError:
                th = thresholds_from_calibration(g[g["label"] == 0], CFG)
        for ses, s in g.groupby("session_id"):
            w = frames_to_windows(s.sort_values("t"), th, CFG)
            w["driver_id"], w["session_id"] = drv, ses
            out.append(w)
    return pd.concat(out, ignore_index=True)


def lodo_report(wins):
    preds, trues = [], []
    for drv in wins["driver_id"].unique():
        tr, te = wins[wins.driver_id != drv], wins[wins.driver_id == drv]
        m = SupervisedModel().fit(tr)
        preds += list(m.predict_proba(te).argmax(1))
        trues += list(te["label"])
    print(classification_report(trues, preds, labels=[0, 1, 2],
                                target_names=[LABEL_NAMES[i] for i in range(3)], zero_division=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="logs/*.csv")
    ap.add_argument("--out", default="models/supervised.joblib")
    a = ap.parse_args()
    frames = pd.concat([pd.read_csv(f) for f in glob.glob(a.data)], ignore_index=True)
    wins = build_windows(frames)
    print(f"{len(wins)} ventanas, {wins.driver_id.nunique()} conductores")
    if wins.driver_id.nunique() > 1:
        print("== Validación deja-un-conductor-fuera ==")
        lodo_report(wins)
    m = SupervisedModel().fit(wins)
    m.save(a.out)
    print("Importancia de características:\n", m.feature_importance().head(8))
    print("[ok] Modelo guardado en", a.out)
