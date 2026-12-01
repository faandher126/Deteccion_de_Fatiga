"""
Características temporales a partir de las medidas por frame (EAR, MAR, pose):

1) RuleEngine: reglas instantáneas con temporizadores (microsueño, bostezo,
   cabeza caída, mirada fuera de la vía, rostro perdido). Basadas en tiempo real
   (segundos), no en nº de frames, porque la ESP32-CAM tiene FPS variable.

2) window_features(): vector de características sobre una ventana deslizante
   (PERCLOS, tasa/duración de parpadeo, bostezos, desviación de cabeza...),
   expresadas RELATIVAS a la línea base del conductor => esto es lo que permite
   que el modelo "aprenda el patrón normal de cada conductor".
"""
import numpy as np
import pandas as pd

from config import CFG

FEATURES = [
    "perclos", "blink_rate", "blink_dur_mean", "max_closure_s", "long_closures",
    "ear_mean_rel", "ear_std_rel",
    "yawn_count", "mar_p95_rel",
    "pitch_dev_mean", "pitch_drop_frac", "pitch_std",
    "yaw_absdev_mean", "yaw_off_frac", "yaw_std", "max_yaw_off_s", "max_pitch_drop_s",
    "face_lost_frac", "max_face_lost_s",
]


def default_thresholds(cfg=CFG):
    return {"ear_open": 0.30, "ear_thr": cfg.ear_thr_default,
            "mar_thr": cfg.mar_thr_default, "pitch_base": 0.0, "yaw_base": 0.0}


def thresholds_from_calibration(frames: pd.DataFrame, cfg=CFG):
    """Umbrales personalizados a partir de frames de conducción normal."""
    f = frames[frames["face"] == 1]
    ear_open = float(np.nanpercentile(f["ear"], 60))      # EAR típico con ojo abierto
    mar_p99 = float(np.nanpercentile(f["mar"], 99))
    return {
        "ear_open": ear_open,
        "ear_thr": cfg.ear_ratio * ear_open,
        "mar_thr": max(cfg.mar_min, cfg.mar_k * mar_p99),
        "pitch_base": float(np.nanmedian(f["pitch"])),
        "yaw_base": float(np.nanmedian(f["yaw"])),
    }


def runs(mask, t):
    """Tramos contiguos donde mask es True -> lista de (i_ini, i_fin, duración_s)."""
    out = []
    if len(mask) == 0:
        return out
    m = np.asarray(mask, dtype=bool)
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.0
    edges = np.diff(np.r_[0, m.astype(int), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
    for s, e in zip(starts, ends):
        out.append((s, e, float(t[e] - t[s] + dt)))
    return out


def window_features(t, ear, mar, pitch, yaw, face, th, cfg=CFG):
    t = np.asarray(t, float)
    ear, mar = np.asarray(ear, float), np.asarray(mar, float)
    pitch, yaw = np.asarray(pitch, float), np.asarray(yaw, float)
    face = np.asarray(face, int)
    dur = max(t[-1] - t[0], 1e-3) if len(t) > 1 else 1.0
    valid = face == 1
    nv = max(valid.sum(), 1)

    closed = np.where(valid, ear < th["ear_thr"], False)
    cr = runs(closed, t)
    blinks = [d for *_, d in cr if cfg.blink_min_s <= d <= cfg.blink_max_s]
    longs = [d for *_, d in cr if d > cfg.blink_max_s]
    yawns = [d for *_, d in runs(np.where(valid, mar > th["mar_thr"], False), t) if d >= cfg.yawn_s * 0.8]

    e, m = ear[valid], mar[valid]
    pd_, yd = pitch[valid] - th["pitch_base"], yaw[valid] - th["yaw_base"]
    sg = lambda f, x, d=0.0: float(f(x)) if len(x) else d
    return {
        "perclos": closed.sum() / nv,
        "blink_rate": len(blinks) / dur * 60.0,
        "blink_dur_mean": sg(np.mean, np.array(blinks)),
        "max_closure_s": max([d for *_, d in cr], default=0.0),
        "long_closures": float(len(longs)),
        "ear_mean_rel": sg(np.mean, e, th["ear_open"]) / th["ear_open"],
        "ear_std_rel": sg(np.std, e) / th["ear_open"],
        "yawn_count": float(len(yawns)),
        "mar_p95_rel": (float(np.percentile(m, 95)) if len(m) else 0.0) / th["mar_thr"],
        "pitch_dev_mean": sg(np.mean, pd_),
        "pitch_drop_frac": sg(np.mean, pd_ < -cfg.head_drop_deg),
        "pitch_std": sg(np.std, pd_),
        "yaw_absdev_mean": sg(np.mean, np.abs(yd)),
        "yaw_off_frac": sg(np.mean, np.abs(yd) > cfg.distraction_yaw_deg),
        "yaw_std": sg(np.std, yd),
        # duración de la mirada fuera de la vía más larga (regla de los 2 s de NHTSA)
        "max_yaw_off_s": max([d for *_, d in runs(np.where(valid, np.abs(yaw - th["yaw_base"]) > cfg.distraction_yaw_deg, False), t)], default=0.0),
        "max_pitch_drop_s": max([d for *_, d in runs(np.where(valid, (pitch - th["pitch_base"]) < -cfg.head_drop_deg, False), t)], default=0.0),
        "face_lost_frac": 1.0 - valid.mean(),
        "max_face_lost_s": max([d for *_, d in runs(~valid, t)], default=0.0),
    }


def frames_to_windows(df: pd.DataFrame, th, cfg=CFG):
    """Convierte un DataFrame de frames (una sesión) en ventanas deslizantes.
    La etiqueta de la ventana es el estado de los últimos `step` segundos más
    frecuente en el último tercio de la ventana (lo que el detector debería decir 'ahora')."""
    t = df["t"].to_numpy()
    rows = []
    t_end = t[0] + cfg.win_s
    while t_end <= t[-1]:
        sel = (t > t_end - cfg.win_s) & (t <= t_end)
        w = df[sel]
        if len(w) > 5:
            feats = window_features(w["t"], w["ear"], w["mar"], w["pitch"], w["yaw"], w["face"], th, cfg)
            feats["t_end"] = t_end
            if "label" in w:
                recent = w[w["t"] > t_end - cfg.win_s / 3]["label"]
                feats["label"] = int(recent.mode().iloc[0])
            if "confounder" in w:
                recent = w[w["t"] > t_end - cfg.win_s / 3]["confounder"]
                feats["confounder"] = recent.mode().iloc[0]
            rows.append(feats)
        t_end += cfg.step_s
    return pd.DataFrame(rows)


class RuleEngine:
    """Reglas con temporizador. update() devuelve la lista de eventos que se
    DISPARAN en este frame (cada episodio dispara una sola vez)."""

    RULES = ("microsueno", "bostezo", "cabeza_caida", "distraccion", "rostro_perdido")

    def __init__(self, th, cfg=CFG):
        self.th, self.cfg = th, cfg
        self.start = {r: None for r in self.RULES}
        self.fired = {r: False for r in self.RULES}

    def _cond(self, m):
        th, c = self.th, self.cfg
        f = m["face"] == 1
        return {
            "microsueno": (f and m["ear"] < th["ear_thr"], c.microsleep_s),
            "bostezo": (f and m["mar"] > th["mar_thr"], c.yawn_s),
            "cabeza_caida": (f and (m["pitch"] - th["pitch_base"]) < -c.head_drop_deg, c.head_drop_s),
            "distraccion": (f and abs(m["yaw"] - th["yaw_base"]) > c.distraction_yaw_deg, c.distraction_s),
            "rostro_perdido": (not f, c.face_lost_s),
        }

    def update(self, t, m):
        events = []
        for r, (active, hold) in self._cond(m).items():
            if active:
                if self.start[r] is None:
                    self.start[r] = t
                if not self.fired[r] and t - self.start[r] >= hold:
                    self.fired[r] = True
                    events.append(r)
            else:
                self.start[r], self.fired[r] = None, False
        return events

    def active_flags(self):
        return {r: self.fired[r] for r in self.RULES}


class SirenLatch:
    """Enclava microsueño / cabeza caída. Solo se libera cuando el rostro es visible,
    con ojos abiertos y cabeza levantada, durante siren_release_s seguidos. Perder el
    rostro NO la libera (la cabeza puede haber caído fuera de cuadro)."""

    CRITICAL = ("microsueno", "cabeza_caida")

    def __init__(self, rules):
        self.rules = rules
        self.kind = None
        self.ok_since = None

    def update(self, t, m, events):
        for ev in events:
            if ev in self.CRITICAL:
                self.kind, self.ok_since = ev, None
        if self.kind:
            cond = self.rules._cond(m)
            recovered = m["face"] == 1 and not any(cond[r][0] for r in self.CRITICAL)
            if not recovered:
                self.ok_since = None
            elif self.ok_since is None:
                self.ok_since = t
            elif t - self.ok_since >= self.rules.cfg.siren_release_s:
                self.kind = self.ok_since = None
        return self.kind


def rule_score(feats: pd.DataFrame, cfg=CFG):
    """Puntaje continuo de las reglas a nivel ventana (>=1 => alguna regla excedida).
    Sirve como línea base 'solo umbrales' para comparar contra los modelos de IA."""
    s = np.column_stack([
        feats["perclos"] / 0.15,
        feats["max_closure_s"] / cfg.microsleep_s,
        feats["yawn_count"] / 1.0,
        feats["max_pitch_drop_s"] / cfg.head_drop_s,
        feats["max_yaw_off_s"] / cfg.distraction_s,
        feats["max_face_lost_s"] / cfg.face_lost_s,
    ])
    return s.max(axis=1)
