"""
Modelos de IA:

* DriverProfile (NO SUPERVISADO, uno por conductor)
    - Se entrena SOLO con ventanas de conducción normal del conductor (calibración).
    - Isolation Forest: aísla ventanas raras respecto al patrón normal.
    - Autoencoder (MLP 16-4-16): aprende a reconstruir lo normal; error alto = anomalía.
    - Umbral de cada detector = percentil 99 de su puntaje en la calibración.

* SupervisedModel (SUPERVISADO, global)
    - Random Forest multiclase: normal / somnolencia / distracción.
    - Se entrena con ventanas etiquetadas de varios conductores. Como las
      características son relativas a la línea base de cada uno, generaliza
      a conductores nuevos.

* fuse(): combina ambos en un riesgo en [0, 1].
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from config import CFG
from features import FEATURES


class DriverProfile:
    def __init__(self, driver_id, thresholds=None, cfg=CFG):
        self.driver_id = driver_id
        self.th = thresholds
        self.cfg = cfg
        self.scaler = self.iforest = self.ae = None
        self.if_thr = self.ae_thr = None

    # ------------------------------------------------------------------
    def fit(self, windows: pd.DataFrame, seed=0):
        X = windows[FEATURES].to_numpy(float)
        self.scaler = StandardScaler().fit(X)
        # evita divisiones por ~0 en rasgos casi constantes (p. ej. yawn_count=0 siempre)
        self.scaler.scale_ = np.maximum(self.scaler.scale_, 0.05)
        Xs = self.scaler.transform(X)

        self.iforest = IsolationForest(n_estimators=200, contamination=self.cfg.iforest_contamination,
                                       random_state=seed).fit(Xs)
        self.ae = MLPRegressor(hidden_layer_sizes=self.cfg.ae_hidden, activation="tanh",
                               max_iter=2000, alpha=1e-3, random_state=seed).fit(Xs, Xs)

        if_s, ae_s = self._raw_scores(Xs)
        self.if_thr = float(np.percentile(if_s, self.cfg.anomaly_pct))
        self.ae_thr = float(np.percentile(ae_s, self.cfg.anomaly_pct))
        return self

    def _raw_scores(self, Xs):
        if_s = -self.iforest.score_samples(Xs)            # mayor = más anómalo
        ae_s = np.mean((self.ae.predict(Xs) - Xs) ** 2, axis=1)
        return if_s, ae_s

    def scores(self, windows: pd.DataFrame):
        """Devuelve (if_norm, ae_norm) en [0,1]; 0.5 == umbral del percentil 99."""
        Xs = self.scaler.transform(windows[FEATURES].to_numpy(float))
        if_s, ae_s = self._raw_scores(Xs)
        return (np.clip(if_s / self.if_thr, 0, 2) / 2, np.clip(ae_s / self.ae_thr, 0, 2) / 2)

    # ------------------------------------------------------------------
    def save(self, root="profiles"):
        d = os.path.join(root, self.driver_id)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "profile.json"), "w", encoding="utf-8") as f:
            json.dump({"driver_id": self.driver_id, "thresholds": self.th,
                       "if_thr": self.if_thr, "ae_thr": self.ae_thr}, f, indent=2)
        joblib.dump({"scaler": self.scaler, "iforest": self.iforest, "ae": self.ae},
                    os.path.join(d, "models.joblib"))
        return d

    @classmethod
    def load(cls, driver_id, root="profiles", cfg=CFG):
        d = os.path.join(root, driver_id)
        meta = json.load(open(os.path.join(d, "profile.json"), encoding="utf-8"))
        p = cls(driver_id, meta["thresholds"], cfg)
        p.if_thr, p.ae_thr = meta["if_thr"], meta["ae_thr"]
        m = joblib.load(os.path.join(d, "models.joblib"))
        p.scaler, p.iforest, p.ae = m["scaler"], m["iforest"], m["ae"]
        return p


class SupervisedModel:
    def __init__(self, seed=0):
        self.clf = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3,
                                          class_weight="balanced", random_state=seed, n_jobs=-1)

    def fit(self, windows: pd.DataFrame):
        self.clf.fit(windows[FEATURES].to_numpy(float), windows["label"].to_numpy(int))
        return self

    def predict_proba(self, windows: pd.DataFrame):
        """Matriz (n, 3) con P(normal), P(somnolencia), P(distracción)."""
        P = self.clf.predict_proba(windows[FEATURES].to_numpy(float))
        full = np.zeros((len(P), 3))
        full[:, self.clf.classes_] = P
        return full

    def save(self, path="models/supervised.joblib"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.clf, path)

    @classmethod
    def load(cls, path="models/supervised.joblib"):
        m = cls()
        m.clf = joblib.load(path)
        return m

    def feature_importance(self):
        return pd.Series(self.clf.feature_importances_, index=FEATURES).sort_values(ascending=False)


def fuse(p_sup, if_norm, ae_norm, cfg=CFG):
    """Riesgo fusionado en [0,1].
    p_sup: matriz (n,3) del supervisado o None si no hay modelo supervisado."""
    if p_sup is None:
        return 0.5 * if_norm + 0.5 * ae_norm, np.zeros(len(if_norm), int)
    p_risk = 1.0 - p_sup[:, 0]
    risk = cfg.w_sup * p_risk + cfg.w_if * if_norm + cfg.w_ae * ae_norm
    kind = np.where(p_sup[:, 1] >= p_sup[:, 2], 1, 2)     # tipo de riesgo más probable
    return np.clip(risk, 0, 1), kind
