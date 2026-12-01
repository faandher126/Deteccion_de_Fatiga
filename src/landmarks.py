"""
Extracción de landmarks faciales con MediaPipe y cálculo de:
  - EAR  (Eye Aspect Ratio)      -> ojos cerrados / parpadeos / PERCLOS
  - MAR  (Mouth Aspect Ratio)    -> bostezos
  - Pose de cabeza (pitch, yaw, roll) con solvePnP -> cabeza caída / distracción

Soporta la API clásica (mp.solutions.face_mesh) y la API "Tasks"
(FaceLandmarker, requiere models/face_landmarker.task) para versiones nuevas de MediaPipe.
"""
import os
import numpy as np
import cv2

# Índices de la malla de 468/478 puntos de MediaPipe Face Mesh
# Orden para EAR: [p1 (esquina ext), p2, p3, p4 (esquina int), p5, p6]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
# Boca: comisuras (61, 291) y tres pares verticales internos
MOUTH_CORNERS = (61, 291)
MOUTH_VERTICAL = [(81, 178), (13, 14), (311, 402)]
# Puntos para pose de cabeza
POSE_IDX = [1, 152, 33, 263, 61, 291]  # nariz, mentón, ojo izq ext, ojo der ext, boca izq, boca der
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),          # punta de la nariz
    (0.0, -63.6, -12.5),      # mentón
    (-43.3, 32.7, -26.0),     # esquina ojo izquierdo
    (43.3, 32.7, -26.0),      # esquina ojo derecho
    (-28.9, -28.9, -24.1),    # comisura izquierda
    (28.9, -28.9, -24.1),     # comisura derecha
], dtype=np.float64)


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(pts, idx):
    p = [pts[i] for i in idx]
    return (_dist(p[1], p[5]) + _dist(p[2], p[4])) / (2.0 * _dist(p[0], p[3]) + 1e-6)


def mouth_aspect_ratio(pts):
    width = _dist(pts[MOUTH_CORNERS[0]], pts[MOUTH_CORNERS[1]])
    vert = sum(_dist(pts[a], pts[b]) for a, b in MOUTH_VERTICAL)
    return vert / (3.0 * width + 1e-6)


def head_pose(pts, w, h):
    """Devuelve (pitch, yaw, roll) en grados. pitch<0 => cabeza hacia abajo."""
    image_pts = np.array([pts[i][:2] for i in POSE_IDX], dtype=np.float64)
    focal = w
    cam = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_3D, image_pts, cam, np.zeros((4, 1)),
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = angles
    # normalizar pitch a [-90, 90]
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return float(-pitch), float(yaw), float(roll)


class FaceAnalyzer:
    """Envuelve MediaPipe y devuelve un dict de medidas por frame."""

    def __init__(self, task_model=None, pitch_sign=1):
        self.pitch_sign = pitch_sign
        if task_model is None:
            task_model = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "models", "face_landmarker.task")
        import mediapipe as mp
        self.mode = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.mode = "solutions"
        else:
            if not os.path.exists(task_model):
                raise FileNotFoundError(
                    f"MediaPipe sin 'solutions': descarga face_landmarker.task en {task_model} "
                    "(https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                    "face_landmarker/float16/latest/face_landmarker.task)")
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=task_model),
                running_mode=vision.RunningMode.VIDEO, num_faces=1)
            self.mesh = vision.FaceLandmarker.create_from_options(opts)
            self._mp = mp
            self._ts = 0
            self.mode = "tasks"

    def _landmarks(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.mode == "solutions":
            res = self.mesh.process(rgb)
            if not res.multi_face_landmarks:
                return None
            return res.multi_face_landmarks[0].landmark
        self._ts += 33
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self.mesh.detect_for_video(img, self._ts)
        if not res.face_landmarks:
            return None
        return res.face_landmarks[0]

    def analyze(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        lms = self._landmarks(frame_bgr)
        if lms is None:
            return {"face": 0, "ear": np.nan, "mar": np.nan,
                    "pitch": np.nan, "yaw": np.nan, "roll": np.nan, "pts": None}
        pts = np.array([(lm.x * w, lm.y * h, lm.z * w) for lm in lms])
        ear = (eye_aspect_ratio(pts, LEFT_EYE) + eye_aspect_ratio(pts, RIGHT_EYE)) / 2.0
        mar = mouth_aspect_ratio(pts)
        pitch, yaw, roll = head_pose(pts, w, h)
        pitch *= self.pitch_sign
        return {"face": 1, "ear": ear, "mar": mar,
                "pitch": pitch, "yaw": yaw, "roll": roll, "pts": pts}


def draw_overlay(frame, m, state_txt="", color=(0, 200, 0)):
    if m.get("pts") is not None:
        for i in LEFT_EYE + RIGHT_EYE + [61, 291, 13, 14, 81, 178, 311, 402]:
            x, y = m["pts"][i][:2]
            cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 255), -1)
    y0 = 22
    for k in ("ear", "mar", "pitch", "yaw"):
        v = m.get(k)
        txt = f"{k.upper()}: {v:.2f}" if v is not None and not np.isnan(v) else f"{k.upper()}: --"
        cv2.putText(frame, txt, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y0 += 22
    if state_txt:
        cv2.putText(frame, state_txt, (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame
