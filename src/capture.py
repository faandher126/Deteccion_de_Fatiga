"""
Fuente de video unificada:
  "0", "1"...                     -> cámara USB / webcam
  "picam"                         -> Raspberry Pi Camera (picamera2)
  "http://<ip>:81/stream"         -> ESP32-CAM (MJPEG)
  "video.mp4"                     -> archivo (pruebas / etiquetado offline)

Se lee en un hilo aparte y se entrega SIEMPRE el último frame (evita el
retraso acumulado típico del stream de la ESP32-CAM).
"""
import threading
import time

import cv2


class FrameStream:
    def __init__(self, source="0", width=640, height=480):
        self.is_file = False
        self.picam = None
        if source == "picam":
            from picamera2 import Picamera2  # type: ignore  # solo Raspberry Pi
            self.picam = Picamera2()
            self.picam.configure(self.picam.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"}))
            self.picam.start()
        else:
            src = int(source) if str(source).isdigit() else source
            self.cap = cv2.VideoCapture(src)
            if isinstance(src, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.is_file = isinstance(src, str) and not src.startswith(("http", "rtsp"))
            if not self.cap.isOpened():
                raise RuntimeError(f"No se pudo abrir la fuente de video: {source}")
        self.frame, self.ok, self.running = None, True, True
        self.fps_file = self.cap.get(cv2.CAP_PROP_FPS) if self.is_file else None
        self.n_read = 0
        if not self.is_file:
            threading.Thread(target=self._loop, daemon=True).start()

    def _grab(self):
        if self.picam is not None:
            return True, cv2.cvtColor(self.picam.capture_array(), cv2.COLOR_RGB2BGR)
        return self.cap.read()

    def _loop(self):
        while self.running:
            ok, f = self._grab()
            if not ok:
                time.sleep(0.05)
                continue
            self.frame = f

    def read(self):
        """Devuelve (ok, frame, t_seg). Para archivos, t sale de los FPS del video."""
        if self.is_file:
            ok, f = self._grab()
            self.n_read += 1
            return ok, f, self.n_read / (self.fps_file or 30.0)
        while self.frame is None and self.running:
            time.sleep(0.01)
        f, self.frame = self.frame, None
        return True, f, time.time()

    def release(self):
        self.running = False
        if self.picam is not None:
            self.picam.stop()
        else:
            self.cap.release()
