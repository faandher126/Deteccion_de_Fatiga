"""
Alertas sonoras con buzzer, sin bloquear el bucle de visión (hilo aparte).

Backends:
  gpio    -> buzzer conectado a la Raspberry Pi (gpiozero, pin BCM configurable)
  esp32   -> buzzer conectado a la ESP32-CAM; se activa con GET http://<ip>/buzz?p=<patrón>
  pc      -> tonos por los altavoces de la PC (Windows, winsound)
  console -> imprime y emite '\a' (para pruebas en PC)

Patrones (on_s, off_s, repeticiones):
  microsueno     -> pitido largo continuo (máxima urgencia)
  somnolencia    -> 3 pitidos medios
  distraccion    -> 2 pitidos cortos
  bostezo        -> 1 pitido corto (aviso temprano)
"""
import queue
import threading
import time
import urllib.request

from config import CFG

try:
    import winsound  # solo Windows
except ImportError:
    winsound = None

PATTERNS = {
    "microsueno": (2.0, 0.0, 1),
    "cabeza_caida": (2.0, 0.0, 1),
    "somnolencia": (0.4, 0.2, 3),
    "distraccion": (0.15, 0.15, 2),
    "rostro_perdido": (0.15, 0.15, 2),
    "bostezo": (0.15, 0.0, 1),
}
PRIORITY = {"microsueno": 3, "cabeza_caida": 3, "somnolencia": 2,
            "distraccion": 2, "rostro_perdido": 1, "bostezo": 1}

# Tonos para PC: lista de (frecuencia_hz, duracion_ms); más agudo = más urgente
TONES = {
    "somnolencia": [(1500, 400)] * 3,
    "distraccion": [(1200, 200)] * 2,
    "rostro_perdido": [(1000, 200)] * 2,
    "bostezo": [(800, 250)],
}
# Sirena continua (microsueño / cabeza caída): se repite hasta la recuperación
SIREN = [(2400, 250), (1600, 250)]


class Buzzer:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.backend = cfg.buzzer_backend
        self._dev = None
        if self.backend in ("auto", "gpio"):
            try:
                from gpiozero import Buzzer as GZ  # type: ignore  # solo Raspberry Pi
                self._dev = GZ(cfg.buzzer_gpio_pin)
                self.backend = "gpio"
            except Exception:
                if self.backend == "gpio":
                    raise
                if cfg.esp32_url:
                    self.backend = "esp32"
                else:
                    self.backend = "pc" if winsound else "console"
        if self.backend == "pc" and winsound is None:
            print("[!] El sonido 'pc' solo funciona en Windows -> se usa 'console'")
            self.backend = "console"
        self.q = queue.Queue()
        self.last = {}
        self.siren = None
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def alert(self, kind):
        """Encola una alerta respetando el tiempo de enfriamiento por tipo."""
        now = time.time()
        if now - self.last.get(kind, 0) < self.cfg.alert_cooldown_s and PRIORITY.get(kind, 1) < 3:
            return False
        self.last[kind] = now
        self.q.put(kind)
        return True

    def set_siren(self, kind):
        """Sirena continua: suena mientras kind no sea None (no bloquea)."""
        self.siren = kind

    def stop(self):
        """Silencia la sirena y espera a que termine el tono en curso."""
        self.siren = None
        self.running = False
        self.thread.join(timeout=3)

    def _worker(self):
        shown = None
        while self.running:
            kind = siren = self.siren
            if siren:
                if siren != shown:
                    print(f"[ALERTA] {siren.upper()} - sirena activa", flush=True)
                    shown = siren
                while not self.q.empty():      # la sirena tiene prioridad
                    self.q.get_nowait()
            else:
                if shown:
                    print("[ok] Conductor recuperado: sirena apagada", flush=True)
                    shown = None
                try:
                    kind = self.q.get(timeout=0.05)
                except queue.Empty:
                    continue
            try:
                if siren:
                    self._siren_step(siren)
                else:
                    self._beep(kind)
            except Exception as e:             # p. ej. sin audio o sin red
                print(f"[buzzer {self.backend}] error:", e)
                time.sleep(0.5)

    def _sleep(self, secs):
        """Espera interrumpible: termina si cambia el estado de la sirena."""
        state, end = self.siren, time.time() + secs
        while time.time() < end and self.siren == state and self.running:
            time.sleep(0.02)

    def _send_esp32(self, kind):
        urllib.request.urlopen(f"{self.cfg.esp32_url}/buzz?p={kind}", timeout=0.5).close()

    def _siren_step(self, kind):
        """Un tramo corto de sirena; _worker lo repite mientras siga activa."""
        if self.backend == "pc":
            for freq, ms in SIREN:
                if self.siren:
                    winsound.Beep(freq, ms)
        elif self.backend == "gpio":
            self._dev.on()
            try:
                self._sleep(60)
            finally:
                self._dev.off()
        elif self.backend == "esp32":
            self._send_esp32(kind)
            self._sleep(PATTERNS[kind][0])     # el firmware suena ese tiempo por petición
        else:
            print("\a", end="", flush=True)
            self._sleep(0.5)

    def _beep(self, kind):
        if self.backend == "esp32":
            self._send_esp32(kind)
            return
        if self.backend == "pc":
            print(f"[ALERTA] {kind.upper()}", flush=True)
            for freq, ms in TONES.get(kind, [(1000, 300)]):
                if self.siren:
                    return                     # cede el paso a la sirena
                winsound.Beep(freq, ms)
            return
        on, off, rep = PATTERNS.get(kind, (0.3, 0.2, 1))
        for _ in range(rep):
            if self.siren:
                return
            if self.backend == "gpio":
                self._dev.on()
                self._sleep(on)
                self._dev.off()
            else:
                print(f"\a[ALERTA] {kind.upper()}", flush=True)
                self._sleep(on)
            self._sleep(off)
