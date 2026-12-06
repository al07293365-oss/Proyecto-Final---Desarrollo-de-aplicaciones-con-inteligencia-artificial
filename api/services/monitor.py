"""
Monitoreo básico: bitácora (log) en archivo + métricas en memoria.

- Cada petición se registra con su endpoint, estado y tiempo de respuesta.
- Los errores se guardan (los últimos 20) para verlos en la interfaz.
- /metrics devuelve todo esto en JSON y Streamlit lo muestra en la pestaña "Monitoreo".
"""
import logging
import os
import threading
import time
from collections import Counter, deque
from logging.handlers import RotatingFileHandler

LOG_DIR = os.environ.get("LOG_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "logs"))


def crear_logger(nombre="asistente_api"):
    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger(nombre)
    if logger.handlers:  # evita duplicar handlers si se importa dos veces
        return logger
    logger.setLevel(logging.INFO)
    formato = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    archivo = RotatingFileHandler(os.path.join(LOG_DIR, "api.log"), maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    archivo.setFormatter(formato)
    consola = logging.StreamHandler()
    consola.setFormatter(formato)

    logger.addHandler(archivo)
    logger.addHandler(consola)
    return logger


class Monitor:
    def __init__(self):
        self._lock = threading.Lock()
        self.inicio = time.time()
        self.peticiones = Counter()       # por endpoint
        self.estados = Counter()          # por código HTTP
        self.intenciones = Counter()
        self.categorias = Counter()
        self.capas_agente = Counter()
        self.fallbacks = 0
        self.latencias = deque(maxlen=500)
        self.confianzas_nlp = deque(maxlen=500)
        self.errores = deque(maxlen=20)

    def registrar_peticion(self, endpoint, estado, ms):
        with self._lock:
            self.peticiones[endpoint] += 1
            self.estados[str(estado)] += 1
            self.latencias.append(ms)

    def registrar_error(self, endpoint, mensaje):
        with self._lock:
            self.errores.append({"hora": time.strftime("%Y-%m-%d %H:%M:%S"), "endpoint": endpoint, "error": mensaje})

    def registrar_nlp(self, intencion, confianza):
        with self._lock:
            self.intenciones[intencion] += 1
            self.confianzas_nlp.append(confianza)

    def registrar_vision(self, categoria):
        with self._lock:
            self.categorias[categoria] += 1

    def registrar_agente(self, capa, fallback=False):
        with self._lock:
            self.capas_agente[capa] += 1
            if fallback:
                self.fallbacks += 1

    def resumen(self):
        with self._lock:
            lat = sorted(self.latencias)
            total = sum(self.peticiones.values())
            errores = sum(v for k, v in self.estados.items() if k.startswith(("4", "5")))
            total_agente = sum(self.capas_agente.values())
            p95 = lat[int(len(lat) * 0.95) - 1] if lat else 0
            return {
                "uptime_seg": round(time.time() - self.inicio, 1),
                "total_peticiones": total,
                "peticiones_por_endpoint": dict(self.peticiones),
                "codigos_http": dict(self.estados),
                "tasa_error": round(errores / total, 4) if total else 0.0,
                "latencia_promedio_ms": round(sum(lat) / len(lat), 1) if lat else 0,
                "latencia_p95_ms": round(p95, 1),
                "intenciones": dict(self.intenciones),
                "confianza_promedio_nlp": round(sum(self.confianzas_nlp) / len(self.confianzas_nlp), 4) if self.confianzas_nlp else 0,
                "categorias_imagen": dict(self.categorias),
                "capas_agente": dict(self.capas_agente),
                "tasa_fallback": round(self.fallbacks / total_agente, 4) if total_agente else 0.0,
                "ultimos_errores": list(self.errores),
            }
