"""
API REST (Flask) del Asistente Corporativo Inteligente.

Endpoints
---------
GET  /health               Estado de la API y de los modelos
POST /api/v1/intent        Clasifica la intención de un texto            {"texto": "..."}
POST /api/v1/image         Clasifica una imagen (multipart, campo "imagen")
POST /api/v1/agent         Agente híbrido: texto y/o imagen + session_id  (multipart o JSON)
POST /api/v1/agent/reset   Borra la memoria de una sesión                 {"session_id": "..."}
GET  /api/v1/metrics       Métricas de monitoreo + métricas de evaluación de los modelos

Ejecutar:  python -m api.app      (desde la carpeta raíz del proyecto)
"""
import glob
import json
import os
import sys
import time
import uuid

from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.services.agent import AgenteHibrido  # noqa: E402
from api.services.monitor import Monitor, crear_logger  # noqa: E402
from api.services.nlp_service import NLPService  # noqa: E402
from api.services.vision_service import ImagenInvalida, VisionService  # noqa: E402

REPORTS_DIR = os.environ.get("REPORTS_DIR", os.path.join(os.path.dirname(__file__), "..", "reports"))
MAX_TEXTO = 1000


def create_app(nlp=None, vision=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024  # rechaza cargas > 6 MB (error 413)
    app.config["JSON_AS_ASCII"] = False
    app.json.ensure_ascii = False

    logger = crear_logger()
    monitor = Monitor()

    if nlp is None:
        nlp = NLPService()
        nlp.cargar()
    if vision is None:
        vision = VisionService()
        vision.cargar()
    agente = AgenteHibrido(nlp, vision, logger)

    logger.info(f"NLP cargado={nlp.cargado} {nlp.error or ''}")
    logger.info(f"Visión cargada={vision.cargado} {vision.error or ''}")

    api_key = os.environ.get("API_KEY")  # opcional: protege la API con una llave

    # ------------------------------------------------------------ middleware
    @app.before_request
    def antes():
        g.inicio = time.perf_counter()
        g.request_id = uuid.uuid4().hex[:8]
        if api_key and request.path.startswith("/api/") and request.headers.get("X-API-Key") != api_key:
            return error(401, "Llave de API inválida o ausente")

    @app.after_request
    def despues(resp):
        ms = (time.perf_counter() - g.get("inicio", time.perf_counter())) * 1000
        monitor.registrar_peticion(request.path, resp.status_code, ms)
        resp.headers["X-Request-ID"] = g.get("request_id", "-")
        resp.headers["X-Response-Time-ms"] = f"{ms:.1f}"
        logger.info(f"[{g.get('request_id', '-')}] {request.method} {request.path} -> {resp.status_code} ({ms:.1f} ms)")
        return resp

    def error(codigo, mensaje):
        monitor.registrar_error(request.path, mensaje)
        logger.warning(f"[{g.get('request_id', '-')}] ERROR {codigo}: {mensaje}")
        return jsonify({"ok": False, "error": mensaje, "codigo": codigo, "request_id": g.get("request_id")}), codigo

    @app.errorhandler(HTTPException)
    def http_error(e):
        mensajes = {404: "Ruta no encontrada", 405: "Método no permitido", 413: "El archivo es demasiado grande (máx. 6 MB)"}
        return error(e.code, mensajes.get(e.code, e.description))

    @app.errorhandler(Exception)
    def error_inesperado(e):
        logger.exception("Error no controlado")
        return error(500, "Error interno del servidor")

    def leer_texto(requerido=True):
        datos = request.get_json(silent=True) or request.form
        texto = (datos.get("texto") or "").strip()
        if requerido and not texto:
            raise ValueError("El campo 'texto' es obligatorio")
        if len(texto) > MAX_TEXTO:
            raise ValueError(f"El texto supera {MAX_TEXTO} caracteres")
        return texto

    # ------------------------------------------------------------- endpoints
    @app.get("/")
    def raiz():
        return jsonify({"servicio": "Asistente Corporativo Inteligente - API", "version": "1.0",
                        "endpoints": ["/health", "/api/v1/intent", "/api/v1/image", "/api/v1/agent",
                                      "/api/v1/agent/reset", "/api/v1/metrics"]})

    @app.get("/health")
    def health():
        ok = nlp.cargado and vision.cargado
        return jsonify({
            "ok": ok,
            "estado": "operativo" if ok else "degradado",
            "modelos": {
                "nlp": {"cargado": nlp.cargado, "error": nlp.error, "clases": nlp.clases},
                "vision": {"cargado": vision.cargado, "error": vision.error, "clases": vision.clases},
            },
        }), 200 if ok else 503

    @app.post("/api/v1/intent")
    def intent():
        try:
            texto = leer_texto()
        except ValueError as e:
            return error(400, str(e))
        if not nlp.cargado:
            return error(503, "El modelo de NLP no está disponible")
        res = nlp.predecir(texto)
        monitor.registrar_nlp(res["intencion"], res["confianza"])
        return jsonify({"ok": True, **res})

    @app.post("/api/v1/image")
    def image():
        archivo = request.files.get("imagen")
        if archivo is None:
            return error(400, "Envía la imagen en el campo 'imagen' (multipart/form-data)")
        try:
            res = vision.predecir(archivo.read())
        except ImagenInvalida as e:
            return error(400, str(e))
        except RuntimeError as e:
            return error(503, str(e))
        monitor.registrar_vision(res["categoria"])
        return jsonify({"ok": True, **res})

    @app.post("/api/v1/agent")
    def agent():
        datos = request.get_json(silent=True) or request.form
        session_id = (datos.get("session_id") or "anonima")[:64]
        archivo = request.files.get("imagen")
        try:
            texto = leer_texto(requerido=False)
            res = agente.procesar(session_id, texto, archivo.read() if archivo else None)
        except (ValueError, ImagenInvalida) as e:
            return error(400, str(e))

        if res.get("nlp"):
            monitor.registrar_nlp(res["nlp"]["intencion"], res["nlp"]["confianza"])
        if res.get("vision"):
            monitor.registrar_vision(res["vision"]["categoria"])
        monitor.registrar_agente(res["capa"], res["fallback"])
        return jsonify({"ok": True, "session_id": session_id, **res})

    @app.post("/api/v1/agent/reset")
    def agent_reset():
        datos = request.get_json(silent=True) or request.form
        agente.reiniciar(datos.get("session_id") or "anonima")
        return jsonify({"ok": True})

    @app.get("/api/v1/metrics")
    def metrics():
        evaluacion = {}
        for ruta in glob.glob(os.path.join(REPORTS_DIR, "metricas_*.json")):
            with open(ruta, encoding="utf-8") as f:
                evaluacion[os.path.basename(ruta)[9:-5]] = json.load(f)
        return jsonify({"ok": True, "monitoreo": monitor.resumen(), "evaluacion_modelos": evaluacion})

    app.extensions["agente"] = agente
    app.extensions["monitor"] = monitor
    return app


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 5000))
    create_app().run(host="0.0.0.0", port=puerto, threaded=True)
