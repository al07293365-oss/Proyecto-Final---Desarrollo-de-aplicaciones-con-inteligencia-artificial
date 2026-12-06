"""
Pruebas automáticas de la API y del agente (pytest).

No necesitan TensorFlow ni tus datos reales:
  * NLP: se entrena un modelo pequeño con frases de ejemplo.
  * Visión: se usa un modelo "falso" que decide por el color de la imagen
    (azul -> Apps, rojo -> Vehiculos), pero con la validación de imágenes real.

Ejecutar:  python -m pytest tests -v
"""
import io
import os
import sys

import joblib
import pytest
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("LOG_DIR", os.path.join(os.path.dirname(__file__), "..", "logs"))

from api.app import create_app  # noqa: E402
from api.services.nlp_service import NLPService  # noqa: E402
from api.services.text_utils import limpiar_texto  # noqa: E402
from api.services.vision_service import VisionService  # noqa: E402

FRASES = {
    "vacaciones": ["quiero pedir vacaciones", "solicitar dias de vacaciones", "cuantos dias de vacaciones tengo",
                   "necesito vacaciones la proxima semana", "tramite de vacaciones", "pedir permiso de vacaciones"],
    "soporte_ti": ["no puedo entrar a mi correo", "mi computadora no enciende", "olvide mi contraseña del sistema",
                   "la impresora no funciona", "error en la aplicacion", "no tengo acceso a la vpn"],
    "vehiculos": ["necesito un vehiculo de la empresa", "reservar camioneta", "el auto de la flotilla tiene una falla",
                  "solicitar vehiculo para visita", "mantenimiento del vehiculo", "asignacion de vehiculo"],
    "incidentes": ["reportar un incidente", "se cayo un compañero", "hay una fuga de agua", "reportar condicion insegura",
                   "incidente en la planta", "reportar un accidente laboral"],
    "auditorias": ["cuando es la auditoria", "documentos para la auditoria", "auditoria interna del area",
                   "resultados de la auditoria", "preparar auditoria de calidad", "calendario de auditorias"],
    "consulta_general": ["horario del comedor", "donde esta recursos humanos", "informacion general de la empresa",
                         "tengo una duda general", "cual es el horario de oficina", "consulta sobre prestaciones"],
}


class VisionFalsa(VisionService):
    """Decide por el color dominante. Usa la validación real de VisionService."""

    def __init__(self):
        super().__init__()
        self.cargado = True

    def predecir(self, datos):
        img = self.validar_imagen(datos)
        r, g, b = img.resize((1, 1)).getpixel((0, 0))
        prob = 0.95 if r > b else 0.05
        indice = int(prob > 0.5)
        return {"categoria": self.clases[indice], "confianza": max(prob, 1 - prob),
                "probabilidades": {"Apps": 1 - prob, "Vehiculos": prob}}


def imagen(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    carpeta = tmp_path_factory.mktemp("models")
    textos = [limpiar_texto(t) for frases in FRASES.values() for t in frases]
    etiquetas = [i for i, frases in FRASES.items() for _ in frases]
    vec = TfidfVectorizer()
    modelo = MultinomialNB(alpha=0.1).fit(vec.fit_transform(textos), etiquetas)
    joblib.dump(modelo, carpeta / "modelo_nlp.pkl")
    joblib.dump(vec, carpeta / "vectorizer.pkl")

    nlp = NLPService(str(carpeta))
    assert nlp.cargar()
    app = create_app(nlp=nlp, vision=VisionFalsa())
    app.config["TESTING"] = True
    return app.test_client()


def agente(client, sesion, texto="", img=None):
    data = {"texto": texto, "session_id": sesion}
    if img:
        data["imagen"] = (io.BytesIO(img), "captura.png")
    r = client.post("/api/v1/agent", data=data, content_type="multipart/form-data")
    return r.status_code, r.get_json()


# ------------------------------------------------------------- endpoints
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["ok"] is True


def test_intent_ok(client):
    r = client.post("/api/v1/intent", json={"texto": "Quiero pedir mis vacaciones"})
    d = r.get_json()
    assert r.status_code == 200 and d["intencion"] == "vacaciones" and 0 <= d["confianza"] <= 1


def test_intent_texto_vacio(client):
    r = client.post("/api/v1/intent", json={"texto": "   "})
    assert r.status_code == 400 and r.get_json()["ok"] is False


def test_intent_texto_muy_largo(client):
    r = client.post("/api/v1/intent", json={"texto": "a" * 1001})
    assert r.status_code == 400


def test_imagen_ok(client):
    r = client.post("/api/v1/image", data={"imagen": (io.BytesIO(imagen("blue")), "app.png")}, content_type="multipart/form-data")
    assert r.status_code == 200 and r.get_json()["categoria"] == "Apps"


def test_imagen_invalida(client):
    r = client.post("/api/v1/image", data={"imagen": (io.BytesIO(b"no soy una imagen"), "x.png")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "imagen" in r.get_json()["error"].lower()


def test_imagen_faltante(client):
    assert client.post("/api/v1/image").status_code == 400


def test_ruta_inexistente(client):
    r = client.get("/no-existe")
    assert r.status_code == 404 and r.get_json()["ok"] is False


# ---------------------------------------------------------------- agente
def test_agente_saludo(client):
    code, d = agente(client, "s1", "Hola")
    assert code == 200 and d["capa"] == "reactiva" and d["intencion"] == "saludo"


def test_agente_urgencia_capa_reactiva(client):
    code, d = agente(client, "s2", "Hubo un accidente, hay un herido en el almacén")
    assert d["capa"] == "reactiva" and d["prioridad"] == "alta" and d["folio"].startswith("INC-")


def test_agente_vacaciones_pide_fechas_y_recuerda(client):
    _, d1 = agente(client, "s3", "Quiero pedir vacaciones")
    assert d1["capa"] == "deliberativa" and d1["estado"] == "esperando_dato"
    assert d1["memoria"]["pendiente"] == "vacaciones"
    _, d2 = agente(client, "s3", "del 15/01 al 20/01")  # el texto solo trae fechas: lo resuelve la memoria
    assert d2["estado"] == "completado" and d2["folio"].startswith("VAC-")


def test_agente_soporte_con_captura(client):
    _, d = agente(client, "s4", "error en la aplicacion", imagen("blue"))
    assert d["intencion"] == "soporte_ti" and d["estado"] == "completado" and not d["advertencias"]


def test_agente_detecta_incoherencia_texto_imagen(client):
    _, d = agente(client, "s5", "no puedo entrar a mi correo", imagen("red"))
    assert d["intencion"] == "soporte_ti" and d["advertencias"]


def test_agente_solo_imagen(client):
    _, d = agente(client, "s6", "", imagen("red"))
    assert d["intencion"] == "vehiculos"


def test_agente_fallback(client):
    _, d = agente(client, "s7", "xyzzy qwerty asdf")
    assert d["fallback"] is True and d["intencion"] == "no_entendida"


def test_agente_sin_entrada(client):
    code, _ = agente(client, "s8", "")
    assert code == 400


def test_metricas(client):
    d = client.get("/api/v1/metrics").get_json()["monitoreo"]
    assert d["total_peticiones"] > 0 and d["tasa_error"] > 0  # hubo errores 400/404 en pruebas anteriores
    assert d["ultimos_errores"]


def test_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "secreta")
    nlp = NLPService(str(tmp_path))  # sin modelos: la API debe arrancar igual (modo degradado)
    nlp.cargar()
    c = create_app(nlp=nlp, vision=VisionFalsa()).test_client()
    assert c.post("/api/v1/intent", json={"texto": "hola"}).status_code == 401
    r = c.post("/api/v1/intent", json={"texto": "hola"}, headers={"X-API-Key": "secreta"})
    assert r.status_code == 503  # llave correcta, pero el modelo no está cargado
    assert c.get("/health").status_code == 503
