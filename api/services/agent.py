"""
Agente inteligente HÍBRIDO (reactivo + deliberativo).

Ciclo del agente:  PERCIBIR  ->  CAPA REACTIVA  ->  CAPA DELIBERATIVA  ->  ACTUAR

1. Percepción: usa el clasificador de intenciones (texto) y el clasificador
   visual (imagen) como sus "sensores".
2. Capa reactiva (reglas condición -> acción, respuesta inmediata):
   - saludo / despedida
   - URGENCIA (accidente, incendio, herido...) -> escala el incidente sin deliberar
   - baja confianza del modelo -> pide aclaración (fallback)
3. Capa deliberativa (razona con su estado/memoria y arma un plan):
   - decide la meta (intención) combinando texto, imagen y memoria de la sesión
   - revisa si texto e imagen son coherentes
   - revisa si le falta algún dato obligatorio (slot) y lo pide
   - ejecuta el plan de la intención y genera un folio
4. Acción: devuelve la respuesta, el plan, las acciones y una TRAZA que
   explica cada decisión (transparencia, consideración ética).
"""
import itertools
import os
import threading
import time

from . import chatbot as cb
from .vision_service import ImagenInvalida

# Con 6 intenciones, el azar daría ~0.17; Naive Bayes reparte la probabilidad, por eso 0.30 es un umbral razonable.
# Ajústalo con variables de entorno según la confianza promedio que veas en Monitoreo.
UMBRAL_CONFIANZA_NLP = float(os.environ.get("UMBRAL_NLP", 0.30))     # debajo: el agente no confía en la intención
UMBRAL_CONFIANZA_VISION = float(os.environ.get("UMBRAL_VISION", 0.60))  # debajo: no usa la imagen para decidir
MAX_SESIONES = 1000

INTENCION_POR_IMAGEN = {"Apps": "soporte_ti", "Vehiculos": "vehiculos"}
IMAGEN_ESPERADA = {"soporte_ti": "Apps", "vehiculos": "Vehiculos"}


class AgenteHibrido:
    def __init__(self, nlp_service, vision_service, logger=None):
        self.nlp = nlp_service
        self.vision = vision_service
        self.logger = logger
        self._sesiones = {}
        self._lock = threading.Lock()
        self._contador_folios = itertools.count(1)

    # ------------------------------------------------------------------ estado
    def _estado(self, session_id):
        with self._lock:
            if session_id not in self._sesiones:
                if len(self._sesiones) >= MAX_SESIONES:  # limpia la sesión más vieja
                    mas_vieja = min(self._sesiones, key=lambda k: self._sesiones[k]["ultima_actividad"])
                    del self._sesiones[mas_vieja]
                self._sesiones[session_id] = {"pendiente": None, "slots": {}, "historial": [], "ultima_actividad": time.time()}
            estado = self._sesiones[session_id]
            estado["ultima_actividad"] = time.time()
            return estado

    def reiniciar(self, session_id):
        with self._lock:
            self._sesiones.pop(session_id, None)

    def _folio(self, intencion):
        return f"{cb.PREFIJOS_FOLIO.get(intencion, 'GEN')}-{next(self._contador_folios):04d}"

    # ------------------------------------------------------------ ciclo principal
    def procesar(self, session_id: str, texto: str = None, imagen: bytes = None) -> dict:
        texto = (texto or "").strip()
        if not texto and not imagen:
            raise ValueError("Envía un mensaje de texto, una imagen o ambos")

        estado = self._estado(session_id)
        traza = []

        # 1) PERCEPCIÓN ---------------------------------------------------
        nlp_res, vis_res = None, None
        if texto:
            if self.nlp.cargado:
                nlp_res = self.nlp.predecir(texto)
                traza.append(f"Percepción (NLP): intención '{nlp_res['intencion']}' con confianza {nlp_res['confianza']:.2f}")
            else:
                traza.append("Percepción (NLP): modelo no disponible")
        if imagen:
            try:
                vis_res = self.vision.predecir(imagen)
                traza.append(f"Percepción (visión): imagen '{vis_res['categoria']}' con confianza {vis_res['confianza']:.2f}")
            except ImagenInvalida:
                raise  # error del usuario: la API responde 400
            except RuntimeError as e:
                traza.append(f"Percepción (visión): {e}; se continúa solo con el texto")

        # 2) CAPA REACTIVA ------------------------------------------------
        reactiva = self._capa_reactiva(texto, nlp_res, vis_res, estado, traza)
        if reactiva:
            return self._salida(reactiva, nlp_res, vis_res, estado, traza)

        # 3) CAPA DELIBERATIVA --------------------------------------------
        deliberativa = self._capa_deliberativa(texto, nlp_res, vis_res, estado, traza)
        return self._salida(deliberativa, nlp_res, vis_res, estado, traza)

    # ---------------------------------------------------------------- reactiva
    def _capa_reactiva(self, texto, nlp_res, vis_res, estado, traza):
        if texto and not vis_res and cb.es_saludo(texto):
            traza.append("Regla reactiva: saludo detectado")
            return self._resp("reactiva", "¡Hola! Soy tu asistente corporativo. Puedo ayudarte con vacaciones, soporte de TI, "
                              "vehículos, incidentes, auditorías o consultas generales. También puedes subir una captura de pantalla.",
                              intencion="saludo")

        if texto and not vis_res and cb.es_despedida(texto):
            traza.append("Regla reactiva: despedida detectada; se limpia la memoria de la sesión")
            estado.update({"pendiente": None, "slots": {}})
            return self._resp("reactiva", "¡Con gusto! Si necesitas algo más, aquí estaré.", intencion="despedida")

        urgencias = cb.detectar_urgencia(texto) if texto else []
        if urgencias:
            folio = self._folio("incidentes")
            traza.append(f"Regla reactiva de URGENCIA: palabras {urgencias}; se escala sin deliberar")
            estado.update({"pendiente": None})
            estado["historial"].append({"intencion": "incidentes", "folio": folio})
            return self._resp(
                "reactiva",
                f"⚠️ Registré un incidente con prioridad ALTA (folio {folio}) y notifiqué de inmediato a Seguridad e Higiene. "
                "Si hay personas lesionadas o en riesgo, llama al número de emergencias (911) y avisa a la brigada de tu área.",
                intencion="incidentes", prioridad="alta", folio=folio,
                acciones=["registrar_incidente", "notificar_seguridad_higiene_inmediato", "mostrar_protocolo_emergencia"],
            )

        # Fallback: el texto no se entiende y no hay otra fuente para decidir
        texto_dudoso = nlp_res and (nlp_res["confianza"] < UMBRAL_CONFIANZA_NLP or not nlp_res["vocabulario_conocido"])
        llena_pendiente = estado["pendiente"] and self._extraer_slot(estado["pendiente"], texto, vis_res)
        imagen_util = vis_res and vis_res["confianza"] >= UMBRAL_CONFIANZA_VISION
        if texto_dudoso and not llena_pendiente and not imagen_util:
            opciones = ", ".join(cb.NOMBRES.get(o["intencion"], o["intencion"]) for o in nlp_res["top3"])
            traza.append(f"Regla reactiva de FALLBACK: confianza {nlp_res['confianza']:.2f} < {UMBRAL_CONFIANZA_NLP}")
            return self._resp("reactiva", f"No estoy seguro de haber entendido. ¿Tu solicitud tiene que ver con alguno de estos temas: {opciones}? "
                              "Puedes darme más detalle.", intencion="no_entendida", fallback=True)
        return None

    # ------------------------------------------------------------ deliberativa
    def _capa_deliberativa(self, texto, nlp_res, vis_res, estado, traza):
        advertencias = []

        # a) Elegir la META combinando memoria, texto e imagen
        if estado["pendiente"] and self._extraer_slot(estado["pendiente"], texto, vis_res):
            meta = estado["pendiente"]
            traza.append(f"Deliberación: el mensaje completa el dato pendiente de '{meta}' (memoria de sesión)")
        elif nlp_res and nlp_res["confianza"] >= UMBRAL_CONFIANZA_NLP and nlp_res["vocabulario_conocido"]:
            meta = nlp_res["intencion"]
            traza.append(f"Deliberación: meta = '{meta}' según el texto")
        elif vis_res and vis_res["confianza"] >= UMBRAL_CONFIANZA_VISION:
            meta = INTENCION_POR_IMAGEN.get(vis_res["categoria"], "consulta_general")
            traza.append(f"Deliberación: no hay texto confiable; meta = '{meta}' inferida de la imagen")
        else:
            traza.append("Deliberación: no hay información suficiente para elegir una meta")
            msg = ("Recibí tu imagen, pero no logro identificar qué necesitas. ¿Me describes tu solicitud?" if vis_res
                   else "Por ahora no puedo interpretar tu mensaje. ¿Me das más detalle de tu solicitud?")
            return self._resp("deliberativa", msg,
                              intencion="no_entendida", fallback=True)

        # b) Coherencia texto <-> imagen
        if vis_res and meta in IMAGEN_ESPERADA and vis_res["confianza"] >= UMBRAL_CONFIANZA_VISION:
            esperada = IMAGEN_ESPERADA[meta]
            if vis_res["categoria"] != esperada:
                advertencias.append(f"La imagen parece de '{vis_res['categoria']}', pero tu solicitud es de {cb.NOMBRES[meta]}. "
                                    "Verifica que adjuntaste la captura correcta.")
                traza.append(f"Deliberación: incoherencia texto-imagen (esperada '{esperada}', recibida '{vis_res['categoria']}')")
            else:
                traza.append("Deliberación: texto e imagen son coherentes")

        # c) Revisar datos obligatorios (slots)
        slot = cb.SLOTS.get(meta)
        plan = cb.PLANES[meta]
        if slot:
            valor = estado["slots"].get(slot) or self._extraer_slot(meta, texto, vis_res)
            if not valor:
                estado["pendiente"] = meta
                traza.append(f"Deliberación: falta el dato '{slot}'; se pide al usuario y se guarda la meta en memoria")
                return self._resp("deliberativa", cb.PREGUNTAS_SLOT[slot], intencion=meta, estado="esperando_dato",
                                  plan=self._plan(plan, hechos=0), advertencias=advertencias)
            estado["slots"][slot] = valor
            traza.append(f"Deliberación: dato '{slot}' = '{valor}'")

        # d) Ejecutar el plan
        folio = self._folio(meta)
        datos = {"folio": folio, **estado["slots"]}
        respuesta = cb.RESPUESTAS[meta].format(**{"sistema": "", "fechas": "", **datos})
        traza.append(f"Acción: se ejecutó el plan {plan} y se generó el folio {folio}")

        estado["historial"].append({"intencion": meta, "folio": folio})
        estado.update({"pendiente": None, "slots": {}})
        return self._resp("deliberativa", respuesta, intencion=meta, folio=folio, estado="completado",
                          plan=self._plan(plan, hechos=len(plan)), acciones=plan, advertencias=advertencias)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _extraer_slot(intencion, texto, vis_res):
        slot = cb.SLOTS.get(intencion)
        if slot == "fechas":
            return cb.extraer_fechas(texto) if texto else None
        if slot == "sistema":
            if texto and cb.extraer_sistema(texto):
                return cb.extraer_sistema(texto)
            if vis_res and vis_res["categoria"] == "Apps" and vis_res["confianza"] >= UMBRAL_CONFIANZA_VISION:
                return "Aplicación corporativa (identificada por la captura)"
        return None

    @staticmethod
    def _plan(pasos, hechos):
        return [{"paso": p, "estado": "completado" if i < hechos else "pendiente"} for i, p in enumerate(pasos)]

    @staticmethod
    def _resp(capa, respuesta, intencion, prioridad="normal", folio=None, estado="completado",
              plan=None, acciones=None, advertencias=None, fallback=False):
        return {"capa": capa, "respuesta": respuesta, "intencion": intencion, "prioridad": prioridad, "folio": folio,
                "estado": estado, "plan": plan or [], "acciones": acciones or [], "advertencias": advertencias or [],
                "fallback": fallback}

    def _salida(self, resultado, nlp_res, vis_res, estado, traza):
        if resultado["advertencias"]:
            resultado["respuesta"] += " " + " ".join(f"⚠️ {a}" for a in resultado["advertencias"])
        resultado.update({
            "nlp": nlp_res, "vision": vis_res, "traza": traza,
            "memoria": {"pendiente": estado["pendiente"], "tramites_en_sesion": len(estado["historial"])},
        })
        if self.logger:
            self.logger.info(f"AGENTE capa={resultado['capa']} intencion={resultado['intencion']} folio={resultado['folio']}")
        return resultado
