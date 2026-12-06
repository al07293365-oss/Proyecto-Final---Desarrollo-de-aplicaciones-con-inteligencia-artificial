"""
Chatbot: conocimiento del dominio (asistente corporativo para empleados).

Aquí vive TODO lo que el asistente "sabe decir": respuestas por intención,
preguntas para pedir datos faltantes y los pasos de cada trámite.
Separarlo del agente permite cambiar textos sin tocar la lógica.
"""
import re

# Nombres legibles de cada intención (para la interfaz)
NOMBRES = {
    "auditorias": "Auditorías",
    "consulta_general": "Consulta general",
    "incidentes": "Incidentes",
    "soporte_ti": "Soporte de TI",
    "vacaciones": "Vacaciones",
    "vehiculos": "Vehículos",
}

# Plan (secuencia de acciones) que el agente deliberativo sigue para cada intención
PLANES = {
    "auditorias": ["identificar_area", "consultar_calendario_auditorias", "enviar_guia_documentacion"],
    "consulta_general": ["buscar_en_base_conocimiento", "responder"],
    "incidentes": ["registrar_incidente", "notificar_seguridad_higiene", "dar_seguimiento"],
    "soporte_ti": ["identificar_sistema", "crear_ticket_ti", "asignar_mesa_ayuda"],
    "vacaciones": ["solicitar_fechas", "crear_solicitud_vacaciones", "notificar_jefe_directo"],
    "vehiculos": ["identificar_solicitud_vehicular", "registrar_en_sistema_vehicular", "notificar_flotilla"],
}

# Dato obligatorio que necesita cada trámite antes de ejecutarse (slot)
SLOTS = {
    "vacaciones": "fechas",
    "soporte_ti": "sistema",
}

PREGUNTAS_SLOT = {
    "fechas": "¿Para qué fechas quieres tus vacaciones? (por ejemplo: del 15/01 al 20/01)",
    "sistema": "¿Qué sistema o aplicación te está fallando? También puedes subir una captura de pantalla.",
}

# Prefijo de folio por intención (simula el sistema de tickets de la empresa)
PREFIJOS_FOLIO = {
    "auditorias": "AUD", "consulta_general": "CON", "incidentes": "INC",
    "soporte_ti": "TI", "vacaciones": "VAC", "vehiculos": "VEH",
}

RESPUESTAS = {
    "auditorias": "Te ayudo con el tema de auditorías. Te enviaré la guía de documentación y el calendario vigente. Folio: {folio}.",
    "consulta_general": "Registré tu consulta (folio {folio}). Si necesitas algo más específico, cuéntame con más detalle.",
    "incidentes": "Registré el incidente con folio {folio} y notifiqué al área de Seguridad e Higiene. Te contactarán para darle seguimiento.",
    "soporte_ti": "Creé el ticket {folio} para Soporte de TI sobre: {sistema}. La mesa de ayuda te contactará pronto.",
    "vacaciones": "Registré tu solicitud de vacaciones ({fechas}) con folio {folio}. Se notificó a tu jefe directo para su aprobación.",
    "vehiculos": "Registré tu solicitud en el sistema de gestión vehicular con folio {folio}. El área de flotilla te dará seguimiento.",
}

# ---- Reglas de la capa reactiva -------------------------------------------
SALUDOS = {"hola", "buenos dias", "buenas tardes", "buenas noches", "buen dia", "que tal", "hey"}
DESPEDIDAS = {"adios", "hasta luego", "bye", "nos vemos", "gracias", "muchas gracias"}

PALABRAS_URGENCIA = [
    "accidente", "herido", "herida", "lesion", "lesionado", "incendio", "fuego",
    "humo", "choque", "choco", "robo", "emergencia", "sangre", "desmayo", "explosion",
    "fuga de gas", "urgente",
]

PALABRAS_SISTEMA = {
    "correo": "Correo electrónico", "outlook": "Correo electrónico", "email": "Correo electrónico",
    "sap": "SAP", "vpn": "VPN", "contrasena": "Contraseña / acceso", "password": "Contraseña / acceso",
    "impresora": "Impresora", "internet": "Internet / red", "red": "Internet / red",
    "teams": "Microsoft Teams", "laptop": "Equipo de cómputo", "computadora": "Equipo de cómputo",
    "app": "Aplicación corporativa", "aplicacion": "Aplicación corporativa", "sistema": "Sistema corporativo",
}

MESES = r"(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
PATRON_FECHA = re.compile(rf"(\b\d{{1,2}}\s*[/-]\s*\d{{1,2}}(\s*[/-]\s*\d{{2,4}})?\b)|(\b\d{{1,2}}\s+de\s+{MESES}\b)|(\b{MESES}\b)|(lunes|martes|miercoles|jueves|viernes|proxima semana|semana que entra)")


def normalizar(texto: str) -> str:
    """Minúsculas y sin acentos, para comparar palabras clave."""
    texto = (texto or "").lower()
    for a, b in zip("áéíóúüñ", "aeiouun"):
        texto = texto.replace(a, b)
    return texto


def es_saludo(texto: str) -> bool:
    t = normalizar(texto).strip(" !¡.?¿")
    return t in SALUDOS or (len(t.split()) <= 3 and any(t.startswith(s) for s in SALUDOS))


def es_despedida(texto: str) -> bool:
    t = normalizar(texto).strip(" !¡.?¿")
    return t in DESPEDIDAS or (len(t.split()) <= 4 and any(d in t for d in DESPEDIDAS))


def detectar_urgencia(texto: str):
    t = normalizar(texto)
    return [p for p in PALABRAS_URGENCIA if p in t]


def extraer_fechas(texto: str):
    m = PATRON_FECHA.search(normalizar(texto))
    return texto.strip() if m else None


def extraer_sistema(texto: str):
    t = normalizar(texto)
    for palabra, sistema in PALABRAS_SISTEMA.items():
        if re.search(rf"\b{palabra}\b", t):
            return sistema
    return None
