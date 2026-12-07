"""
Interfaz web (Streamlit) del Asistente Corporativo Inteligente.

La interfaz NO carga modelos: todo lo pide a la API REST de Flask (que corre en
Colab y se publica con Cloudflare Tunnel). Por eso se puede desplegar gratis
en Streamlit Community Cloud con dependencias muy ligeras.

Configura la URL de la API en .streamlit/secrets.toml (o en los Secrets de
Streamlit Cloud):
    API_URL = "https://xxxx.trycloudflare.com"
    API_KEY = ""   # opcional
"""
import os
import time
import uuid

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Asistente Corporativo IA", page_icon="🤖", layout="wide")


def config(nombre, defecto=""):
    try:
        return st.secrets.get(nombre, os.environ.get(nombre, defecto))
    except Exception:  # no existe secrets.toml
        return os.environ.get(nombre, defecto)


API_URL = config("API_URL", "http://localhost:5000").rstrip("/")
API_KEY = config("API_KEY", "")
TIMEOUT = 30

NOMBRES = {"auditorias": "Auditorías", "consulta_general": "Consulta general", "incidentes": "Incidentes",
           "soporte_ti": "Soporte de TI", "vacaciones": "Vacaciones", "vehiculos": "Vehículos",
           "saludo": "Saludo", "despedida": "Despedida", "no_entendida": "No entendida"}

# ---------------------------------------------------------------- estado
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
    st.session_state.mensajes = []
    st.session_state.errores_cliente = []
    st.session_state.uploader_key = 0


# ------------------------------------------------------------ cliente API
def llamar_api(metodo, ruta, **kwargs):
    """Llama a la API y SIEMPRE regresa (datos, error). Nunca rompe la interfaz."""
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    for intento in range(2):  # 1 reintento ante fallas de red
        try:
            r = requests.request(metodo, f"{API_URL}{ruta}", headers=headers, timeout=TIMEOUT, **kwargs)
            datos = r.json()
            if r.ok or ruta == "/health":
                return datos, None
            return None, datos.get("error", f"Error HTTP {r.status_code}")
        except requests.exceptions.Timeout:
            err = "La API tardó demasiado en responder."
        except requests.exceptions.ConnectionError:
            err = "No se pudo conectar con la API. Verifica que el servidor y el túnel estén activos."
        except ValueError:
            err = "La API respondió en un formato inesperado."
            break
        time.sleep(0.5)
    st.session_state.errores_cliente.append({"hora": time.strftime("%H:%M:%S"), "ruta": ruta, "error": err})
    return None, err


@st.cache_data(ttl=15, show_spinner=False)
def estado_api():
    datos, err = llamar_api("GET", "/health")
    return datos, err


# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🤖 Asistente IA")
    st.caption("Asistente corporativo para empleados")

    salud, err = estado_api()
    if err:
        st.error(f"API sin conexión\n\n{err}")
    elif salud.get("ok"):
        st.success("API operativa ✅")
    else:
        st.warning("API en modo degradado ⚠️")
    if salud:
        m = salud.get("modelos", {})
        st.write(f"NLP: {'🟢' if m.get('nlp', {}).get('cargado') else '🔴'} · Visión: {'🟢' if m.get('vision', {}).get('cargado') else '🔴'}")
    if st.button("🔄 Revisar conexión", use_container_width=True):
        estado_api.clear()
        st.rerun()

    st.divider()
    st.markdown("**Puedo ayudarte con:**\n- 🏖️ Vacaciones\n- 💻 Soporte de TI\n- 🚗 Vehículos\n- ⚠️ Incidentes\n- 📋 Auditorías\n- ❓ Consultas generales")
    st.divider()
    if st.button("🗑️ Nueva conversación", use_container_width=True):
        llamar_api("POST", "/api/v1/agent/reset", json={"session_id": st.session_state.session_id})
        st.session_state.session_id = uuid.uuid4().hex[:12]
        st.session_state.mensajes = []
        st.rerun()
    st.caption(f"Sesión: `{st.session_state.session_id}`")
    st.caption("🔒 No compartas contraseñas ni datos personales sensibles. Las respuestas son generadas por IA y "
               "no sustituyen la revisión de RH, TI o Seguridad.")

tab_chat, tab_vision, tab_monitor, tab_info = st.tabs(["💬 Asistente", "🖼️ Clasificador visual", "📊 Monitoreo", "ℹ️ Acerca de"])


# ------------------------------------------------------------ tab: chat
def mostrar_detalle(res):
    """Panel de transparencia: qué entendió el sistema y por qué decidió eso."""
    with st.expander("🔍 ¿Cómo lo decidió el agente?"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Intención", NOMBRES.get(res.get("intencion"), res.get("intencion")))
        if res.get("nlp"):
            c2.metric("Confianza NLP", f"{res['nlp']['confianza']:.0%}")
        if res.get("vision"):
            c3.metric("Imagen", res["vision"]["categoria"], f"{res['vision']['confianza']:.0%}")
        st.write(f"**Capa del agente:** {res.get('capa')} · **Prioridad:** {res.get('prioridad')} · **Estado:** {res.get('estado')}")
        if res.get("plan"):
            st.write("**Plan:** " + " → ".join(("✅ " if p["estado"] == "completado" else "⏳ ") + p["paso"] for p in res["plan"]))
        st.write("**Traza de razonamiento:**")
        for paso in res.get("traza", []):
            st.write(f"- {paso}")


with tab_chat:
    st.subheader("💬 ¿En qué te puedo ayudar hoy?")
    if not st.session_state.mensajes:
        st.info("Ejemplos: *“Quiero pedir vacaciones del 15/01 al 20/01”*, *“No puedo entrar a mi correo”*, "
                "*“Hubo un accidente en el almacén”*. Puedes adjuntar una captura de pantalla.")

    for msg in st.session_state.mensajes:
        with st.chat_message(msg["rol"], avatar="🧑" if msg["rol"] == "user" else "🤖"):
            if msg.get("imagen"):
                st.image(msg["imagen"], width=220)
            st.write(msg["texto"])
            if msg.get("detalle"):
                mostrar_detalle(msg["detalle"])

    imagen = st.file_uploader("📎 Adjuntar captura (opcional)", type=["png", "jpg", "jpeg", "webp"],
                              key=f"up_{st.session_state.uploader_key}")
    texto = st.chat_input("Escribe tu mensaje…")
    enviar_solo_imagen = imagen is not None and st.button("Enviar solo la imagen")

    if texto or enviar_solo_imagen:
        bytes_img = imagen.getvalue() if imagen else None
        st.session_state.mensajes.append({"rol": "user", "texto": texto or "(imagen adjunta)", "imagen": bytes_img})
        archivos = {"imagen": (imagen.name, bytes_img, imagen.type)} if imagen else None
        with st.spinner("El agente está pensando…"):
            res, err = llamar_api("POST", "/api/v1/agent", data={"texto": texto or "", "session_id": st.session_state.session_id},
                                  files=archivos)
        if err:
            st.session_state.mensajes.append({"rol": "assistant", "texto": f"❌ {err}"})
        else:
            st.session_state.mensajes.append({"rol": "assistant", "texto": res["respuesta"], "detalle": res})
        st.session_state.uploader_key += 1  # limpia el adjunto
        st.rerun()

# ---------------------------------------------------------- tab: visión
with tab_vision:
    st.subheader("🖼️ Clasificador visual (ResNet50)")
    st.write("Sube una captura y el modelo indicará si corresponde a una **aplicación corporativa** o al **sistema de gestión vehicular**.")
    archivo = st.file_uploader("Imagen", type=["png", "jpg", "jpeg", "webp"], key="vision_up")
    if archivo:
        c1, c2 = st.columns([1, 1])
        c1.image(archivo, use_container_width=True)
        with c2, st.spinner("Clasificando…"):
            res, err = llamar_api("POST", "/api/v1/image", files={"imagen": (archivo.name, archivo.getvalue(), archivo.type)})
            if err:
                st.error(err)
            else:
                st.metric("Categoría", res["categoria"], f"confianza {res['confianza']:.0%}")
                st.bar_chart(pd.Series(res["probabilidades"], name="probabilidad"))
                if res["confianza"] < 0.6:
                    st.warning("Confianza baja: el resultado podría no ser correcto.")

    st.divider()
    st.subheader("🧪 Probar el clasificador de intenciones")
    frase = st.text_input("Escribe una frase", placeholder="Necesito reportar un accidente")
    if frase:
        res, err = llamar_api("POST", "/api/v1/intent", json={"texto": frase})
        if err:
            st.error(err)
        else:
            st.metric("Intención", NOMBRES.get(res["intencion"], res["intencion"]), f"{res['confianza']:.0%}")
            st.bar_chart(pd.DataFrame(res["top3"]).set_index("intencion"))
            st.caption(f"Texto procesado: `{res['texto_procesado']}`")

# -------------------------------------------------------- tab: monitoreo
with tab_monitor:
    st.subheader("📊 Monitoreo del sistema")
    if st.button("Actualizar métricas"):
        st.rerun()
    datos, err = llamar_api("GET", "/api/v1/metrics")
    if err:
        st.error(err)
    else:
        mon = datos["monitoreo"]
        c = st.columns(5)
        c[0].metric("Peticiones", mon["total_peticiones"])
        c[1].metric("Tasa de error", f"{mon['tasa_error']:.1%}")
        c[2].metric("Latencia prom.", f"{mon['latencia_promedio_ms']:.0f} ms")
        c[3].metric("Latencia p95", f"{mon['latencia_p95_ms']:.0f} ms")
        c[4].metric("Tasa de fallback", f"{mon['tasa_fallback']:.1%}")

        c1, c2 = st.columns(2)
        if mon["intenciones"]:
            c1.write("**Intenciones detectadas**")
            c1.bar_chart(pd.Series(mon["intenciones"]))
        if mon["capas_agente"]:
            c2.write("**Decisiones por capa del agente**")
            c2.bar_chart(pd.Series(mon["capas_agente"]))
        st.caption(f"Confianza promedio NLP: {mon['confianza_promedio_nlp']:.0%} · Activo hace {mon['uptime_seg'] / 60:.0f} min")

        st.write("**Métricas de evaluación de los modelos**")
        ev = datos.get("evaluacion_modelos", {})
        filas = [{"Modelo": k.upper(), "Accuracy": v.get("accuracy"), "Precisión": v.get("precision_macro"),
                  "Recall": v.get("recall_macro"), "F1": v.get("f1_macro")} for k, v in ev.items()]
        if filas:
            st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)
        else:
            st.info("Aún no hay métricas de evaluación (ejecuta los scripts de entrenamiento).")

        errores = mon["ultimos_errores"] + st.session_state.errores_cliente
        st.write("**Últimos errores**")
        if errores:
            st.dataframe(pd.DataFrame(errores), hide_index=True, use_container_width=True)
        else:
            st.success("Sin errores registrados.")

# ------------------------------------------------------------ tab: info
with tab_info:
    st.subheader("ℹ️ Acerca del sistema")
    st.markdown("""
**Problema:** los empleados pierden tiempo buscando a qué área dirigir sus solicitudes (vacaciones, soporte de TI,
vehículos, incidentes, auditorías) y las urgencias pueden atenderse tarde.

**Cómo funciona:**
1. **Chatbot / NLP**: limpia tu mensaje (minúsculas, sin stopwords, stemming), lo convierte con TF-IDF y un modelo
   Naive Bayes predice la intención.
2. **Visión por computadora**: una red ResNet50 clasifica tu captura como *Apps* o *Vehículos*.
3. **Agente híbrido**:
   - *Capa reactiva*: reglas inmediatas (urgencias, saludos, baja confianza).
   - *Capa deliberativa*: combina texto, imagen y memoria de la conversación, pide datos faltantes y ejecuta un plan.

**Uso responsable:** el sistema puede equivocarse. Las decisiones importantes (aprobar vacaciones, atender un
incidente) siempre las revisa una persona. No ingreses contraseñas ni datos personales sensibles.

Creado por Jose Manuel Leal Chapa:)

Me gusta mucho esto de crear tabs jejeje
""")
