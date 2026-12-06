# Guía paso a paso – Proyecto final

Orden recomendado. En cada paso se explica **qué haces**, **qué aprendes** y **qué evidencia guardas**.

---

## Paso 0 · Entiende la arquitectura (10 min)

Abre `docs/arquitectura.png`. La idea clave:

- **Streamlit** (la interfaz) es *ligera*: no carga modelos, solo le pregunta a la API.
- **Flask** (la API) corre en **Colab** porque ahí hay TensorFlow y memoria para ResNet50.
- **Cloudflare Tunnel** le da a tu Colab una URL pública HTTPS para que Streamlit Cloud lo encuentre.
- El **agente híbrido** coordina todo: recibe texto e imagen, consulta los dos modelos y decide.

> 💡 Aprendizaje: separar *frontend* y *backend* con una API REST permite cambiar uno sin tocar el otro, y desplegar cada uno donde conviene.

---

## Paso 1 · Prepara los datos en Drive (5 min)

Crea esta estructura en tu Google Drive:

```
MyDrive/ProyectoFinal/
├── Datasheet.csv          (columnas: texto, intent)
└── dataset/
    ├── train/       Apps/  Vehiculos/
    ├── validation/  Apps/  Vehiculos/
    └── test/        Apps/  Vehiculos/
```

⚠️ **Agrega más imágenes.** Con 5 de entrenamiento el modelo adivina. Toma capturas de apps corporativas
(correo, SAP, Teams, portales) y del sistema vehicular / fotos de vehículos: **mínimo 30 por clase** en `train`,
y ~10 por clase en `validation` y `test`.

---

## Paso 2 · Sube el código a GitHub (10 min)

1. Entra a github.com → **New repository** → nombre `asistente-ia` → **Public** → *Create*.
2. En la página del repo vacío: **uploading an existing file** → arrastra **el contenido** de la carpeta
   `asistente-ia` (no la carpeta en sí) → *Commit changes*.
   - Si usas Git: `git init && git add . && git commit -m "Proyecto final" && git branch -M main && git remote add origin URL && git push -u origin main`
3. Revisa que se vean `streamlit_app.py`, `api/`, `training/`, etc. en la raíz del repo.

📸 **Captura:** página principal del repositorio.

---

## Paso 3 · Entrena y levanta la API en Colab (20–30 min)

1. En GitHub abre `notebooks/deploy_colab.ipynb` → copia la URL → en Colab: *Archivo → Abrir notebook → GitHub* y pégala.
2. *Entorno de ejecución → Cambiar tipo* → **GPU T4** (entrena más rápido; opcional).
3. En la celda 1 cambia `REPO_URL` por la de tu repo.
4. *Entorno de ejecución → Ejecutar todas*.

Qué pasa en cada sección y qué aprendes:

| Sección | Qué hace | Concepto |
|---|---|---|
| 4. Entrenar NLP | limpia texto → TF-IDF → Naive Bayes, validación cruzada | Pipeline de NLP, métricas por clase |
| 4. Entrenar visión | ResNet50 congelada + capa nueva, data augmentation, early stopping | Transfer learning, sobreajuste |
| 5. pytest | 18 pruebas automáticas de API y agente | Pruebas unitarias / de integración |
| 6. Flask | levanta la API en el puerto 5000 | API REST, códigos HTTP |
| 7. Cloudflare | crea la URL pública `https://xxx.trycloudflare.com` | Túneles, exposición segura |
| 8. Pruebas funcionales | 18 casos contra la URL pública → CSV + métricas | Pruebas funcionales, evidencias |

📸 **Capturas:** salida de métricas NLP, curvas y matriz de visión, `pytest` en verde, la URL del túnel,
la tabla de pruebas funcionales. Descarga la carpeta `ProyectoFinal/salida/` de tu Drive (ahí quedan
`reports/*.json`, `*.png` y `pruebas_funcionales.csv`).

⚠️ **No cierres Colab** mientras usas o grabas la app: si se desconecta, la API se apaga. Si reinicias,
la URL del túnel **cambia** y tienes que actualizarla en Streamlit (paso 4.4).

---

## Paso 4 · Despliega la interfaz en Streamlit Community Cloud (10 min)

1. Entra a **share.streamlit.io** e inicia sesión con GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repositorio `TU_USUARIO/asistente-ia`, rama `main`, archivo `streamlit_app.py`. Elige una URL bonita
   (ej. `asistente-corporativo-jmleal`).
4. **Advanced settings → Secrets** y pega:
   ```toml
   API_URL = "https://xxx.trycloudflare.com"
   API_KEY = ""
   ```
5. *Deploy*. En la barra lateral debe aparecer **“API operativa ✅”**.

📸 **Capturas:** pantalla de configuración del deploy, Secrets (tapa la URL si quieres), app funcionando con la URL pública visible.

---

## Paso 5 · Prueba la app tú mismo (10 min)

Prueba esta secuencia (sirve también para el video):

1. “Hola” → saludo (capa **reactiva**).
2. “Quiero pedir vacaciones” → te pide fechas (**deliberativa**, guarda la meta en memoria).
3. “del 15/01 al 20/01” → completa la solicitud con folio (usó la **memoria**).
4. “Me sale un error en el sistema” + captura de una app → ticket de TI (texto + imagen **coherentes**).
5. “No funciona mi correo” + foto de vehículo → advierte **incoherencia**.
6. “Hubo un accidente y hay un herido” → prioridad **ALTA** inmediata (regla reactiva de urgencia).
7. “asdf qwerty” → pide aclaración (**fallback**).
8. Pestaña **Clasificador visual** y **Monitoreo**.

En cada respuesta abre **“¿Cómo lo decidió el agente?”**: muestra la traza de razonamiento.

---

## Paso 6 · Graba el video (5–10 min de duración)

Guion sugerido:

| Min | Contenido |
|---|---|
| 0:00–1:00 | Presentación, problema y objetivo |
| 1:00–2:30 | Arquitectura (muestra el diagrama) y repositorio en GitHub |
| 2:30–3:30 | Colab: métricas de NLP y visión, API corriendo y URL del túnel |
| 3:30–7:00 | App en Streamlit: la secuencia del Paso 5, abriendo la traza del agente |
| 7:00–8:00 | Pestaña Monitoreo, manejo de errores (sube un archivo que no es imagen) |
| 8:00–9:00 | Ética, limitaciones y mejoras futuras, cierre |

Herramientas: OBS Studio, la grabadora de Windows (Win + Alt + R con Xbox Game Bar) o Loom.

---

## Paso 7 · Documento técnico (15–20 cuartillas)

Secciones que pide la rúbrica y de dónde sale el contenido:

| Sección | Fuente |
|---|---|
| Introducción / Descripción del problema | Pestaña “Acerca de”, problema, objetivo, usuarios (empleados, RH, TI, Seguridad), alcance |
| Arquitectura general | `docs/arquitectura.png` + explicación del Paso 0 |
| Módulo de NLP | `text_utils.py`, `train_nlp.py`, `reports/metricas_nlp.json`, matriz de confusión |
| Módulo de visión | `train_vision.py`, correcciones hechas, `metricas_vision.json`, curvas |
| Arquitectura del agente | Docstring de `agent.py`: percepción → reactiva → deliberativa → acción; umbrales |
| Desarrollo web | Pestañas de Streamlit, decisiones de UX (ejemplos, traza, avisos de privacidad) |
| API REST | Tabla de endpoints del README, ejemplos de petición/respuesta, códigos de error |
| Despliegue | Pasos 2–4 con capturas |
| Resultados | Métricas de clasificación, `metricas_chatbot.json`, tabla `pruebas_funcionales.md` |
| Desempeño, escalabilidad, mantenibilidad | Ver abajo |
| Consideraciones éticas | Ver abajo |
| Conclusiones / Plan de mejoras / Referencias | Ver abajo |

### Desempeño, escalabilidad y mantenibilidad (ideas)
- **Desempeño:** NLP responde en milisegundos; la visión domina la latencia (ResNet50). Reporta latencia promedio y p95 del monitoreo.
- **Escalabilidad:** Colab + túnel temporal es para demostración (URL cambia, sesión limitada). La memoria de sesiones vive en RAM (se pierde al reiniciar y no se comparte entre instancias). Producción: contenedor Docker en Cloud Run / Render, Redis para sesiones, túnel con nombre fijo, Gunicorn con varios workers.
- **Mantenibilidad:** código modular (servicios separados), respuestas del dominio aisladas en `chatbot.py`, pruebas automáticas, métricas versionadas en `reports/`.

### Consideraciones éticas (ideas)
- **Privacidad:** los mensajes pueden contener datos personales o de salud (incidentes). Aviso en la interfaz, no se guardan conversaciones en disco, solo métricas agregadas.
- **Errores y seguridad de las personas:** un falso negativo en un incidente es grave → regla reactiva de urgencia que no depende del modelo y siempre muestra el protocolo de emergencia.
- **Supervisión humana:** el agente registra y canaliza, no aprueba vacaciones ni cierra incidentes.
- **Transparencia:** se muestra la confianza y la traza de decisión; el sistema admite cuando no entiende (fallback).
- **Sesgo y representatividad:** 240 frases y pocas imágenes → el modelo puede fallar con lenguaje coloquial, regionalismos o capturas distintas a las del entrenamiento.
- **Seguridad:** validación de entradas, límite de tamaño, API key opcional, HTTPS por el túnel.

### Plan de mejoras futuras (ideas)
| Plazo | Mejora |
|---|---|
| Corto | Ampliar dataset de imágenes (≥100 por clase) y de frases (≥100 por intención); fine-tuning de las últimas capas de ResNet50 |
| Corto | Túnel de Cloudflare con nombre fijo o despliegue de la API en Render / Cloud Run |
| Mediano | Modelo de lenguaje basado en embeddings (BETO, sentence-transformers) para entender sinónimos |
| Mediano | Persistir sesiones y folios en una base de datos; integración real con el sistema de tickets / RH |
| Largo | Autenticación con la cuenta corporativa, panel de analítica para RH/TI, retroalimentación del usuario (👍/👎) para reentrenar |

### Referencias sugeridas (formato APA)
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3.ª ed.). O'Reilly.
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770–778.
- Russell, S. y Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4.ª ed.). Pearson.
- Bird, S., Klein, E. y Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*, 2825–2830.
- Documentación oficial: Flask, Streamlit, TensorFlow/Keras, Cloudflare Tunnel.
- UNESCO (2021). *Recomendación sobre la ética de la inteligencia artificial*.

---

## Lista de entregables

- [ ] PDF técnico (15–20 cuartillas)
- [ ] Enlace al repositorio de GitHub
- [ ] Video de 5–10 min
- [ ] URL pública de la app (`*.streamlit.app`)
- [ ] Diagrama de arquitectura (`docs/arquitectura.png`)
- [ ] Evidencias de pruebas (`pytest` + `pruebas_funcionales.csv`)
- [ ] Capturas de despliegue (GitHub, Colab/túnel, Streamlit Cloud)
- [ ] Métricas de clasificación (`metricas_nlp.json`, `metricas_vision.json`, matrices)
- [ ] Métricas del chatbot (`metricas_chatbot.json` + pestaña Monitoreo)
- [ ] Plan de mejoras futuras
