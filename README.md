# 🤖 Asistente Corporativo Inteligente

Aplicación web que ayuda a los empleados a canalizar sus solicitudes (vacaciones, soporte de TI, vehículos,
incidentes, auditorías y consultas generales) combinando:

| Componente | Tecnología |
|---|---|
| Chatbot / NLP | Preprocesamiento en español (NLTK) + TF-IDF + Naive Bayes |
| Visión por computadora | ResNet50 (transfer learning) – clasifica capturas en *Apps* / *Vehiculos* |
| Agente inteligente | Híbrido: capa reactiva (reglas) + capa deliberativa (memoria, slots y planes) |
| API REST | Flask (corre en Google Colab) |
| Interfaz web | Streamlit (Streamlit Community Cloud) |
| Publicación de la API | Cloudflare Tunnel |

**App:** `https://TU-APP.streamlit.app` · **Video:** `ENLACE` · **Documento:** `docs/`

## Arquitectura

```mermaid
flowchart LR
    U[👤 Empleado] -->|navegador| S[Streamlit<br/>Community Cloud]
    S -->|HTTPS + JSON| CF[Cloudflare Tunnel]
    CF --> F[API Flask<br/>Google Colab]
    F --> A[Agente híbrido]
    A -->|texto| N[NLP<br/>TF-IDF + NB]
    A -->|imagen| V[Visión<br/>ResNet50]
    A --> M[(Memoria<br/>de sesión)]
    F --> MO[Monitoreo<br/>logs + métricas]
```

## Estructura

```
├── streamlit_app.py          Interfaz web
├── requirements.txt          Dependencias de la interfaz
├── api/
│   ├── app.py                API REST (Flask)
│   ├── requirements.txt      Dependencias de la API
│   └── services/
│       ├── text_utils.py     Limpieza de texto
│       ├── nlp_service.py    Clasificador de intenciones
│       ├── vision_service.py Clasificador visual + validación de imágenes
│       ├── agent.py          Agente híbrido
│       ├── chatbot.py        Respuestas, planes y reglas del dominio
│       └── monitor.py        Logs y métricas
├── training/                 Entrenamiento de los modelos (genera métricas en reports/)
├── tests/                    Pruebas automáticas (pytest) y funcionales
├── notebooks/deploy_colab.ipynb   Entrena + levanta la API + túnel en Colab
└── docs/                     Diagrama y guía
```

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado de la API y de los modelos |
| POST | `/api/v1/intent` | `{"texto": "..."}` → intención y confianza |
| POST | `/api/v1/image` | multipart `imagen` → categoría y confianza |
| POST | `/api/v1/agent` | `texto`, `imagen` (opcional), `session_id` → respuesta del agente |
| POST | `/api/v1/agent/reset` | Borra la memoria de una sesión |
| GET | `/api/v1/metrics` | Monitoreo + métricas de evaluación |

## Ejecutar en local

```bash
pip install -r api/requirements.txt tensorflow
python training/train_nlp.py --data data/Datasheet.csv
python training/train_vision.py --data dataset
python -m api.app                       # API en http://localhost:5000
pip install -r requirements.txt
streamlit run streamlit_app.py          # Interfaz en http://localhost:8501
python -m pytest tests -v               # Pruebas
```

## Despliegue

1. **API:** abre `notebooks/deploy_colab.ipynb` en Colab y ejecútalo completo; copia la URL `trycloudflare.com`.
2. **Interfaz:** en [share.streamlit.io](https://share.streamlit.io) crea una app desde este repositorio
   (`streamlit_app.py`) y en *Settings → Secrets* pon `API_URL = "https://....trycloudflare.com"`.

Autor: José Manuel Leal Chapa
