"""
Servicio de NLP: clasificador de intenciones (TF-IDF + Naive Bayes).

Carga el modelo y el vectorizador entrenados por training/train_nlp.py
y expone una sola función: predecir(texto) -> intención + confianza.
"""
import os

import joblib

from .text_utils import limpiar_texto

MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "models"))


class NLPService:
    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.modelo = None
        self.vectorizer = None
        self.cargado = False
        self.error = None

    def cargar(self):
        """Carga los archivos .pkl. Si fallan, la API sigue viva y lo reporta en /health."""
        try:
            self.modelo = joblib.load(os.path.join(self.models_dir, "modelo_nlp.pkl"))
            self.vectorizer = joblib.load(os.path.join(self.models_dir, "vectorizer.pkl"))
            self.cargado = True
            self.error = None
        except Exception as e:  # archivo no encontrado, versión incompatible, etc.
            self.cargado = False
            self.error = f"{type(e).__name__}: {e}"
        return self.cargado

    @property
    def clases(self):
        return list(self.modelo.classes_) if self.cargado else []

    def predecir(self, texto: str) -> dict:
        if not self.cargado:
            raise RuntimeError("El modelo de NLP no está cargado")

        texto_limpio = limpiar_texto(texto)
        vector = self.vectorizer.transform([texto_limpio])
        probabilidades = self.modelo.predict_proba(vector)[0]

        # Top 3 intenciones ordenadas por probabilidad
        ranking = sorted(zip(self.modelo.classes_, probabilidades), key=lambda x: x[1], reverse=True)
        intencion, confianza = ranking[0]

        return {
            "intencion": str(intencion),
            "confianza": round(float(confianza), 4),
            "top3": [{"intencion": str(i), "confianza": round(float(p), 4)} for i, p in ranking[:3]],
            "texto_procesado": texto_limpio,
            # Si no quedó ninguna palabra conocida, el modelo solo está adivinando
            "vocabulario_conocido": int(vector.nnz) > 0,
        }
