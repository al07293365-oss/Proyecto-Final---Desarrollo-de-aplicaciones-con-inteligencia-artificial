"""
Servicio de visión por computadora: clasificador ResNet50 (Apps vs Vehiculos).

Carga el modelo entrenado por training/train_vision.py. TensorFlow se importa
solo cuando se carga el modelo, así la API puede arrancar (y responder /health)
aunque TensorFlow tarde o falle.
"""
import io
import json
import os

import numpy as np
from PIL import Image, UnidentifiedImageError

MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "models"))
IMG_SIZE = (224, 224)
FORMATOS_PERMITIDOS = {"JPEG", "PNG", "WEBP", "BMP", "AVIF", "MPO"}
MAX_BYTES = 5 * 1024 * 1024  # 5 MB


class ImagenInvalida(ValueError):
    """Error controlado: la imagen que mandó el usuario no se puede usar."""


class VisionService:
    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.modelo = None
        self.clases = ["Apps", "Vehiculos"]
        self.cargado = False
        self.error = None
        self._preprocess = None

    def cargar(self):
        try:
            import tensorflow as tf
            from tensorflow.keras.applications.resnet50 import preprocess_input

            self.modelo = tf.keras.models.load_model(os.path.join(self.models_dir, "vision_model.keras"))
            self._preprocess = preprocess_input

            ruta_clases = os.path.join(self.models_dir, "vision_classes.json")
            if os.path.exists(ruta_clases):
                with open(ruta_clases, encoding="utf-8") as f:
                    self.clases = json.load(f)

            self.cargado = True
            self.error = None
        except Exception as e:
            self.cargado = False
            self.error = f"{type(e).__name__}: {e}"
        return self.cargado

    @staticmethod
    def validar_imagen(datos: bytes) -> Image.Image:
        """Revisa tamaño y formato antes de pasarle la imagen al modelo."""
        if not datos:
            raise ImagenInvalida("El archivo está vacío")
        if len(datos) > MAX_BYTES:
            raise ImagenInvalida("La imagen supera el límite de 5 MB")
        try:
            img = Image.open(io.BytesIO(datos))
            img.verify()                      # detecta archivos corruptos
            img = Image.open(io.BytesIO(datos))  # verify() deja la imagen inutilizable, se reabre
        except (UnidentifiedImageError, OSError):
            raise ImagenInvalida("El archivo no es una imagen válida")
        if img.format not in FORMATOS_PERMITIDOS:
            raise ImagenInvalida(f"Formato no permitido ({img.format}). Usa JPG, PNG, WEBP o BMP")
        return img.convert("RGB")

    def predecir(self, datos: bytes) -> dict:
        img = self.validar_imagen(datos)  # se valida aunque el modelo no esté cargado
        if not self.cargado:
            raise RuntimeError("El modelo de visión no está cargado")

        arr = np.asarray(img.resize(IMG_SIZE), dtype="float32")
        arr = self._preprocess(np.expand_dims(arr, axis=0))
        prob = float(self.modelo.predict(arr, verbose=0)[0][0])  # prob. de la clase 1

        indice = int(prob > 0.5)
        confianza = prob if indice == 1 else 1 - prob
        return {
            "categoria": self.clases[indice],
            "confianza": round(confianza, 4),
            "probabilidades": {self.clases[0]: round(1 - prob, 4), self.clases[1]: round(prob, 4)},
        }
