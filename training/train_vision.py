"""
Entrenamiento del clasificador visual (ResNet50 + transfer learning).

Estructura esperada del dataset:
    dataset/
      train/       Apps/  Vehiculos/
      validation/  Apps/  Vehiculos/
      test/        Apps/  Vehiculos/

Uso:   python training/train_vision.py --data dataset --epochs 10
Salida:
  models/vision_model.keras, models/vision_classes.json
  reports/metricas_vision.json, reports/curvas_vision.png, reports/matriz_confusion_vision.png

Correcciones respecto al notebook original:
  * Se borran carpetas .ipynb_checkpoints (Keras las tomaba como una 3a clase -> loss negativa)
  * Clases fijas ["Apps", "Vehiculos"]
  * preprocess_input de ResNet50 en vez de dividir entre 255
  * Data augmentation + Dropout + EarlyStopping (hay muy pocas imágenes)
"""
import argparse
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from tensorflow.keras.applications import ResNet50  # noqa: E402
from tensorflow.keras.applications.resnet50 import preprocess_input  # noqa: E402
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D  # noqa: E402
from tensorflow.keras.models import Model  # noqa: E402
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASES = ["Apps", "Vehiculos"]
IMG_SIZE = (224, 224)


def limpiar_checkpoints(carpeta):
    for raiz, dirs, _ in os.walk(carpeta):
        for d in list(dirs):
            if d == ".ipynb_checkpoints":
                shutil.rmtree(os.path.join(raiz, d))
                print("Eliminada:", os.path.join(raiz, d))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(RAIZ, "dataset"))
    p.add_argument("--models", default=os.path.join(RAIZ, "models"))
    p.add_argument("--reports", default=os.path.join(RAIZ, "reports"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    os.makedirs(args.models, exist_ok=True)
    os.makedirs(args.reports, exist_ok=True)
    tf.random.set_seed(42)
    limpiar_checkpoints(args.data)

    aumentado = ImageDataGenerator(preprocessing_function=preprocess_input, rotation_range=15, width_shift_range=0.1,
                                   height_shift_range=0.1, zoom_range=0.1, horizontal_flip=True)
    normal = ImageDataGenerator(preprocessing_function=preprocess_input)
    comun = dict(target_size=IMG_SIZE, class_mode="binary", classes=CLASES)

    train = aumentado.flow_from_directory(os.path.join(args.data, "train"), batch_size=args.batch, **comun)
    val = normal.flow_from_directory(os.path.join(args.data, "validation"), batch_size=args.batch, **comun)
    test = normal.flow_from_directory(os.path.join(args.data, "test"), batch_size=1, shuffle=False, **comun)
    print("Clases:", train.class_indices)
    if train.samples < 20:
        print(f"⚠️  Solo hay {train.samples} imágenes de entrenamiento. Se recomiendan al menos 30-50 por clase.")

    base = ResNet50(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    base.trainable = False  # transfer learning: solo se entrena la "cabeza"
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.3)(x)
    salida = Dense(1, activation="sigmoid")(x)
    model = Model(base.input, salida)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])

    history = model.fit(train, validation_data=val, epochs=args.epochs, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])

    # Evaluación en el conjunto de prueba
    probs = model.predict(test, verbose=0).ravel()
    pred = (probs > 0.5).astype(int)
    reales = test.classes
    acc = accuracy_score(reales, pred)
    reporte = classification_report(reales, pred, labels=[0, 1], target_names=CLASES, output_dict=True, zero_division=0)
    cm = confusion_matrix(reales, pred, labels=[0, 1])
    print(f"Accuracy prueba: {acc:.4f}")
    print(classification_report(reales, pred, labels=[0, 1], target_names=CLASES, zero_division=0))

    model.save(os.path.join(args.models, "vision_model.keras"))
    with open(os.path.join(args.models, "vision_classes.json"), "w") as f:
        json.dump(CLASES, f)

    metricas = {
        "modelo": "ResNet50 (ImageNet, congelada) + GAP + Dropout(0.3) + Dense(1, sigmoid)",
        "imagenes": {"train": train.samples, "validation": val.samples, "test": test.samples},
        "epocas_entrenadas": len(history.history["loss"]),
        "accuracy": round(acc, 4),
        "precision_macro": round(reporte["macro avg"]["precision"], 4),
        "recall_macro": round(reporte["macro avg"]["recall"], 4),
        "f1_macro": round(reporte["macro avg"]["f1-score"], 4),
        "por_clase": {c: {m: round(reporte[c][m], 4) for m in ("precision", "recall", "f1-score", "support")} for c in CLASES},
        "matriz_confusion": cm.tolist(),
        "historial": {k: [round(float(v), 4) for v in vals] for k, vals in history.history.items()},
    }
    with open(os.path.join(args.reports, "metricas_vision.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m in zip(axs, ["accuracy", "loss"]):
        ax.plot(history.history[m], label="Entrenamiento")
        ax.plot(history.history[f"val_{m}"], label="Validación")
        ax.set_title(m.capitalize()); ax.set_xlabel("Época"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.reports, "curvas_vision.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASES); ax.set_yticks([0, 1], CLASES)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Predicción"); ax.set_ylabel("Valor real"); ax.set_title("Matriz de confusión – Visión")
    fig.tight_layout(); fig.savefig(os.path.join(args.reports, "matriz_confusion_vision.png"), dpi=150)
    print("Modelo y métricas guardados en models/ y reports/")


if __name__ == "__main__":
    np.random.seed(42)
    main()
