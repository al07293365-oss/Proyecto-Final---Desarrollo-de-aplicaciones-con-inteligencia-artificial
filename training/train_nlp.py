"""
Entrenamiento del clasificador de intenciones (TF-IDF + Naive Bayes).

Uso:   python training/train_nlp.py --data data/Datasheet.csv
Salida:
  models/modelo_nlp.pkl, models/vectorizer.pkl
  reports/metricas_nlp.json            (accuracy, precision, recall, F1, validación cruzada)
  reports/matriz_confusion_nlp.png
"""
import argparse
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from api.services.text_utils import limpiar_texto  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(RAIZ, "data", "Datasheet.csv"))
    p.add_argument("--models", default=os.path.join(RAIZ, "models"))
    p.add_argument("--reports", default=os.path.join(RAIZ, "reports"))
    args = p.parse_args()
    os.makedirs(args.models, exist_ok=True)
    os.makedirs(args.reports, exist_ok=True)

    # 1. Cargar y limpiar datos -------------------------------------------
    df = pd.read_csv(args.data)
    assert {"texto", "intent"} <= set(df.columns), "El CSV debe tener las columnas 'texto' e 'intent'"
    df = df.dropna(subset=["texto", "intent"]).drop_duplicates(subset=["texto"])
    df["texto_procesado"] = df["texto"].apply(limpiar_texto)
    print(f"Registros: {len(df)}\n{df['intent'].value_counts()}\n")

    # 2. Dividir 80/20 estratificado --------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df["texto_procesado"], df["intent"], test_size=0.20, random_state=42, stratify=df["intent"])

    # 3. Vectorizar y entrenar --------------------------------------------
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))  # unigramas + bigramas
    modelo = MultinomialNB(alpha=0.5)
    modelo.fit(vectorizer.fit_transform(X_train), y_train)

    # 4. Evaluar ----------------------------------------------------------
    pred = modelo.predict(vectorizer.transform(X_test))
    acc = accuracy_score(y_test, pred)
    reporte = classification_report(y_test, pred, output_dict=True, zero_division=0)
    etiquetas = sorted(df["intent"].unique())
    cm = confusion_matrix(y_test, pred, labels=etiquetas)

    # Validación cruzada de 5 particiones (resultado más estable con pocos datos)
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), MultinomialNB(alpha=0.5))
    cv = cross_val_score(pipe, df["texto_procesado"], df["intent"],
                         cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro")

    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, pred, zero_division=0))
    print(f"F1 macro (validación cruzada 5-fold): {cv.mean():.4f} ± {cv.std():.4f}")

    # 5. Guardar modelo (entrenado con TODOS los datos para producción) -----
    vectorizer_final = TfidfVectorizer(ngram_range=(1, 2))
    modelo_final = MultinomialNB(alpha=0.5).fit(vectorizer_final.fit_transform(df["texto_procesado"]), df["intent"])
    joblib.dump(modelo_final, os.path.join(args.models, "modelo_nlp.pkl"))
    joblib.dump(vectorizer_final, os.path.join(args.models, "vectorizer.pkl"))

    metricas = {
        "modelo": "TF-IDF (1-2 gramas) + Multinomial Naive Bayes (alpha=0.5)",
        "registros": int(len(df)), "registros_prueba": int(len(y_test)),
        "accuracy": round(acc, 4),
        "precision_macro": round(reporte["macro avg"]["precision"], 4),
        "recall_macro": round(reporte["macro avg"]["recall"], 4),
        "f1_macro": round(reporte["macro avg"]["f1-score"], 4),
        "f1_macro_cv5_media": round(float(cv.mean()), 4), "f1_macro_cv5_std": round(float(cv.std()), 4),
        "por_clase": {k: {m: round(v[m], 4) for m in ("precision", "recall", "f1-score", "support")}
                      for k, v in reporte.items() if k in etiquetas},
        "etiquetas": etiquetas, "matriz_confusion": cm.tolist(),
    }
    with open(os.path.join(args.reports, "metricas_nlp.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(etiquetas)), etiquetas, rotation=45, ha="right")
    ax.set_yticks(range(len(etiquetas)), etiquetas)
    for i in range(len(etiquetas)):
        for j in range(len(etiquetas)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicción"); ax.set_ylabel("Valor real"); ax.set_title("Matriz de confusión – Intenciones")
    fig.tight_layout(); fig.savefig(os.path.join(args.reports, "matriz_confusion_nlp.png"), dpi=150)
    print("\nModelo y métricas guardados en models/ y reports/")


if __name__ == "__main__":
    np.random.seed(42)
    main()
