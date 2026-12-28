"""
inference.py
Módulo de carga de artefactos, inferencia en tiempo real, explicabilidad local
y proyección temática (K-means + PCA) para la app de Streamlit del ACA N° 1.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import utils_texto
from utils_texto import (
    COL_TEXTO,
    COLS_CAT,
    COLS_NUM,
    COLUMNAS_MODELO,
    ETIQUETAS,
    crear_caracteristicas,
)

# Rutas estándar generadas por el notebook ACA1_Analisis_Sentimiento_Ecommerce_V3.ipynb
RUTAS_MODELOS: dict[str, str] = {
    "Regresión Logística": "models/modelo_regresion_logistica.joblib",
    "Random Forest": "models/modelo_random_forest.joblib",
    "Red Neuronal (MLP)": "models/modelo_red_neuronal_mlp.joblib",
}
RUTA_SEGMENTACION = "models/segmentacion.joblib"
RUTA_METADATOS = "models/metadatos.json"
RUTA_METRICAS = "data/metricas_modelos.csv"
RUTA_PROYECCION = "data/proyeccion_2d.csv"

# Palabras frecuentes en español para advertir si el usuario ingresa texto fuera del idioma de entrenamiento
_PALABRAS_ES = {
    "el", "la", "los", "las", "un", "una", "muy", "pero", "porque", "para",
    "con", "sin", "esta", "este", "está", "tela", "talla", "vestido", "camisa",
    "encantó", "horrible", "buena", "mala", "pequeña", "grande", "recomiendo",
}


def detectar_posible_espanol(texto: str) -> bool:
    """Heurística ligera para alertar si la reseña parece estar escrita en español."""
    if not texto:
        return False
    tokens = {t.strip(".,!?;:\"'()").lower() for t in texto.split()}
    coincidencias = tokens.intersection(_PALABRAS_ES)
    return len(coincidencias) >= 2


def cargar_metadatos(base_dir: Path | str = ".") -> dict[str, Any]:
    """Carga los metadatos reales; no inventa resultados si falta el archivo."""
    ruta = Path(base_dir) / RUTA_METADATOS
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta el archivo {ruta}")
    with ruta.open("r", encoding="utf-8") as f:
        return json.load(f)


def cargar_modelos_supervisados(base_dir: Path | str = ".") -> tuple[dict[str, Any], list[str]]:
    """Carga los 3 pipelines supervisados desde disco y reporta los faltantes."""
    base = Path(base_dir)
    modelos: dict[str, Any] = {}
    faltantes: list[str] = []
    for nombre, rel_path in RUTAS_MODELOS.items():
        ruta = base / rel_path
        if ruta.is_file():
            modelos[nombre] = joblib.load(ruta)
        else:
            faltantes.append(rel_path)
    return modelos, faltantes


def cargar_segmentacion(base_dir: Path | str = ".") -> dict[str, Any] | None:
    """Carga el artefacto de segmentación no supervisada (TF-IDF + SVD + KMeans + PCA)."""
    ruta = Path(base_dir) / RUTA_SEGMENTACION
    if not ruta.is_file():
        return None
    return joblib.load(ruta)


def cargar_metricas_csv(base_dir: Path | str = ".") -> pd.DataFrame | None:
    """Carga la tabla comparativa de métricas generada por el notebook."""
    ruta = Path(base_dir) / RUTA_METRICAS
    if not ruta.is_file():
        return None
    return pd.read_csv(ruta)


def cargar_proyeccion_2d(base_dir: Path | str = ".") -> pd.DataFrame | None:
    """Carga la proyección PCA 2D de reseñas para visualización interactiva."""
    ruta = Path(base_dir) / RUTA_PROYECCION
    if not ruta.is_file():
        return None
    return pd.read_csv(ruta)


def preparar_dataframe_individual(
    title: str,
    review_text: str,
    age: float | int,
    division: str,
    department: str,
    class_name: str,
) -> pd.DataFrame:
    """Construye el DataFrame de entrada de una sola reseña compatible con utils_texto."""
    return pd.DataFrame(
        [
            {
                "Title": title or "",
                "Review Text": review_text or "",
                "Age": float(age),
                "Division Name": division,
                "Department Name": department,
                "Class Name": class_name,
            }
        ]
    )


def predecir_individual(
    modelos: dict[str, Any],
    df_entrada: pd.DataFrame,
    umbral: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ejecuta inferencia en tiempo real con todos los modelos cargados.
    Retorna:
      - df_resultados: tabla con probabilidad positiva/negativa, etiqueta y latencia (ms) por modelo.
      - X_feat: DataFrame con las 9 características generadas por utils_texto.crear_caracteristicas.
    """
    df_proc = crear_caracteristicas(df_entrada)
    X_feat = df_proc[COLUMNAS_MODELO]

    filas = []
    for nombre, modelo in modelos.items():
        t0 = time.perf_counter()
        prob_pos = float(modelo.predict_proba(X_feat)[0, 1])
        latencia_ms = (time.perf_counter() - t0) * 1000.0
        pred_clase = int(prob_pos >= umbral)
        filas.append(
            {
                "Modelo": nombre,
                "Prob. Positiva": prob_pos,
                "Prob. Negativa": 1.0 - prob_pos,
                "Clase": pred_clase,
                "Predicción": ETIQUETAS[pred_clase],
                "Latencia (ms)": latencia_ms,
            }
        )

    return pd.DataFrame(filas), df_proc


def explicar_regresion_logistica(
    pipe_lr: Any,
    df_proc: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Calcula la contribución exacta (peso TF-IDF * coeficiente lineal) de las palabras
    presentes en la reseña para el modelo de Regresión Logística.
    """
    try:
        prep = pipe_lr.named_steps["prep"]
        modelo = pipe_lr.named_steps["modelo"]
        vectorizer = prep.named_transformers_["txt"].named_steps["vectorizer"]
        vocab = np.array(vectorizer.get_feature_names_out())
        coef_txt = modelo.coef_[0][: len(vocab)]

        x_txt = vectorizer.transform(df_proc[COL_TEXTO])
        _, cols_activas = x_txt.nonzero()
        if len(cols_activas) == 0:
            return pd.DataFrame(columns=["Término", "Contribución", "Dirección"])

        contribuciones = []
        for idx in cols_activas:
            val = float(x_txt[0, idx]) * float(coef_txt[idx])
            contribuciones.append(
                {
                    "Término": str(vocab[idx]),
                    "Contribución": val,
                    "Dirección": "Positiva (+)" if val >= 0 else "Negativa (-)",
                }
            )

        df_exp = pd.DataFrame(contribuciones)
        df_exp["abs_val"] = df_exp["Contribución"].abs()
        df_exp = df_exp.sort_values("abs_val", ascending=False).head(top_n)
        return df_exp.drop(columns=["abs_val"]).sort_values("Contribución")
    except Exception:
        return pd.DataFrame(columns=["Término", "Contribución", "Dirección"])


def asignar_cluster_y_pca(
    segmentacion: dict[str, Any] | None,
    texto_limpio: str,
) -> dict[str, Any] | None:
    """Asigna una reseña limpia a su clúster K-means y calcula sus coordenadas PCA 2D."""
    if segmentacion is None or not texto_limpio:
        return None
    try:
        x_tfidf = segmentacion["tfidf"].transform([texto_limpio])
        x_svd = segmentacion["normalizador"].transform(segmentacion["svd"].transform(x_tfidf))
        cluster_id = int(segmentacion["kmeans"].predict(x_svd)[0])
        coords = segmentacion["pca"].transform(x_svd)[0]

        info_match = next(
            (c for c in segmentacion.get("clusters", []) if int(c["cluster"]) == cluster_id),
            None,
        )
        return {
            "cluster": cluster_id,
            "x_pca": float(coords[0]),
            "y_pca": float(coords[1]),
            "info": info_match,
        }
    except Exception:
        return None


def predecir_lote(
    modelos: dict[str, Any],
    df_entrada: pd.DataFrame,
    modelo_principal: str,
    umbral: float = 0.50,
    segmentacion: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Ejecuta predicción por lotes sobre un DataFrame cargado por el usuario.
    Agrega probabilidades por modelo, veredicto del modelo principal, consenso y clúster temático.
    """
    df_proc = crear_caracteristicas(df_entrada)
    X_feat = df_proc[COLUMNAS_MODELO]
    resultado = df_entrada.copy()

    votos_negativos = np.zeros(len(X_feat), dtype=int)
    for nombre, modelo in modelos.items():
        p_pos = modelo.predict_proba(X_feat)[:, 1]
        resultado[f"Prob_Pos_{nombre}"] = np.round(p_pos, 4)
        pred = (p_pos >= umbral).astype(int)
        resultado[f"Pred_{nombre}"] = pd.Series(pred, index=resultado.index).map(ETIQUETAS)
        votos_negativos += (pred == 0).astype(int)

    if modelo_principal in modelos:
        resultado["Sentimiento_Final"] = resultado[f"Pred_{modelo_principal}"]
        resultado["Prob_Positiva_Principal"] = resultado[f"Prob_Pos_{modelo_principal}"]
        resultado["Prob_Negativa_Principal"] = np.round(1.0 - resultado["Prob_Positiva_Principal"], 4)

    n_modelos = max(len(modelos), 1)
    resultado["Votos_Negativa"] = [f"{v}/{n_modelos}" for v in votos_negativos]
    resultado["Alerta_Prioritaria"] = np.where(
        votos_negativos == n_modelos,
        "Alta (Consenso Negativo)",
        np.where(votos_negativos > 0, "Media (Revisión)", "Baja (Positiva)"),
    )

    if segmentacion is not None:
        try:
            x_tfidf = segmentacion["tfidf"].transform(df_proc[COL_TEXTO])
            x_svd = segmentacion["normalizador"].transform(segmentacion["svd"].transform(x_tfidf))
            resultado["Cluster_Tematico"] = segmentacion["kmeans"].predict(x_svd)
        except Exception:
            pass

    return resultado


def generar_plantilla_csv() -> bytes:
    """Genera un CSV de ejemplo listo para probar el modo de predicción por lotes."""
    ejemplos = pd.DataFrame(
        [
            {
                "Title": "Love this dress!",
                "Review Text": "Beautiful dress, fits perfectly and the fabric is super soft. I received so many compliments!",
                "Age": 34,
                "Division Name": "General",
                "Department Name": "Dresses",
                "Class Name": "Dresses",
            },
            {
                "Title": "Very disappointed",
                "Review Text": "The fabric is cheap and see-through, and it runs way too small. Definitely returning it.",
                "Age": 42,
                "Division Name": "General",
                "Department Name": "Tops",
                "Class Name": "Blouses",
            },
            {
                "Title": "Pretty color but weird fit",
                "Review Text": "I really wanted to love this sweater because the color is gorgeous, however the sleeves are too tight and the material feels itchy.",
                "Age": 29,
                "Division Name": "General Petite",
                "Department Name": "Tops",
                "Class Name": "Sweaters",
            },
            {
                "Title": "Best jeans ever",
                "Review Text": "True to size, comfortable stretch, and flattering waist. Bought a second pair immediately.",
                "Age": 38,
                "Division Name": "General",
                "Department Name": "Bottoms",
                "Class Name": "Jeans",
            },
            {
                "Title": "Poor stitching",
                "Review Text": "After one wash the seam came apart completely. Not worth the price at all.",
                "Age": 47,
                "Division Name": "General",
                "Department Name": "Dresses",
                "Class Name": "Dresses",
            },
        ]
    )
    return ejemplos.to_csv(index=False).encode("utf-8")