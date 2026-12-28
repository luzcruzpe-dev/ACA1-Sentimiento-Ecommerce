"""
utils_texto.py
Funciones compartidas por el notebook y la app de Streamlit.
Así el texto se limpia exactamente igual al entrenar y al predecir.
"""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PALABRAS_A_CONSERVAR = {
    "no", "not", "nor", "never", "none", "nothing", "neither", "nobody", "cannot",
    "without", "against", "but", "however", "too", "very", "off", "down", "up",
    "over", "under", "few", "more", "most", "less", "least",
}
STOPWORDS = sorted(set(ENGLISH_STOP_WORDS) - PALABRAS_A_CONSERVAR)

COL_TEXTO = "texto_limpio"

# Prevención de Data Leakage
COLS_NUM = [
    "Age",
    "n_palabras",
    "n_caracteres",
    "n_exclamaciones",
    "proporcion_mayusculas",
]
COLS_CAT = ["Division Name", "Department Name", "Class Name"]
COLUMNAS_MODELO = [COL_TEXTO] + COLS_NUM + COLS_CAT

ETIQUETAS = {0: "Negativa", 1: "Positiva"}

def limpiar_texto(texto):
    """Minúsculas, quita enlaces, números y signos; expande \"n't\" -> \" not\"."""
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return ""
    t = str(texto).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = t.replace("’", "'")
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def crear_caracteristicas(df):
    """Agrega las variables derivadas para el modelado."""
    df = df.copy()
    for c in ["Title", "Review Text"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)

    texto_crudo = (df["Title"] + ". " + df["Review Text"]).str.strip(" .")
    df[COL_TEXTO] = texto_crudo.apply(limpiar_texto)
    df["n_palabras"] = df[COL_TEXTO].str.split().str.len().fillna(0).astype(float)
    df["n_caracteres"] = df["Review Text"].str.len().fillna(0).astype(float)
    df["n_exclamaciones"] = texto_crudo.str.count("!").fillna(0).astype(float)
    letras = texto_crudo.str.count(r"[A-Za-z]").replace(0, 1).fillna(1)
    df["proporcion_mayusculas"] = (texto_crudo.str.count(r"[A-Z]").fillna(0) / letras).fillna(0)

    for c in COLS_NUM:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in COLS_CAT:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = df[c].astype(object)
    return df

def predecir_con_modelos(modelos, df_entrada):
    X_feat = crear_caracteristicas(df_entrada)[COLUMNAS_MODELO]
    salida = pd.DataFrame(index=X_feat.index)
    for nombre, modelo in modelos.items():
        salida[nombre] = modelo.predict_proba(X_feat)[:, 1]
    return salida
