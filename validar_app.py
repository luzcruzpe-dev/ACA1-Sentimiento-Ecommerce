"""Validación de integración sin entrenar modelos. Ejecutar: python validar_app.py"""
import io
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import inference as inf
import utils_texto

base = Path(__file__).resolve().parent
meta = inf.cargar_metadatos(base)
for package, expected in meta["versiones"].items():
    actual = version(package)
    assert actual == expected, f"{package}: instalada {actual}, esperada {expected}"
print("OK: versiones de entrenamiento")
modelos, faltantes = inf.cargar_modelos_supervisados(base)
assert len(modelos) == 3 and not faltantes, faltantes
assert all(list(m.classes_) == [0, 1] for m in modelos.values())
seg = inf.cargar_segmentacion(base)
assert seg is not None
assert {"tfidf", "svd", "normalizador", "kmeans", "pca", "clusters"} <= set(seg)
assert len(seg["clusters"]) == seg["kmeans"].n_clusters == meta["k_clusters"]
assert sum(c["n_resenas"] for c in seg["clusters"]) == meta["n_resenas_modelo"]
metricas = inf.cargar_metricas_csv(base).set_index("Modelo")
assert metricas["F1 Macro CV"].idxmax() == meta["mejor_modelo"]
assert np.isclose(metricas.loc[meta["mejor_modelo"], "F1-Score Macro"], meta["metricas"]["f1_macro_test_mejor"], atol=1e-9, rtol=0)
proy = inf.cargar_proyeccion_2d(base)
assert {"x_pca", "y_pca", "cluster", "sentimiento_txt", "Rating", "resena"} <= set(proy)
assert np.isfinite(proy[["x_pca", "y_pca"]].to_numpy()).all()
assert proy["cluster"].between(0, meta["k_clusters"]-1).all()
print("OK: modelos, métricas, segmentación y datos")
ejemplos = pd.read_csv(io.BytesIO(inf.generar_plantilla_csv()))
for entrada in [ejemplos, ejemplos[["Review Text"]]]:
    ref = utils_texto.predecir_con_modelos(modelos, entrada)
    lote = inf.predecir_lote(modelos, entrada, meta["mejor_modelo"], segmentacion=seg)
    assert len(lote) == len(entrada)
    assert lote["Cluster_Tematico"].between(0, meta["k_clusters"]-1).all()
    for j in range(len(entrada)):
        individual, proc = inf.predecir_individual(modelos, entrada.iloc[[j]])
        individual = individual.set_index("Modelo")
        for nombre in modelos:
            p = ref[nombre].iloc[j]
            assert 0 <= p <= 1
            np.testing.assert_allclose(individual.loc[nombre, "Prob. Positiva"], p, atol=1e-7, rtol=0)
            np.testing.assert_allclose(lote[f"Prob_Pos_{nombre}"].iloc[j], p, atol=5.01e-5, rtol=0)
        a = inf.asignar_cluster_y_pca(seg, str(proc[utils_texto.COL_TEXTO].iloc[0]))
        assert a is not None and a["cluster"] == lote["Cluster_Tematico"].iloc[j]
        assert np.isfinite([a["x_pca"], a["y_pca"]]).all()
        assert not inf.explicar_regresion_logistica(modelos["Regresión Logística"], proc).empty
print("OK: inferencia individual, por lotes, explicación y PCA")
from streamlit.testing.v1 import AppTest
app = AppTest.from_file(str(base / "app.py"), default_timeout=120).run()
assert not app.exception, [e.message for e in app.exception]
assert not app.error, [e.value for e in app.error]
assert len(app.tabs) >= 5, "No se renderizaron las pestañas"
print("OK: carga inicial de interfaz")
print("VALIDACIÓN DE INTEGRACIÓN EXITOSA (sin reentrenamiento)")
