"""
app.py
Entregable 2 - App Interactiva en Streamlit
Proyecto Integrador ACA N° 1: Análisis de Sentimiento en E-Commerce con 3 Modelos de ML
Corporación Unificada Nacional de Educación Superior (CUN) - Especialización en IA
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import inference as inf
from utils_texto import COL_TEXTO

# ==============================================================================
# 1. CONFIGURACIÓN DE PÁGINA Y ESTILOS
# ==============================================================================
st.set_page_config(
    page_title="ACA 1 · Análisis de Sentimiento E-Commerce",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 60%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0 0 0.3rem 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.96rem;
        color: #E2E8F0;
    }
    .verdict-card {
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    .verdict-pos {
        background-color: #ECFDF5;
        border-color: #10B981;
        color: #065F46;
    }
    .verdict-neg {
        background-color: #FEF2F2;
        border-color: #EF4444;
        color: #991B1B;
    }
    .verdict-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .small-muted {
        color: #64748B;
        font-size: 0.85rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 0.85rem 1rem;
        border-radius: 10px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent

EJEMPLOS_RAPIDOS = {
    "positiva": {
        "label": "🌟 Positiva clara",
        "title": "Absolutely love this dress!",
        "text": (
            "This dress is gorgeous! The fabric is soft, breathable, and super flattering. "
            "It fits true to size and I got compliments all night. Worth every penny!"
        ),
        "age": 34,
        "division": "General",
        "department": "Dresses",
        "class_name": "Dresses",
    },
    "negativa_tela": {
        "label": "⚠️ Queja de tela y talla",
        "title": "Cheap fabric and awful fit",
        "text": (
            "So disappointed. The material feels thin and completely see-through, and it runs "
            "at least two sizes too small. I will definitely be returning this."
        ),
        "age": 41,
        "division": "General",
        "department": "Tops",
        "class_name": "Blouses",
    },
    "mixta": {
        "label": "⚖️ Mixta / Ambigua",
        "title": "Pretty print, weird cut",
        "text": (
            "I really wanted to love this top because the colors are beautiful, but the sleeves "
            "are weirdly tight and the neckline does not sit right. Sending it back."
        ),
        "age": 31,
        "division": "General Petite",
        "department": "Tops",
        "class_name": "Knits",
    },
    "negativa_calidad": {
        "label": "🧵 Queja de costura",
        "title": "Fell apart after one wash",
        "text": (
            "Horrible quality for the price. The stitching on the waist unraveled the first time "
            "I washed it on gentle cycle. Do not waste your money."
        ),
        "age": 46,
        "division": "General",
        "department": "Bottoms",
        "class_name": "Skirts",
    },
}

COLORES_MODELOS = {
    "Baseline (Dummy)": "#94A3B8",
    "Regresión Logística": "#2563EB",
    "Random Forest": "#10B981",
    "Red Neuronal (MLP)": "#EF4444",
}


# ==============================================================================
# 2. CARGA EN CACHÉ DE ARTEFACTOS
# ==============================================================================
@st.cache_resource(show_spinner="Cargando modelos entrenados...")
def obtener_modelos():
    return inf.cargar_modelos_supervisados(BASE_DIR)


@st.cache_resource(show_spinner="Cargando modelo de segmentación...")
def obtener_segmentacion():
    return inf.cargar_segmentacion(BASE_DIR)


@st.cache_data
def obtener_metadatos():
    return inf.cargar_metadatos(BASE_DIR)


@st.cache_data
def obtener_metricas():
    return inf.cargar_metricas_csv(BASE_DIR)


@st.cache_data
def obtener_proyeccion():
    return inf.cargar_proyeccion_2d(BASE_DIR)


try:
    modelos, modelos_faltantes = obtener_modelos()
    segmentacion = obtener_segmentacion()
    metadatos = obtener_metadatos()
    df_metricas = obtener_metricas()
    df_proyeccion = obtener_proyeccion()
except Exception as exc:
    st.error(f"No fue posible cargar los artefactos. Verifica las versiones de las dependencias y los archivos exportados. Detalle: {exc}")
    st.stop()

if modelos_faltantes or len(modelos) != 3 or segmentacion is None or df_metricas is None or df_proyeccion is None:
    st.error("La aplicación necesita los tres modelos, la segmentación y las dos tablas exportadas. Revisa las carpetas models/ y data/.")
    st.stop()

# Inicializar estado de sesión para los controles del simulador
if "input_title" not in st.session_state:
    st.session_state.input_title = EJEMPLOS_RAPIDOS["positiva"]["title"]
    st.session_state.input_text = EJEMPLOS_RAPIDOS["positiva"]["text"]
    st.session_state.input_age = int(metadatos.get("valores_por_defecto", {}).get("Age", 41))
    st.session_state.input_division = "General"
    st.session_state.input_department = "Dresses"
    st.session_state.input_class = "Dresses"
if "ultima_proyeccion" not in st.session_state:
    st.session_state.ultima_proyeccion = None


# ==============================================================================
# 3. BARRA LATERAL (CONFIGURACIÓN GLOBAL)
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛍️ ACA N° 1 · ML & Deep Learning")
    st.caption("Especialización en Inteligencia Artificial · CUN")
    st.divider()

    st.markdown("#### ⚙️ Parámetros de Simulación")
    nombres_disponibles = list(modelos.keys())
    mejor_default = metadatos.get("mejor_modelo", "Regresión Logística")
    idx_default = nombres_disponibles.index(mejor_default) if mejor_default in nombres_disponibles else 0

    if nombres_disponibles:
        modelo_principal = st.selectbox(
            "Modelo principal para veredicto",
            options=nombres_disponibles,
            index=idx_default,
            help="Por defecto se selecciona el modelo ganador en validación cruzada (F1-Score Macro).",
        )
    else:
        modelo_principal = mejor_default

    umbral_decision = st.slider(
        "Umbral de decisión P(Positiva)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help=(
            "Si P(Positiva) es menor al umbral, la reseña se clasifica como Negativa. "
            "Subir el umbral aumenta la sensibilidad (recall) para detectar quejas."
        ),
    )
    st.caption(
        f"Regla activa: **Negativa** si `P(Positiva) < {umbral_decision:.2f}` "
        f"(equivale a `P(Negativa) > {1 - umbral_decision:.2f}`)."
    )

    st.divider()
    st.markdown("#### 📦 Estado de Artefactos")
    st.write(f"- Modelos supervisados: **{len(modelos)} / 3**")
    st.write(f"- Segmentación K-means: **{'Activa (k=' + str(metadatos.get('k_clusters', 14)) + ')' if segmentacion else 'No encontrada'}**")
    st.write(f"- Reseñas modeladas: **{metadatos.get('n_resenas_modelo', 19817):,}**")
    st.write(f"- Ganador CV: **{mejor_default}**")

    if modelos_faltantes:
        st.warning(
            "Faltan archivos en `models/`. Descomprime `ACA1_Artefactos_Colab.zip` "
            "en la misma carpeta que `app.py`."
        )

    st.divider()
    st.markdown("#### 👥 Equipo")
    st.caption(
        "Luz Andrea Cruz Peñuela · Cielo Alexandra González González · "
        "Andrés Leonardo Riaño Montañez · Joyce Viviana Tovar Cubillos · "
        "Héctor Camilo Serrano\n\n"
        "**Docente:** Hamilton Rivera Flor"
    )


# ==============================================================================
# 4. ENCABEZADO PRINCIPAL
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <h1>🛍️ Monitor Inteligente de Sentimiento en Reseñas E-Commerce</h1>
        <p>
            Simulación en tiempo real con 3 modelos entrenados (Regresión Logística, Random Forest y Red Neuronal MLP),
            explicabilidad léxica y segmentación temática K-means sobre <em>Women's E-Commerce Clothing Reviews</em>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not modelos:
    st.error(
        "No se encontraron los modelos entrenados (`models/modelo_*.joblib`). "
        "Asegúrate de descomprimir `ACA1_Artefactos_Colab.zip` en la raíz del proyecto "
        "para que existan las carpetas `models/`, `data/`, `figures/` y `utils_texto.py`."
    )
    st.stop()


# ==============================================================================
# 5. PESTAÑAS DE LA APLICACIÓN
# ==============================================================================
tab_sim, tab_batch, tab_eval, tab_clusters, tab_arch = st.tabs(
    [
        "🔮 Simulador en Tiempo Real",
        "📂 Predicción por Lotes (CSV)",
        "📊 Comparativa de Modelos",
        "🧩 Segmentación Temática",
        "ℹ️ Arquitectura y Negocio",
    ]
)


# ------------------------------------------------------------------------------
# TAB 1: SIMULADOR INDIVIDUAL EN TIEMPO REAL
# ------------------------------------------------------------------------------
with tab_sim:
    st.subheader("Simulación interactiva con los 3 modelos entrenados")
    st.caption(
        "Ingresa una reseña en inglés (idioma del dataset de entrenamiento) o carga un caso de prueba "
        "para evaluar en tiempo real el sentimiento, el consenso entre modelos y su clúster temático."
    )

    # Botones de ejemplos rápidos para demostración fluida
    cols_ej = st.columns(len(EJEMPLOS_RAPIDOS))
    for col, (clave, ej) in zip(cols_ej, EJEMPLOS_RAPIDOS.items()):
        if col.button(ej["label"], use_container_width=True, key=f"btn_{clave}"):
            st.session_state.input_title = ej["title"]
            st.session_state.input_text = ej["text"]
            st.session_state.input_age = ej["age"]
            st.session_state.input_division = ej["division"]
            st.session_state.input_department = ej["department"]
            st.session_state.input_class = ej["class_name"]

    opciones_cat = metadatos.get("opciones", {})
    lista_div = opciones_cat.get("Division Name", ["General", "General Petite", "Initmates"])
    lista_dep = opciones_cat.get("Department Name", ["Bottoms", "Dresses", "Intimate", "Jackets", "Tops", "Trend"])
    lista_cls = opciones_cat.get("Class Name", ["Blouses", "Dresses", "Jeans", "Knits", "Skirts", "Sweaters"])

    with st.container(border=True):
        c_txt1, c_txt2 = st.columns([1, 2])
        with c_txt1:
            titulo = st.text_input(
                "Título de la reseña (Title)",
                key="input_title",
                placeholder="Ej. Love this dress!",
            )
            edad = st.number_input(
                "Edad de la clienta (Age)",
                min_value=18,
                max_value=99,
                step=1,
                key="input_age",
            )
        with c_txt2:
            resena = st.text_area(
                "Texto de la reseña (Review Text — en inglés)",
                height=118,
                key="input_text",
                placeholder="Write a product review in English...",
            )

        c_meta1, c_meta2, c_meta3 = st.columns(3)
        with c_meta1:
            if st.session_state.input_division not in lista_div:
                st.session_state.input_division = lista_div[0]
            division = st.selectbox("División (Division Name)", lista_div, key="input_division")
        with c_meta2:
            if st.session_state.input_department not in lista_dep:
                st.session_state.input_department = lista_dep[0]
            departamento = st.selectbox("Departamento (Department Name)", lista_dep, key="input_department")
        with c_meta3:
            if st.session_state.input_class not in lista_cls:
                st.session_state.input_class = lista_cls[0]
            clase_prenda = st.selectbox("Clase de prenda (Class Name)", lista_cls, key="input_class")

        analizar = st.button("🚀 Analizar reseña con los 3 modelos", type="primary", use_container_width=True)

    texto_combinado = f"{titulo} {resena}".strip()
    if inf.detectar_posible_espanol(texto_combinado):
        st.warning(
            "El texto ingresado parece estar en español. Los modelos fueron entrenados sobre reseñas en "
            "**inglés** (*Women's E-Commerce Clothing Reviews*); para predicciones fiables, escribe la reseña en inglés."
        )

    if analizar or texto_combinado:
        if not texto_combinado:
            st.info("Escribe un título o texto de reseña para ejecutar la predicción.")
        else:
            df_in = inf.preparar_dataframe_individual(
                title=titulo,
                review_text=resena,
                age=edad,
                division=division,
                department=departamento,
                class_name=clase_prenda,
            )
            df_res, df_proc = inf.predecir_individual(modelos, df_in, umbral=umbral_decision)
            fila_ppal = df_res[df_res["Modelo"] == modelo_principal].iloc[0]

            es_positiva = int(fila_ppal["Clase"]) == 1
            n_neg = int((df_res["Clase"] == 0).sum())
            n_tot = len(df_res)
            if n_neg == 0:
                consenso_txt = f"Consenso total: {n_tot}/{n_tot} modelos predicen Positiva."
            elif n_neg == n_tot:
                consenso_txt = f"Alerta de consenso: {n_tot}/{n_tot} modelos predicen Negativa."
            else:
                consenso_txt = (
                    f"Opinión dividida: {n_neg}/{n_tot} modelos predicen Negativa y "
                    f"{n_tot - n_neg}/{n_tot} predicen Positiva (caso sugerido para revisión humana)."
                )

            clase_css = "verdict-pos" if es_positiva else "verdict-neg"
            icono = "✅" if es_positiva else "🚨"
            accion_negocio = (
                "Sin acción correctiva inmediata. Candidata a destacarse como reseña positiva."
                if es_positiva
                else "Priorizar revisión de servicio al cliente y control de calidad/talla del producto."
            )

            st.markdown(
                f"""
                <div class="verdict-card {clase_css}">
                    <div class="verdict-title">{icono} Veredicto ({modelo_principal}): Sentimiento {fila_ppal['Predicción'].upper()}</div>
                    <div>
                        Probabilidad Positiva: <strong>{fila_ppal['Prob. Positiva']:.1%}</strong> ·
                        Probabilidad Negativa: <strong>{fila_ppal['Prob. Negativa']:.1%}</strong> ·
                        Umbral: <strong>{umbral_decision:.2f}</strong><br>
                        <span>{consenso_txt}</span><br>
                        <small><strong>Acción sugerida:</strong> {accion_negocio}</small>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Tarjetas KPI por modelo
            cols_kpi = st.columns(len(df_res))
            for col, (_, row) in zip(cols_kpi, df_res.iterrows()):
                etiqueta_emoji = "🟢 Positiva" if row["Clase"] == 1 else "🔴 Negativa"
                es_ganador = " ⭐" if row["Modelo"] == metadatos.get("mejor_modelo") else ""
                col.metric(
                    label=f"{row['Modelo']}{es_ganador}",
                    value=etiqueta_emoji,
                    delta=f"P(Pos): {row['Prob. Positiva']:.1%} | {row['Latencia (ms)']:.1f} ms",
                    delta_color="normal" if row["Clase"] == 1 else "inverse",
                )

            # Gráfica comparativa de probabilidades + Explicabilidad
            col_g1, col_g2 = st.columns([1.05, 1.15])

            with col_g1:
                fig_prob = go.Figure()
                colores_bar = [
                    "#10B981" if c == 1 else "#EF4444" for c in df_res["Clase"]
                ]
                fig_prob.add_trace(
                    go.Bar(
                        y=df_res["Modelo"],
                        x=df_res["Prob. Positiva"],
                        orientation="h",
                        marker_color=colores_bar,
                        text=[f"{p:.1%}" for p in df_res["Prob. Positiva"]],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>P(Positiva): %{x:.2%}<extra></extra>",
                    )
                )
                fig_prob.add_vline(
                    x=umbral_decision,
                    line_dash="dash",
                    line_color="#0F172A",
                    annotation_text=f"Umbral ({umbral_decision:.2f})",
                    annotation_position="top right",
                )
                fig_prob.update_layout(
                    title="Probabilidad de Sentimiento Positivo por Modelo",
                    xaxis=dict(title="P(Positiva)", range=[0, 1.12], tickformat=".0%"),
                    yaxis=dict(title="", autorange="reversed"),
                    height=320,
                    margin=dict(l=10, r=20, t=45, b=30),
                )
                st.plotly_chart(fig_prob, use_container_width=True)

            with col_g2:
                if "Regresión Logística" in modelos:
                    df_exp = inf.explicar_regresion_logistica(
                        modelos["Regresión Logística"], df_proc, top_n=10
                    )
                    if not df_exp.empty:
                        fig_exp = px.bar(
                            df_exp,
                            x="Contribución",
                            y="Término",
                            color="Dirección",
                            orientation="h",
                            color_discrete_map={
                                "Positiva (+)": "#10B981",
                                "Negativa (-)": "#EF4444",
                            },
                            title="Palabras más influyentes (Regresión Logística)",
                        )
                        fig_exp.add_vline(x=0, line_color="#475569", line_width=1)
                        fig_exp.update_layout(
                            height=320,
                            margin=dict(l=10, r=15, t=45, b=30),
                            xaxis_title="Contribución (TF-IDF × Coeficiente)",
                            yaxis_title="",
                            legend_title="",
                        )
                        st.plotly_chart(fig_exp, use_container_width=True)
                    else:
                        st.info(
                            "No se encontraron términos del vocabulario entrenado en esta reseña "
                            "para calcular contribuciones léxicas."
                        )

            # Segmentación temática en tiempo real + variables extraídas
            col_c1, col_c2 = st.columns([1.2, 1])
            texto_limpio = str(df_proc.loc[0, COL_TEXTO])
            asignacion = inf.asignar_cluster_y_pca(segmentacion, texto_limpio)
            st.session_state.ultima_proyeccion = asignacion

            with col_c1:
                if asignacion and asignacion.get("info"):
                    info_c = asignacion["info"]
                    terminos = ", ".join(info_c.get("terminos_clave", [])[:8])
                    riesgo_cluster = "alto" if info_c["pct_negativas"] >= 20 else (
                        "moderado" if info_c["pct_negativas"] >= 10 else "bajo"
                    )
                    st.info(
                        f"**🧩 Clúster temático asignado: Grupo #{asignacion['cluster']}** "
                        f"(riesgo histórico de queja **{riesgo_cluster}**: **{info_c['pct_negativas']:.1f}%** negativas, "
                        f"calificación media **{info_c['rating_promedio']:.2f}⭐** sobre {info_c['n_resenas']:,} reseñas).\n\n"
                        f"**Términos clave del grupo:** `{terminos}`"
                    )
                else:
                    st.caption("La segmentación temática requiere `models/segmentacion.joblib` y texto válido.")

            with col_c2:
                with st.expander("🔍 Ver preprocesamiento y variables derivadas (utils_texto.py)"):
                    st.write("**Texto limpio enviado a TF-IDF:**")
                    st.code(texto_limpio or "(vacío)", language=None)
                    vars_num = pd.DataFrame(
                        {
                            "Variable": [
                                "Age",
                                "n_palabras",
                                "n_caracteres",
                                "n_exclamaciones",
                                "proporcion_mayusculas",
                            ],
                            "Valor": [
                                f"{df_proc.loc[0, 'Age']:.0f}",
                                f"{df_proc.loc[0, 'n_palabras']:.0f}",
                                f"{df_proc.loc[0, 'n_caracteres']:.0f}",
                                f"{df_proc.loc[0, 'n_exclamaciones']:.0f}",
                                f"{df_proc.loc[0, 'proporcion_mayusculas']:.4f}",
                            ],
                        }
                    )
                    st.dataframe(vars_num, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 2: PREDICCIÓN POR LOTES (BATCH CSV)
# ------------------------------------------------------------------------------
with tab_batch:
    st.subheader("Evaluación masiva de reseñas desde archivo CSV")
    st.caption(
        "Carga un archivo CSV con reseñas de clientes para clasificarlas simultáneamente con los 3 modelos, "
        "identificar alertas prioritarias por consenso y descargar el reporte enriquecido."
    )

    c_up1, c_up2 = st.columns([2.2, 1])
    with c_up1:
        archivo_csv = st.file_uploader(
            "Sube un archivo CSV (debe incluir al menos la columna `Review Text`)",
            type=["csv"],
        )
    with c_up2:
        st.markdown("**¿Necesitas un archivo de prueba?**")
        st.download_button(
            label="⬇️ Descargar plantilla CSV de ejemplo",
            data=inf.generar_plantilla_csv(),
            file_name="plantilla_resenas_ecommerce.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if archivo_csv is not None:
        try:
            df_lote = pd.read_csv(archivo_csv)
        except Exception as exc:
            st.error(f"No se pudo leer el archivo CSV: {exc}")
            df_lote = None

        if df_lote is not None:
            if "Review Text" not in df_lote.columns:
                st.error(
                    "El archivo debe contener la columna `Review Text`. "
                    f"Columnas detectadas: {', '.join(df_lote.columns)}"
                )
            elif df_lote.empty or df_lote["Review Text"].fillna("").astype(str).str.strip().eq("").any():
                st.warning("El CSV está vacío o contiene reseñas sin texto. Corrige el archivo antes de continuar.")
            else:
                with st.spinner(f"Procesando {len(df_lote):,} reseñas con los 3 modelos..."):
                    df_out = inf.predecir_lote(
                        modelos=modelos,
                        df_entrada=df_lote,
                        modelo_principal=modelo_principal,
                        umbral=umbral_decision,
                        segmentacion=segmentacion,
                    )

                total_lote = len(df_out)
                neg_lote = int((df_out["Sentimiento_Final"] == "Negativa").sum())
                consenso_neg = int((df_out["Alerta_Prioritaria"] == "Alta (Consenso Negativo)").sum())

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Reseñas procesadas", f"{total_lote:,}")
                k2.metric("Predichas Negativas", f"{neg_lote:,}", f"{(neg_lote / max(total_lote, 1)):.1%}", delta_color="inverse")
                k3.metric("Alertas Prioritarias (3/3)", f"{consenso_neg:,}")
                k4.metric("Modelo principal", modelo_principal)

                c_b1, c_b2 = st.columns([1, 1.4])
                with c_b1:
                    conteo_alerta = df_out["Alerta_Prioritaria"].value_counts().reset_index()
                    conteo_alerta.columns = ["Nivel de Alerta", "Cantidad"]
                    fig_alerta = px.pie(
                        conteo_alerta,
                        names="Nivel de Alerta",
                        values="Cantidad",
                        color="Nivel de Alerta",
                        color_discrete_map={
                            "Alta (Consenso Negativo)": "#EF4444",
                            "Media (Revisión)": "#F59E0B",
                            "Baja (Positiva)": "#10B981",
                        },
                        hole=0.45,
                        title="Distribución de alertas por consenso",
                    )
                    fig_alerta.update_layout(height=320, margin=dict(l=10, r=10, t=45, b=10))
                    st.plotly_chart(fig_alerta, use_container_width=True)

                with c_b2:
                    filtro_sent = st.multiselect(
                        "Filtrar resultados por nivel de alerta",
                        options=df_out["Alerta_Prioritaria"].unique().tolist(),
                        default=df_out["Alerta_Prioritaria"].unique().tolist(),
                    )
                    df_filtrado = df_out[df_out["Alerta_Prioritaria"].isin(filtro_sent)]
                    st.dataframe(df_filtrado, use_container_width=True, height=275)

                st.download_button(
                    label="📥 Descargar resultados completos (CSV)",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="predicciones_sentimiento_lote.csv",
                    mime="text/csv",
                    type="primary",
                )


# ------------------------------------------------------------------------------
# TAB 3: COMPARATIVA DE MODELOS Y MÉTRICAS
# ------------------------------------------------------------------------------
with tab_eval:
    st.subheader("Evaluación cuantitativa en el conjunto de prueba (3,964 reseñas)")

    if df_metricas is not None and not df_metricas.empty:
        mejor_nombre = metadatos.get("mejor_modelo", "Regresión Logística")
        fila_mejor = df_metricas[df_metricas["Modelo"] == mejor_nombre]

        if not fila_mejor.empty:
            fm = fila_mejor.iloc[0]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Modelo Ganador", mejor_nombre)
            m2.metric("F1-Score Macro (Test)", f"{fm['F1-Score Macro']:.4f}")
            m3.metric("F1-Score Macro (CV)", f"{fm['F1 Macro CV']:.4f}")
            m4.metric("ROC-AUC", f"{fm['ROC-AUC']:.4f}")
            m5.metric("Recall Negativas (0)", f"{fm['Recall Negativas (0)']:.2%}")

        metricas_disponibles = [
            c
            for c in [
                "Accuracy",
                "F1-Score Macro",
                "Recall Negativas (0)",
                "Precisión Negativas (0)",
                "F1 Negativas (0)",
                "ROC-AUC",
            ]
            if c in df_metricas.columns
        ]

        seleccion_metricas = st.multiselect(
            "Selecciona las métricas a comparar visualmente",
            options=metricas_disponibles,
            default=["Accuracy", "F1-Score Macro", "Recall Negativas (0)", "F1 Negativas (0)", "ROC-AUC"],
        )

        if seleccion_metricas:
            df_melt = df_metricas.melt(
                id_vars="Modelo",
                value_vars=seleccion_metricas,
                var_name="Métrica",
                value_name="Valor",
            )
            fig_comp = px.bar(
                df_melt,
                x="Métrica",
                y="Valor",
                color="Modelo",
                barmode="group",
                text_auto=".3f",
                color_discrete_map=COLORES_MODELOS,
                title="Desempeño comparativo: Baseline vs. 3 Modelos de ML",
            )
            fig_comp.update_layout(
                yaxis=dict(range=[0, 1.08], title="Puntaje"),
                xaxis_title="",
                height=420,
                legend_title="Algoritmo",
            )
            st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown("#### 📋 Tabla completa de métricas y tiempos")
        cols_num_fmt = {
            c: "{:.4f}"
            for c in [
                "Accuracy",
                "Precision Macro",
                "Recall Macro",
                "F1-Score Macro",
                "Precisión Negativas (0)",
                "Recall Negativas (0)",
                "F1 Negativas (0)",
                "ROC-AUC",
                "F1 Macro CV",
                "Tiempo Predicción (ms/obs)",
            ]
            if c in df_metricas.columns
        }
        st.dataframe(
            df_metricas.style.format(cols_num_fmt, na_rep="N/A"),
            use_container_width=True,
            hide_index=True,
        )

        baseline = df_metricas.loc[df_metricas["Modelo"] == "Baseline (Dummy)"]
        entrenados = df_metricas.loc[df_metricas["Modelo"] != "Baseline (Dummy)"]
        if not fila_mejor.empty and not baseline.empty and not entrenados.empty:
            b = baseline.iloc[0]
            precision = entrenados.loc[entrenados["Precisión Negativas (0)"].idxmax()]
            st.success(
                f"**Lectura de negocio:** El baseline logra {b['Accuracy']:.2%} de exactitud, "
                f"pero identifica {b['Recall Negativas (0)']:.2%} de las reseñas negativas. "
                f"El modelo ganador en validación cruzada, **{mejor_nombre}**, logra "
                f"F1-Macro {fm['F1-Score Macro']:.4f}, ROC-AUC {fm['ROC-AUC']:.4f} "
                f"y recall negativo {fm['Recall Negativas (0)']:.2%} en prueba. "
                f"**{precision['Modelo']}** tiene la mayor precisión negativa ({precision['Precisión Negativas (0)']:.2%})."
            )
    else:
        st.warning("No se encontró `data/metricas_modelos.csv`.")

    # Galería de gráficos diagnósticos exportados del notebook
    figuras_eval = [
        ("Matrices de Confusión", "figures/06_matrices_confusion.png"),
        ("Curvas ROC y Precisión-Recall", "figures/07_roc_pr.png"),
        ("Interpretabilidad (LR y RF)", "figures/08_interpretabilidad.png"),
        ("Curva de Pérdida MLP", "figures/04_curva_mlp.png"),
    ]
    figuras_existentes = [(t, BASE_DIR / p) for t, p in figuras_eval if (BASE_DIR / p).is_file()]
    if figuras_existentes:
        st.markdown("#### 🖼️ Gráficos diagnósticos del entrenamiento")
        tabs_fig = st.tabs([t for t, _ in figuras_existentes])
        for tf, (titulo_f, ruta_f) in zip(tabs_fig, figuras_existentes):
            with tf:
                st.image(str(ruta_f), caption=titulo_f, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 4: SEGMENTACIÓN TEMÁTICA (APRENDIZAJE NO SUPERVISADO)
# ------------------------------------------------------------------------------
with tab_clusters:
    st.subheader("Segmentación temática no supervisada (TF-IDF + SVD + K-means + PCA)")
    st.caption(
        "El aprendizaje no supervisado agrupa las 19,817 reseñas por similitud de vocabulario "
        "para explorar temas (tela, talla, ajuste) sin usar etiquetas previas. Los grupos son exploratorios, no categorías definitivas."
    )

    if segmentacion is not None and "clusters" in segmentacion:
        df_clusters = pd.DataFrame(segmentacion["clusters"]).sort_values("pct_negativas", ascending=False)
        df_clusters["terminos_str"] = df_clusters["terminos_clave"].apply(
            lambda lst: ", ".join(lst) if isinstance(lst, list) else str(lst)
        )

        # Bar chart de % negativas por clúster
        fig_cl = px.bar(
            df_clusters,
            x=df_clusters["cluster"].astype(str),
            y="pct_negativas",
            color="pct_negativas",
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            hover_data=["n_resenas", "n_negativas", "rating_promedio", "terminos_str"],
            text=df_clusters["pct_negativas"].map(lambda v: f"{v:.1f}%"),
            title="Porcentaje de reseñas negativas por clúster temático (k = 14)",
        )
        fig_cl.update_layout(
            xaxis_title="ID del Clúster",
            yaxis_title="% de Reseñas Negativas",
            coloraxis_showscale=False,
            height=360,
        )
        st.plotly_chart(fig_cl, use_container_width=True)

        principales = df_clusters.nlargest(2, "n_negativas")
        total_negativas = df_clusters["n_negativas"].sum()
        if total_negativas:
            ids = ", ".join(principales["cluster"].astype(str))
            porcentaje = principales["n_negativas"].sum() / total_negativas
            st.info(f"**Hallazgo exploratorio:** Los clústeres {ids} concentran el {porcentaje:.2%} "
                    "de las reseñas negativas. La segmentación orienta la revisión humana; no demuestra causalidad.")

        # Mapa PCA 2D interactivo
        if df_proyeccion is not None and not df_proyeccion.empty:
            col_opt1, col_opt2 = st.columns([1, 2])
            with col_opt1:
                modo_color = st.radio(
                    "Colorear mapa PCA 2D por:",
                    options=["Sentimiento real", "Clúster K-means"],
                    horizontal=True,
                )
            with col_opt2:
                st.caption(
                    "Muestra de 4,000 reseñas proyectadas a 2 dimensiones mediante PCA sobre los 100 componentes SVD."
                )

            if modo_color == "Sentimiento real":
                fig_pca = px.scatter(
                    df_proyeccion,
                    x="x_pca",
                    y="y_pca",
                    color="sentimiento_txt",
                    color_discrete_map={"Positiva": "#10B981", "Negativa": "#EF4444"},
                    hover_data={"cluster": True, "Rating": True, "resena": True, "x_pca": ":.3f", "y_pca": ":.3f"},
                    opacity=0.65,
                    title="Proyección PCA 2D de reseñas por sentimiento real",
                )
            else:
                df_proy_plot = df_proyeccion.assign(cluster_str=df_proyeccion["cluster"].astype(str))
                fig_pca = px.scatter(
                    df_proy_plot,
                    x="x_pca",
                    y="y_pca",
                    color="cluster_str",
                    hover_data={"sentimiento_txt": True, "Rating": True, "resena": True, "x_pca": ":.3f", "y_pca": ":.3f"},
                    opacity=0.65,
                    title="Proyección PCA 2D de reseñas por clúster K-means",
                )

            # Superponer la última reseña evaluada en el Tab 1
            ultima = st.session_state.get("ultima_proyeccion")
            if ultima is not None:
                fig_pca.add_trace(
                    go.Scatter(
                        x=[ultima["x_pca"]],
                        y=[ultima["y_pca"]],
                        mode="markers+text",
                        marker=dict(size=16, symbol="star", color="#1D4ED8", line=dict(width=2, color="#FFFFFF")),
                        text=["Tu reseña"],
                        textposition="top center",
                        name="Tu reseña actual",
                    )
                )

            fig_pca.update_traces(marker=dict(size=5), selector=dict(mode="markers"))
            fig_pca.update_layout(
                xaxis_title="Componente Principal 1 (PC1)",
                yaxis_title="Componente Principal 2 (PC2)",
                height=480,
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        st.markdown("#### 📑 Detalle de los 14 clústeres temáticos")
        st.dataframe(
            df_clusters[["cluster", "n_resenas", "n_negativas", "pct_negativas", "rating_promedio", "terminos_str"]].rename(
                columns={
                    "cluster": "Clúster",
                    "n_resenas": "Total Reseñas",
                    "n_negativas": "Negativas",
                    "pct_negativas": "% Negativas",
                    "rating_promedio": "Rating Promedio",
                    "terminos_str": "Términos Clave",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Figuras del notebook si existen
        rutas_ns = [
            ("Selección de k (Codo y Silueta)", BASE_DIR / "figures/02_seleccion_k.png"),
            ("Proyección PCA del Notebook", BASE_DIR / "figures/03_no_supervisado_pca.png"),
        ]
        existentes_ns = [(t, r) for t, r in rutas_ns if r.is_file()]
        if existentes_ns:
            with st.expander("🖼️ Ver gráficas originales del notebook (Selección de k y PCA)"):
                for titulo_ns, ruta_ns in existentes_ns:
                    st.image(str(ruta_ns), caption=titulo_ns, use_container_width=True)
    else:
        st.warning("No se encontró `models/segmentacion.joblib`.")


# ------------------------------------------------------------------------------
# TAB 5: ARQUITECTURA, EDA Y LINEAMIENTOS DE NEGOCIO
# ------------------------------------------------------------------------------
with tab_arch:
    st.subheader("Arquitectura técnica, prevención de fuga de datos y contexto de negocio")

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown(
            """
            #### 🏗️ Flujo del Pipeline de Machine Learning
            1. **Integración multi-tabla:** Separación e integración del catálogo de 1,206 productos con 23,486 reseñas originales (`validate="many_to_one"`).
            2. **Limpieza y objetivo:** Eliminación de reseñas sin texto/duplicadas y exclusión de reseñas neutras (3 estrellas), obteniendo **19,817 reseñas** (88% positivas, 12% negativas).
            3. **Prevención de *Data Leakage*:** `Positive Feedback Count` y `popularidad_producto` se excluyen estrictamente del entrenamiento.
            4. **9 Variables de entrada:** `texto_limpio` (TF-IDF unigramas y bigramas, conservando negaciones como *not*, *no*, *never*), 5 variables numéricas (`Age`, `n_palabras`, `n_caracteres`, `n_exclamaciones`, `proporcion_mayusculas`) y 3 categóricas (`Division Name`, `Department Name`, `Class Name`).
            5. **Modelado y balanceo:** `GridSearchCV` con `StratifiedKFold(n_splits=3)` optimizando `f1_macro`:
               - **Regresión Logística** (`class_weight="balanced"`, `C=10.0`)
               - **Random Forest** (`class_weight="balanced_subsample"`, `n_estimators=200`, `max_depth=40`)
               - **Red Neuronal MLP** (`ImbPipeline` + `RandomOverSampler(0.5)`, capas `(64, 32)`)
            """
        )

    with col_a2:
        st.markdown(
            """
            #### 🛡️ Consideraciones Éticas y Limitaciones Operativas
            - **Idioma y dominio:** Los modelos fueron entrenados exclusivamente con reseñas en **inglés** del sector de moda femenina; no se ha validado su desempeño en otros idiomas o categorías.
            - **Ironía y reseñas mixtas:** Las reseñas con elogios iniciales seguidos de devolución por talla o costura pueden dificultar la clasificación; el consenso es una señal complementaria para revisión humana.
            - **Supervisión humana (*Human-in-the-Loop*):** Esta aplicación está diseñada para priorizar alertas de servicio al cliente y control de calidad, no para sustituir el criterio humano en decisiones críticas.
            - **Umbral adaptable:** El deslizador lateral permite ajustar el punto de corte según el costo operativo de una falsa alarma frente a una queja no atendida.
            """
        )

    ruta_eda = BASE_DIR / "figures/01_eda.png"
    if ruta_eda.is_file():
        st.markdown("#### 📈 Análisis Exploratorio de Datos (EDA)")
        st.image(str(ruta_eda), caption="Resumen exploratorio del dataset (Notebook Entregable 1)", use_container_width=True)

    versiones = metadatos.get("versiones", {})
    if versiones:
        with st.expander("🔧 Versiones de librerías con las que se entrenaron los modelos"):
            st.json(versiones)