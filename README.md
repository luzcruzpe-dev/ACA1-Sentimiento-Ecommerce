# ACA 1 — Entregable 2: aplicación de sentimiento e-commerce

La aplicación utiliza los archivos exportados desde Colab. No requiere volver a entrenar los modelos. Conserva utils_texto.py, los modelos, los CSV, metadatos y figuras originales. El código de Andrés se ajustó para corregir la gráfica de probabilidades, usar las versiones numéricas de los metadatos, comprobar archivos faltantes y mostrar resultados calculados desde los artefactos.

## Validación en Colab (sin instalar Python en Windows)

1. Abre un notebook nuevo de Google Colab y sube el ZIP al panel Archivos (carpeta).
2. Ejecuta en una celda:

    !unzip -q "/content/ACA1_Streamlit_Lista.zip" -d /content/aca1_streamlit
    %cd /content/aca1_streamlit
    import sys
    print(sys.version)
    %pip install -r requirements.txt

3. Si Colab solicita reiniciar, reinicia solamente esa sesión nueva. Ejecuta:

    %cd /content/aca1_streamlit
    !python validar_app.py

La prueba verifica versiones de seis paquetes, predicciones, coherencia de CSV y metadatos, segmentación y carga inicial de Streamlit. No entrena ningún modelo. El entorno original reportado por Colab era Python 3.13.18; si falta una versión exacta de una dependencia, revisar el error antes de sustituirla.

## Despliegue posterior

Sube el contenido descomprimido (no el ZIP) a un repositorio GitHub, conservando la raíz app.py, inference.py, utils_texto.py, requirements.txt, models/, data/ y figures/. El archivo MLP supera 25 MiB: utiliza GitHub Desktop o Git en lugar de cargarlo desde el navegador. Ninguno supera 100 MiB. No publiques claves ni información privada. Revisa los datos y las condiciones de uso del dataset antes de hacer público el repositorio.

En Streamlit Community Cloud conecta el repositorio, elige app.py y, si está disponible, Python 3.13 para reproducir el entorno original. Espera el despliegue y prueba las cinco pestañas, ejemplos positivos y negativos, reajuste de umbral, CSV y descarga de resultados. Copia la URL solo después de verificar el funcionamiento.

## Estado

Se verificó la integridad del ZIP, la sintaxis de Python y la conservación de los artefactos; la ejecución con las versiones originales y el despliegue permanecen pendientes de prueba. Las métricas pertenecen al entrenamiento exportado, no a una nueva evaluación.
