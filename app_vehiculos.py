
import re
import os
import cv2
import pandas as pd
import numpy as np
import streamlit as st
import easyocr # type: ignore
from pathlib import Path
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# =====================================================
# 1. CONFIGURACIÓN
# =====================================================

st.set_page_config(
    page_title="Sistema Inteligente Vehicular",
    page_icon="🚘",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELO_VEHICULOS = os.path.join(
    BASE_DIR, "models", "yolo11n.pt"
)

MODELO_PATENTES = os.path.join(
    BASE_DIR, "models", "license_plate_detector.pt"
)

ARCHIVO_DATOS = os.path.join(
    BASE_DIR, "data", "vehiculos.csv"
)

st.title("🚘 Sistema Inteligente de Control Vehicular")
st.markdown("""
**Inteligencia Artificial aplicada a seguridad vial**

Detección de vehículos, reconocimiento de patentes y
verificación de registros de TAG impago y vehículos robados.
""")

# =====================================================
# 2. CARGA DE MODELOS
# =====================================================

# Rutas absolutas basadas en la ubicación del archivo
BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"

MODELO_VEHICULOS = MODELS_DIR / "yolo11n.pt"

MODELO_PATENTES = MODELS_DIR / "license_plate_detector.pt"


@st.cache_resource
def cargar_modelos():

    # Crear carpeta si no existe
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------
    # 1. MODELO DE DETECCIÓN VEHICULAR
    # -----------------------------------------

    if MODELO_VEHICULOS.exists():

        st.success("Modelo YOLO11 encontrado.")

        modelo_vehiculos = YOLO(
            str(MODELO_VEHICULOS)
        )

    else:

        st.warning(
            "No se encontró yolo11n.pt. "
            "Descargando modelo YOLO11 nano..."
        )

        # Ultralytics descarga automáticamente
        # los pesos oficiales si no están disponibles.
        modelo_vehiculos = YOLO("yolo11n.pt")

    # -----------------------------------------
    # 2. MODELO DE DETECCIÓN DE PATENTES
    # -----------------------------------------

    if not MODELO_PATENTES.exists():

        raise FileNotFoundError(
            f"No se encuentra el detector de patentes: "
            f"{MODELO_PATENTES}\n"
            "Debes instalar un modelo YOLO especializado "
            "en detección de matrículas."
        )

    modelo_patentes = YOLO(
        str(MODELO_PATENTES)
    )

    # -----------------------------------------
    # 3. RECONOCIMIENTO OCR
    # -----------------------------------------

    lector = easyocr.Reader(
        ["en"],
        gpu=False
    )

    return modelo_vehiculos, modelo_patentes, lector

# =====================================================
# 3. BASE DE DATOS DE DEMOSTRACIÓN
# =====================================================

def inicializar_datos():

    os.makedirs(
        os.path.dirname(ARCHIVO_DATOS),
        exist_ok=True
    )

    if not os.path.exists(ARCHIVO_DATOS):

        datos = pd.DataFrame([
            {
                "patente": "ABCD12",
                "estado_tag": "IMPAGO",
                "denunciado_robo": "NO",
                "fuente": "DEMO",
                "observacion": "Registro ficticio de prueba"
            },
            {
                "patente": "AB1234",
                "estado_tag": "PAGADO",
                "denunciado_robo": "SI",
                "fuente": "DEMO",
                "observacion": "Registro ficticio de prueba"
            },
            {
                "patente": "CD5678",
                "estado_tag": "PAGADO",
                "denunciado_robo": "NO",
                "fuente": "DEMO",
                "observacion": "Registro ficticio de prueba"
            }
        ])

        datos.to_csv(
            ARCHIVO_DATOS,
            index=False,
            encoding="utf-8-sig"
        )


def cargar_base_datos():

    inicializar_datos()

    datos = pd.read_csv(
        ARCHIVO_DATOS,
        dtype=str
    ).fillna("")

    columnas = [
        "patente",
        "estado_tag",
        "denunciado_robo",
        "fuente",
        "observacion"
    ]

    for columna in columnas:
        if columna not in datos.columns:
            datos[columna] = ""

    datos["patente"] = datos["patente"].apply(
        normalizar_patente
    )

    return datos


# =====================================================
# 4. NORMALIZACIÓN DE PATENTES
# =====================================================

def normalizar_patente(patente):

    if pd.isna(patente):
        return ""

    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(patente).upper()
    )


# =====================================================
# 5. DETECCIÓN DE VEHÍCULOS
# =====================================================

def detectar_vehiculos(frame, modelo):

    resultados = modelo(
        frame,
        conf=0.40,
        verbose=False
    )

    nombres = modelo.names

    clases_vehiculos = {
        "car",
        "motorcycle",
        "bus",
        "truck"
    }

    vehiculos = []

    for box in resultados[0].boxes:

        clase_id = int(box.cls[0])
        nombre = nombres[clase_id]

        if nombre not in clases_vehiculos:
            continue

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        vehiculos.append({
            "tipo": nombre,
            "confianza": float(box.conf[0]),
            "coordenadas": (x1, y1, x2, y2)
        })

    return vehiculos, resultados[0].plot()


# =====================================================
# 6. DETECCIÓN DE PATENTES
# =====================================================

def detectar_patentes(frame, modelo, lector):

    resultados = modelo(
        frame,
        conf=0.35,
        verbose=False
    )

    patentes = []

    alto, ancho = frame.shape[:2]

    for box in resultados[0].boxes:

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        # Evitar coordenadas fuera de la imagen
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(ancho, x2)
        y2 = min(alto, y2)

        recorte = frame[y1:y2, x1:x2]

        if recorte.size == 0:
            continue

        # OCR: reconocimiento de caracteres
        recorte_rgb = cv2.cvtColor(
            recorte,
            cv2.COLOR_BGR2RGB
        )

        lecturas = lector.readtext(
            recorte_rgb,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            detail=1
        )

        for lectura in lecturas:

            texto = normalizar_patente(
                lectura[1]
            )

            # Filtro básico: patentes de 5 o 6 caracteres
            if len(texto) not in (5, 6):
                continue

            patentes.append({
                "patente": texto,
                "confianza_ocr": float(lectura[2]),
                "confianza_deteccion": float(box.conf[0]),
                "coordenadas": (x1, y1, x2, y2)
            })

    # Evitar duplicados
    unicas = {}

    for patente in patentes:

        clave = patente["patente"]

        if (
            clave not in unicas
            or patente["confianza_ocr"]
            > unicas[clave]["confianza_ocr"]
        ):
            unicas[clave] = patente

    return list(unicas.values())


# =====================================================
# 7. VERIFICACIÓN DE REGISTROS
# =====================================================

def verificar_vehiculo(patente, base_datos):

    patente = normalizar_patente(patente)

    registros = base_datos[
        base_datos["patente"] == patente
    ]

    if registros.empty:

        return {
            "encontrado": False,
            "estado_tag": "DESCONOCIDO",
            "denunciado_robo": "DESCONOCIDO",
            "fuente": "",
            "observacion": "Sin coincidencia en la base consultada"
        }

    registro = registros.iloc[0]

    return {
        "encontrado": True,
        "estado_tag": registro["estado_tag"].upper(),
        "denunciado_robo": registro["denunciado_robo"].upper(),
        "fuente": registro["fuente"],
        "observacion": registro["observacion"]
    }


# =====================================================
# 8. CLASIFICACIÓN DE ALERTAS
# =====================================================

def clasificar_alerta(registro):

    alertas = []

    if registro["denunciado_robo"] == "SI":
        alertas.append("🚨 VEHÍCULO REPORTADO COMO ROBADO")

    if registro["estado_tag"] == "IMPAGO":
        alertas.append("⚠️ POSIBLE TAG IMPAGO")

    if not registro["encontrado"]:
        alertas.append("ℹ️ VEHÍCULO SIN REGISTRO")

    if not alertas:
        alertas.append("✅ SIN ALERTAS EN LA BASE CONSULTADA")

    return alertas


# =====================================================
# 9. INTERFAZ PRINCIPAL
# =====================================================

st.sidebar.header("Configuración")

modo = st.sidebar.radio(
    "Fuente de imagen",
    [
        "Cámara web",
        "Subir fotografía"
    ]
)

confianza = st.sidebar.slider(
    "Confianza mínima OCR",
    0.0,
    1.0,
    0.50,
    0.05
)

st.sidebar.info(
    "La base de datos utilizada es demostrativa. "
    "No está conectada a registros oficiales."
)

base_datos = cargar_base_datos()

imagen = None

if modo == "Cámara web":

    imagen = st.camera_input(
        "Capturar vehículo y patente"
    )

else:

    imagen = st.file_uploader(
        "Seleccionar fotografía",
        type=["jpg", "jpeg", "png"]
    )


# =====================================================
# 10. PROCESAMIENTO
# =====================================================

if imagen is not None:

    try:

        with st.spinner("Cargando modelos de inteligencia artificial..."):

            modelo_vehiculos, modelo_patentes, lector = (
                cargar_modelos()
            )

        bytes_imagen = np.frombuffer(
            imagen.getvalue(),
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            bytes_imagen,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            st.error("No fue posible leer la imagen.")
            st.stop()

        with st.spinner("Analizando vehículos y patentes..."):

            vehiculos, frame_anotado = detectar_vehiculos(
                frame,
                modelo_vehiculos
            )

            patentes = detectar_patentes(
                frame,
                modelo_patentes,
                lector
            )

        # Mostrar imagen
        st.subheader("Resultado de visión artificial")

        frame_rgb = cv2.cvtColor(
            frame_anotado,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            frame_rgb,
            caption="Vehículos detectados por YOLO11",
            use_container_width=True
        )

        # Métricas
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Vehículos detectados",
            len(vehiculos)
        )

        col2.metric(
            "Patentes reconocidas",
            len(patentes)
        )

        col3.metric(
            "Registros consultados",
            len(base_datos)
        )

        # Resultados
        st.subheader("Análisis de seguridad vehicular")

        if not patentes:

            st.warning(
                "No se reconocieron patentes. "
                "Intenta utilizar una fotografía más nítida, "
                "con buena iluminación y la placa visible."
            )

        for item in patentes:

            patente = item["patente"]

            registro = verificar_vehiculo(
                patente,
                base_datos
            )

            alertas = clasificar_alerta(registro)

            st.divider()

            st.markdown(
                f"### 🚘 Patente: `{patente}`"
            )

            st.write(
                f"Confianza OCR: "
                f"{item['confianza_ocr']:.2%}"
            )

            if item["confianza_ocr"] < confianza:

                st.warning(
                    "Lectura de baja confianza. "
                    "Se requiere verificación manual."
                )

                continue

            st.write(
                f"Estado TAG: {registro['estado_tag']}"
            )

            st.write(
                f"Estado de robo: "
                f"{registro['denunciado_robo']}"
            )

            for alerta in alertas:
                st.warning(alerta)

            st.caption(
                f"Fuente: {registro['fuente'] or 'Sin registro'}"
            )

            st.caption(
                registro["observacion"]
            )

        st.divider()

        st.caption(
            "Sistema experimental de apoyo a la seguridad. "
            "Las coincidencias deben verificarse mediante "
            "fuentes oficiales y revisión humana."
        )

    except Exception as error:

        st.error(
            f"Error durante el procesamiento: {error}"
        )

        st.exception(error)


# =====================================================
# 11. ADMINISTRACIÓN DE REGISTROS DEMO
# =====================================================

with st.expander("Administrar registros de demostración"):

    st.dataframe(
        base_datos,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Estos datos son ficticios y sirven exclusivamente "
        "para probar el funcionamiento de la aplicación."
    )
