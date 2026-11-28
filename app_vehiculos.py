
import itertools
import re
from pathlib import Path

import cv2
import easyocr  # type: ignore
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# =====================================================
# 1. CONFIGURACIÓN
# =====================================================

st.set_page_config(
    page_title="Sistema Inteligente Vehicular",
    page_icon="🚘",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODELO_VEHICULOS = MODELS_DIR / "yolo11n.pt"
MODELO_PATENTES = MODELS_DIR / "license_plate_detector.pt"
ARCHIVO_DATOS = BASE_DIR / "data" / "vehiculos.csv"

CLASES_VEHICULO = {"car", "motorcycle", "bus", "truck", "train"}

# EasyOCR solo descarga los modelos del alfabeto que se elige.
IDIOMAS_OCR = {
    "Latino (por defecto)": ("en",),
    "Latino + español": ("en", "es"),
    "Cirílico (Rusia, Ucrania, etc.)": ("en", "ru"),
    "Asiático (chino, japonés, coreano)": ("en", "ch_sim", "ja", "ko"),
    "Árabe": ("en", "ar"),
}

# Se prueban en orden: los formatos específicos antes que los genéricos.
FORMATOS_PLACA = [
    (
        "Chile (clásica)",
        re.compile(
            r"^(?:[A-Z]{2}\d{4}|\d{4}[A-Z]{2}|[A-Z]{4}\d{2})$"
        ),
    ),
    (
        "Chile (nueva)",
        re.compile(r"^[A-Z]{2}\d{2,3}[A-Z]{2}$"),
    ),
    (
        "Mercosur / Brasil",
        re.compile(
            r"^(?:[A-Z]{3}\d[A-Z]\d{2}|\d[A-Z]{3}\d{3}"
            r"|[A-Z]{2,4}\d{2,4}[A-Z]?\d?)$"
        ),
    ),
    (
        "Unión Europea",
        re.compile(r"^[A-Z]{1,3}\d{3,4}[A-Z]{0,2}$"),
    ),
    (
        "Reino Unido",
        re.compile(r"^[A-Z]{2}\d{2}[A-Z]{3}$"),
    ),
    (
        "Norteamérica",
        re.compile(r"^[A-Z0-9]{2,8}$"),
    ),
    (
        "Internacional",
        re.compile(r"^(?=.{2,12}$)(?=\D*\d)[^\W_]+$", re.UNICODE),
    ),
]

PREFIJOS_PAIS = {
    "ARG", "AUS", "BRA", "CAN", "CH", "CHL", "CHN", "CL", "COL",
    "DEU", "ESP", "FRA", "GBR", "ITA", "JPN", "KOR", "MEX", "NZL",
    "PER", "PRY", "RUS", "URY", "USA", "ZAF",
}

# Confus habituales del OCR en placas. Se generan variantes acotadas.
REEMPLAZOS_OCR = {
    "O": "0", "0": "O", "I": "1", "1": "I", "L": "1",
    "S": "5", "5": "S", "B": "8", "8": "B", "Z": "2",
    "2": "Z", "G": "6", "6": "G",
}

st.title("🚘 Sistema Inteligente de Control Vehicular")
st.markdown("""
**Inteligencia Artificial aplicada a seguridad vial**

Detección de vehículos, lectura de patentes chilenas e internacionales
(foto o cámara del móvil) y verificación de registros de TAG impago
y vehículos robados.
""")

# =====================================================
# 2. CARGA DE MODELOS
# =====================================================


@st.cache_resource(show_spinner=False)
def cargar_modelos():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if MODELO_VEHICULOS.exists():
        modelo_vehiculos = YOLO(str(MODELO_VEHICULOS))
    else:
        # Ultralytics descarga los pesos oficiales si no están disponibles.
        modelo_vehiculos = YOLO("yolo11n.pt")

    modelo_patentes = (
        YOLO(str(MODELO_PATENTES)) if MODELO_PATENTES.exists() else None
    )

    return modelo_vehiculos, modelo_patentes


@st.cache_resource(show_spinner=False)
def cargar_lector(idiomas: tuple[str, ...]):
    return easyocr.Reader(list(idiomas), gpu=False)


# =====================================================
# 3. NORMALIZACIÓN Y FORMATOS INTERNACIONALES
# =====================================================


def normalizar_patente(patente):
    """Clave de comparación para la base de datos de demostración."""
    if pd.isna(patente):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(patente).upper())


def limpiar_texto(texto):
    """Conserva letras y números de cualquier alfabeto."""
    return "".join(ch for ch in str(texto).upper() if ch.isalnum())


def variantes_ocr(texto, max_cambios=3):
    """Genera variantes corregidas de caracteres confundidos por el OCR."""
    posiciones = [
        i for i, caracter in enumerate(texto) if caracter in REEMPLAZOS_OCR
    ][:8]

    variantes = {texto}

    for cantidad in range(1, min(max_cambios, len(posiciones)) + 1):
        for indices in itertools.combinations(posiciones, cantidad):
            opciones = [
                [texto[i], REEMPLAZOS_OCR[texto[i]]] for i in indices
            ]
            for reemplazos in itertools.product(*opciones):
                caracteres = list(texto)
                for i, valor in zip(indices, reemplazos):
                    caracteres[i] = valor
                variantes.add("".join(caracteres))

    return variantes


def quitar_prefijo(texto):
    """Separa códigos de país escritos antes de la patente."""
    for prefijo in PREFIJOS_PAIS:
        if texto.startswith(prefijo) and len(texto) - len(prefijo) >= 4:
            return texto[len(prefijo):], prefijo
    return texto, ""


def es_patente_valida(texto):
    return (
        3 <= len(texto) <= 12
        and any(caracter.isdigit() for caracter in texto)
        and any(caracter.isalpha() for caracter in texto)
    )


def clasificar_formato(texto):
    for nombre, patron in FORMATOS_PLACA:
        if patron.fullmatch(texto):
            return nombre
    return "Internacional"


def mejor_lectura(texto_ocr):
    """Devuelve (patente, formato, prefijo) o None si no parece una placa."""
    texto, prefijo = quitar_prefijo(limpiar_texto(texto_ocr))
    nombres = [nombre for nombre, _ in FORMATOS_PLACA]
    especificos = set(nombres[:5])

    formato_original = clasificar_formato(texto)
    if es_patente_valida(texto) and formato_original in especificos:
        return texto, formato_original, prefijo

    # Sin al menos un dígito, cualquier "corrección" sería una invención.
    if not any(caracter.isdigit() for caracter in texto):
        return None

    mejor = None
    for variante in variantes_ocr(texto):
        if not es_patente_valida(variante):
            continue

        formato = clasificar_formato(variante)
        especificidad = (
            nombres.index(formato) if formato in nombres else len(nombres)
        )
        distancia = sum(a != b for a, b in zip(variante, texto))
        candidato = (
            0 if formato in especificos else 1,
            distancia,
            especificidad,
            -sum(caracter.isdigit() for caracter in variante),
            variante,
            formato,
        )

        if mejor is None or candidato[:4] < mejor[:4]:
            mejor = candidato

    if mejor is None:
        return None

    return mejor[4], mejor[5], prefijo


# =====================================================
# 4. BASE DE DATOS DE DEMOSTRACIÓN
# =====================================================


def inicializar_datos():
    ARCHIVO_DATOS.parent.mkdir(parents=True, exist_ok=True)

    if not ARCHIVO_DATOS.exists():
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

    datos = pd.read_csv(ARCHIVO_DATOS, dtype=str).fillna("")

    columnas = [
        "patente", "estado_tag", "denunciado_robo", "fuente", "observacion"
    ]
    for columna in columnas:
        if columna not in datos.columns:
            datos[columna] = ""

    datos["patente"] = datos["patente"].apply(normalizar_patente)
    return datos


# =====================================================
# 5. DETECCIÓN DE VEHÍCULOS Y CAJAS DE PATENTE
# =====================================================


def detectar_vehiculos(frame, modelo):
    resultados = modelo(frame, conf=0.35, verbose=False)
    nombres = modelo.names
    vehiculos = []

    for box in resultados[0].boxes:
        clase_id = int(box.cls[0])
        nombre = nombres[clase_id]

        if nombre not in CLASES_VEHICULO:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        vehiculos.append({
            "tipo": nombre,
            "confianza": float(box.conf[0]),
            "coordenadas": (x1, y1, x2, y2)
        })

    return vehiculos


def detectar_cajas_patentes(frame, modelo):
    if modelo is None:
        return []

    resultados = modelo(frame, conf=0.30, verbose=False)
    alto, ancho = frame.shape[:2]
    cajas = []

    for box in resultados[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(ancho, x2), min(alto, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        cajas.append({
            "coordenadas": (x1, y1, x2, y2),
            "confianza_deteccion": float(box.conf[0])
        })

    return cajas


def vehiculo_de_caja(caja, vehiculos):
    """Índice del vehículo que contiene la caja, o None."""
    x1, y1, x2, y2 = caja
    area = max(1, (x2 - x1) * (y2 - y1))
    mejor_indice = None
    mejor_fraccion = 0.35

    for indice, vehiculo in enumerate(vehiculos):
        vx1, vy1, vx2, vy2 = vehiculo["coordenadas"]
        margen = 8
        inter_x = max(
            0,
            min(x2, vx2 + margen) - max(x1, vx1 - margen)
        )
        inter_y = max(
            0,
            min(y2, vy2 + margen) - max(y1, vy1 - margen)
        )
        fraccion = (inter_x * inter_y) / area

        if fraccion > mejor_fraccion:
            mejor_indice = indice
            mejor_fraccion = fraccion

    return mejor_indice


def recortes_del_vehiculo(caja):
    """Zonas donde suele estar la placa cuando el detector falla."""
    x1, y1, x2, y2 = caja
    ancho, alto = x2 - x1, y2 - y1

    return [
        (
            int(x1 + 0.08 * ancho), int(y1 + 0.45 * alto),
            int(x2 - 0.08 * ancho), y2
        ),
        (
            int(x1 + 0.20 * ancho), int(y1 + 0.55 * alto),
            int(x2 - 0.20 * ancho), y2
        ),
        (x1, y1, x2, y2),
    ]


# =====================================================
# 6. OCR MULTILINGÜE
# =====================================================


def preparar_recorte(recorte):
    if recorte is None or recorte.size == 0:
        return None

    ancho = recorte.shape[1]
    factor = min(4.0, max(1.0, 320 / max(ancho, 1)))

    if factor > 1:
        recorte = cv2.resize(
            recorte, None, fx=factor, fy=factor,
            interpolation=cv2.INTER_CUBIC
        )

    recorte = cv2.convertScaleAbs(recorte, alpha=1.3, beta=0)
    return cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)


def leer_patente(recorte, lector, usar_allowlist, confianza_minima):
    rgb = preparar_recorte(recorte)
    if rgb is None:
        return None

    opciones = {"detail": 1, "paragraph": False}
    if usar_allowlist:
        opciones["allowlist"] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    try:
        lecturas = lector.readtext(rgb, **opciones)
    except Exception:
        return None

    mejor = None

    for lectura in lecturas:
        confianza = float(lectura[2])
        if confianza < confianza_minima:
            continue

        resultado = mejor_lectura(lectura[1])
        if resultado is None:
            continue

        patente, formato, prefijo = resultado
        if mejor is None or confianza > mejor["confianza_ocr"]:
            mejor = {
                "patente": patente,
                "formato": formato,
                "prefijo": prefijo,
                "confianza_ocr": confianza
            }

    return mejor


def analizar_imagen(
    frame, modelo_vehiculos, modelo_patentes, lector,
    usar_allowlist, confianza, busqueda_intensiva
):
    vehiculos = detectar_vehiculos(frame, modelo_vehiculos)
    cajas = detectar_cajas_patentes(frame, modelo_patentes)
    patentes = []

    for caja in cajas:
        x1, y1, x2, y2 = caja["coordenadas"]
        lectura = leer_patente(
            frame[y1:y2, x1:x2], lector, usar_allowlist, confianza
        )
        if lectura is None:
            continue

        lectura["coordenadas"] = caja["coordenadas"]
        lectura["vehiculo"] = vehiculo_de_caja(
            caja["coordenadas"], vehiculos
        )
        lectura["origen"] = "detector"
        patentes.append(lectura)

    if busqueda_intensiva:
        for indice, vehiculo in enumerate(vehiculos):
            if any(item["vehiculo"] == indice for item in patentes):
                continue

            for caja in recortes_del_vehiculo(vehiculo["coordenadas"]):
                x1, y1, x2, y2 = caja
                lectura = leer_patente(
                    frame[y1:y2, x1:x2], lector, usar_allowlist, confianza
                )
                if lectura is None:
                    continue

                lectura["coordenadas"] = caja
                lectura["vehiculo"] = indice
                lectura["origen"] = "vehículo"
                patentes.append(lectura)
                break

    # Una sola lectura por vehículo (o por imagen si no hay vehículo).
    unicas = {}
    for item in patentes:
        clave = (item["vehiculo"], item["patente"])
        if (
            clave not in unicas
            or item["confianza_ocr"] > unicas[clave]["confianza_ocr"]
        ):
            unicas[clave] = item

    return vehiculos, list(unicas.values())


def dibujar_anotaciones(frame, vehiculos, patentes):
    imagen = frame.copy()

    for vehiculo in vehiculos:
        x1, y1, x2, y2 = vehiculo["coordenadas"]
        cv2.rectangle(imagen, (x1, y1), (x2, y2), (255, 140, 0), 2)
        cv2.putText(
            imagen, vehiculo["tipo"].upper(), (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 140, 0), 2
        )

    for item in patentes:
        x1, y1, x2, y2 = item["coordenadas"]
        cv2.rectangle(imagen, (x1, y1), (x2, y2), (0, 220, 90), 2)
        etiqueta = (
            item["patente"].encode("ascii", "ignore").decode() or "PLATE"
        )
        cv2.putText(
            imagen, etiqueta[:12], (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 90), 2
        )

    return imagen


# =====================================================
# 7. VERIFICACIÓN Y ALERTAS
# =====================================================


def verificar_vehiculo(patente, base_datos):
    patente = normalizar_patente(patente)
    registros = base_datos[base_datos["patente"] == patente]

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
# 8. INTERFAZ PRINCIPAL
# =====================================================

st.sidebar.header("Configuración")

modo = st.sidebar.radio(
    "Fuente de imagen",
    ["Cámara web o móvil", "Subir fotografía"]
)

opcion_idioma = st.sidebar.selectbox(
    "Alfabeto de la patente",
    list(IDIOMAS_OCR),
    help=(
        "Los idiomas adicionales descargan sus modelos de OCR la primera vez. "
        "El alfabeto latino cubre Chile, América, Europa y Oceanía."
    )
)
idiomas = IDIOMAS_OCR[opcion_idioma]
usar_allowlist = all(
    idioma in {"en", "es", "fr", "de", "pt", "it"} for idioma in idiomas
)

confianza = st.sidebar.slider(
    "Confianza mínima OCR", 0.0, 1.0, 0.50, 0.05
)

busqueda_intensiva = st.sidebar.toggle(
    "Búsqueda intensiva de patentes",
    value=True,
    help=(
        "Si el detector no encuentra la placa, busca OCR dentro de cada "
        "vehículo. Es más lento pero reconoce más países."
    )
)

st.sidebar.info(
    "La base de datos de TAG y robo es demostrativa y solo contiene "
    "patentes chilenas. Las patentes extranjeras se leen, pero no tienen "
    "registro oficial en esta base."
)

base_datos = cargar_base_datos()

imagen = None

if modo == "Cámara web o móvil":
    imagen = st.camera_input("Capturar vehículo y patente")
else:
    imagen = st.file_uploader(
        "Seleccionar fotografía", type=["jpg", "jpeg", "png"]
    )

# =====================================================
# 9. PROCESAMIENTO
# =====================================================

resultado_slot = st.container()

if imagen is not None:
    try:
        with st.spinner("Cargando modelos de inteligencia artificial..."):
            modelo_vehiculos, modelo_patentes = cargar_modelos()
            lector = cargar_lector(idiomas)

        bytes_imagen = np.frombuffer(imagen.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(bytes_imagen, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("No fue posible leer la imagen.")
            st.stop()

        if modelo_patentes is None:
            st.info(
                "No se encontró el detector de patentes. Se usa la búsqueda "
                "intensiva dentro de cada vehículo."
            )

        with st.spinner("Analizando vehículos y patentes..."):
            vehiculos, patentes = analizar_imagen(
                frame, modelo_vehiculos, modelo_patentes, lector,
                usar_allowlist, confianza, busqueda_intensiva
            )

        with resultado_slot:
            st.subheader("Resultado de visión artificial")

            frame_rgb = cv2.cvtColor(
                dibujar_anotaciones(frame, vehiculos, patentes),
                cv2.COLOR_BGR2RGB
            )

            st.image(
                frame_rgb,
                caption="Vehículos y patentes detectados",
                alt="Imagen con los vehículos y las patentes reconocidas",
                width="stretch"
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Vehículos detectados", len(vehiculos))
            col2.metric("Patentes reconocidas", len(patentes))
            col3.metric("Registros consultados", len(base_datos))

            st.subheader("Análisis de seguridad vehicular")

            if not vehiculos and not patentes:
                st.warning(
                    "No se detectaron vehículos. Prueba con una foto más "
                    "cercana, con buena iluminación y el vehículo centrado."
                )

            for indice, vehiculo in enumerate(vehiculos):
                lecturas = [
                    item for item in patentes if item["vehiculo"] == indice
                ]

                with st.container(border=True):
                    st.markdown(
                        f"### 🚘 Vehículo {indice + 1}: "
                        f"`{vehiculo['tipo']}`"
                    )

                    if not lecturas:
                        st.info(
                            "Patente no leída. Acércate a la placa, evita "
                            "reflejos y comprueba el alfabeto seleccionado."
                        )
                        continue

                    for item in lecturas:
                        st.markdown(
                            f"**Patente:** `{item['patente']}`"
                        )
                        st.write(f"Formato: {item['formato']}")
                        st.write(
                            f"Confianza OCR: "
                            f"{item['confianza_ocr']:.2%}"
                        )

                        if item["prefijo"]:
                            st.caption(
                                f"Código de país detectado: "
                                f"{item['prefijo']}"
                            )

                        registro = verificar_vehiculo(
                            item["patente"], base_datos
                        )
                        alertas = clasificar_alerta(registro)

                        for alerta in alertas:
                            st.warning(alerta)

                        st.caption(
                            f"Fuente: {registro['fuente'] or 'Sin registro'}"
                        )
                        st.caption(registro["observacion"])

            sin_vehiculo = [
                item for item in patentes if item["vehiculo"] is None
            ]
            for item in sin_vehiculo:
                with st.container(border=True):
                    st.markdown(
                        f"### 🚘 Patente sin vehículo asociado: "
                        f"`{item['patente']}`"
                    )
                    st.write(f"Formato: {item['formato']}")
                    st.write(
                        f"Confianza OCR: {item['confianza_ocr']:.2%}"
                    )

            st.divider()
            st.caption(
                "Sistema experimental de apoyo a la seguridad. El OCR puede "
                "confundir 0/O, 1/I o 8/B. Toda coincidencia debe "
                "verificarse con fuentes oficiales y revisión humana."
            )

    except Exception as error:
        st.error(f"Error durante el procesamiento: {error}")
        st.exception(error)

# =====================================================
# 10. ADMINISTRACIÓN DE REGISTROS DEMO
# =====================================================

with st.expander("Administrar registros de demostración"):
    st.dataframe(base_datos, width="stretch", hide_index=True)
    st.warning(
        "Estos datos son ficticios y sirven exclusivamente para probar "
        "el funcionamiento de la aplicación."
    )
