
import base64
import itertools
import json
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from vehicular_db import (
    CAMPOS_DETALLE,
    ESTADOS,
    RUTA_DB,
    consultar_vehiculo,
    contar_registros,
    contar_registros_filtrados,
    eliminar_registros,
    exportar_csv,
    guardar_ediciones,
    importar_registros,
    listar_importaciones,
    listar_registros_filtrados,
    normalizar_patente,
    resumen_estados,
)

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

CLASES_VEHICULO = {"car", "motorcycle", "bus", "truck", "train"}

# RapidOCR trae sus modelos dentro del paquete: no hay descargas en runtime.
IDIOMAS_OCR = {"Latino (integrado)": ("en",)}


# La tabla completa tiene cientos de miles de filas: cargarla en cada rerun
# (y peor aún, convertirla en CSV en cada rerun) agotaba la memoria del plan
# gratuito de Streamlit Cloud. Solo se consultan páginas cortas y agregados.
def _marcador_db():
    try:
        estado = RUTA_DB.stat()
        return (estado.st_mtime_ns, estado.st_size)
    except FileNotFoundError:
        return (0, 0)


@st.cache_data(show_spinner=False)
def _resumen_cached(marker):
    return resumen_estados()


@st.cache_data(show_spinner=False)
def _total_filtrado_cached(marker, patente, estado, fuente):
    return contar_registros_filtrados(patente, estado, fuente)


@st.cache_data(show_spinner=False)
def _filtrados_cached(marker, patente, estado, fuente, limite, desplazamiento):
    return listar_registros_filtrados(
        patente, estado, fuente, limite, desplazamiento
    )


def _preparar_descarga_completa():
    """Genera el CSV completo bajo demanda, sin retenerlo en memoria."""
    handle_anterior = st.session_state.pop("csv_completo_handle", None)
    if handle_anterior is not None:
        try:
            handle_anterior.close()
        except OSError:
            pass
    ruta_anterior = st.session_state.pop("csv_completo_path", None)
    if ruta_anterior:
        try:
            Path(ruta_anterior).unlink(missing_ok=True)
        except OSError:
            pass

    temporal = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8-sig", newline=""
    )
    ruta = Path(temporal.name)
    temporal.close()
    exportar_csv(ruta)
    st.session_state["csv_completo_path"] = str(ruta)
    st.session_state["csv_completo_handle"] = open(ruta, "rb")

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
(foto o cámara del móvil) y clasificación orientativa contra una base local
SQLite editable con datos abiertos oficiales reales de Chile.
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


class LectorOCR:
    """Adaptador de RapidOCR con la interfaz que usa la app.

    Los modelos ONNX vienen incluidos en el paquete instalado, así que la
    lectura funciona sin descargas, sin claves y sin depender de un servicio
    externo: es gratuita y reproducible mientras exista el repositorio.
    """

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR  # import local y explícito

        self._motor = RapidOCR()

    def readtext(self, imagen, **opciones):
        # RapidOCR espera BGR (cv2); el preproceso de la app entrega RGB.
        entrada = (
            cv2.cvtColor(imagen, cv2.COLOR_RGB2BGR)
            if imagen.ndim == 3 and imagen.shape[2] == 3
            else imagen
        )
        try:
            resultados, _ = self._motor(entrada)
        except Exception:
            return []

        if not resultados:
            return []

        # Mismo formato que devolvía EasyOCR: (caja, texto, confianza).
        return [
            (caja, str(texto), float(confianza))
            for caja, texto, confianza in resultados
        ]


@st.cache_resource(show_spinner=False)
def cargar_lector(idiomas: tuple[str, ...] = ("en",)):
    return LectorOCR()


# -----------------------------------------------------
# Componente CCv2: video en vivo + capturas periódicas
# -----------------------------------------------------

HTML_CAMARA_LIVE = """
<div class="lv-root">
  <div class="lv-title">Cámara en vivo · OCR continuo</div>
  <video id="lv-video" autoplay playsinline muted></video>
  <canvas id="lv-canvas" width="640" height="480" hidden></canvas>
  <div class="lv-buttons">
    <button id="lv-start" type="button">▶ Iniciar cámara</button>
    <button id="lv-stop" type="button" disabled>■ Detener</button>
    <button id="lv-now" type="button" disabled>📸 Leer ahora</button>
  </div>
  <div id="lv-status" class="lv-status">Cámara detenida. Pulsa «Iniciar cámara».</div>
  <div class="lv-grid">
    <div><span>Última patente</span><strong id="lv-plate">—</strong></div>
    <div><span>Confianza OCR</span><strong id="lv-conf">—</strong></div>
    <div><span>Clasificación</span><strong id="lv-class">—</strong></div>
    <div><span>Cuadros analizados</span><strong id="lv-count">0</strong></div>
  </div>
</div>
"""

CSS_CAMARA_LIVE = """
.lv-root { font-family: var(--st-font-family, sans-serif); color: var(--st-text-color, inherit); }
.lv-title { font-weight: 700; margin-bottom: .5rem; }
#lv-video { width: 100%; max-height: 420px; background: #000; border-radius: .6rem; object-fit: contain; }
.lv-buttons { display: flex; gap: .5rem; flex-wrap: wrap; margin: .7rem 0; }
.lv-buttons button { border: 1px solid var(--st-primary-color, #ff4b4b); background: var(--st-primary-color, #ff4b4b); color: #fff; border-radius: .5rem; padding: .45rem .8rem; cursor: pointer; }
.lv-buttons button:disabled { opacity: .45; cursor: not-allowed; }
#lv-stop, #lv-now { background: transparent; color: var(--st-text-color, inherit); }
.lv-status { font-size: .9rem; opacity: .85; margin-bottom: .6rem; }
.lv-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem; }
.lv-grid div { background: var(--st-secondary-background-color, rgba(128, 128, 128, .12)); border-radius: .5rem; padding: .55rem; }
.lv-grid span { display: block; font-size: .78rem; opacity: .75; }
.lv-grid strong { font-size: 1rem; word-break: break-word; }
"""

JS_CAMARA_LIVE = """
const INSTANCIAS_LIVE = new WeakMap()

export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const datos = data || {}
  const video = parentElement.querySelector('#lv-video')
  const canvas = parentElement.querySelector('#lv-canvas')
  const botonStart = parentElement.querySelector('#lv-start')
  const botonStop = parentElement.querySelector('#lv-stop')
  const botonNow = parentElement.querySelector('#lv-now')
  const estado = parentElement.querySelector('#lv-status')
  const salidaPlaca = parentElement.querySelector('#lv-plate')
  const salidaConf = parentElement.querySelector('#lv-conf')
  const salidaClase = parentElement.querySelector('#lv-class')
  const salidaCount = parentElement.querySelector('#lv-count')
  if (!video || !canvas || !botonStart || !botonStop || !botonNow || !estado) return

  let local = INSTANCIAS_LIVE.get(parentElement)
  if (!local) {
    local = { stream: null, timer: null, pending: false, frameId: 0, pendingAt: 0, intervalo: 0 }
    INSTANCIAS_LIVE.set(parentElement, local)
  }

  const intervalo = Math.max(1000, Number(datos.intervalMs || 3000))
  const ack = Number(datos.ackId || 0)
  if (local.pending && (ack >= local.frameId || Date.now() - local.pendingAt > 15000)) {
    local.pending = false
    local.pendingAt = 0
  }

  salidaPlaca.textContent = datos.ultimaPatente || '—'
  salidaConf.textContent = datos.ultimaConfianza
    ? Math.round(Number(datos.ultimaConfianza) * 100) + '%'
    : '—'
  salidaClase.textContent = datos.ultimaClasificacion || '—'
  salidaCount.textContent = String(datos.cuadros || 0)

  const actualizarBotones = () => {
    const activa = !!local.stream
    botonStart.disabled = activa
    botonStop.disabled = !activa
    botonNow.disabled = !activa
  }

  const capturar = () => {
    // Si el servidor no confirmó un cuadro, liberamos el bloqueo para que
    // la lectura continua nunca se detenga por un paquete perdido.
    if (local.pending && Date.now() - local.pendingAt > Math.max(8000, intervalo * 3)) {
      local.pending = false
      local.pendingAt = 0
    }
    if (!local.stream || local.pending || video.readyState < 2) return
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    const imagen = canvas.toDataURL('image/jpeg', 0.72)
    local.frameId += 1
    local.pending = true
    local.pendingAt = Date.now()
    estado.textContent = 'Analizando cuadro ' + local.frameId + '…'
    setTriggerValue('frame', { id: local.frameId, imagen: imagen })
  }

  const iniciarTimer = () => {
    if (local.timer) clearInterval(local.timer)
    local.timer = setInterval(capturar, intervalo)
    local.intervalo = intervalo
  }

  botonStart.onclick = async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      estado.textContent = 'Este navegador no permite usar la cámara.'
      return
    }
    try {
      estado.textContent = 'Solicitando permiso de cámara…'
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false
      })
      local.stream = stream
      video.srcObject = stream
      await video.play()
      actualizarBotones()
      estado.textContent = 'Cámara activa · lectura cada ' + (intervalo / 1000) + ' s'
      iniciarTimer()
    } catch (error) {
      estado.textContent = 'No se pudo abrir la cámara: ' +
        (error && error.message ? error.message : String(error))
    }
  }

  botonStop.onclick = () => {
    if (local.timer) { clearInterval(local.timer); local.timer = null }
    if (local.stream) { local.stream.getTracks().forEach(t => t.stop()); local.stream = null }
    video.srcObject = null
    local.pending = false
    actualizarBotones()
    estado.textContent = 'Cámara detenida.'
  }

  botonNow.onclick = capturar

  actualizarBotones()
  if (local.stream && local.intervalo !== intervalo) iniciarTimer()
  if (local.stream && !local.pending) {
    estado.textContent = 'Cámara activa · lectura cada ' + (intervalo / 1000) + ' s'
  }

  return () => {
    if (local.timer) clearInterval(local.timer)
    if (local.stream) local.stream.getTracks().forEach(t => t.stop())
    local.stream = null
    local.timer = null
  }
}
"""

COMPONENTE_CAMARA_LIVE = st.components.v2.component(
    "camara_live_ocr",
    html=HTML_CAMARA_LIVE,
    css=CSS_CAMARA_LIVE,
    js=JS_CAMARA_LIVE,
)


def decodificar_cuadro(imagen_base64):
    """Convierte el data URL JPEG enviado por el navegador en un frame cv2."""
    try:
        datos = base64.b64decode(imagen_base64.split(",", 1)[-1])
        return cv2.imdecode(
            np.frombuffer(datos, dtype=np.uint8), cv2.IMREAD_COLOR
        )
    except Exception:
        return None


# =====================================================
# 3. NORMALIZACIÓN Y FORMATOS INTERNACIONALES
# =====================================================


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


FORMATOS_CHILE = {"Chile (clásica)", "Chile (nueva)"}
FORMATOS_ESPECIFICOS = {
    "Chile (clásica)",
    "Chile (nueva)",
    "Mercosur / Brasil",
    "Unión Europea",
    "Reino Unido",
}


def mejor_lectura(texto_ocr):
    """Devuelve (patente, formato, prefijo) o None si no parece una placa.

    Se corrigen confusiones típicas del OCR (O/0, I/1, etc.) incluso cuando el
    texto original encaja en un formato extranjero permisivo. Así ``AB191O``
    se convierte en ``AB1910`` y puede consultarse en la base chilena.
    """
    texto, prefijo = quitar_prefijo(limpiar_texto(texto_ocr))
    if not texto:
        return None

    # Sin al menos un dígito, cualquier "corrección" sería una invención.
    if not any(caracter.isdigit() for caracter in texto):
        return None

    mejor = None
    for variante in variantes_ocr(texto):
        if not es_patente_valida(variante):
            continue

        formato = clasificar_formato(variante)
        distancia = sum(a != b for a, b in zip(variante, texto))
        candidato = (
            0 if formato in FORMATOS_CHILE else 1,
            0 if formato in FORMATOS_ESPECIFICOS else 1,
            distancia,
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
# 4. DETECCIÓN DE VEHÍCULOS Y CAJAS DE PATENTE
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
# 5. OCR MULTILINGÜE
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


def leer_patente_foto(frame, lector, usar_allowlist, confianza_minima):
    """Lee una foto que ya contiene solo la placa, probando dos variantes."""
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    realce = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(gris)
    variantes = [frame, cv2.cvtColor(realce, cv2.COLOR_GRAY2BGR)]

    mejor = None
    for variante in variantes:
        lectura = leer_patente(
            variante, lector, usar_allowlist, confianza_minima
        )
        if lectura and (
            mejor is None
            or lectura["confianza_ocr"] > mejor["confianza_ocr"]
        ):
            mejor = lectura

    return mejor


def leer_imagen_completa(frame, lector, usar_allowlist, confianza):
    """Respaldo: aplica OCR a toda la foto cuando no hay cajas detectadas."""
    alto, ancho = frame.shape[:2]
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    realce = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(gris)

    regiones = [
        frame,
        frame[int(alto * 0.35):, :],
        frame[:, int(ancho * 0.08):int(ancho * 0.92)],
        cv2.cvtColor(realce, cv2.COLOR_GRAY2BGR),
    ]

    # Un respaldo más permisivo compensa fotos de cámara poco nítidas.
    umbral_respaldo = max(0.0, confianza - 0.15)
    mejor = None
    for region in regiones:
        if region is None or region.size == 0:
            continue
        lectura = leer_patente(
            region, lector, usar_allowlist, umbral_respaldo
        )
        if lectura and (
            mejor is None
            or lectura["confianza_ocr"] > mejor["confianza_ocr"]
        ):
            mejor = lectura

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

    patentes = list(unicas.values())

    # Último recurso para fotos de cámara: la placa puede estar legible aunque
    # el detector de vehículos o de placas no haya generado ninguna caja.
    if not patentes:
        lectura = leer_imagen_completa(
            frame, lector, usar_allowlist, confianza
        )
        if lectura:
            lectura["coordenadas"] = None
            lectura["vehiculo"] = None
            lectura["origen"] = "imagen completa"
            patentes.append(lectura)

    return vehiculos, patentes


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
        if not item.get("coordenadas"):
            continue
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
# 6. VERIFICACIÓN Y CLASIFICACIÓN
# =====================================================


def verificar_vehiculo(patente):
    """Consulta la base local SQLite."""
    return consultar_vehiculo(patente)


def clasificar_alerta(registro):
    """Clasifica contra la base local; distingue datos oficiales abiertos."""
    estado = registro["estado"]

    if estado == "ROBADO":
        return ["🚨 VEHÍCULO REPORTADO COMO ROBADO EN LA BASE LOCAL"]

    if estado == "TAG_IMPAGO":
        return ["⚠️ TAG IMPAGO SEGÚN LA BASE LOCAL"]

    if estado == "NUEVO_SIN_REGISTRO":
        return [
            "🆕 AUTO NUEVO SIN REGISTRO EN LA BASE LOCAL "
            "(verificar inscripción en el Registro Civil)"
        ]

    if estado == "REGISTRADO_EXTRANJERO":
        return [
            "🌎 REGISTRO EXTRANJERO EN LA BASE LOCAL "
            "(verificar con la autoridad del país)"
        ]

    if estado == "REGISTRADO":
        return ["✅ REGISTRADO EN LA BASE LOCAL (sin alertas cargadas)"]

    if estado == "PERMISO_PAGADO_OFICIAL":
        return [
            "✅ PERMISO DE CIRCULACIÓN PAGADO SEGÚN DATO OFICIAL ABIERTO "
            "(cobertura parcial: no acredita dueño ni registro nacional)"
        ]

    return [
        "ℹ️ Sin coincidencia en la base local. NO significa que el vehículo "
        "esté sin registrar; verifica con fuentes oficiales."
    ]


CAMPOS_INFO = [
    ("pais", "País"),
    ("marca", "Marca"),
    ("modelo", "Modelo"),
    ("anio", "Año de fabricación"),
    *[(campo, etiqueta) for campo, etiqueta in CAMPOS_DETALLE.items()],
]


def enlaces_oficiales(registro):
    """Enlaces de verificación manual, sin clave ni API."""
    pais = str(registro.get("pais") or "").upper()

    if pais in {"CL", "CHL", "CHILE"}:
        st.link_button(
            "Consultar encargo por robo (Autoseguro CL)",
            "https://www.autoseguro.gob.cl/consultas/vehiculos-robados/",
        )
        st.link_button(
            "Certificados en línea (Registro Civil CL)",
            "https://www.registrocivil.cl/certificados",
        )
        st.link_button(
            "Trámites de vehículos (Registro Civil CL)",
            "http://www.registrocivil.cl/principal/canal-tramites/"
            "vehiculos-multas-y-conductores",
        )
    else:
        st.link_button(
            "Verificar con autoridad oficial de tránsito",
            "https://www.interpol.int/How-we-work/Databases/"
            "Stolen-and-recovered-motor-vehicles",
        )


def mostrar_registro(registro):
    """Muestra la clasificación, los datos del vehículo y las fuentes."""
    es_oficial = registro["estado"] == "PERMISO_PAGADO_OFICIAL"
    for alerta in clasificar_alerta(registro):
        if es_oficial:
            st.info(alerta)
        else:
            st.warning(alerta)

    st.write(f"**Estado en la base local:** `{registro['estado']}`")

    st.markdown("**Datos del vehículo**")
    datos = [
        (etiqueta, str(registro.get(campo) or "").strip())
        for campo, etiqueta in CAMPOS_INFO
    ]
    datos = [(etiqueta, valor) for etiqueta, valor in datos if valor]

    if datos:
        columnas_datos = st.columns(2)
        for indice, (etiqueta, valor) in enumerate(datos):
            with columnas_datos[indice % 2]:
                st.write(f"**{etiqueta}:** {valor}")
    else:
        st.caption("No hay datos de detalle cargados para esta patente.")

    st.caption(
        "Dueño, número de dueños y demás datos son informativos: provienen de "
        "la base local/importada. En Chile, el dato oficial se obtiene con el "
        "Certificado de Anotaciones Vigentes del Registro Civil (de pago)."
    )
    if es_oficial:
        st.caption(
            "Los datos abiertos municipales no incluyen dueño, VIN ni "
            "limitaciones al dominio; solo acreditan un pago de permiso en una "
            "comuna y año determinados."
        )
    st.caption(
        f"Fuente: {registro['fuente'] or 'Sin registro'} · "
        f"Actualizado: {registro['actualizado'] or '—'}"
    )
    st.caption(registro["observacion"])
    enlaces_oficiales(registro)


# =====================================================
# 7. LECTURA CONTINUA SOBRE VIDEO EN VIVO
# =====================================================


@st.fragment
def panel_camara_en_vivo(
    idiomas, usar_allowlist, confianza, busqueda_intensiva, intervalo
):
    """Mantiene la cámara abierta y analiza un cuadro cada pocos segundos."""
    st.subheader("Lectura continua sobre video en vivo")
    st.caption(
        "La cámara se abre en tu navegador (necesita HTTPS). Cada cuadro se "
        "analiza en la app con los mismos modelos de la foto: detección de "
        "vehículos, OCR y consulta inmediata a la base oficial local."
    )

    # El disparo del componente ya está en Session State antes de montarlo:
    # procesamos el cuadro primero para devolverle el resultado actualizado.
    cuadro = st.session_state.get("camara_live_ocr", {}).get("frame")
    if isinstance(cuadro, dict) and cuadro.get("imagen"):
        frame = decodificar_cuadro(cuadro["imagen"])
        if frame is None:
            st.error("No se pudo decodificar el cuadro recibido.")
        else:
            with st.spinner("Analizando cuadro en vivo..."):
                lector = cargar_lector(idiomas)
                modelo_vehiculos, modelo_patentes = cargar_modelos()
                vehiculos, patentes = analizar_imagen(
                    frame, modelo_vehiculos, modelo_patentes, lector,
                    usar_allowlist, confianza, busqueda_intensiva
                )

            total = int(st.session_state.get("live_cuadros", 0)) + 1
            st.session_state["live_cuadros"] = total
            st.session_state["live_ack_id"] = int(cuadro.get("id", 0))

            if patentes:
                mejor = max(patentes, key=lambda item: item["confianza_ocr"])
                patente = mejor["patente"]
                registro = verificar_vehiculo(patente)
                clasificacion = clasificar_alerta(registro)[0]
                st.session_state["live_ultimo"] = {
                    "patente": patente,
                    "confianza": float(mejor["confianza_ocr"]),
                    "clasificacion": clasificacion,
                }
                st.session_state.setdefault("live_historial", {})[patente] = {
                    "cuadro": total,
                    "clasificacion": clasificacion,
                }
            else:
                st.caption(
                    "Este cuadro no tiene una patente legible; se conserva "
                    "la última lectura."
                )

    ack = int(st.session_state.get("live_ack_id", 0))
    ultimo = st.session_state.get("live_ultimo")
    cuadros = int(st.session_state.get("live_cuadros", 0))

    COMPONENTE_CAMARA_LIVE(
        key="camara_live_ocr",
        data={
            "intervalMs": int(intervalo * 1000),
            "ackId": ack,
            "ultimaPatente": ultimo["patente"] if ultimo else "",
            "ultimaConfianza": ultimo["confianza"] if ultimo else 0.0,
            "ultimaClasificacion": ultimo["clasificacion"] if ultimo else "",
            "cuadros": cuadros,
        },
        on_frame_change=lambda: None,
    )

    st.caption(f"Cuadros analizados en esta sesión: {cuadros}")

    ultimo = st.session_state.get("live_ultimo")
    if ultimo:
        with st.container(border=True):
            st.markdown(
                f"### 🚘 Última patente en vivo: `{ultimo['patente']}`"
            )
            st.write(f"Confianza OCR: {ultimo['confianza']:.2%}")
            mostrar_registro(verificar_vehiculo(ultimo["patente"]))
    else:
        st.info("Pulsa «Iniciar cámara» para comenzar el OCR continuo.")

    historial = st.session_state.get("live_historial", {})
    if historial:
        st.caption(
            "Patentes vistas en esta sesión: "
            + ", ".join(f"`{patente}`" for patente in historial)
        )

    st.caption(
        "El video se procesa cuadro por cuadro en el servidor; el navegador "
        "solo envía imágenes JPEG comprimidas. Pulsa «Detener» para liberar "
        "la cámara."
    )


# =====================================================
# 8. INTERFAZ PRINCIPAL
# =====================================================

st.sidebar.header("Configuración")

modo = st.sidebar.radio(
    "Fuente de imagen",
    [
        "Cámara web o móvil",
        "Cámara en vivo (OCR continuo)",
        "Subir fotografía",
        "Subir foto de patente",
    ]
)

idiomas = IDIOMAS_OCR["Latino (integrado)"]
usar_allowlist = True
st.sidebar.caption(
    "OCR latino integrado: modelos incluidos, sin descargas ni claves."
)

intervalo_vivo = 3
if modo == "Cámara en vivo (OCR continuo)":
    intervalo_vivo = st.sidebar.slider(
        "Intervalo de OCR en vivo (segundos)",
        min_value=1, max_value=5, value=3,
        help=(
            "Cada cuadro se analiza en el servidor. Si tu móvil o la app "
            "tardan, aumenta el intervalo para evitar acumular cuadros."
        )
    )

confianza = st.sidebar.slider(
    "Confianza mínima OCR", 0.0, 1.0, 0.50, 0.05
)

busqueda_intensiva = st.sidebar.toggle(
    "Búsqueda intensiva de patentes",
    value=True,
    help=(
        "Si el detector no encuentra la placa, busca OCR dentro de cada "
        "vehículo y, como último recurso, en toda la imagen. Es más lento "
        "pero reconoce más países y fotos de cámara."
    )
)

st.sidebar.info(
    "La clasificación usa una base SQLite local con datos abiertos oficiales "
    "reales (permisos de circulación de municipalidades chilenas), ejemplos "
    "sintéticos y registros que importes. Si los detectores no encuentran la "
    "placa, se aplica OCR de respaldo a toda la imagen. No es el registro "
    "oficial nacional: verifica siempre con las fuentes gubernamentales."
)

total_registros = contar_registros()
marcador_db = _marcador_db()
conteos = _resumen_cached(marcador_db)

st.subheader("Consulta directa por patente")
patente_consulta = st.text_input(
    "Escribe la patente",
    key="patente_consulta",
    placeholder="Ej.: AB1234",
)
if patente_consulta.strip():
    mostrar_registro(verificar_vehiculo(patente_consulta))

st.divider()

imagen = None

if modo == "Cámara web o móvil":
    imagen = st.camera_input("Capturar vehículo y patente")
elif modo == "Subir foto de patente":
    imagen = st.file_uploader(
        "Subir foto de la patente", type=["jpg", "jpeg", "png"]
    )
elif modo == "Subir fotografía":
    imagen = st.file_uploader(
        "Seleccionar fotografía", type=["jpg", "jpeg", "png"]
    )

if modo == "Cámara en vivo (OCR continuo)":
    panel_camara_en_vivo(
        idiomas, usar_allowlist, confianza, busqueda_intensiva,
        intervalo_vivo
    )

# =====================================================
# 9. PROCESAMIENTO DE FOTOS
# =====================================================

resultado_slot = st.container()

if imagen is not None:
    try:
        with st.spinner("Cargando modelos de inteligencia artificial..."):
            lector = cargar_lector(idiomas)
            if modo == "Subir foto de patente":
                modelo_vehiculos, modelo_patentes = None, None
            else:
                modelo_vehiculos, modelo_patentes = cargar_modelos()

        bytes_imagen = np.frombuffer(imagen.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(bytes_imagen, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("No fue posible leer la imagen.")
            st.stop()

        if modelo_patentes is None and modo != "Subir foto de patente":
            st.info(
                "No se encontró el detector de patentes. Se usa la búsqueda "
                "intensiva dentro de cada vehículo."
            )

        if modo == "Subir foto de patente":
            with st.spinner("Leyendo la patente..."):
                lectura = leer_patente_foto(
                    frame, lector, usar_allowlist, confianza
                )

            vehiculos = []
            patentes = []
            if lectura:
                lectura["coordenadas"] = None
                lectura["vehiculo"] = None
                lectura["origen"] = "foto patente"
                patentes.append(lectura)
        else:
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
            col3.metric("Registros en la base local", total_registros)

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

                        mostrar_registro(verificar_vehiculo(item["patente"]))

            sin_vehiculo = [
                item for item in patentes if item["vehiculo"] is None
            ]
            for item in sin_vehiculo:
                with st.container(border=True):
                    if item.get("origen") == "foto patente":
                        etiqueta = "Patente leída desde foto"
                    elif item.get("origen") == "imagen completa":
                        etiqueta = "Patente leída en la imagen completa"
                    else:
                        etiqueta = "Patente sin vehículo asociado"
                    st.markdown(
                        f"### 🚘 {etiqueta}: `{item['patente']}`"
                    )
                    st.write(f"Formato: {item['formato']}")
                    st.write(
                        f"Confianza OCR: {item['confianza_ocr']:.2%}"
                    )
                    if item.get("origen") == "imagen completa":
                        st.caption(
                            "Lectura de respaldo: los detectores no "
                            "encontraron la placa y se aplicó OCR a toda "
                            "la imagen con un umbral más permisivo."
                        )
                    mostrar_registro(verificar_vehiculo(item["patente"]))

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
# 10. BASE DE DATOS LOCAL
# =====================================================

st.divider()

st.header("🗄️ Base de datos local")

st.info(
    "**No existe una API pública gratuita y sin clave con las patentes de "
    "todos los vehículos de Chile ni del mundo**: sería un registro personal "
    "masivo. Esta base incluye un snapshot de **461.066 patentes reales** de "
    "22 municipalidades chilenas (vía datos.gob.cl; en el Gran Santiago solo "
    "Pudahuel y Peñalolén), además de ejemplos sintéticos y de la información "
    "que tú importes. Las Condes no publica datos abiertos de permisos de "
    "circulación. La cobertura es parcial y la clasificación es orientativa: "
    "confirma siempre en el Registro Civil o Autoseguro."
)
st.caption(
    "Fuentes: datos abiertos municipales en datos.gob.cl (CC BY, CC0, PDDL, "
    "ODC BY, ODbL, GFDL y otras licencias abiertas). Detalle y licencias en "
    "`data/FUENTES_OFICIALES.md`."
)
st.caption(
    f"Archivo local: `{RUTA_DB}` · Los cambios se conservan mientras la "
    "instancia de la app siga viva; Streamlit Cloud reinicia el archivo al "
    "redesplegar. Usa la descarga CSV (filtrada o completa, esta última bajo "
    "demanda) para conservar tu información."
)

columnas_metricas = st.columns(3)
for indice, estado in enumerate(ESTADOS):
    with columnas_metricas[indice % 3]:
        st.metric(
            estado.replace("_", " ").title(),
            int(conteos.get(estado, 0)),
        )

st.subheader("Registros y edición")

st.caption(
    "El editor muestra solo una página de resultados para no saturar la "
    "memoria de Streamlit Cloud. Filtra por patente, estado o fuente para "
    "encontrar el registro que quieres modificar; también puedes filtrar por "
    "fuente o comuna. Los cambios se guardan sin borrar las demás patentes."
)

col_filtro_patente, col_filtro_estado, col_filtro_fuente = st.columns(3)
with col_filtro_patente:
    filtro_patente = st.text_input("Filtrar por patente", key="filtro_patente")
with col_filtro_estado:
    filtro_estado = st.selectbox(
        "Filtrar por estado", ["Todos", *ESTADOS], key="filtro_estado"
    )
with col_filtro_fuente:
    filtro_fuente = st.text_input(
        "Filtrar por fuente o comuna",
        key="filtro_fuente",
        placeholder="Ej.: Pudahuel",
    )

limite_editor = st.slider(
    "Filas visibles", 50, 1000, 200, step=50, key="limite_editor"
)

total_filtrado = _total_filtrado_cached(
    marcador_db, filtro_patente, filtro_estado, filtro_fuente
)
base_visible = _filtrados_cached(
    marcador_db, filtro_patente, filtro_estado, filtro_fuente, limite_editor, 0
)
st.caption(
    f"Mostrando {len(base_visible)} de {total_filtrado} registros "
    f"coincidentes ({total_registros} en la base local)."
)

configuracion_columnas = {
    "id": None,
    "actualizado": None,
    "patente": st.column_config.TextColumn("Patente", required=True),
    "pais": st.column_config.TextColumn("País", help="Ej.: CL, BR, US"),
    "estado": st.column_config.SelectboxColumn(
        "Estado", options=list(ESTADOS)
    ),
    "marca": st.column_config.TextColumn("Marca"),
    "modelo": st.column_config.TextColumn("Modelo"),
    "anio": st.column_config.TextColumn("Año fab."),
    **{
        campo: st.column_config.TextColumn(etiqueta)
        for campo, etiqueta in CAMPOS_DETALLE.items()
    },
    "fuente": st.column_config.TextColumn("Fuente"),
    "observacion": st.column_config.TextColumn("Observación", width="large"),
}

editados = st.data_editor(
    base_visible,
    column_config=configuracion_columnas,
    num_rows="dynamic",
    hide_index=True,
    width="stretch",
    key="editor_base_local",
)

col_guardar, col_descargar = st.columns(2)
with col_guardar:
    if st.button("Guardar cambios", type="primary", key="guardar_base"):
        originales = {
            normalizar_patente(valor)
            for valor in base_visible["patente"]
            if normalizar_patente(valor)
        }
        actuales = {
            normalizar_patente(valor)
            for valor in editados["patente"]
            if normalizar_patente(valor)
        }
        borradas = originales - actuales
        if borradas:
            eliminar_registros(borradas)
        guardados = guardar_ediciones(editados)
        st.cache_data.clear()
        mensaje = f"{guardados} registros guardados"
        if borradas:
            mensaje += f" y {len(borradas)} eliminados"
        st.success(f"Base local actualizada: {mensaje}.")
        st.rerun()

with col_descargar:
    st.download_button(
        "Descargar filtrado (CSV)",
        data=editados.to_csv(index=False).encode("utf-8-sig"),
        file_name="vehiculos_filtrados.csv",
        mime="text/csv",
        width="stretch",
    )

st.markdown("##### Descarga completa")
col_preparar, col_completa = st.columns(2)
with col_preparar:
    if st.button(
        "Preparar descarga completa (CSV)", key="preparar_csv_completo"
    ):
        with st.spinner("Generando el CSV completo..."):
            _preparar_descarga_completa()
        st.rerun()
with col_completa:
    handle_csv = st.session_state.get("csv_completo_handle")
    if handle_csv is not None:
        handle_csv.seek(0)
        st.download_button(
            "Descargar base completa (CSV)",
            data=handle_csv,
            file_name="vehiculos_local.csv",
            mime="text/csv",
            width="stretch",
            key="descargar_csv_completo",
        )
    else:
        st.caption("El CSV completo se genera solo cuando lo solicitas.")

st.subheader("Importar datos autorizados")

archivo_importado = st.file_uploader(
    "Seleccionar CSV o JSON",
    type=["csv", "json"],
    key="archivo_importado",
    help=(
        "Columnas admitidas: patente, pais, estado, marca, modelo, anio, "
        "anio_permiso, tipo_vehiculo, vencimiento_permiso, dueno_actual, "
        "numero_duenos, color, combustible, vin, motor, chasis, peso_bruto, "
        "limitaciones_dominio, partes, fuente y observacion. "
        "Patentes duplicadas se actualizan."
    ),
)

if archivo_importado is not None:
    try:
        es_json = archivo_importado.name.lower().endswith(".json")

        if es_json:
            contenido = json.loads(
                archivo_importado.getvalue().decode("utf-8-sig")
            )
            if isinstance(contenido, dict):
                contenido = contenido.get(
                    "vehiculos", contenido.get("registros", [])
                )
            nuevos = contenido if isinstance(contenido, list) else []
        else:
            nuevos = (
                pd.read_csv(archivo_importado, dtype=str)
                .fillna("")
                .to_dict("records")
            )

        if not nuevos:
            st.warning("El archivo no contiene registros para importar.")
        else:
            st.caption(f"Vista previa: {len(nuevos)} registros")
            st.dataframe(
                pd.DataFrame(nuevos).head(20),
                width="stretch",
                hide_index=True,
            )

            if st.button("Importar registros", key="confirmar_importacion"):
                resumen = importar_registros(
                    nuevos,
                    nombre=archivo_importado.name,
                    tipo="JSON" if es_json else "CSV",
                )
                st.success(
                    f"Importados {resumen['total']} registros "
                    f"({resumen['insertados']} nuevos, "
                    f"{resumen['actualizados']} actualizados)."
                )
                st.rerun()
    except Exception as error:
        st.error(f"No se pudo leer el archivo: {error}")

with st.expander("Historial de cargas"):
    st.dataframe(
        listar_importaciones(),
        width="stretch",
        hide_index=True,
    )

st.warning(
    "La base incluye datos abiertos oficiales reales de cobertura parcial, "
    "pero no es el registro oficial nacional: los ejemplos sintéticos están "
    "marcados como SINTÉTICO y una patente ausente no está 'sin registrar'. "
    "Para Chile consulta encargos por robo en Autoseguro y la situación "
    "registral en el Registro Civil. Para otros países, consulta la autoridad "
    "de tránsito local."
)
