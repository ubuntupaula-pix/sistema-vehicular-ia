"""Genera data/vehiculos_oficiales.csv desde datos abiertos oficiales chilenos.

Fuentes: Municipalidad de Angol (CC BY), Cochamó (PDDL), Purranque (CC0) y
Pudahuel (CC BY, Gran Santiago), publicadas en datos.gob.cl. Solo se conservan
campos no personales: patente, tipo de vehículo, marca/modelo/año (cuando
existen) y año/vencimiento del permiso. Nunca se guardan RUT ni datos de pago.
"""

import io
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen, urlretrieve

import pandas as pd

BASE = Path(__file__).resolve().parent
TMP = BASE / "_tmp_oficiales"
TMP.mkdir(exist_ok=True)
SALIDA = BASE / "data" / "vehiculos_oficiales.csv"

FUENTES = {
    "angol": {
        "url": (
            "https://datos.gob.cl/dataset/580f58eb-b84a-4b55-94b2-127b926d0b84/"
            "resource/1072d26e-a04d-441b-8b34-f25fab2743bb/download/"
            "circulacion-2014.xlsx"
        ),
        "licencia": "CC BY",
        "comuna": "Angol",
    },
    "cochamo": {
        "url": (
            "https://datos.gob.cl/dataset/9334b99a-c57a-46a9-83b6-aec39250d1d9/"
            "resource/8fc7da16-1fd8-4539-9736-4a3c55be3a49/download/pc2025.xlsx"
        ),
        "licencia": "PDDL",
        "comuna": "Cochamó",
    },
    "purranque": {
        "url": (
            "https://datos.gob.cl/dataset/a1190ee4-22cd-4ef9-a231-64c1806c918f/"
            "resource/64af3aac-21d8-41fd-8d7c-2050ba1c2768/download/"
            "permisos-de-circulacion-junio-2025.csv"
        ),
        "licencia": "CC0",
        "comuna": "Purranque",
    },
}

PUDAHUEL_API = (
    "https://datos.gob.cl/api/3/action/package_show?id="
    "a00ac17a-c264-443a-8c0f-dbcc24c6851c"
)


def limpiar(valor):
    if valor is None:
        return ""
    try:
        if pd.isna(valor):
            return ""
    except (TypeError, ValueError):
        pass
    return str(valor).strip()


def patente(valor):
    """Normaliza una patente conservando todos sus dígitos (formato histórico)."""
    return re.sub(r"[^A-Z0-9]", "", limpiar(valor).upper())


def patente_pudahuel(valor):
    """Quita solo el dígito verificador `CTKC54-1` de los informes de Pudahuel."""
    texto = limpiar(valor).upper()
    coincidencia = re.fullmatch(r"([A-Z0-9]{6})-(\d)", texto)
    if coincidencia:
        texto = coincidencia.group(1)
    return patente(texto)


def año(valor):
    texto = limpiar(valor)
    encontrado = re.search(r"(20\d{2}|19\d{2})", texto)
    return encontrado.group(1) if encontrado else ""


def fecha_iso(valor):
    texto = limpiar(valor)
    if not texto:
        return ""
    fecha = pd.to_datetime(texto, errors="coerce", dayfirst=True)
    return "" if pd.isna(fecha) else fecha.strftime("%Y-%m-%d")


def nombre_columna(valor):
    """Normaliza encabezados con acentos, guiones bajos y codificaciones viejas."""
    texto = str(valor).lower().replace("¾", "n").replace("½", "o")
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", texto)


def valor_en(fila, alias, columnas):
    """Devuelve el primer campo presente entre varios nombres posibles."""
    for nombre in alias:
        columna = columnas.get(nombre)
        if columna is not None:
            valor = limpiar(fila.get(columna))
            if valor:
                return valor
    return ""


def descargar_pudahuel(recurso):
    """Descarga un CSV con reintentos y lo guarda en caché local."""
    destino = TMP / "pudahuel" / (recurso["id"] + ".csv")
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists():
        return destino.read_text(encoding="latin-1")
    solicitud = Request(recurso["url"], headers={"User-Agent": "Mozilla/5.0"})
    for intento in range(3):
        try:
            crudo = urlopen(solicitud, timeout=240).read().decode("latin-1")
            destino.write_text(crudo, encoding="latin-1")
            return crudo
        except Exception:
            if intento == 2:
                raise
            sleep(2)
    raise RuntimeError("No se pudo descargar " + recurso["url"])


def agregar(grupos, clave, comuna, licencia, **campos):
    item = grupos[clave]
    anio_permiso = campos.get("anio_permiso", "")
    item["comunas"].add(
        comuna + (" " + anio_permiso if anio_permiso else "")
    )
    item["licencias"].add(licencia)
    if campos.get("vencimiento_permiso"):
        item["vencimientos"].add(campos["vencimiento_permiso"])
    for campo, valor in campos.items():
        if valor and not item["datos"].get(campo):
            item["datos"][campo] = valor


grupos = defaultdict(
    lambda: {
        "datos": {},
        "comunas": set(),
        "licencias": set(),
        "vencimientos": set(),
    }
)

# Angol 2014: trae marca, modelo y tipo de vehículo.
ruta = TMP / "circulacion-2014.xlsx"
urlretrieve(FUENTES["angol"]["url"], ruta)
datos = pd.read_excel(ruta, dtype=str)
for fila in datos.to_dict("records"):
    clave = patente(fila.get(" Placa "))
    if not clave:
        continue
    agregar(
        grupos,
        clave,
        "Angol",
        "CC BY",
        anio_permiso=año(fila.get("Año")),
        tipo_vehiculo=limpiar(fila.get(" Tipo de Vehiculo ")),
        marca=limpiar(fila.get(" Marca ")),
        modelo=limpiar(fila.get(" Modelo ")),
    )

# Cochamó 2025: tipo de vehículo y año del permiso.
ruta = TMP / "pc2025.xlsx"
urlretrieve(FUENTES["cochamo"]["url"], ruta)
datos = pd.read_excel(ruta, dtype=str)
for fila in datos.to_dict("records"):
    clave = patente(fila.get("PATENTE"))
    if not clave:
        continue
    agregar(
        grupos,
        clave,
        "Cochamó",
        "PDDL",
        anio_permiso=año(fila.get("AÑO DEL PERMISO")),
        tipo_vehiculo=limpiar(fila.get("TIPO VEHICULO")),
    )

# Purranque 2025: año del permiso y fecha de vencimiento.
ruta = TMP / "permisos-de-circulacion-junio-2025.csv"
urlretrieve(FUENTES["purranque"]["url"], ruta)
datos = pd.read_csv(ruta, sep=";", dtype=str, encoding="latin-1")
for fila in datos.to_dict("records"):
    clave = patente(fila.get("placa"))
    if not clave:
        continue
    agregar(
        grupos,
        clave,
        "Purranque",
        "CC0",
        anio_permiso=año(fila.get("año_permiso")),
        vencimiento_permiso=fecha_iso(fila.get("FECHA_VENCIMIENTO")),
    )

# Pudahuel 2020-2026: serie mensual/anual con patente, marca, modelo y año.
# Los recursos se descubren por API para no depender de URLs fijas.
paquete = json.load(urlopen(PUDAHUEL_API, timeout=120))["result"]
recursos = [r for r in paquete["resources"] if r.get("format") == "csv"]
for recurso in recursos:
    crudo = descargar_pudahuel(recurso)
    lineas = crudo.splitlines()
    cabecera = next(
        (i for i, linea in enumerate(lineas[:30]) if "placa" in linea.lower()),
        None,
    )
    if cabecera is None:
        continue
    separador = (
        ";" if lineas[cabecera].count(";") > lineas[cabecera].count(",") else ","
    )
    tabla = pd.read_csv(
        io.StringIO(crudo),
        sep=separador,
        dtype=str,
        skiprows=cabecera,
        encoding="latin-1",
        on_bad_lines="skip",
    )
    columnas = {nombre_columna(c): c for c in tabla.columns if not str(c).startswith("Unnamed")}
    placa_col = next(
        (
            columnas[n]
            for n in ("placapatenteunica", "placapatente", "placa")
            if n in columnas
        ),
        None,
    )
    if placa_col is None:
        continue

    for fila in tabla.to_dict("records"):
        clave = patente_pudahuel(fila.get(placa_col))
        if len(clave) < 6:
            continue
        agregar(
            grupos,
            clave,
            "Pudahuel",
            "CC BY",
            anio=año(
                valor_en(
                    fila,
                    ("anovehiculo", "anodefabricacion", "anofab"),
                    columnas,
                )
            ),
            anio_permiso=año(
                valor_en(
                    fila,
                    ("aniodelpermiso", "anodelpermiso", "anopcv", "ano"),
                    columnas,
                )
            ),
            tipo_vehiculo=valor_en(fila, ("tipovehiculo", "tipo"), columnas),
            marca=valor_en(fila, ("marca",), columnas),
            modelo=valor_en(fila, ("modelo",), columnas),
            color=valor_en(fila, ("color",), columnas),
            vencimiento_permiso=fecha_iso(
                valor_en(
                    fila,
                    ("fechavencimientodelpago", "fechavigencia"),
                    columnas,
                )
            ),
        )

CAMPOS = [
    "patente",
    "pais",
    "estado",
    "marca",
    "modelo",
    "anio",
    "anio_permiso",
    "tipo_vehiculo",
    "vencimiento_permiso",
    "dueno_actual",
    "numero_duenos",
    "color",
    "combustible",
    "vin",
    "motor",
    "chasis",
    "peso_bruto",
    "limitaciones_dominio",
    "partes",
    "fuente",
    "observacion",
]

filas = []
for clave in sorted(grupos):
    grupo = grupos[clave]
    datos = grupo["datos"]
    comunas = ", ".join(sorted(grupo["comunas"]))
    licencias = " + ".join(sorted(grupo["licencias"]))
    vencimientos = sorted(grupo["vencimientos"])
    filas.append(
        {
            "patente": clave,
            "pais": "CL",
            "estado": "PERMISO_PAGADO_OFICIAL",
            "marca": datos.get("marca", ""),
            "modelo": datos.get("modelo", ""),
            "anio": datos.get("anio", ""),
            "anio_permiso": datos.get("anio_permiso", ""),
            "tipo_vehiculo": datos.get("tipo_vehiculo", ""),
            "vencimiento_permiso": vencimientos[-1] if vencimientos else "",
            "dueno_actual": "",
            "numero_duenos": "",
            "color": datos.get("color", ""),
            "combustible": "",
            "vin": "",
            "motor": "",
            "chasis": "",
            "peso_bruto": "",
            "limitaciones_dominio": "",
            "partes": "",
            "fuente": "OFICIAL·datos.gob.cl·" + licencias,
            "observacion": (
                "Permiso de circulación pagado: " + comunas + ". "
                "Dato abierto oficial de cobertura parcial: NO acredita dueño "
                "ni inscripción nacional. Verificar en el Registro Civil."
            ),
        }
    )

resultado = pd.DataFrame(filas, columns=CAMPOS)
resultado.to_csv(SALIDA, index=False, encoding="utf-8-sig")

print("filas oficiales:", len(resultado))
print("con marca:", int((resultado["marca"] != "").sum()))
print("con modelo:", int((resultado["modelo"] != "").sum()))
print("con vencimiento:", int((resultado["vencimiento_permiso"] != "").sum()))
print("recursos Pudahuel:", len(recursos))
print("archivo:", SALIDA)
