"""Genera data/vehiculos_oficiales.csv desde datos abiertos oficiales chilenos.

Fuentes: Municipalidad de Angol (CC BY), Cochamó (PDDL) y Purranque (CC0),
publicadas en datos.gob.cl. Solo se conservan campos no personales: patente,
tipo de vehículo, marca/modelo (cuando existen) y año/vencimiento del permiso.
"""

import re
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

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
    return re.sub(r"[^A-Z0-9]", "", limpiar(valor).upper())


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


def agregar(grupos, clave, comuna, licencia, **campos):
    item = grupos[clave]
    item["comunas"].add(comuna + (" " + campos["anio_permiso"] if campos.get("anio_permiso") else ""))
    item["licencias"].add(licencia)
    for campo, valor in campos.items():
        if valor and not item["datos"].get(campo):
            item["datos"][campo] = valor


grupos = defaultdict(lambda: {"datos": {}, "comunas": set(), "licencias": set()})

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
    filas.append(
        {
            "patente": clave,
            "pais": "CL",
            "estado": "PERMISO_PAGADO_OFICIAL",
            "marca": datos.get("marca", ""),
            "modelo": datos.get("modelo", ""),
            "anio": "",
            "anio_permiso": datos.get("anio_permiso", ""),
            "tipo_vehiculo": datos.get("tipo_vehiculo", ""),
            "vencimiento_permiso": datos.get("vencimiento_permiso", ""),
            "dueno_actual": "",
            "numero_duenos": "",
            "color": "",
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
print("con vencimiento:", int((resultado["vencimiento_permiso"] != "").sum()))
print("archivo:", SALIDA)
