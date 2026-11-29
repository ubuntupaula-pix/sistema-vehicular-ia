"""Genera data/vehiculos_oficiales.csv desde datos abiertos oficiales chilenos.

Descubre automáticamente, vía la API CKAN oficial de datos.gob.cl (gratuita y sin
claves), todos los datasets abiertos de municipalidades sobre permisos de
circulación vehicular. Solo conserva campos no personales: patente, marca, modelo,
año de fabricación, año del permiso, tipo, color, combustible y vencimiento.
Nunca guarda RUT, nombres, direcciones, pagos, motor, chasis ni VIN.
"""

import io
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from time import sleep
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

BASE = Path(__file__).resolve().parent
TMP = BASE / "_tmp_oficiales" / "descargas"
TMP.mkdir(parents=True, exist_ok=True)
SALIDA = BASE / "data" / "vehiculos_oficiales.csv"
BASE_PATENTES = BASE / "data" / "patentes_base.txt"
API = "https://datos.gob.cl/api/3/action"

CONSULTAS = (
    "permisos de circulacion",
    "patentes de circulacion",
    "circulacion vehicular",
)

# Datasets de "patentes comerciales", alcohol, etc., no son patentes de vehículos.
EXCLUIR = re.compile(
    r"comercial|alcohol|profesional|industrial|minas|aguas|cipam|"
    r"patente municipal|patentes municipales",
    re.I,
)

LICENCIAS = {
    "cc-by": "CC BY",
    "cc-zero": "CC0",
    "odc-pddl": "PDDL",
    "odc-by": "ODC BY",
    "odc-odbl": "ODbL",
    "other-open": "Open Data Commons",
    "gfdl": "GFDL",
}

ALIAS_PLACA = {
    "placa",
    "patente",
    "matricula",
    "placapatente",
    "placapatenteunica",
    "numeropatente",
    "patentevehiculo",
    "placavehiculo",
    "patenteactual",
    "placavehicular",
    "patentes",
    "placas",
    "ppu",
    "pat",
}

ALIAS_ANIO_FAB = (
    "anovehiculo",
    "anofabricacion",
    "anofab",
    "anofabricacionvehiculo",
)
ALIAS_ANIO_PERMISO = (
    "anopermiso",
    "aniodelpermiso",
    "anodelpermiso",
    "anodelpagopermiso",
    "anogiro",
    "anopcv",
    "periodo",
    "ano",
    "fechaemisionpago",
    "fechaemisionpermiso",
    "fechapago",
    "fechaemision",
)
ALIAS_TIPO = ("tipovehiculo", "tipodevehiculo", "vehiculo", "grupovehiculo", "clasevehiculo", "tipo")
ALIAS_VENCIMIENTO = (
    "fechavencimiento",
    "fechavencimientodelpago",
    "fechavigencia",
)


def api(ruta):
    """Consulta la API CKAN con reintentos."""
    for intento in range(3):
        try:
            solicitud = Request(
                API + ruta, headers={"User-Agent": "SistemaVehicularIA/1.0"}
            )
            return json.load(urlopen(solicitud, timeout=180))["result"]
        except Exception:
            if intento == 2:
                raise
            sleep(2)


def limpiar(valor):
    if valor is None:
        return ""
    try:
        if pd.isna(valor):
            return ""
    except (TypeError, ValueError):
        pass
    return str(valor).strip()


def nombre_columna(valor):
    """Normaliza encabezados con acentos, guiones y codificaciones viejas."""
    texto = str(valor).lower().replace("¾", "n").replace("½", "o")
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", texto)


def patente(valor):
    """Mayúsculas y solo alfanuméricos, conservando los dígitos históricos."""
    return re.sub(r"[^A-Z0-9]", "", limpiar(valor).upper())


def normalizar_placa(valor, quitar_dv=False):
    """Normaliza la placa; solo Pudahuel quita su dígito verificador `CTKC54-1`."""
    texto = limpiar(valor).upper()
    if quitar_dv:
        coincidencia = re.fullmatch(r"([A-Z0-9]{6})-(\d)", texto)
        if coincidencia:
            texto = coincidencia.group(1)
    return patente(texto)


def placa_valida(clave):
    return (
        5 <= len(clave) <= 7
        and bool(re.search(r"[A-Z]", clave))
        and bool(re.search(r"\d", clave))
        and not re.fullmatch(r"\d{7,8}[A-Z0-9]", clave)
    )


def año(valor):
    encontrado = re.search(r"(20\d{2}|19\d{2})", limpiar(valor))
    return encontrado.group(1) if encontrado else ""


def resumir_anios(anios):
    """Comprime años consecutivos: 2020,2021,2022 → 2020-2022."""
    numeros = sorted(int(a) for a in anios if str(a).isdigit())
    if not numeros:
        return ""
    partes = []
    inicio = fin = numeros[0]
    for numero in numeros[1:]:
        if numero == fin + 1:
            fin = numero
        else:
            partes.append(str(inicio) if inicio == fin else f"{inicio}-{fin}")
            inicio = fin = numero
    partes.append(str(inicio) if inicio == fin else f"{inicio}-{fin}")
    return ",".join(partes)


def fecha_iso(valor):
    texto = limpiar(valor)
    if not texto:
        return ""
    fecha = pd.to_datetime(texto, errors="coerce", dayfirst=True)
    return "" if pd.isna(fecha) else fecha.strftime("%Y-%m-%d")


def valor_en(fila, alias):
    """Primer campo no vacío entre varios nombres de columna normalizados."""
    for nombre in alias:
        valor = limpiar(fila.get(nombre))
        if valor:
            return valor
    return ""


def extension_recurso(recurso):
    formato = (recurso.get("format") or "").lower()
    url = (recurso.get("url") or "").lower()
    if "csv" in formato or url.endswith(".csv"):
        return "csv"
    if "xlsx" in formato or url.endswith(".xlsx"):
        return "xlsx"
    if "xls" in formato or url.endswith(".xls"):
        return "xls"
    return ""


def descargar(recurso, ext):
    """Descarga con reintentos y caché local."""
    destino = TMP / (recurso["id"] + "." + ext)
    if destino.exists():
        return destino.read_bytes()
    solicitud = Request(recurso["url"], headers={"User-Agent": "Mozilla/5.0"})
    for intento in range(3):
        try:
            with urlopen(solicitud, timeout=240) as respuesta:
                crudo = respuesta.read(80 * 1024 * 1024)
            destino.write_bytes(crudo)
            return crudo
        except Exception:
            if intento == 2:
                raise
            sleep(2)
    raise RuntimeError("No se pudo descargar " + str(recurso.get("url")))


def leer_tabla(crudo, ext):
    """Lee CSV/XLSX con cabeceras en filas intermedias y nombres variables."""
    if ext == "xls" and crudo[:2] == b"PK":
        ext = "xlsx"
    if ext == "csv":
        texto = ""
        for codificacion in ("utf-8-sig", "latin-1", "cp1252"):
            try:
                texto = crudo.decode(codificacion)
                break
            except UnicodeDecodeError:
                continue
        separador = max(",;\t|", key=lambda s: texto[:5000].count(s))
        if texto[:5000].count(separador) == 0:
            separador = ","
        tabla = pd.read_csv(
            io.StringIO(texto),
            sep=separador,
            dtype=str,
            header=None,
            on_bad_lines="skip",
        )
    else:
        motor = "xlrd" if ext == "xls" else "openpyxl"
        tabla = pd.read_excel(
            io.BytesIO(crudo), header=None, dtype=str, engine=motor
        )

    cabecera = None
    for i in range(min(40, len(tabla))):
        celdas = [nombre_columna(x) for x in tabla.iloc[i].to_numpy(dtype=object)]
        if any(
            celda in ALIAS_PLACA or "placa" in celda or "patent" in celda or "matricul" in celda
            for celda in celdas
        ):
            cabecera = i
            break
    if cabecera is None:
        return None

    columnas = []
    vistos = defaultdict(int)
    for valor in tabla.iloc[cabecera].to_numpy(dtype=object):
        nombre = nombre_columna(valor) or "sinnombre"
        vistos[nombre] += 1
        if vistos[nombre] > 1:
            nombre = nombre + "_" + str(vistos[nombre])
        columnas.append(nombre)

    tabla = tabla.iloc[cabecera + 1 :].copy()
    tabla.columns = columnas
    tabla = tabla.dropna(axis=1, how="all")
    tabla = tabla.loc[:, ~tabla.columns.isin(["nan", "sinnombre"])]
    tabla = tabla.loc[:, ~tabla.columns.str.startswith("unnamed")]
    return tabla


def columna_placa(tabla):
    for alias in ("placa", "patente", "matricula", "placapatente", "placapatenteunica"):
        if alias in tabla.columns:
            return alias
    mejor = None
    mejores = 0
    for columna in tabla.columns:
        valores = tabla[columna].dropna().astype(str).head(500).tolist()
        validos = sum(placa_valida(patente(v)) for v in valores)
        if validos > mejores:
            mejor, mejores = columna, validos
    if mejor and mejores >= max(3, len(valores) // 2):
        return mejor
    return None


def licencia(paquete):
    clave = (paquete.get("license_id") or "").lower()
    return LICENCIAS.get(clave, paquete.get("license_title") or clave or "Abierta")


def comuna(paquete):
    titulo = (paquete.get("organization") or {}).get("title", "")
    return re.sub(r"^Municipalidad de\s+", "", titulo, flags=re.I) or titulo


def agregar(grupos, clave, comuna_nombre, licencia_nombre, **campos):
    item = grupos[clave]
    anio_permiso = campos.get("anio_permiso", "")
    if anio_permiso:
        item["anios"].add(anio_permiso)
    item["comunas"].add(
        comuna_nombre + (" " + anio_permiso if anio_permiso else "")
    )
    item["comunas_base"].add(comuna_nombre)
    item["licencias"].add(licencia_nombre)
    if campos.get("vencimiento_permiso"):
        item["vencimientos"].add(campos["vencimiento_permiso"])
    for campo, valor in campos.items():
        if valor and not item["datos"].get(campo):
            item["datos"][campo] = valor


def descubrir_paquetes():
    encontrados = {}
    for consulta in CONSULTAS:
        resultado = api("/package_search?q=" + quote(consulta) + "&rows=1000")
        for paquete in resultado.get("results", []):
            encontrados[paquete["id"]] = paquete

    utiles = []
    for paquete in encontrados.values():
        if not paquete.get("isopen"):
            continue
        org = (paquete.get("organization") or {}).get("title", "")
        if not org.lower().startswith("municipalidad"):
            continue
        texto = paquete.get("title", "") + " " + paquete.get("notes", "")
        if not re.search(r"circulaci[oó]n", texto, re.I):
            continue
        if EXCLUIR.search(texto):
            continue
        utiles.append(paquete)
    return sorted(utiles, key=lambda p: comuna(p).lower() + p.get("title", "").lower())


grupos = defaultdict(
    lambda: {
        "datos": {},
        "comunas": set(),
        "comunas_base": set(),
        "licencias": set(),
        "vencimientos": set(),
        "anios": set(),
    }
)

# Lista estable de patentes del snapshot inicial: hace que el generador sea
# reproducible y no dependa del CSV que él mismo produce.
anteriores = set()
if BASE_PATENTES.exists():
    anteriores = {
        linea.strip()
        for linea in BASE_PATENTES.read_text(encoding="utf-8").splitlines()
        if linea.strip()
    }

paquetes = descubrir_paquetes()
recursos_procesados = 0
comunas_catalogo = set()

for paquete in paquetes:
    nombre_comuna = comuna(paquete)
    comunas_catalogo.add(nombre_comuna)
    licencia_nombre = licencia(paquete)
    anio_fallback = año(paquete.get("title", "") + " " + paquete.get("notes", ""))
    detalle = api("/package_show?id=" + paquete["id"])
    recursos = [
        r
        for r in detalle.get("resources", [])
        if r.get("url") and extension_recurso(r)
        and "informe" not in (r.get("name") or "").lower()
    ]
    for recurso in recursos:
        ext = extension_recurso(recurso)
        try:
            tabla = leer_tabla(descargar(recurso, ext), ext)
        except Exception as error:
            print("omitido", nombre_comuna, recurso.get("name"), type(error).__name__)
            continue
        if tabla is None or tabla.empty:
            continue
        placa_col = columna_placa(tabla)
        if placa_col is None:
            continue
        recursos_procesados += 1
        anio_recurso = año(recurso.get("name", "")) or anio_fallback
        for fila in tabla.to_dict("records"):
            clave = normalizar_placa(
                fila.get(placa_col), quitar_dv=(nombre_comuna == "Pudahuel")
            )
            if not placa_valida(clave):
                continue
            agregar(
                grupos,
                clave,
                nombre_comuna,
                licencia_nombre,
                anio=año(valor_en(fila, ALIAS_ANIO_FAB)),
                anio_permiso=año(valor_en(fila, ALIAS_ANIO_PERMISO)) or anio_recurso,
                tipo_vehiculo=valor_en(fila, ALIAS_TIPO),
                marca=valor_en(fila, ("marca",)),
                modelo=valor_en(fila, ("modelo",)),
                color=valor_en(fila, ("color",)),
                combustible=valor_en(fila, ("combustible",)),
                vencimiento_permiso=fecha_iso(valor_en(fila, ALIAS_VENCIMIENTO)),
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
descartados = 0
comunas_con_datos = set()
for clave in sorted(grupos):
    grupo = grupos[clave]
    datos = grupo["datos"]
    anios = sorted(a for a in grupo["anios"] if a.isdigit())
    # Snapshot ágil: se conservan las patentes de la lista base y las vigentes
    # desde 2024 en adelante. Las más antiguas no justifican millones de filas.
    if clave not in anteriores and not any(int(a) >= 2024 for a in anios):
        descartados += 1
        continue
    comunas_con_datos.update(grupo["comunas_base"])
    comunas_txt = ", ".join(sorted(grupo["comunas_base"]))
    anios_txt = resumir_anios(anios)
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
            "anio_permiso": anios[-1] if anios else datos.get("anio_permiso", ""),
            "tipo_vehiculo": datos.get("tipo_vehiculo", ""),
            "vencimiento_permiso": vencimientos[-1] if vencimientos else "",
            "dueno_actual": "",
            "numero_duenos": "",
            "color": datos.get("color", ""),
            "combustible": datos.get("combustible", ""),
            "vin": "",
            "motor": "",
            "chasis": "",
            "peso_bruto": "",
            "limitaciones_dominio": "",
            "partes": "",
            "fuente": "OFICIAL·datos.gob.cl·" + licencias,
            # Texto breve y repetido: el descargo completo está en la app y
            # en FUENTES_OFICIALES.md (así el CSV cabe en GitHub y carga rápido).
            "observacion": (
                "Pago: " + comunas_txt
                + (" (" + anios_txt + ")" if anios_txt else "")
                + ". Cobertura parcial; no acredita dueño ni registro."
            ),
        }
    )

resultado = pd.DataFrame(filas, columns=CAMPOS)
resultado.to_csv(SALIDA, index=False, encoding="utf-8-sig")

print("paquetes oficiales:", len(paquetes))
print("comunas catalogadas:", len(comunas_catalogo))
print("comunas con patentes:", len(comunas_con_datos), "|", ", ".join(sorted(comunas_con_datos)))
print("recursos procesados:", recursos_procesados)
print("patentes de la lista base:", len(anteriores))
print("patentes antiguas descartadas:", descartados)
print("filas oficiales:", len(resultado))
print("con marca:", int((resultado["marca"] != "").sum()))
print("con modelo:", int((resultado["modelo"] != "").sum()))
print("con vencimiento:", int((resultado["vencimiento_permiso"] != "").sum()))
print("archivo:", SALIDA)
