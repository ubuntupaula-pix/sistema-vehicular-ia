"""Base local SQLite del sistema vehicular.

No contiene datos oficiales ni los sustituye. Se siembra con registros
sintéticos y permite importar información que el usuario tenga autorizada
desde CSV/JSON. Las consultas oficiales deben hacerse en las fuentes
gubernamentales correspondientes (ver README).
"""

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RUTA_DB = BASE_DIR / "data" / "vehiculos.db"

ESTADOS = (
    "REGISTRADO",
    "ROBADO",
    "TAG_IMPAGO",
    "NUEVO_SIN_REGISTRO",
    "REGISTRADO_EXTRANJERO",
    "DESCONOCIDO",
)

COLUMNAS = [
    "id",
    "patente",
    "pais",
    "estado",
    "marca",
    "modelo",
    "anio",
    "fuente",
    "observacion",
    "actualizado",
]

# Datos ficticios para probar la clasificación. Ninguno es un registro real.
REGISTROS_DEMO = [
    {
        "patente": "AB1234",
        "pais": "CL",
        "estado": "ROBADO",
        "marca": "Toyota",
        "modelo": "Yaris",
        "anio": "2020",
        "fuente": "SINTÉTICO",
        "observacion": "Demo: alerta de robo. Verificar en Autoseguro.",
    },
    {
        "patente": "ABCD12",
        "pais": "CL",
        "estado": "TAG_IMPAGO",
        "marca": "Volkswagen",
        "modelo": "Polo",
        "anio": "2019",
        "fuente": "SINTÉTICO",
        "observacion": "Demo: TAG impago. Verificar con el concesionario.",
    },
    {
        "patente": "CD5678",
        "pais": "CL",
        "estado": "REGISTRADO",
        "marca": "Renault",
        "modelo": "Clio",
        "anio": "2021",
        "fuente": "SINTÉTICO",
        "observacion": "Demo: registrado, sin alertas en la base local.",
    },
    {
        "patente": "AB12CD",
        "pais": "CL",
        "estado": "NUEVO_SIN_REGISTRO",
        "marca": "BYD",
        "modelo": "Dolphin",
        "anio": "2026",
        "fuente": "SINTÉTICO",
        "observacion": "Demo: auto nuevo sin inscripción en la base local.",
    },
    {
        "patente": "EF34GH",
        "pais": "CL",
        "estado": "NUEVO_SIN_REGISTRO",
        "marca": "Tesla",
        "modelo": "Model 3",
        "anio": "2026",
        "fuente": "SINTÉTICO",
        "observacion": "Demo: auto nuevo sin inscripción en la base local.",
    },
    {
        "patente": "ABC1D23",
        "pais": "BR",
        "estado": "REGISTRADO_EXTRANJERO",
        "marca": "Fiat",
        "modelo": "Mobi",
        "anio": "2023",
        "fuente": "SINTÉTICO",
        "observacion": "Demo: registro extranjero. Verificar en el país de origen.",
    },
]


@contextmanager
def conexion():
    """Abre una conexión SQLite segura para cada operación."""
    RUTA_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(RUTA_DB, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def normalizar_patente(patente):
    """Clave de comparación: mayúsculas y solo caracteres alfanuméricos."""
    if patente is None:
        return ""
    try:
        if pd.isna(patente):
            return ""
    except (TypeError, ValueError):
        pass
    return re.sub(r"[^A-Z0-9]", "", str(patente).upper())


def inicializar_db():
    """Crea las tablas y siembra datos sintéticos solo si está vacía."""
    with conexion() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vehiculos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patente TEXT NOT NULL UNIQUE,
                pais TEXT NOT NULL DEFAULT '',
                estado TEXT NOT NULL DEFAULT 'DESCONOCIDO',
                marca TEXT NOT NULL DEFAULT '',
                modelo TEXT NOT NULL DEFAULT '',
                anio TEXT NOT NULL DEFAULT '',
                fuente TEXT NOT NULL DEFAULT '',
                observacion TEXT NOT NULL DEFAULT '',
                actualizado TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS importaciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT NOT NULL,
                tipo TEXT NOT NULL,
                registros INTEGER NOT NULL,
                fecha TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        total = conn.execute("SELECT COUNT(*) FROM vehiculos").fetchone()[0]
        if total == 0:
            conn.executemany(
                """
                INSERT INTO vehiculos
                    (patente, pais, estado, marca, modelo, anio, fuente, observacion)
                VALUES
                    (:patente, :pais, :estado, :marca, :modelo, :anio,
                     :fuente, :observacion)
                """,
                REGISTROS_DEMO,
            )
            conn.execute(
                """
                INSERT INTO importaciones (nombre, tipo, registros)
                VALUES (?, ?, ?)
                """,
                ("Datos sintéticos iniciales", "SEMILLA", len(REGISTROS_DEMO)),
            )


def listar_registros():
    """Devuelve todos los registros como DataFrame."""
    inicializar_db()
    with conexion() as conn:
        filas = conn.execute(
            """
            SELECT id, patente, pais, estado, marca, modelo, anio, fuente,
                   observacion, actualizado
            FROM vehiculos
            ORDER BY id
            """
        ).fetchall()
    return pd.DataFrame([dict(fila) for fila in filas], columns=COLUMNAS)


def _texto(valor, defecto=""):
    if valor is None:
        return defecto
    try:
        if pd.isna(valor):
            return defecto
    except (TypeError, ValueError):
        pass
    return str(valor)


def _preparar(item, nombre_fuente):
    estado = _texto(item.get("estado"), "DESCONOCIDO").upper()
    if estado not in ESTADOS:
        estado = "DESCONOCIDO"
    return {
        "patente": normalizar_patente(item.get("patente", "")),
        "pais": _texto(item.get("pais")).upper(),
        "estado": estado,
        "marca": _texto(item.get("marca")),
        "modelo": _texto(item.get("modelo")),
        "anio": _texto(item.get("anio")),
        "fuente": _texto(item.get("fuente"), str(nombre_fuente)),
        "observacion": _texto(item.get("observacion")),
    }


_SQL_UPSERT = """
INSERT INTO vehiculos
    (patente, pais, estado, marca, modelo, anio, fuente, observacion)
VALUES
    (:patente, :pais, :estado, :marca, :modelo, :anio, :fuente, :observacion)
ON CONFLICT(patente) DO UPDATE SET
    pais = excluded.pais,
    estado = excluded.estado,
    marca = excluded.marca,
    modelo = excluded.modelo,
    anio = excluded.anio,
    fuente = excluded.fuente,
    observacion = excluded.observacion,
    actualizado = CURRENT_TIMESTAMP
"""


def consultar_vehiculo(patente):
    """Busca una patente en la base local. Nunca afirma estado oficial."""
    clave = normalizar_patente(patente)
    inicializar_db()

    if not clave:
        return {
            "encontrado": False,
            "patente": "",
            "pais": "",
            "estado": "DESCONOCIDO",
            "marca": "",
            "modelo": "",
            "anio": "",
            "fuente": "",
            "observacion": "No se ingresó una patente válida.",
            "actualizado": "",
        }

    with conexion() as conn:
        fila = conn.execute(
            "SELECT * FROM vehiculos WHERE patente = ?", (clave,)
        ).fetchone()

    if fila is None:
        return {
            "encontrado": False,
            "patente": clave,
            "pais": "",
            "estado": "DESCONOCIDO",
            "marca": "",
            "modelo": "",
            "anio": "",
            "fuente": "",
            "observacion": (
                "Sin coincidencia en la base local. Esto NO significa que el "
                "vehículo esté sin registrar: verifica con fuentes oficiales."
            ),
            "actualizado": "",
        }

    registro = dict(fila)
    registro["encontrado"] = True
    return registro


def importar_registros(registros, nombre="importación", tipo="CSV"):
    """Importa/actualiza registros autorizados y devuelve un resumen."""
    inicializar_db()
    insertados = 0
    actualizados = 0

    with conexion() as conn:
        for item in registros or []:
            if not hasattr(item, "get"):
                continue
            valores = _preparar(item, str(nombre))
            if not valores["patente"]:
                continue

            existe = conn.execute(
                "SELECT 1 FROM vehiculos WHERE patente = ?",
                (valores["patente"],),
            ).fetchone()
            conn.execute(_SQL_UPSERT, valores)

            if existe:
                actualizados += 1
            else:
                insertados += 1

        total = insertados + actualizados
        conn.execute(
            """
            INSERT INTO importaciones (nombre, tipo, registros)
            VALUES (?, ?, ?)
            """,
            (str(nombre), str(tipo), total),
        )

    return {
        "insertados": insertados,
        "actualizados": actualizados,
        "total": total,
    }


def guardar_ediciones(registros):
    """Reemplaza la tabla con el contenido editado y devuelve el total."""
    inicializar_db()

    if isinstance(registros, pd.DataFrame):
        items = registros.to_dict("records")
    else:
        items = list(registros or [])

    guardados = 0
    with conexion() as conn:
        conn.execute("DELETE FROM vehiculos")
        vistos = set()

        for item in items:
            if not hasattr(item, "get"):
                continue
            valores = _preparar(item, "EDICIÓN MANUAL")
            patente = valores["patente"]
            if not patente or patente in vistos:
                continue
            vistos.add(patente)
            conn.execute(_SQL_UPSERT, valores)
            guardados += 1

        conn.execute(
            """
            INSERT INTO importaciones (nombre, tipo, registros)
            VALUES (?, ?, ?)
            """,
            ("Edición manual", "EDITOR", guardados),
        )

    return guardados


def listar_importaciones(limite=10):
    """Historial de cargas realizadas."""
    inicializar_db()
    with conexion() as conn:
        filas = conn.execute(
            """
            SELECT nombre, tipo, registros, fecha
            FROM importaciones
            ORDER BY id DESC
            LIMIT ?
            """,
            (limite,),
        ).fetchall()
    return pd.DataFrame(
        [dict(fila) for fila in filas],
        columns=["nombre", "tipo", "registros", "fecha"],
    )
