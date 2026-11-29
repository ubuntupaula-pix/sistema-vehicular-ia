"""Base local SQLite del sistema vehicular.

Incluye un snapshot de datos abiertos oficiales reales (patentes chilenas con
permiso de circulación pagado, publicados por municipalidades en datos.gob.cl)
y registros sintéticos para probar alertas no disponibles en esos datasets.
También permite importar información que el usuario tenga autorizada desde
CSV/JSON. La clasificación es orientativa: las consultas oficiales completas
deben hacerse en el Registro Civil y Autoseguro (ver README).
"""

import csv
import hashlib
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

try:  # fcntl en Linux/macOS; msvcrt en Windows.
    import fcntl
except ImportError:
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None

BASE_DIR = Path(__file__).resolve().parent
RUTA_DB = BASE_DIR / "data" / "vehiculos.db"
RUTA_OFICIAL = BASE_DIR / "data" / "vehiculos_oficiales.csv"
RUTA_BLOQUEO = BASE_DIR / "data" / "vehiculos.lock"

# El re-sembrado de cientos de miles de filas tarda decenas de segundos. Sin
# estos cerrojos, dos sesiones de Streamlit intentan escribir a la vez y SQLite
# responde "database is locked" (error visto en Streamlit Cloud).
_CERROJO_HILO = threading.RLock()
_CERROJO_PROCESO = None
_INICIALIZADO = False
TIEMPO_ESPERA_SQLITE = 180  # segundos

ESTADOS = (
    "PERMISO_PAGADO_OFICIAL",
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
    "actualizado",
]

CAMPOS_DETALLE = {
    "anio_permiso": "Año del permiso",
    "tipo_vehiculo": "Tipo de vehículo",
    "vencimiento_permiso": "Vencimiento del permiso",
    "dueno_actual": "Dueño actual",
    "numero_duenos": "Número de dueños",
    "color": "Color",
    "combustible": "Combustible",
    "vin": "VIN",
    "motor": "Número de motor",
    "chasis": "Número de chasis",
    "peso_bruto": "Peso bruto vehicular",
    "limitaciones_dominio": "Limitaciones al dominio",
    "partes": "Partes / antecedentes",
}

COLUMNAS_NUEVAS = {
    "anio_permiso": "TEXT NOT NULL DEFAULT ''",
    "tipo_vehiculo": "TEXT NOT NULL DEFAULT ''",
    "vencimiento_permiso": "TEXT NOT NULL DEFAULT ''",
    "dueno_actual": "TEXT NOT NULL DEFAULT ''",
    "numero_duenos": "TEXT NOT NULL DEFAULT ''",
    "color": "TEXT NOT NULL DEFAULT ''",
    "combustible": "TEXT NOT NULL DEFAULT ''",
    "vin": "TEXT NOT NULL DEFAULT ''",
    "motor": "TEXT NOT NULL DEFAULT ''",
    "chasis": "TEXT NOT NULL DEFAULT ''",
    "peso_bruto": "TEXT NOT NULL DEFAULT ''",
    "limitaciones_dominio": "TEXT NOT NULL DEFAULT ''",
    "partes": "TEXT NOT NULL DEFAULT ''",
}

# Datos ficticios para probar la clasificación. Ninguno es un registro real.
# Los nombres de dueño y números de identificación son inventados.
REGISTROS_DEMO = [
    {
        "patente": "AB1234",
        "pais": "CL",
        "estado": "ROBADO",
        "marca": "Toyota",
        "modelo": "Yaris",
        "anio": "2020",
        "dueno_actual": "Dueño Demo Uno (SINTÉTICO)",
        "numero_duenos": "2",
        "color": "Blanco",
        "combustible": "Bencina",
        "vin": "DEMO-VIN-0001",
        "motor": "DEMO-MOTOR-0001",
        "chasis": "DEMO-CHASIS-0001",
        "peso_bruto": "1.200 kg",
        "limitaciones_dominio": "Ninguna registrada en el ejemplo",
        "partes": "Parte policial DEMO-001 (ficticio)",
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
        "dueno_actual": "Dueño Demo Dos (SINTÉTICO)",
        "numero_duenos": "1",
        "color": "Gris",
        "combustible": "Diésel",
        "vin": "DEMO-VIN-0002",
        "motor": "DEMO-MOTOR-0002",
        "chasis": "DEMO-CHASIS-0002",
        "peso_bruto": "1.350 kg",
        "limitaciones_dominio": "Prenda demo (ficticia)",
        "partes": "Sin partes registradas",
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
        "dueno_actual": "Dueño Demo Tres (SINTÉTICO)",
        "numero_duenos": "1",
        "color": "Azul",
        "combustible": "Bencina",
        "vin": "DEMO-VIN-0003",
        "motor": "DEMO-MOTOR-0003",
        "chasis": "DEMO-CHASIS-0003",
        "peso_bruto": "1.100 kg",
        "limitaciones_dominio": "Ninguna registrada en el ejemplo",
        "partes": "Sin partes registradas",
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
        "dueno_actual": "Concesionaria Demo (sin inscripción)",
        "numero_duenos": "0",
        "color": "Negro",
        "combustible": "Eléctrico",
        "vin": "DEMO-VIN-0004",
        "motor": "DEMO-MOTOR-0004",
        "chasis": "DEMO-CHASIS-0004",
        "peso_bruto": "1.900 kg",
        "limitaciones_dominio": "Sin inscripción en la base local",
        "partes": "Sin partes registradas",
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
        "dueno_actual": "Importador Demo (sin inscripción)",
        "numero_duenos": "0",
        "color": "Blanco",
        "combustible": "Eléctrico",
        "vin": "DEMO-VIN-0005",
        "motor": "DEMO-MOTOR-0005",
        "chasis": "DEMO-CHASIS-0005",
        "peso_bruto": "1.830 kg",
        "limitaciones_dominio": "Sin inscripción en la base local",
        "partes": "Sin partes registradas",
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
        "dueno_actual": "Dueño extranjero Demo (SINTÉTICO)",
        "numero_duenos": "1",
        "color": "Rojo",
        "combustible": "Bencina",
        "vin": "DEMO-VIN-0006",
        "motor": "DEMO-MOTOR-0006",
        "chasis": "DEMO-CHASIS-0006",
        "peso_bruto": "1.050 kg",
        "limitaciones_dominio": "Verificar en el país de origen",
        "partes": "Sin partes registradas",
        "fuente": "SINTÉTICO",
        "observacion": "Demo: registro extranjero. Verificar en el país de origen.",
    },
]


@contextmanager
def conexion():
    """Abre una conexión SQLite con espera larga para escrituras lentas."""
    RUTA_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(RUTA_DB, timeout=TIEMPO_ESPERA_SQLITE)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(f"PRAGMA busy_timeout={TIEMPO_ESPERA_SQLITE * 1000}")
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            # Si otra sesión tiene el modo en cambio, se continúa sin WAL.
            pass
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _abrir_cerrojo():
    global _CERROJO_PROCESO
    RUTA_DB.parent.mkdir(parents=True, exist_ok=True)
    if _CERROJO_PROCESO is None or _CERROJO_PROCESO.closed:
        _CERROJO_PROCESO = open(RUTA_BLOQUEO, "a+b")
        if _CERROJO_PROCESO.seek(0, 2) == 0:
            _CERROJO_PROCESO.write(b"0")
            _CERROJO_PROCESO.flush()
    return _CERROJO_PROCESO


def _tomar_cerrojo(archivo):
    if fcntl is not None:
        fcntl.flock(archivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        archivo.seek(0)
        msvcrt.locking(archivo.fileno(), msvcrt.LK_NBLCK, 1)


def _soltar_cerrojo(archivo):
    if fcntl is not None:
        fcntl.flock(archivo.fileno(), fcntl.LOCK_UN)
    else:
        archivo.seek(0)
        msvcrt.locking(archivo.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def _bloqueo_inicializacion():
    """Serializa la siembra entre hilos y entre procesos del servidor."""
    with _CERROJO_HILO:
        if fcntl is None and msvcrt is None:
            yield
            return
        archivo = _abrir_cerrojo()
        limite = time.monotonic() + TIEMPO_ESPERA_SQLITE
        while True:
            try:
                _tomar_cerrojo(archivo)
                break
            except OSError:
                if time.monotonic() >= limite:
                    raise sqlite3.OperationalError(
                        "Otra sesión está actualizando la base. "
                        "Recarga la página en unos segundos."
                    )
                time.sleep(0.25)
        try:
            yield
        finally:
            _soltar_cerrojo(archivo)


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


def cargar_registros_oficiales():
    """Lee el snapshot de datos abiertos oficiales incluido en el repo."""
    if not RUTA_OFICIAL.exists():
        return []
    datos = pd.read_csv(RUTA_OFICIAL, dtype=str, encoding="utf-8-sig")
    for columna in COLUMNAS:
        if columna not in datos.columns:
            datos[columna] = ""
    return datos[COLUMNAS].to_dict("records")


def inicializar_db():
    """Crea tablas, migra versiones anteriores y siembra datos oficiales."""
    global _INICIALIZADO
    if _INICIALIZADO:
        return
    with _bloqueo_inicializacion():
        # Otra sesión pudo terminar mientras esperábamos el cerrojo.
        if _INICIALIZADO:
            return
        _inicializar_db_bloqueado()
        _INICIALIZADO = True


def _inicializar_db_bloqueado():
    """Trabajo real de siembra, ejecutado una sola vez por proceso."""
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
                anio_permiso TEXT NOT NULL DEFAULT '',
                tipo_vehiculo TEXT NOT NULL DEFAULT '',
                vencimiento_permiso TEXT NOT NULL DEFAULT '',
                dueno_actual TEXT NOT NULL DEFAULT '',
                numero_duenos TEXT NOT NULL DEFAULT '',
                color TEXT NOT NULL DEFAULT '',
                combustible TEXT NOT NULL DEFAULT '',
                vin TEXT NOT NULL DEFAULT '',
                motor TEXT NOT NULL DEFAULT '',
                chasis TEXT NOT NULL DEFAULT '',
                peso_bruto TEXT NOT NULL DEFAULT '',
                limitaciones_dominio TEXT NOT NULL DEFAULT '',
                partes TEXT NOT NULL DEFAULT '',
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
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                clave TEXT PRIMARY KEY,
                valor TEXT NOT NULL
            )
            """
        )

        # Base creada con una versión anterior: agrega columnas faltantes.
        existentes = {
            fila["name"]
            for fila in conn.execute("PRAGMA table_info(vehiculos)").fetchall()
        }
        for columna, tipo in COLUMNAS_NUEVAS.items():
            if columna not in existentes:
                conn.execute(
                    f"ALTER TABLE vehiculos ADD COLUMN {columna} {tipo}"
                )

        # Si la base anterior ya tenía las filas de ejemplo, completa los
        # campos nuevos para que los datos de demostración sigan visibles.
        columnas_actualizar = [
            campo for campo in COLUMNAS if campo in REGISTROS_DEMO[0]
        ]
        asignaciones = ", ".join(
            campo + " = :" + campo for campo in columnas_actualizar
        )
        sql_actualizar = (
            "UPDATE vehiculos SET " + asignaciones + " WHERE patente = :patente"
        )
        for demo in REGISTROS_DEMO:
            fila = conn.execute(
                "SELECT fuente, dueno_actual FROM vehiculos WHERE patente = ?",
                (demo["patente"],),
            ).fetchone()
            if (
                fila is not None
                and fila["fuente"] == "SINTÉTICO"
                and not fila["dueno_actual"]
            ):
                conn.execute(sql_actualizar, demo)

        # Ejemplos sintéticos: cubren alertas que no están en los datos abiertos.
        total_inicial = conn.execute(
            "SELECT COUNT(*) FROM vehiculos"
        ).fetchone()[0]
        if total_inicial == 0:
            columnas_demo = [c for c in COLUMNAS if c in REGISTROS_DEMO[0]]
            nombres = ", ".join(columnas_demo)
            marcadores = ", ".join(f":{c}" for c in columnas_demo)
            conn.executemany(
                f"INSERT OR IGNORE INTO vehiculos ({nombres}) VALUES ({marcadores})",
                REGISTROS_DEMO,
            )
            conn.execute(
                """
                INSERT INTO importaciones (nombre, tipo, registros)
                VALUES (?, ?, ?)
                """,
                ("Datos sintéticos iniciales", "SEMILLA", len(REGISTROS_DEMO)),
            )

        # Snapshot oficial real: se agrega también a bases creadas antes.
        # La huella evita que una base ya existente conserve patentes de una
        # versión anterior del CSV cuando Streamlit actualiza solo el código.
        huella = ""
        if RUTA_OFICIAL.exists():
            huella = hashlib.sha256(RUTA_OFICIAL.read_bytes()).hexdigest()
        guardada = conn.execute(
            "SELECT valor FROM metadata WHERE clave = ?",
            ("oficiales_sha256",),
        ).fetchone()
        valor_guardado = guardada["valor"] if guardada else ""
        if huella and huella != valor_guardado:
            oficiales = cargar_registros_oficiales()
            # La fuente real es "OFICIAL·datos.gob.cl·<licencia>".
            conn.execute("DELETE FROM vehiculos WHERE fuente LIKE 'OFICIAL%'")
            valores_oficiales = []
            for item in oficiales:
                valores = _preparar(item, "OFICIAL")
                if valores["patente"]:
                    valores_oficiales.append(valores)
            conn.executemany(_SQL_UPSERT, valores_oficiales)
            ya_importado = conn.execute(
                """
                SELECT 1 FROM importaciones
                WHERE nombre = ? LIMIT 1
                """,
                ("Datos oficiales abiertos (datos.gob.cl)",),
            ).fetchone()
            if not ya_importado:
                conn.execute(
                    """
                    INSERT INTO importaciones (nombre, tipo, registros)
                    VALUES (?, ?, ?)
                    """,
                    ("Datos oficiales abiertos (datos.gob.cl)", "OFICIAL", len(oficiales)),
                )
            conn.execute(
                """
                INSERT INTO metadata (clave, valor) VALUES (?, ?)
                ON CONFLICT(clave) DO UPDATE SET valor = excluded.valor
                """,
                ("oficiales_sha256", huella),
            )


def listar_registros():
    """Devuelve todos los registros como DataFrame."""
    inicializar_db()
    with conexion() as conn:
        filas = conn.execute("SELECT * FROM vehiculos ORDER BY id").fetchall()

    datos = pd.DataFrame([dict(fila) for fila in filas])
    for columna in COLUMNAS:
        if columna not in datos.columns:
            datos[columna] = ""
    return datos[COLUMNAS]


def contar_registros():
    """Cuenta las filas sin construir un DataFrame."""
    inicializar_db()
    with conexion() as conn:
        return conn.execute("SELECT COUNT(*) FROM vehiculos").fetchone()[0]


def resumen_estados():
    """Conteo por estado calculado en SQLite, sin cargar la tabla completa."""
    inicializar_db()
    with conexion() as conn:
        filas = conn.execute(
            "SELECT estado, COUNT(*) AS total FROM vehiculos GROUP BY estado"
        ).fetchall()
    return {fila["estado"]: fila["total"] for fila in filas}


def _condiciones_filtro(patente="", estado="", fuente=""):
    condiciones = []
    parametros = []
    if patente:
        condiciones.append("patente LIKE ?")
        parametros.append(f"%{normalizar_patente(patente)}%")
    if estado and estado != "Todos":
        condiciones.append("estado = ?")
        parametros.append(estado)
    if fuente:
        texto = f"%{str(fuente).strip()}%"
        condiciones.append("(fuente LIKE ? OR observacion LIKE ?)")
        parametros.extend([texto, texto])
    where = (" WHERE " + " AND ".join(condiciones)) if condiciones else ""
    return where, parametros


def contar_registros_filtrados(patente="", estado="", fuente=""):
    """Cuenta los registros que coinciden con los filtros del editor."""
    inicializar_db()
    where, parametros = _condiciones_filtro(patente, estado, fuente)
    with conexion() as conn:
        return conn.execute(
            f"SELECT COUNT(*) FROM vehiculos{where}", parametros
        ).fetchone()[0]


def listar_registros_filtrados(
    patente="", estado="", fuente="", limite=200, desplazamiento=0
):
    """Devuelve una página corta para mostrar en la interfaz."""
    inicializar_db()
    where, parametros = _condiciones_filtro(patente, estado, fuente)
    columnas = ", ".join(COLUMNAS)
    with conexion() as conn:
        filas = conn.execute(
            f"SELECT {columnas} FROM vehiculos{where} "
            "ORDER BY id LIMIT ? OFFSET ?",
            (*parametros, int(limite), int(desplazamiento)),
        ).fetchall()
    return pd.DataFrame([dict(fila) for fila in filas], columns=COLUMNAS)


def exportar_csv(ruta):
    """Escribe la tabla completa en CSV sin cargarla toda en memoria."""
    inicializar_db()
    columnas = ", ".join(COLUMNAS)
    with conexion() as conn, open(
        ruta, "w", encoding="utf-8-sig", newline=""
    ) as salida:
        escritor = csv.writer(salida)
        escritor.writerow(COLUMNAS)
        for fila in conn.execute(
            f"SELECT {columnas} FROM vehiculos ORDER BY id"
        ):
            escritor.writerow([fila[columna] or "" for columna in COLUMNAS])
    return ruta


def eliminar_registros(patentes):
    """Elimina las patentes indicadas, normalizadas como claves de búsqueda."""
    claves = list(dict.fromkeys(
        clave for clave in (normalizar_patente(p) for p in patentes) if clave
    ))
    if not claves:
        return 0
    inicializar_db()
    with conexion() as conn:
        conn.executemany(
            "DELETE FROM vehiculos WHERE patente = ?",
            [(clave,) for clave in claves],
        )
    return len(claves)


def _texto(valor, defecto=""):
    if valor is None:
        return defecto
    try:
        if pd.isna(valor):
            return defecto
    except (TypeError, ValueError):
        pass
    return str(valor)


def _registro_no_encontrado(clave, observacion):
    registro = {campo: "" for campo in COLUMNAS_NUEVAS}
    registro.update({
        "id": None,
        "encontrado": False,
        "patente": clave,
        "pais": "",
        "estado": "DESCONOCIDO",
        "marca": "",
        "modelo": "",
        "anio": "",
        "fuente": "",
        "observacion": observacion,
        "actualizado": "",
    })
    return registro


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
        **{campo: _texto(item.get(campo)) for campo in COLUMNAS_NUEVAS},
        "fuente": _texto(item.get("fuente"), str(nombre_fuente)),
        "observacion": _texto(item.get("observacion")),
    }


_CAMPOS_UPSERT = [
    "patente",
    "pais",
    "estado",
    "marca",
    "modelo",
    "anio",
    *COLUMNAS_NUEVAS.keys(),
    "fuente",
    "observacion",
]

_NOMBRES_UPSERT = ", ".join(_CAMPOS_UPSERT)
_MARCADORES_UPSERT = ", ".join(":" + campo for campo in _CAMPOS_UPSERT)
_ACTUALIZACIONES_UPSERT = ", ".join(
    campo + " = excluded." + campo
    for campo in _CAMPOS_UPSERT
    if campo != "patente"
)

_SQL_UPSERT = f"""
INSERT INTO vehiculos ({_NOMBRES_UPSERT})
VALUES ({_MARCADORES_UPSERT})
ON CONFLICT(patente) DO UPDATE SET
    {_ACTUALIZACIONES_UPSERT},
    actualizado = CURRENT_TIMESTAMP
"""


def consultar_vehiculo(patente):
    """Busca una patente en la base local. Nunca afirma estado oficial."""
    clave = normalizar_patente(patente)
    inicializar_db()

    if not clave:
        return _registro_no_encontrado(
            "", "No se ingresó una patente válida."
        )

    with conexion() as conn:
        fila = conn.execute(
            "SELECT * FROM vehiculos WHERE patente = ?", (clave,)
        ).fetchone()

    if fila is None:
        return _registro_no_encontrado(
            clave,
            "Sin coincidencia en la base local. Esto NO significa que el "
            "vehículo esté sin registrar: verifica con fuentes oficiales.",
        )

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
    """Actualiza o inserta solo las filas entregadas; conserva las demás."""
    inicializar_db()

    if isinstance(registros, pd.DataFrame):
        items = registros.to_dict("records")
    else:
        items = list(registros or [])

    guardados = 0
    vistos = set()
    valores_editados = []
    for item in items:
        if not hasattr(item, "get"):
            continue
        valores = _preparar(item, "EDICIÓN MANUAL")
        patente = valores["patente"]
        if not patente or patente in vistos:
            continue
        vistos.add(patente)
        valores_editados.append(valores)
        guardados += 1

    if valores_editados:
        with conexion() as conn:
            conn.executemany(_SQL_UPSERT, valores_editados)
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
