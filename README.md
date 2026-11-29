# Sistema inteligente de control vehicular

Prototipo de visión por computador con Streamlit: detección de vehículos con YOLO11,
reconocimiento de patentes con RapidOCR (modelos incluidos en el paquete, sin descargas
en tiempo de ejecución) y clasificación contra una base de datos local SQLite que puedes
editar y ampliar. La base incluye un snapshot de **datos abiertos oficiales reales** de
patentes chilenas (permisos de circulación municipales), gratuitos y conservados dentro
del repositorio.

## Cámaras: foto y video en vivo

- **Cámara web o móvil** usa `st.camera_input`: tomas una foto y la app la analiza.
- **Cámara en vivo (OCR continuo)** mantiene el video abierto en el navegador con
  `getUserMedia`, captura un cuadro cada 1–5 segundos (configurable) y ejecuta el mismo
  pipeline de detección + OCR + consulta oficial en el servidor. Muestra la última
  patente, su confianza, la clasificación y las patentes vistas en la sesión. Puedes
  forzar una lectura con **📸 Leer ahora** y liberar la cámara con **■ Detener**.
- El flujo en vivo usa un componente Streamlit v2 (`st.components.v2.component`) dentro
  de un `st.fragment`: cada cuadro actualiza solo el panel de cámara, sin recargar la
  tabla de más de 115.000 registros ni reiniciar el resto de la app.

El navegador solo permite la cámara en HTTPS (Streamlit Cloud cumple esto). Si solicita
permiso, acéptalo. En móvil se solicita la cámara trasera (`facingMode: environment`).

## Lectura de patentes en Chile y el mundo

- Detecta vehículos (auto, moto, bus, camión y tren) y asocia cada patente al vehículo
  que la contiene.
- Usa el detector de placas y, si no encuentra ninguna, busca OCR en la parte baja de
  cada vehículo (activable con **Búsqueda intensiva de patentes**). Si tampoco hay
  resultado, aplica OCR de respaldo a toda la imagen con un umbral más permisivo:
  así una foto de cámara con la placa legible igual puede consultarse.
- Reconoce formatos chilenos clásicos y nuevos, Mercosur/Brasil, Unión Europea,
  Reino Unido, Norteamérica y un formato internacional genérico.
- Corrige confusiones típicas del OCR (`O/0`, `I/1`, `B/8`, `Z/2`) y elimina prefijos
  de país escritos delante de la placa (por ejemplo `CL AB1234`). La corrección
  prioriza los formatos chilenos: `AB191O` se convierte en `AB1910` en vez de
  quedarse como un formato extranjero aproximado.
- El alfabeto latino integrado cubre Chile, América, Europa y Oceanía. Los modelos
  vienen dentro de `rapidocr-onnxruntime` (Apache-2.0), así que no se descarga nada en
  runtime y no se necesita clave ni conexión externa para leer una patente.
- La patente leída se clasifica contra la base local SQLite y se muestra con enlaces
  de verificación oficial (Chile: Autoseguro y Registro Civil).
- Hay cuatro formas de consultar: foto con la cámara/subir foto del vehículo,
  **video en vivo con OCR continuo**, subir una **foto de la patente** (solo OCR, sin
  detector de vehículos), o escribir la patente en **Consulta directa por patente**.
- En todos los casos se muestran los datos disponibles en la base local.

El OCR no es infalible: verifica siempre la lectura y toda coincidencia con fuentes
oficiales.

## Base de datos local y clasificación

**No existe una API pública gratuita y sin clave con las patentes de todos los
vehículos de Chile ni del mundo.** Ese registro sería un conjunto masivo de datos
personales y no está disponible de forma abierta. Por eso la app no promete cobertura
global: usa una base **local** en `data/vehiculos.db` (SQLite), sin servicios de pago
ni claves.

- Tabla `vehiculos`: `patente`, `pais`, `estado`, `marca`, `modelo`, `anio`,
  `anio_permiso`, `tipo_vehiculo`, `vencimiento_permiso`, `dueno_actual`,
  `numero_duenos`, `color`, `combustible`, `vin`, `motor`, `chasis`, `peso_bruto`,
  `limitaciones_dominio`, `partes`, `fuente`, `observacion`, `actualizado`. La patente
  es única y se normaliza (mayúsculas, sin guiones ni espacios). Las columnas nuevas
  se agregan automáticamente a bases anteriores.
- Tabla `importaciones`: historial de cargas.
- Estados de clasificación: `PERMISO_PAGADO_OFICIAL`, `REGISTRADO`, `ROBADO`,
  `TAG_IMPAGO`, `NUEVO_SIN_REGISTRO`, `REGISTRADO_EXTRANJERO` y `DESCONOCIDO`.
- Si una patente **no** está en la base, el mensaje es explícito: *"Sin coincidencia
  en la base local. NO significa que el vehículo esté sin registrar"*.
- La app se siembra con **datos oficiales abiertos reales** y, además, con algunos
  registros **sintéticos** (incluye autos nuevos sin registro) marcados con fuente
  `SINTÉTICO`. Estos últimos no son datos reales y sirven solo para probar alertas
  que no aparecen en los datasets abiertos.
- En la sección **Base de datos local** puedes:
  - editar, agregar y borrar filas con `st.data_editor` y guardar en SQLite;
  - importar CSV/JSON con las columnas anteriores (las patentes repetidas se
    actualizan);
  - descargar la base en CSV y consultar el historial de importaciones.
- `data/vehiculos.csv` es un archivo de ejemplo para probar la importación.

### Datos oficiales abiertos reales (gratuitos y conservados en el repo)

`data/vehiculos_oficiales.csv` contiene **115.075 patentes chilenas reales** obtenidas
de datos abiertos oficiales publicados por municipalidades en
[datos.gob.cl](https://datos.gob.cl/). El snapshot se guarda dentro del repositorio,
así que sigue disponible aunque el portal cambie de dirección: es una copia local con
licencia abierta, sin claves ni pagos.

| Comuna | Dataset | Licencia | Campos reales incorporados |
|---|---|---|---|
| Angol | [Permisos de Circulación 2014](https://datos.gob.cl/dataset/580f58eb-b84a-4b55-94b2-127b926d0b84) | CC BY | patente, tipo de vehículo, marca, modelo, año del permiso |
| Cochamó | [Permisos de Circulación 2025](https://datos.gob.cl/dataset/9334b99a-c57a-46a9-83b6-aec39250d1d9) | PDDL | patente, tipo de vehículo, año del permiso |
| Purranque | [Permisos de Circulación a junio 2025](https://datos.gob.cl/dataset/a1190ee4-22cd-4ef9-a231-64c1806c918f) | CC0 | patente, año del permiso, vencimiento |
| Pudahuel (Gran Santiago) | [Permisos de Circulación 2020–2026](https://datos.gob.cl/dataset/a00ac17a-c264-443a-8c0f-dbcc24c6851c) | CC BY | patente, marca, modelo, año de fabricación, año del permiso, tipo, color, vencimiento |

Detalle de procedencia, transformación y límites: [`data/FUENTES_OFICIALES.md`](data/FUENTES_OFICIALES.md).
Para regenerar el snapshot cuando haya nuevas publicaciones: `python generar_oficiales.py`
(requiere internet; sobrescribe `data/vehiculos_oficiales.csv`).

**Qué significa `PERMISO_PAGADO_OFICIAL`:** existe un pago de permiso de circulación
registrado en esa comuna y año según el dato abierto oficial. **No** significa que el
vehículo esté inscrito en el Registro Civil, ni revela su dueño, VIN o motor.

**Límites:** cobertura parcial (cuatro comunas, incluida Pudahuel en el Gran Santiago,
y períodos concretos). Una patente que no
aparezca no está "sin registrar": solo significa que no está en este snapshot.
El dueño real, los dueños anteriores y las limitaciones al dominio solo se obtienen
mediante el Certificado de Anotaciones Vigentes del Registro Civil (de pago).

### Datos del vehículo

Al consultar una patente se muestran, cuando existen en la base local: dueño actual,
marca, modelo, año de fabricación, año del permiso, tipo de vehículo, vencimiento
del permiso, número de dueños, color, combustible, VIN, motor, chasis, peso bruto,
limitaciones al dominio y partes/antecedentes.

Estos datos son **informativos** y solo aparecen si están cargados en la base. Las
patentes oficiales reales entregan marca, modelo, tipo y año del permiso cuando el
snapshot lo contiene (Pudahuel también aporta año de fabricación, color y vencimiento); los ejemplos
sintéticos entregan el resto de campos para probar la interfaz. No hay una API abierta
que entregue el dueño real de cualquier patente. En Chile, el dueño actual, los dueños
anteriores y las limitaciones se
obtienen en el **Certificado de Anotaciones Vigentes** del Registro Civil (de pago, sin
Clave Única); la app abre el enlace para solicitarlo.

### Persistencia y verificaciones oficiales

El archivo SQLite se crea en el equipo donde corre la app. En local los cambios
persisten; en Streamlit Cloud el sistema de archivos es efímero y el archivo se
reinicia al redesplegar, así que descarga el CSV si quieres conservar tus datos.

La clasificación es orientativa. Para confirmar cualquier resultado, consulta:

- Robos/encargos en Chile: https://www.autoseguro.gob.cl/consultas/vehiculos-robados/
- Registro de vehículos en Chile: http://www.registrocivil.cl/principal/canal-tramites/vehiculos-multas-y-conductores
- Certificados en línea (Anotaciones Vigentes, padrón): https://www.registrocivil.cl/certificados
- Otros países: autoridad de tránsito/registro local (Interpol solo mantiene una base
  policial no pública: https://www.interpol.int/How-we-work/Databases/Stolen-and-recovered-motor-vehicles)

## Ejecutar en local

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app_vehiculos.py
```

## Despliegue

- Reproducción pública: https://github.com/ubuntupaula-pix/sistema-vehicular-ia
- Streamlit Cloud (app principal): https://appvehiculospy-3h99reicopkhczv63qumpp.streamlit.app/
- Vercel: entrada pública que redirige a Streamlit Cloud, porque Vercel no soporta el
  servidor WebSocket persistente que necesita Streamlit.

## Datos

`data/vehiculos.db` se genera automáticamente con el snapshot oficial real
(`data/vehiculos_oficiales.csv`) más unos pocos registros sintéticos. El archivo `.db`
se ignora en Git porque se recrea al iniciar; las copias estables y versionadas son
`data/vehiculos_oficiales.csv` (datos abiertos oficiales) y `data/vehiculos.csv`
(ejemplo de importación). Cualquier coincidencia debe verificarse manualmente en las
fuentes gubernamentales.
