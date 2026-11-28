# Sistema inteligente de control vehicular

Prototipo de visión por computador con Streamlit: detección de vehículos con YOLO11,
reconocimiento de patentes con EasyOCR y clasificación contra una base de datos local
SQLite que puedes editar y ampliar con información autorizada.

## Cámara del móvil

La app usa `st.camera_input`, que abre la cámara del dispositivo cuando se accede desde
un teléfono. El navegador solo permite la cámara en HTTPS, por eso la app se sirve desde
Streamlit Cloud (HTTPS). Si el navegador solicita permiso, acepta el acceso a la cámara.

## Lectura de patentes en Chile y el mundo

- Detecta vehículos (auto, moto, bus, camión y tren) y asocia cada patente al vehículo
  que la contiene.
- Usa el detector de placas y, si no encuentra ninguna, busca OCR en la parte baja de
  cada vehículo (activable con **Búsqueda intensiva de patentes**).
- Reconoce formatos chilenos clásicos y nuevos, Mercosur/Brasil, Unión Europea,
  Reino Unido, Norteamérica y un formato internacional genérico.
- Corrige confusiones típicas del OCR (`O/0`, `I/1`, `B/8`, `Z/2`) y elimina prefijos
  de país escritos delante de la placa (por ejemplo `CL AB1234`).
- El alfabeto latino es el predeterminado y cubre Chile, América, Europa y Oceanía.
  En el sidebar se pueden elegir alfabetos cirílico, chino/japonés/coreano y árabe;
  los modelos adicionales se descargan la primera vez que se seleccionan.
- La patente leída se clasifica contra la base local SQLite y se muestra con enlaces
  de verificación oficial (Chile: Autoseguro y Registro Civil).
- Hay tres formas de consultar: tomar foto con la cámara/subir foto del vehículo,
  subir una **foto de la patente** (solo OCR, sin detector de vehículos), o escribir
  la patente directamente en **Consulta directa por patente**.
- En los tres casos se muestran los datos del vehículo disponibles en la base local.

El OCR no es infalible: verifica siempre la lectura y toda coincidencia con fuentes
oficiales.

## Base de datos local y clasificación

**No existe una API pública gratuita y sin clave con las patentes de todos los
vehículos de Chile ni del mundo.** Ese registro sería un conjunto masivo de datos
personales y no está disponible de forma abierta. Por eso la app no promete cobertura
global: usa una base **local** en `data/vehiculos.db` (SQLite), sin servicios de pago
ni claves.

- Tabla `vehiculos`: `patente`, `pais`, `estado`, `marca`, `modelo`, `anio`,
  `dueno_actual`, `numero_duenos`, `color`, `combustible`, `vin`, `motor`, `chasis`,
  `peso_bruto`, `limitaciones_dominio`, `partes`, `fuente`, `observacion`,
  `actualizado`. La patente es única y se normaliza (mayúsculas, sin guiones ni
  espacios). Las columnas nuevas se agregan automáticamente a bases anteriores.
- Tabla `importaciones`: historial de cargas.
- Estados de clasificación: `REGISTRADO`, `ROBADO`, `TAG_IMPAGO`,
  `NUEVO_SIN_REGISTRO`, `REGISTRADO_EXTRANJERO` y `DESCONOCIDO`.
- Si una patente **no** está en la base, el mensaje es explícito: *"Sin coincidencia
  en la base local. NO significa que el vehículo esté sin registrar"*.
- La app se siembra con registros **sintéticos** (incluye autos nuevos sin registro)
  marcados con fuente `SINTÉTICO`. No son datos reales.
- En la sección **Base de datos local** puedes:
  - editar, agregar y borrar filas con `st.data_editor` y guardar en SQLite;
  - importar CSV/JSON con las columnas anteriores (las patentes repetidas se
    actualizan);
  - descargar la base en CSV y consultar el historial de importaciones.
- `data/vehiculos.csv` es un archivo de ejemplo para probar la importación.

### Datos del vehículo

Al consultar una patente se muestran, cuando existen en la base local: dueño actual,
marca, modelo, año de fabricación, número de dueños, color, combustible, VIN, motor,
chasis, peso bruto, limitaciones al dominio y partes/antecedentes.

Estos datos son **informativos** y solo aparecen si están cargados en la base (los
ejemplos son ficticios). No hay una API abierta que entregue el dueño real de cualquier
patente. En Chile, el dueño actual, los dueños anteriores y las limitaciones se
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

`data/vehiculos.db` se genera automáticamente con registros sintéticos. No contiene
datos oficiales y cualquier coincidencia debe verificarse manualmente. El archivo se
ignora en Git para no versionar información personal; `data/vehiculos.csv` sirve solo
como ejemplo de importación.
