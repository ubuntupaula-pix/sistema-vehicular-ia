# Fuentes oficiales del archivo `vehiculos_oficiales.csv`

Snapshot generado el **28-11-2026** desde el Portal de Datos Abiertos del Estado de Chile
([`datos.gob.cl`](https://datos.gob.cl/)). Se conserva dentro del repositorio para que los
datos sigan disponibles aunque el portal cambie de URL: es una copia local con licencia
abierta, sin claves ni pagos.

## Descubrimiento automático (API oficial)

`generar_oficiales.py` consulta la API CKAN oficial `https://datos.gob.cl/api/3/action`
(con `package_search`, `package_show` y descarga de recursos) con tres búsquedas:
`permisos de circulacion`, `patentes de circulacion` y `circulacion vehicular`.
De los resultados conserva solo paquetes con `isopen = True`, organización que empieza
con `Municipalidad` y texto sobre circulación; excluye patentes comerciales, de
alcoholes, profesionales, industriales, minas, aguas, CIPAM y patentes municipales
(neutrales, no vehiculares).

- **251 paquetes abiertos** y **337 recursos** CSV/XLSX/XLS procesados.
- **24 comunas catalogadas** y **22 comunas con patentes extraídas**.
- **1.106.995 patentes** en el descubrimiento completo; el snapshot publicado conserva
  **461.066 patentes únicas**.

### Comunas con patentes (22)

Angol, Arica, Calbuco, Cañete, Cochamó, Curacautín, Frutillar, La Serena, Laja, Maule,
Perquenco, Peñalolén, Pinto, Pudahuel, Puerto Octay, Purranque, Rauco, Río Ibáñez,
San Felipe, San Rosendo, Santa Juana y Talca.

Las 24 comunas catalogadas incluyen además **Huechuraba** y **La Reina**, cuyos paquetes
no entregaron patentes aprovechables (cabeceras sin columna de placa o recursos sin
datos), por lo que no aparecen en el CSV.

### Situación de Santiago y Las Condes

- **Pudahuel:** 99.992 patentes (Gran Santiago).
- **Peñalolén:** 3.811 patentes (Gran Santiago).
- **Las Condes:** sin datos. Su portal de open data mantiene la capa
  `permisos_de_circulacion` (id 77) con `publicado: NO`, `structure: null` y
  `sample_data: null`; no hay CSV, XLS ni API abierta de permisos de circulación.
  La consulta de su sitio web no es una API pública documentada, así que no se usa.
- **Autoseguro:** la app enlaza a `https://www.autoseguro.gob.cl/` para consultar
  encargo por robo en Las Condes y todo Chile. Es gratuita y oficial, pero no es un
  dataset ni una API abierta: el formulario usa reCAPTCHA y token anti-forgery, así
  que no se extraen ni almacenan datos. Solo entrega encargo por robo, no dueño,
  permiso de circulación ni historial.
- No existe una API oficial nacional gratuita y sin clave con todas las patentes de
  Chile; el Registro Civil y Autoseguro no ofrecen ese reemplazo masivo y abierto.

## Transformación aplicada

- **Filtro reproducible:** se conservan las patentes de `patentes_base.txt` (las 115.075
  del snapshot inicial) y toda patente con permiso **2024 o posterior**. Se descartaron
  658.507 placas antiguas: el descubrimiento completo es demasiado grande para el
  repositorio y para el plan gratuito de Streamlit Cloud. El generador es idempotente:
  la lista base es un archivo estable, no el CSV que él mismo escribe.
- Una fila por patente; años consecutivos se resumen en rangos (por ejemplo
  `2020-2026`) y comunas/años se indican en `observacion`.
- Se normalizan mayúsculas y se quitan guiones/espacios. **Solo en Pudahuel** se recorta
  el dígito verificador de placas tipo `CTKC54-1` → `CTKC54`; en el resto se conservan
  todos los dígitos (`AB-1910` → `AB1910`, `BBHG60-7` → `BBHG607`).
- `anio` es el año de fabricación cuando la fuente lo entrega; `anio_permiso` es el
  último año de permiso detectado. `vencimiento_permiso` se convierte a ISO.
- `estado = PERMISO_PAGADO_OFICIAL`: significa únicamente que existe un pago de permiso
  de circulación en esa comuna/año según datos abiertos oficiales.
- **Privacidad:** no se incluyen nombres, RUT, direcciones, pagos, motor, chasis, VIN ni
  dueños. Las columnas personales están vacías en las 461.066 filas. La validación no
  encontró correos, teléfonos, URLs ni direcciones; los únicos textos con forma de RUT
  son modelos de camión (`15.180-4800 M.M.` y `OTU1-120-2700`).
- La app guarda la huella SHA256 del CSV en SQLite. Si el snapshot cambia, reemplaza
  solo las filas oficiales (`fuente LIKE 'OFICIAL%'`) sin borrar importaciones propias.

## Límites

- Cobertura **parcial**: 22 comunas, con foco en permisos 2024-2026. Una patente ausente
  no implica que el vehículo esté sin registrar.
- No entrega dueño, número de dueños, VIN, motor, chasis ni limitaciones al dominio.
  Esos datos solo los entrega el **Certificado de Anotaciones Vigentes** del Registro
  Civil (de pago, por patente): https://www.registrocivil.cl/certificados
- Para encargos por robo: https://www.autoseguro.gob.cl/consultas/vehiculos-robados/

## Atribución

Datos abiertos de municipalidades chilenas publicados en `datos.gob.cl`, bajo licencias
CC BY, CC0, PDDL, ODC BY, ODbL, GFDL y otras licencias abiertas (según el paquete).
Se acredita la fuente y la licencia en cada fila del CSV (`fuente`).
