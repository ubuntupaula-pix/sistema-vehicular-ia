# Fuentes oficiales del archivo `vehiculos_oficiales.csv`

Snapshot generado el **28-11-2026** desde el Portal de Datos Abiertos del Estado de Chile
（`datos.gob.cl`). Se conserva dentro del repositorio para que los datos sigan
disponibles aunque el portal cambie de URL: es una copia local con licencia abierta.

| Comuna | Dataset | Licencia | Campos usados |
|---|---|---|---|
| Angol | [Permisos de Circulación 2014](https://datos.gob.cl/dataset/580f58eb-b84a-4b55-94b2-127b926d0b84) | CC BY | `Placa`, `Tipo de Vehiculo`, `Marca`, `Modelo`, `Año` |
| Cochamó | [Permisos de Circulación 2025](https://datos.gob.cl/dataset/9334b99a-c57a-46a9-83b6-aec39250d1d9) | PDDL (Open Data Commons) | `PATENTE`, `TIPO VEHICULO`, `AÑO DEL PERMISO` |
| Purranque | [Permisos de Circulación a junio 2025](https://datos.gob.cl/dataset/a1190ee4-22cd-4ef9-a231-64c1806c918f) | CC0 | `placa`, `año_permiso`, `FECHA_VENCIMIENTO` |
| Pudahuel (Gran Santiago) | [Permisos de Circulación 2020–2026](https://datos.gob.cl/dataset/a00ac17a-c264-443a-8c0f-dbcc24c6851c) | CC BY | placa, marca, modelo, año de fabricación, año del permiso, tipo, color, vencimiento (25 CSV) |

## Transformación aplicada

- La app guarda la huella SHA256 del CSV en la base SQLite. Si el snapshot cambia,
  reemplaza solo las filas oficiales para que Streamlit Cloud use siempre la versión
  versionada en el repositorio, sin borrar importaciones propias.
- Una fila por patente (`115.075` patentes únicas); si una patente aparece en varias
  comunas/años se conservan todos los años y comunas en `observacion`.
- Las patentes se normalizan a mayúsculas sin guiones ni espacios. En Pudahuel solo se
  recorta el dígito verificador cuando la placa tiene seis caracteres y un sufijo
  `-\d` (por ejemplo `CTKC54-1` → `CTKC54`); en Angol se conservan todos los dígitos
  (`AB-1910` → `AB1910`).
- `anio_permiso` es el **año del permiso de circulación**, no el año de fabricación.
  `anio` (año de fabricación) se completa cuando el dato oficial lo entrega, como en
  las series de Pudahuel.
- `estado = PERMISO_PAGADO_OFICIAL`: significa únicamente que existe un pago de
  permiso de circulación en esa comuna/año según datos abiertos oficiales.
- **No se incluyen nombres, RUT, direcciones ni códigos de pago** de personas.

## Límites

- Cobertura **parcial**: solo Angol, Cochamó, Purranque y Pudahuel (Gran Santiago),
  con períodos específicos. Una patente ausente no implica que el vehículo esté sin
  registrar.
- No entrega dueño, número de dueños, VIN, motor, chasis ni limitaciones al dominio.
  Esos datos solo los entrega el **Certificado de Anotaciones Vigentes** del Registro
  Civil (de pago, por patente): https://www.registrocivil.cl/certificados
- Para encargos por robo: https://www.autoseguro.gob.cl/consultas/vehiculos-robados/

## Atribución

Datos de las municipalidades de Angol y Pudahuel (CC BY), Cochamó (PDDL) y Purranque
(CC0), publicados en datos.gob.cl. Se acredita la fuente en cada fila del CSV
(`fuente`) y en el README del proyecto.
