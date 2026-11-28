# Sistema inteligente de control vehicular

Prototipo de visión por computador con Streamlit: detección de vehículos con YOLO11,
reconocimiento de patentes con EasyOCR y consulta de una base de datos demostrativa de
TAG impago y vehículos robados.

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
- La base de datos de TAG/robo es solo de demostración y contiene patentes chilenas:
  una patente extranjera se lee, pero se muestra como "sin registro".

El OCR no es infalible: verifica siempre la lectura y toda coincidencia con fuentes
oficiales.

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

`data/vehiculos.csv` contiene registros ficticios con fines de demostración. No son
registros oficiales y cualquier coincidencia debe verificarse manualmente.
