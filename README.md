# Sistema inteligente de control vehicular

Prototipo de visión por computador con Streamlit: detección de vehículos con YOLO11,
reconocimiento de patentes con EasyOCR y consulta de una base de datos demostrativa de
TAG impago y vehículos robados.

## Cámara del móvil

La app usa `st.camera_input`, que abre la cámara del dispositivo cuando se accede desde
un teléfono. El navegador solo permite la cámara en HTTPS, por eso la app se sirve desde
Streamlit Cloud (HTTPS). Si el navegador solicita permiso, acepta el acceso a la cámara.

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
