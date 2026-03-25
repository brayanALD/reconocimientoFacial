# ReconocimientoFacial

Aplicacion Python ligera para detectar rostros desconocidos desde una camara IP,
mostrar el video en escritorio y guardar snapshots locales de alertas.

## Requisitos

- Python 3.11 o 3.12 recomendado
- Camara IP (idealmente RTSP; tambien puede funcionar con MJPEG/HTTP)
- Windows con webcam/camara accesible por red local

Nota importante:
- `face_recognition` depende de `dlib` y suele dar problemas en Python 3.13+.
- En esta maquina se detecto Python 3.14, por lo que para modo real de reconocimiento conviene instalar Python 3.11 o 3.12.

## Instalacion

1. Abre una terminal en la carpeta del proyecto:
   `C:\Users\ASUS\Desktop\ProyectosPersonales\ReconocimientoFacial`
2. (Opcional) crea un entorno virtual:
   - `python -m venv .venv`
   - `.venv\Scripts\activate`
3. Instala dependencias:
   - `pip install -r requirements.txt`

Nota:
- `requirements.txt` fija `setuptools<81` para evitar un problema de compatibilidad de `face_recognition_models` con `pkg_resources`.
- `numpy` queda fijado en `<2` para evitar fallos nativos con `dlib/face_recognition` en Windows.

## Estructura principal

- `app.py`: loop principal de video + UI + overlays
- `config.py`: ajustes de conexion, rendimiento y modelos
- `camera/stream.py`: conexion a camara con reconexion/fallback
- `recognition/engine.py`: deteccion y matching facial local
- `alerts/snapshot.py`: guardado de snapshots con cooldown
- `smoke_test.py`: prueba de humo sin camara real
- `data/known_faces`: fotos de personas conocidas
- `data/unknown_captures`: evidencias de desconocidos

## Configuracion inicial

Edita `config.py` antes de correr:

- `camera_url`: URL principal de la camara IP.
  - Ejemplo RTSP: `rtsp://usuario:clave@192.168.1.50:554/stream1`
- `camera_fallback_urls`: URLs alternativas si la principal falla.
  - Ejemplo: `("http://192.168.1.50:8080/video",)`
- `match_tolerance`: sensibilidad de reconocimiento.
  - Menor valor => mas estricto (menos falsos conocidos)
  - Mayor valor => mas flexible (mas riesgo de falsos conocidos)
- `detection_model`: `hog` para CPU modesta.
- `encoding_model`: `small` para reducir carga.
- `frame_skip`: procesa 1 de cada N frames (rendimiento).
- `resize_width`: ancho maximo de inferencia.
- `unknown_cooldown_seconds`: segundos entre snapshots de desconocidos.

## Cargar rostros conocidos

Guarda una imagen por persona dentro de `data/known_faces`:

- `ana.jpg`
- `carlos.png`
- `persona_3.jpeg`

Recomendaciones:
- Imagen frontal del rostro
- Buena iluminacion
- Evitar fondos muy cargados
- Idealmente una sola cara por imagen

## Ejecucion

- `python app.py`
- `python app.py --camera-url "rtsp://usuario:clave@IP:554/stream1"`
- `python app.py --headless --max-frames 300`

Controles:
- Presiona `q` para cerrar la app.

## Prueba de humo

Puedes validar el flujo base sin camara ni dependencias pesadas:

- `python smoke_test.py`
- o `python app.py --smoke-test`

La prueba verifica:
- loop principal de monitoreo
- deteccion de evento desconocido
- cooldown anti-spam
- guardado local de evidencia de prueba

## Ajustes recomendados para i3 + 8GB RAM

Valores iniciales ya optimizados para equipo modesto:

- `frame_skip = 4`
- `resize_width = 640`
- `model='hog'` en deteccion (CPU-friendly)
- `unknown_cooldown_seconds = 12`

Si notas uso alto de CPU:
- Sube `frame_skip` a `5` o `6`
- Baja `resize_width` a `480` o `512`

Si notas poco reconocimiento:
- Mejora fotos en `known_faces`
- Ajusta `match_tolerance` a `0.48 - 0.55`

## Troubleshooting rapido

- **No conecta a la camara**
  - Verifica IP, usuario, clave y puerto
  - Prueba URL RTSP en VLC
  - Agrega una URL de fallback en `camera_fallback_urls`

- **La app dice que faltan dependencias**
  - Instala Python 3.11 o 3.12
  - Crea un entorno virtual nuevo
  - Ejecuta `pip install -r requirements.txt`

- **face_recognition pide instalar face_recognition_models aunque ya esta instalado**
  - Reinstala usando `pip install -r requirements.txt`
  - Confirma que el entorno use `setuptools<81`

- **No reconoce a personas conocidas**
  - Reemplaza imagen por una mas nitida/frontal
  - Confirma que la imagen contenga una cara detectable

- **Guarda demasiadas capturas**
  - Incrementa `unknown_cooldown_seconds`

## Estado actual

- Conectividad de camara con reconexion y fallback: listo
- Reconocimiento facial local: listo
- Alertas con snapshot anti-spam: listo
- UI de escritorio simple: listo
- Smoke test local sin camara: listo
