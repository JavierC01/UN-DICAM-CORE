# UN-DICAM CORE

Herramienta DIC 2D (correlación digital de imágenes) para ensayos mecánicos. Todo se ejecuta desde `main.py`.

## Instalación (una sola vez)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Solo para carga por OCR: instalar [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) y tenerlo en el PATH.

## Uso

```powershell
.venv\Scripts\python main.py
```

El asistente pregunta paso a paso (Enter acepta el valor entre `[corchetes]`):

1. **Identificación de la probeta** (ej. `P-01`) y descripción opcional. Da nombre a la carpeta de resultados y al reporte.
2. **Fuente de imágenes y datos por segundo**: la herramienta detecta si el equipo tiene cámara. Si no hay ninguna,
   la opción "Cámara en vivo" aparece tachada y no se puede elegir.
   - *Archivo de video*: número de la lista de `videos/`, nombre del archivo (con o sin extensión) o ruta completa;
     inicio y fin del análisis en segundos, y **cuántos datos por segundo** se necesitan. El video se descompone
     tomando 1 de cada N frames (p. ej. video a 30 fps y 10 datos/s → 1 de cada 3 frames). Si el cociente no es
     exacto se usa el valor más cercano y se informa.
   - *Cámara en vivo*: se elige la cámara (si hay varias), los datos por segundo y la duración. La captura arranca al
     final del asistente (Enter), se guarda en memoria con el tiempo real de cada imagen y después se analiza.
3. **Tipo de ensayo**: tracción, compresión, flexión, cortante/conexión o pórtico. Solo cambia los valores sugeridos.
4. **Calibración**: marca con el mouse dos puntos cuya distancia real conozcas y escribe esa distancia en mm.
   La herramienta calcula px/mm y muestra la línea para confirmar.
5. **Contorno y malla de Delaunay**: contornea la probeta siguiendo su borde y elige el nivel de detalle (bajo, medio,
   alto, muy alto o una separación en mm). El asistente muestra cuántos nodos tiene cada nivel. Más detalle ubica mejor
   la falla, pero tarda más. Los nodos rojos no se pueden rastrear (poca textura).
6. **Contorno auxiliar**: escribe el desplazamiento máximo esperado en mm, con algo de margen (300 mm sugeridos para un
   pórtico que llega a 250 mm). La herramienta avisa si ese espacio no cabe en la imagen.
7. **Puntos a medir**: marca los puntos que necesites (P1, P2, ...) y elige qué desplazamiento va en la curva:
   horizontal, vertical o resultante. El CSV siempre trae los tres.
8. **Carga**: ninguna, archivo de la máquina (`cargas/`, CSV/TXT/XLSX) u OCR de la pantalla.
9. **Movimiento máximo entre dos imágenes analizadas** (px). Si la probeta se mueve rápido, pide más datos por segundo
   o sube este valor.

En las ventanas: clic izquierdo agrega un punto, clic derecho o Backspace deshace, Enter acepta, R repite la vista previa
y Esc cancela.

Resultados en `resultados/<id>_<fecha>/`: `desplazamientos.xlsx` (un resumen y una hoja por punto con su curva), `resultados.csv`, `resultados.json`, `reporte.pdf`, `resumen.jpg` (curva carga
vs desplazamiento), `malla_inicial.jpg`, `malla_final.jpg` y `config_usada.json`. Para repetir un análisis sin volver a
marcar nada (los `config_usada.json` anteriores a la versión 2 no sirven, porque medían deformaciones):

```powershell
.venv\Scripts\python main.py --config resultados\P-01_20261108_120000\config_usada.json
```

## Cómo funciona

1. **Malla.** Se colocan nodos sobre el contorno, en su interior y en cada punto elegido, y se unen con triangulación de
   Delaunay. Si un lado del contorno no queda como arista, se parte hasta que aparece; así la malla cubre toda la
   probeta sin cruzar huecos. En los nodos del borde solo se comparan los píxeles que pertenecen a la probeta.
2. **Seguimiento.** Cada nodo se compara siempre con la imagen de referencia, pero se busca alrededor de su última
   posición. La plantilla se gira con la rotación local de la malla, porque un pórtico que se desplaza también gira.
3. **Contorno auxiliar.** Es el contorno inicial ampliado hacia afuera. Una lectura fuera de él se descarta, y si la
   probeta se pierde se la busca de nuevo dentro de ese alcance.
4. **Falla.** Si la superficie alrededor de un nodo cambia tanto que ya no se parece a la imagen de referencia, el nodo
   se continúa contra la última imagen en la que se leyó bien. Esas lecturas se marcan como `continuada` porque pueden
   acumular error: si el material se pliega y tapa el punto, siguen la superficie visible en ese lugar.
5. **Resultado.** El desplazamiento de cada punto es el del nodo colocado en él, sin interpolar. Signos: x positivo a la
   derecha, y positivo hacia abajo. Si un punto no se puede leer en una imagen (correlación menor que 0,6), su dato
   queda vacío y se informa en las advertencias.

## Estructura

| Archivo | Contenido |
|---|---|
| `main.py` | Asistente, ejecución y exportación |
| `dic/calibracion.py` | Calibración px ↔ mm con dos puntos de distancia conocida |
| `dic/mallado.py` | Pasos del asistente: contorno, malla, contorno auxiliar y puntos |
| `dic/rastreo.py` | Malla de Delaunay y contorno auxiliar en offset |
| `dic/seguimiento.py` | Seguimiento de los nodos con desplazamientos y giros grandes |
| `dic/correlation.py`, `displacement.py` | ZNCC con máscara (numba) y refinamiento subpíxel |
| `dic/analisis.py` | Análisis completo del video |
| `dic/fuentes.py` | Detección de cámaras, descomposición del video a N datos/s y captura en vivo |
| `dic/ensayos.py` | Valores sugeridos por tipo de ensayo |
| `dic/cargas/` | Importación y sincronización de la carga de la máquina |
| `dic/ocr.py` | Lectura de carga por OCR |
| `dic/mapas.py`, `export.py` | Vistas de la malla y exportación CSV/PDF/JPG |
| `dic/excel.py` | Excel de desplazamientos por punto |
| `dic/interactivo.py`, `consola.py` | Ventanas de marcación y preguntas por consola |
| `tests/` | Pruebas con videos sintéticos (`pip install pytest`, luego `python -m pytest`) |
| `videos/`, `cargas/` | Carpetas sugeridas para los videos y los archivos de la máquina |
