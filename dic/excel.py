"""Excel de desplazamientos: una hoja de resumen y una hoja por punto, con su curva como grafico editable."""

import io
import math
import re

from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ENCABEZADO = PatternFill("solid", fgColor="D9E2F3")
COLUMNAS = [
    "Imagen", "Tiempo [s]", "Carga [N]", "Desplaz. horizontal [mm]", "Desplaz. vertical [mm]", "Resultante [mm]",
    "Correlacion", "Tipo de lectura",
]
COLUMNA_COMPONENTE = {"x": 4, "y": 5, "resultante": 6}
COLORES = ("1F77B4", "FF7F0E", "2CA02C", "D62728", "9467BD", "8C564B", "E377C2", "7F7F7F")


def _celda(valor):
    """Excel no admite NaN: un dato faltante es una celda vacia."""
    return None if valor is None or (isinstance(valor, float) and not math.isfinite(valor)) else valor


def _nombre_hoja(nombre: str, usados: set[str]) -> str:
    base = re.sub(r"[\[\]:*?/\\']", "_", nombre).strip()[:28] or "Punto"
    hoja, n = base, 2
    while hoja.lower() in usados:
        hoja, n = f"{base}~{n}", n + 1
    usados.add(hoja.lower())
    return hoja


def _encabezar(hoja, fila: int, columnas: int) -> None:
    for c in range(1, columnas + 1):
        celda = hoja.cell(fila, c)
        celda.font, celda.fill = Font(name="Calibri", bold=True), ENCABEZADO
        celda.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")


def _grafico(titulo: str, eje_x: str, eje_y: str) -> ScatterChart:
    g = ScatterChart()
    g.title, g.style, g.height, g.width = titulo, 2, 10, 18
    g.x_axis.title, g.y_axis.title = eje_x, eje_y
    g.x_axis.delete = g.y_axis.delete = False
    g.x_axis.number_format = g.y_axis.number_format = "General"
    g.x_axis.tickLblPos = g.y_axis.tickLblPos = "low"
    g.display_blanks = "gap"
    return g


def exportar_excel(data: dict, id_probeta: str = "") -> bytes:
    meta = data["metadatos"]
    con_carga = data["carga"]["fuente"] != "ninguna"
    componente = COLUMNA_COMPONENTE[data["componente"]]
    ejes = (COLUMNAS[componente - 1], COLUMNAS[2]) if con_carga else (COLUMNAS[1], COLUMNAS[componente - 1])
    titulo = "Carga - desplazamiento" if con_carga else "Desplazamiento - tiempo"

    libro = Workbook()
    resumen = libro.active
    resumen.title = "Resumen"
    for fila in (
        ("Probeta", id_probeta),
        ("Ensayo", meta["ensayo"]["nombre"]),
        ("Fecha (UTC)", meta["fecha_utc"]),
        ("Carga maxima [N]", _celda(data["carga_max_n"])),
        ("Signos", "horizontal positivo hacia la derecha; vertical positivo hacia abajo"),
    ):
        resumen.append(fila)
        resumen.cell(resumen.max_row, 1).font = Font(name="Calibri", bold=True)
    resumen.append(())
    resumen.append(
        ("Punto", "Maximo horizontal [mm]", "Maximo vertical [mm]", "Resultante maxima [mm]", "Lecturas directas",
         "Lecturas continuadas", "Sin lectura")
    )
    _encabezar(resumen, resumen.max_row, 7)

    general = _grafico(titulo, *ejes)
    usados = {"resumen"}
    for n, (nombre, maximos) in enumerate(data["desplazamiento_max_mm"].items()):
        hoja = libro.create_sheet(_nombre_hoja(nombre, usados))
        hoja.append(COLUMNAS)
        _encabezar(hoja, 1, len(COLUMNAS))
        tipos = {"directa": 0, "continuada": 0, "sin lectura": 0}
        for f in data["frames"]:
            p = f["puntos"][nombre]
            tipos[p["lectura"]] += 1
            valores = (f["frame"], f["tiempo_s"], f["carga_n"], p["x"], p["y"], p["resultante"], p["coef_correlacion"])
            hoja.append([*map(_celda, valores), p["lectura"]])
        ultima = hoja.max_row
        for c, formato in ((2, "0.00"), (3, "0.0"), (4, "0.000"), (5, "0.000"), (6, "0.000"), (7, "0.000")):
            for fila in range(2, ultima + 1):
                hoja.cell(fila, c).number_format = formato
        for c in range(1, len(COLUMNAS) + 1):
            hoja.column_dimensions[get_column_letter(c)].width = 17
        hoja.row_dimensions[1].height = 32
        hoja.freeze_panes = "A2"
        hoja.auto_filter.ref = hoja.dimensions

        columna_x, columna_y = (componente, 3) if con_carga else (2, componente)
        propio = _grafico(f"{nombre}: {titulo.lower()}", *ejes)
        propio.legend = None
        for grafico in (propio, general):
            serie = Series(
                Reference(hoja, min_col=columna_y, min_row=2, max_row=ultima),
                Reference(hoja, min_col=columna_x, min_row=2, max_row=ultima),
                title=nombre,
            )
            serie.marker.symbol = "none"
            serie.smooth = False
            serie.graphicalProperties.line.solidFill = COLORES[n % len(COLORES)]
            serie.graphicalProperties.line.width = 19000
            grafico.series.append(serie)
        hoja.add_chart(propio, "J2")
        resumen.append([nombre, *(_celda(maximos[c]) for c in ("x", "y", "resultante")), *tipos.values()])
        for c in (2, 3, 4):
            resumen.cell(resumen.max_row, c).number_format = "0.000"

    resumen.append(())
    notas = ["Lectura continuada: la superficie cambio tanto que se comparo con una imagen reciente y no con la inicial."]
    for nota in notas + [f"Advertencia: {a}" for a in data["advertencias"]]:
        resumen.append((nota,))
        fila = resumen.max_row
        resumen.merge_cells(start_row=fila, start_column=1, end_row=fila, end_column=7)
        resumen.cell(fila, 1).alignment = Alignment(wrap_text=True, vertical="top")
        resumen.row_dimensions[fila].height = 15 * (1 + len(nota) // 105)
    resumen.column_dimensions["A"].width = 20
    for c in "BCDEFG":
        resumen.column_dimensions[c].width = 16
    resumen.add_chart(general, "I2")

    buffer = io.BytesIO()
    libro.save(buffer)
    return buffer.getvalue()
