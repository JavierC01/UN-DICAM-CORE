"""Exportacion de resultados. Todas las salidas incluyen los metadatos de reproducibilidad del analisis."""

import io
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table

NOMBRE_COMPONENTE = {"x": "horizontal", "y": "vertical", "resultante": "resultante"}
MARCAS = "os^Dv*XP"


def exportar_csv(data: dict) -> str:
    """Tabla por imagen; los metadatos van como comentarios '#' al inicio (pandas.read_csv(comment='#'))."""
    encabezado = [f"# {linea}" for linea in json.dumps(data["metadatos"], ensure_ascii=False, indent=1).splitlines()]
    encabezado += [f"# ADVERTENCIA: {a}" for a in data["advertencias"]]
    filas = []
    for f in data["frames"]:
        fila = {"frame": f["frame"], "tiempo_s": f["tiempo_s"], "carga_N": f["carga_n"]}
        for nombre, p in f["puntos"].items():
            fila |= {
                f"{nombre}_ux_mm": p["x"],
                f"{nombre}_uy_mm": p["y"],
                f"{nombre}_resultante_mm": p["resultante"],
                f"{nombre}_correlacion": p["coef_correlacion"],
                f"{nombre}_lectura": p["lectura"],
            }
        filas.append(
            fila
            | {
                "correlacion_malla": f["coef_correlacion"],
                "nodos_perdidos": f["nodos_perdidos"],
                "nodos_continuados": f["nodos_continuados"],
            }
        )
    return "\n".join(encabezado) + "\n" + pd.DataFrame(filas).to_csv(index=False)


def figura_curvas(data: dict) -> bytes:
    """Carga vs desplazamiento, una curva por punto. Sin carga, desplazamiento vs tiempo."""
    con_carga = data["carga"]["fuente"] != "ninguna"
    desplazamiento = f"Desplazamiento {NOMBRE_COMPONENTE[data['componente']]} [mm]"
    tiempos = [f["tiempo_s"] for f in data["frames"]]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    hay_datos = False
    for n, curva in enumerate(data["curvas_carga_desplazamiento"]):
        x, y = (curva["x"], curva["y"]) if con_carga else (tiempos, curva["x"])
        hay_datos |= any(math.isfinite(a) and math.isfinite(b) for a, b in zip(x, y))
        # los datos faltantes (NaN) cortan la linea: no se une lo que no se midio
        ax.plot(x, y, marker=MARCAS[n % len(MARCAS)], markersize=3.5, linewidth=1.4, label=curva["punto"])
    if hay_datos:
        ax.legend(title="Punto", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Sin datos validos", ha="center", va="center", transform=ax.transAxes, color="red")
    ax.set_title("Carga - desplazamiento" if con_carga else "Desplazamiento - tiempo (sin carga)")
    ax.set_xlabel(desplazamiento if con_carga else "Tiempo [s]")
    ax.set_ylabel("Carga [N]" if con_carga else desplazamiento)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="jpg", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


def exportar_jpg(data: dict, carpeta: Path) -> bytes:
    """Una sola imagen con la curva arriba y la malla inicial y final abajo."""
    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(2, 1, 1)
    ax.imshow(plt.imread(io.BytesIO(figura_curvas(data)), format="jpg"))
    ax.axis("off")
    for i, (vista, titulo) in enumerate(zip(data["vistas"], ("Malla inicial y contorno auxiliar", "Malla en la ultima imagen"))):
        ax = fig.add_subplot(2, 2, 3 + i)
        ax.imshow(plt.imread(carpeta / vista))
        ax.set_title(titulo, fontsize=10)
        ax.axis("off")
    meta = data["metadatos"]
    fig.suptitle(
        f"UN-DICAM {meta['software']['version']} · {meta['fecha_utc']} · video sha256 {str(meta['video'].get('sha256'))[:12]}",
        fontsize=9,
    )
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="jpg", dpi=110)
    plt.close(fig)
    return buffer.getvalue()


def _fmt(valor, decimales: int = 4) -> str:
    return "sin dato" if valor is None or not math.isfinite(valor) else f"{valor:.{decimales}g}"


def exportar_pdf(data: dict, carpeta: Path, nombre_proyecto: str) -> bytes:
    estilos = getSampleStyleSheet()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, title=f"UN-DICAM {nombre_proyecto}")
    ancho = A4[0] - 3.6 * cm
    historia = [Paragraph(f"Reporte DIC 2D - {nombre_proyecto}", estilos["Title"])]

    carga, ensayo = data["carga"], data["metadatos"]["ensayo"]
    resumen = [
        f"Ensayo: {ensayo['nombre']}",
        f"Fuente de carga: {carga['fuente']} ({carga['frames_con_carga']} de {len(data['frames'])} imagenes con carga)",
        f"Carga maxima: {_fmt(data['carga_max_n'])} N",
        f"Coeficiente de correlacion medio: {_fmt(data['coef_correlacion_medio'], 3)}",
        "Signos: x positivo hacia la derecha, y positivo hacia abajo.",
    ]
    historia += [Paragraph("Resumen", estilos["Heading2"])] + [Paragraph(t, estilos["Normal"]) for t in resumen]

    filas = [["Punto", "x maximo [mm]", "y maximo [mm]", "Resultante maxima [mm]"]]
    filas += [[n, _fmt(m["x"]), _fmt(m["y"]), _fmt(m["resultante"])] for n, m in data["desplazamiento_max_mm"].items()]
    tabla = Table(filas, hAlign="LEFT")
    tabla.setStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)])
    historia += [Paragraph("Desplazamiento maximo por punto", estilos["Heading2"]), tabla]

    if data["advertencias"]:
        historia.append(Paragraph("Advertencias", estilos["Heading2"]))
        historia += [Paragraph(f"• {escape(a)}", estilos["Normal"]) for a in data["advertencias"]]

    historia += [
        Paragraph("Curva", estilos["Heading2"]),
        Image(io.BytesIO(figura_curvas(data)), width=ancho, height=ancho * 0.6),
        Paragraph("Malla inicial y en la ultima imagen", estilos["Heading2"]),
    ]
    historia += [Image(str(carpeta / v), width=ancho * 0.75, height=ancho * 0.6, kind="proportional") for v in data["vistas"]]

    historia += [
        Spacer(1, 0.4 * cm),
        Paragraph("Metadatos de reproducibilidad", estilos["Heading2"]),
        Preformatted(json.dumps(data["metadatos"], ensure_ascii=False, indent=1), estilos["Code"]),
    ]
    doc.build(historia)
    return buffer.getvalue()
