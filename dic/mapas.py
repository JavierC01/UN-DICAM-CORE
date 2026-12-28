"""Vistas de la malla sobre la imagen, para comprobar que el seguimiento no se solto de la probeta."""

from pathlib import Path

import cv2
import numpy as np

from dic.interactivo import dibujar_malla
from dic.rastreo import ContornoAuxiliar, GeometriaMalla


def guardar_vista(
    imagen: np.ndarray,
    geometria: GeometriaMalla,
    auxiliar: ContornoAuxiliar,
    nombres: list[str],
    lecturas: list | None,
    ruta: Path,
) -> None:
    """Malla inicial (lecturas=None) o deformada, con el contorno auxiliar y los puntos elegidos."""
    vista = dibujar_malla(imagen, geometria, auxiliar, nombres, lecturas)
    # imencode + write_bytes: cv2.imwrite falla en Windows con rutas que tienen tildes
    ruta.write_bytes(cv2.imencode(".jpg", vista, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
