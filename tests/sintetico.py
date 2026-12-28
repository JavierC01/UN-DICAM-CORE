"""Videos sinteticos de movimiento conocido: un medio portico (columna + viga) que gira alrededor de su base."""

import math
from pathlib import Path

import cv2
import numpy as np

ANCHO, ALTO = 900, 760
PX_POR_MM = 0.5
BASE = (300.0, 700.0)  # articulacion en la base de la columna
CONTORNO = [(260, 700), (260, 100), (700, 100), (700, 180), (340, 180), (340, 700)]
FPS = 10.0


def _textura(semilla: int, media: int) -> np.ndarray:
    ruido = np.random.default_rng(semilla).normal(size=(ALTO, ANCHO))
    ruido = cv2.GaussianBlur(ruido, (0, 0), 1.6)
    return np.clip(media + 45 * ruido / ruido.std(), 0, 255).astype(np.uint8)


def poligono(contorno=CONTORNO) -> list[dict[str, float]]:
    return [{"x": float(x), "y": float(y)} for x, y in contorno]


def giro(angulo: float) -> np.ndarray:
    """Matriz 2x3 que gira `angulo` rad alrededor de la base (x a la derecha, y hacia abajo)."""
    c, s = math.cos(angulo), math.sin(angulo)
    bx, by = BASE
    return np.array([[c, -s, bx - c * bx + s * by], [s, c, by - s * bx - c * by]])


def imagen(angulo: float, dano: float = 0.0, centro: dict[str, float] | None = None) -> np.ndarray:
    """Portico girado sobre un fondo fijo con otra textura.

    `dano` (0 a 1) reemplaza poco a poco la textura alrededor de `centro`, como una falla que destruye la superficie.
    """
    m = giro(angulo)
    mascara = np.zeros((ALTO, ANCHO), np.uint8)
    cv2.fillPoly(mascara, [np.array(CONTORNO, np.int32)], 255)
    textura = _textura(1, 140)
    if dano:
        y, x = np.mgrid[0:ALTO, 0:ANCHO]
        peso = dano * (np.hypot(x - centro["x"], y - centro["y"]) < 45)
        textura = (textura * (1 - peso) + _textura(3, 140) * peso).astype(np.uint8)
    pieza = cv2.warpAffine(textura, m, (ANCHO, ALTO), flags=cv2.INTER_CUBIC)
    donde = cv2.warpAffine(mascara, m, (ANCHO, ALTO), flags=cv2.INTER_NEAREST)
    return np.where(donde > 0, pieza, _textura(2, 90))


def desplazamiento_mm(punto: dict[str, float], angulo: float) -> tuple[float, float]:
    x, y = giro(angulo) @ np.array([punto["x"], punto["y"], 1.0])
    return (x - punto["x"]) / PX_POR_MM, (y - punto["y"]) / PX_POR_MM


def angulo_para(desplazamiento_x_mm: float, punto: dict[str, float]) -> float:
    """Giro que lleva `punto` a ese desplazamiento horizontal."""
    a, b = 0.0, 0.6
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if desplazamiento_mm(punto, m)[0] < desplazamiento_x_mm else (a, m)
    return a


def escribir_video(ruta: Path, angulos: list[float]) -> None:
    video = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (ANCHO, ALTO))
    assert video.isOpened()
    for a in angulos:
        video.write(cv2.cvtColor(imagen(a), cv2.COLOR_GRAY2BGR))
    video.release()
