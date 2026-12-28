"""Correlacion ZNCC con mascara: solo cuentan los pixeles del subset que pertenecen a la probeta."""

import cv2
import numpy as np
from numba import njit, prange


def extraer_plantilla(
    imagen: np.ndarray, mascara: np.ndarray, centro: tuple[int, int], subset_size: int, angulo: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Subset de referencia (y su mascara 0/1) girado `angulo` rad, como se veria en la probeta deformada."""
    half = subset_size // 2
    lado = 2 * half + 1
    x, y = centro
    c, s = np.cos(angulo), np.sin(angulo)
    # pixel de salida d -> referencia X + R^T d
    m = np.array([[c, s, x - (c + s) * half], [-s, c, y + (s - c) * half]], dtype=np.float64)
    interpolacion = cv2.INTER_NEAREST if angulo == 0.0 else cv2.INTER_CUBIC
    plantilla = cv2.warpAffine(
        imagen, m, (lado, lado), flags=interpolacion | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    pesos = cv2.warpAffine(mascara, m, (lado, lado), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
    return plantilla.astype(np.float64), (pesos > 0).astype(np.float64)


@njit(cache=True, parallel=True, fastmath=True)
def mapa_correlacion(
    plantilla: np.ndarray, pesos: np.ndarray, imagen_def: np.ndarray, centro: tuple[int, int], search_range: int
) -> np.ndarray:
    """ZNCC de la plantilla en cada posicion a +-search_range px de `centro`.

    Devuelve un mapa [dy, dx]. Las posiciones donde un pixel de la probeta saldria de la imagen, o donde la
    ventana no tiene contraste, valen -1.
    """
    n = pesos.sum()
    t = (plantilla - (plantilla * pesos).sum() / n) * pesos
    norma_t = (t * t).sum()
    lado = 2 * search_range + 1
    mapa = np.full((lado, lado), -1.0)
    alto_s, ancho_s = t.shape
    alto, ancho = imagen_def.shape
    # rectangulo que ocupan los pixeles de la probeta dentro del subset
    f0, f1, c0, c1 = alto_s, -1, ancho_s, -1
    for f in range(alto_s):
        for c in range(ancho_s):
            if pesos[f, c] > 0:
                f0, f1, c0, c1 = min(f0, f), max(f1, f), min(c0, c), max(c1, c)
    x0 = centro[0] - search_range - ancho_s // 2
    y0 = centro[1] - search_range - alto_s // 2
    if norma_t < n or f1 < 0:
        return mapa

    for j in prange(lado):
        y = y0 + j
        if y + f0 < 0 or y + f1 >= alto:
            continue
        for i in range(lado):
            x = x0 + i
            if x + c0 < 0 or x + c1 >= ancho:
                continue
            s1 = s2 = st = 0.0
            for f in range(f0, f1 + 1):
                for c in range(c0, c1 + 1):
                    v = float(imagen_def[y + f, x + c])
                    w = pesos[f, c]
                    s1 += w * v
                    s2 += w * v * v
                    st += t[f, c] * v
            varianza = s2 - s1 * s1 / n
            if varianza >= n:  # menos de 1 nivel de gris de desviacion: zona lisa
                mapa[j, i] = st / np.sqrt(varianza * norma_t)
    return mapa


def pico_entero(mapa: np.ndarray) -> tuple[int, int, float]:
    j, i = np.unravel_index(int(np.argmax(mapa)), mapa.shape)
    return int(i), int(j), float(mapa[j, i])
