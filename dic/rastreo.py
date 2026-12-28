"""Geometria del analisis: malla de Delaunay de la probeta y contorno auxiliar en offset.

Los nodos se colocan sobre el contorno marcado, en su interior y en cada punto elegido por el usuario. La
triangulacion de Delaunay se ajusta al contorno: si un lado del contorno no aparece como arista, se parte por la
mitad hasta que aparece. Asi la malla cubre toda la probeta y nunca cruza huecos o esquinas entrantes.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from matplotlib.tri import Triangulation

Punto = dict[str, float]

FRACCION_MINIMA = 0.2  # parte del subset que debe caer dentro de la probeta (una esquina recta tiene ~0.25)
CONTRASTE_MINIMO = 3.0  # desviacion estandar minima del subset, en niveles de gris
MAX_NODOS = 3000


def generar_mascara(ancho: int, alto: int, puntos: list[Punto]) -> np.ndarray:
    poligono = np.array([[(int(round(p["x"])), int(round(p["y"]))) for p in puntos]], dtype=np.int32)
    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    cv2.fillPoly(mascara, poligono, 255)
    return mascara


def area_poligono(puntos: list[Punto]) -> float:
    x = np.array([p["x"] for p in puntos])
    y = np.array([p["y"] for p in puntos])
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _se_cruza(vertices: list[tuple[int, int]]) -> bool:
    """True si dos lados no contiguos del poligono se tocan."""
    lado = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    en_caja = lambda a, b, c: min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
    n = len(vertices)
    for i in range(n):
        a, b = vertices[i], vertices[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = vertices[j], vertices[(j + 1) % n]
            s1, s2, s3, s4 = lado(a, b, c), lado(a, b, d), lado(c, d, a), lado(c, d, b)
            if s1 != s2 and s3 != s4:
                return True
            if (s1 == 0 and en_caja(a, b, c)) or (s2 == 0 and en_caja(a, b, d)):
                return True
    return False


NIVELES_DETALLE = {"bajo": 80, "medio": 200, "alto": 500, "muy_alto": 1000}  # nodos aproximados


def separacion_para(poligono: list[Punto], detalle: str) -> int:
    """Separacion entre nodos (px) que da aproximadamente los nodos del nivel de detalle."""
    # en una red de triangulos equilateros de lado s, cada nodo ocupa s^2 * sqrt(3) / 2
    return max(5, round(math.sqrt(area_poligono(poligono) / NIVELES_DETALLE[detalle] * 2 / math.sqrt(3))))


# ----------------------------------------------------------------------------- malla de Delaunay

@dataclass(frozen=True)
class GeometriaMalla:
    nodos: list[Punto]
    validos: list[bool]  # el nodo tiene suficiente probeta y textura alrededor para rastrearlo
    triangulos: list[tuple[int, int, int]]
    borde: list[int]  # nodos del contorno, en orden
    puntos: list[int]  # nodo que corresponde a cada punto elegido por el usuario
    mascara: np.ndarray = field(repr=False)

    def vecinos(self) -> list[list[int]]:
        conjuntos: list[set[int]] = [set() for _ in self.nodos]
        for tri in self.triangulos:
            for i in tri:
                conjuntos[i].update(tri)
        return [sorted(c - {i}) for i, c in enumerate(conjuntos)]


def _delaunay(nodos: list[tuple[int, int]]) -> np.ndarray:
    xy = np.array(nodos, dtype=np.float64)
    try:
        return Triangulation(xy[:, 0], xy[:, 1]).triangles
    except (ValueError, RuntimeError) as exc:
        raise ValueError("No se pudo triangular la region marcada") from exc


def mallar_delaunay(
    poligono: list[Punto], paso_px: float, puntos: list[Punto] | None = None
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]], list[int], list[int]]:
    """Malla de Delaunay ajustada al contorno. Devuelve (nodos, triangulos, nodos del borde en orden, nodo de cada punto)."""
    if paso_px < 3:
        raise ValueError("La separacion entre nodos debe ser de al menos 3 px")
    vertices: list[tuple[int, int]] = []
    for p in poligono:
        v = (int(round(p["x"])), int(round(p["y"])))
        if v not in vertices:
            vertices.append(v)
    if len(vertices) < 3 or _se_cruza(vertices):
        raise ValueError("El contorno se cruza a si mismo o tiene menos de 3 puntos distintos; marcalo en orden")
    if area_poligono(poligono) / paso_px**2 > MAX_NODOS:
        raise ValueError(f"La malla tendria mas de {MAX_NODOS} nodos; aumenta la separacion")

    nodos: list[tuple[int, int]] = []
    indice: dict[tuple[int, int], int] = {}

    def agregar(x: float, y: float) -> int:
        clave = (int(round(x)), int(round(y)))
        if clave not in indice:
            indice[clave] = len(nodos)
            nodos.append(clave)
        return indice[clave]

    borde: list[int] = []
    for (ax, ay), (bx, by) in zip(vertices, vertices[1:] + vertices[:1]):
        partes = max(1, round(math.hypot(bx - ax, by - ay) / paso_px))
        for k in range(partes):
            i = agregar(ax + (bx - ax) * k / partes, ay + (by - ay) * k / partes)
            if i not in borde:
                borde.append(i)

    contorno = np.array(vertices, dtype=np.float32)
    distancia = lambda x, y: cv2.pointPolygonTest(contorno, (float(x), float(y)), True)
    elegidos = []
    for n, p in enumerate(puntos or [], 1):
        if distancia(p["x"], p["y"]) < -1:
            raise ValueError(f"El punto {n} queda fuera del contorno de la probeta")
        elegidos.append(agregar(p["x"], p["y"]))

    # Interior: red de triangulos equilateros, dejando aire alrededor del borde y de los puntos elegidos
    fijos = np.array([nodos[i] for i in elegidos], dtype=np.float64).reshape(-1, 2)
    (x0, y0), (x1, y1) = contorno.min(axis=0), contorno.max(axis=0)
    alto_fila = paso_px * math.sqrt(3) / 2
    for fila in range(int((y1 - y0) / alto_fila) + 1):
        y = y0 + (fila + 0.5) * alto_fila
        for x in np.arange(x0 + (paso_px / 2 if fila % 2 else 0), x1, paso_px):
            if distancia(x, y) < 0.5 * paso_px:
                continue
            if len(fijos) and np.hypot(fijos[:, 0] - x, fijos[:, 1] - y).min() < 0.5 * paso_px:
                continue
            agregar(x, y)

    # Partir los lados del contorno que no quedaron como aristas
    for _ in range(20):
        triangulos = _delaunay(nodos)
        aristas = {frozenset((int(t[a]), int(t[b]))) for t in triangulos for a, b in ((0, 1), (1, 2), (2, 0))}
        nuevo, cambio = [], False
        for a, b in zip(borde, borde[1:] + borde[:1]):
            nuevo.append(a)
            if frozenset((a, b)) in aristas:
                continue
            medio = agregar((nodos[a][0] + nodos[b][0]) / 2, (nodos[a][1] + nodos[b][1]) / 2)
            if medio not in (a, b) and medio not in borde and medio not in nuevo:
                nuevo.append(medio)
                cambio = True
        borde = nuevo
        if not cambio:
            break

    limite = np.array([nodos[i] for i in borde], dtype=np.float32)
    dentro = []
    for a, b, c in triangulos.tolist():
        pa, pb, pc = nodos[a], nodos[b], nodos[c]
        if abs((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pc[0] - pa[0]) * (pb[1] - pa[1])) < 1:
            continue
        centro = (sum(p[0] for p in (pa, pb, pc)) / 3, sum(p[1] for p in (pa, pb, pc)) / 3)
        if cv2.pointPolygonTest(limite, centro, False) > 0:
            dentro.append((a, b, c))
    if not dentro:
        raise ValueError("La region marcada es demasiado pequena para esa separacion entre nodos")
    return nodos, dentro, borde, elegidos


def construir_malla(
    imagen_ref: np.ndarray, poligono: list[Punto], paso_px: float, subset_size: int, puntos: list[Punto] | None = None
) -> GeometriaMalla:
    """Malla la probeta y marca que nodos se pueden rastrear en la imagen de referencia (en grises)."""
    alto, ancho = imagen_ref.shape
    nodos, triangulos, borde, elegidos = mallar_delaunay(poligono, paso_px, puntos)
    mascara = generar_mascara(ancho, alto, poligono)
    validos = [rastreable(imagen_ref, mascara, n, subset_size) for n in nodos]
    if sum(validos) < 3:
        raise ValueError(
            "Menos de 3 nodos se pueden rastrear: la zona no tiene textura suficiente o es muy pequena para el subset"
        )
    return GeometriaMalla(
        nodos=[{"x": float(x), "y": float(y)} for x, y in nodos],
        validos=validos,
        triangulos=triangulos,
        borde=borde,
        puntos=elegidos,
        mascara=mascara,
    )


def rastreable(imagen: np.ndarray, mascara: np.ndarray, centro: tuple[int, int], subset_size: int) -> bool:
    half = subset_size // 2
    x, y = centro
    ventana = np.s_[max(0, y - half) : max(0, y + half + 1), max(0, x - half) : max(0, x + half + 1)]
    pixeles = imagen[ventana][mascara[ventana] > 0]
    return bool(pixeles.size >= FRACCION_MINIMA * (2 * half + 1) ** 2 and pixeles.std() >= CONTRASTE_MINIMO)


# ----------------------------------------------------------------------------- contorno auxiliar

@dataclass(frozen=True)
class ContornoAuxiliar:
    """Contorno de la probeta ampliado hacia afuera: zona donde se la busca mientras se desplaza."""

    offset_px: float
    mascara: np.ndarray = field(repr=False)
    poligono: list[Punto] = field(repr=False)  # solo la parte que cabe en la imagen
    margenes_px: dict[str, float]  # espacio entre la probeta y cada borde de la imagen

    def contiene(self, x: float, y: float) -> bool:
        alto, ancho = self.mascara.shape
        i, j = int(round(x)), int(round(y))
        return 0 <= i < ancho and 0 <= j < alto and self.mascara[j, i] > 0


def contorno_auxiliar(mascara: np.ndarray, offset_px: float) -> ContornoAuxiliar:
    if offset_px <= 0:
        raise ValueError("El desplazamiento maximo del contorno auxiliar debe ser mayor que cero")
    distancia = cv2.distanceTransform((mascara == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ampliada = (distancia <= offset_px).astype(np.uint8) * 255
    contornos, _ = cv2.findContours(ampliada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    borde = cv2.approxPolyDP(max(contornos, key=cv2.contourArea), 1.0, True)[:, 0, :]
    ys, xs = np.where(mascara > 0)
    alto, ancho = mascara.shape
    return ContornoAuxiliar(
        offset_px=float(offset_px),
        mascara=ampliada,
        poligono=[{"x": float(x), "y": float(y)} for x, y in borde],
        margenes_px={
            "izquierda": float(xs.min()),
            "derecha": float(ancho - 1 - xs.max()),
            "arriba": float(ys.min()),
            "abajo": float(alto - 1 - ys.max()),
        },
    )
