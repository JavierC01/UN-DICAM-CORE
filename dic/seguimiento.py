"""Seguimiento de los nodos de la malla con desplazamientos y giros grandes.

La plantilla siempre sale de la imagen de referencia (no se acumula error), pero en cada imagen se busca alrededor de
la ultima posicion del nodo, no de la inicial. Ademas la plantilla se gira con la rotacion local de la malla, porque
en un portico que se desplaza 250 mm la probeta tambien gira y sin eso la correlacion se pierde.

Cerca de una falla la superficie cambia tanto que deja de parecerse a la referencia. Ahi el nodo se continua contra la
ultima imagen en la que se leyo bien. Es una medicion, pero puede acumular error, asi que la lectura queda marcada.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from dic.correlation import extraer_plantilla, mapa_correlacion, pico_entero
from dic.displacement import lsq_refinement
from dic.rastreo import ContornoAuxiliar, GeometriaMalla

RADIO_CORTO = 4  # px
CORRELACION_CLARA = 0.85
CORRELACION_CONTINUAR = 0.8  # entre imagenes cercanas la superficie se parece mucho; menos que esto ya no es confiable
GIRO_MAX_BASE = math.radians(2)
MAX_SEMILLAS = 8  # nodos que se buscan en todo el contorno auxiliar cuando se pierde la probeta


@dataclass(frozen=True)
class LecturaNodo:
    u_px: float
    v_px: float
    coef_correlacion: float
    continuada: bool = False  # comparada con una imagen reciente, no con la de referencia


@dataclass(frozen=True)
class _Base:
    """Aspecto reciente de un nodo que ya no se parece a la referencia."""

    plantilla: np.ndarray
    pesos: np.ndarray
    desfase: np.ndarray  # posicion real del nodo menos el centro (entero) de la plantilla
    angulo: float


@dataclass(frozen=True)
class ResultadoImagen:
    nodos: list[LecturaNodo | None]  # None: no rastreable o perdido en esta imagen
    coef_correlacion_medio: float  # NaN si se perdieron todos
    nodos_perdidos: int
    nodos_continuados: int
    fuera_del_contorno: int  # nodos cuya mejor coincidencia salio del contorno auxiliar


def _movimiento_rigido(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Giro y centros (inicial, final) del movimiento rigido que mejor lleva los puntos p a q."""
    cp, cq = p.mean(axis=0), q.mean(axis=0)
    a, b = p - cp, q - cq
    return math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum())), cp, cq


def _mover(xy: np.ndarray, angulo: float, centro_ini: np.ndarray, centro_fin: np.ndarray) -> np.ndarray:
    c, s = math.cos(angulo), math.sin(angulo)
    return (xy - centro_ini) @ np.array([[c, s], [-s, c]]) + centro_fin


class Rastreador:
    def __init__(
        self,
        imagen_ref: np.ndarray,
        geometria: GeometriaMalla,
        contorno: ContornoAuxiliar,
        subset_size: int,
        search_range: int,
        correlacion_minima: float,
    ) -> None:
        self.imagen_ref = imagen_ref
        self.geometria = geometria
        self.contorno = contorno
        self.subset_size = subset_size
        self.search_range = search_range
        self.correlacion_minima = correlacion_minima
        self.xy = np.array([[n["x"], n["y"]] for n in geometria.nodos])
        self.indices = [i for i, v in enumerate(geometria.validos) if v]
        self.vecinos = geometria.vecinos()
        self.previo = np.zeros_like(self.xy)  # ultimo desplazamiento conocido de cada nodo
        self.angulos = np.zeros(len(self.xy))
        self.imagen_previa = imagen_ref
        self.leidos: set[int] = set(self.indices)  # nodos con lectura en la imagen previa
        self.bases: dict[int, _Base] = {}

    def _plantilla(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        centro = (int(self.xy[i, 0]), int(self.xy[i, 1]))
        return extraer_plantilla(self.imagen_ref, self.geometria.mascara, centro, self.subset_size, float(self.angulos[i]))

    def _buscar(self, imagen: np.ndarray, i: int, prediccion: np.ndarray, radio: int) -> tuple[LecturaNodo | None, bool]:
        """Devuelve (lectura, salio del contorno auxiliar)."""
        plantilla, pesos = self._plantilla(i)
        return self._coincidencia(imagen, plantilla, pesos, i, self.xy[i] + prediccion, radio, self.correlacion_minima)

    def _coincidencia(
        self, imagen: np.ndarray, plantilla: np.ndarray, pesos: np.ndarray, i: int, posicion: np.ndarray, radio: int,
        minima: float, desfase: np.ndarray | float = 0.0,
    ) -> tuple[LecturaNodo | None, bool]:
        if pesos.sum() == 0:
            return None, False
        cx, cy = (int(round(v)) for v in posicion - desfase)
        # Casi siempre el nodo se movio poco: una coincidencia clara muy cerca evita recorrer todo el rango
        for r in (RADIO_CORTO, radio):
            mapa = mapa_correlacion(plantilla, pesos, imagen, (cx, cy), r)
            a, b, coef = pico_entero(mapa)
            interior = 0 < a < 2 * r and 0 < b < 2 * r  # en el borde de la ventana no es un maximo comprobado
            if r >= radio or (coef >= CORRELACION_CLARA and interior):
                break
        if coef < minima or not interior:
            return None, False
        dx, dy = lsq_refinement(mapa, (a, b))
        x, y = np.array([cx + a - r + dx, cy + b - r + dy]) + desfase
        if not self.contorno.contiene(x, y):
            return None, True
        return LecturaNodo(float(x - self.xy[i, 0]), float(y - self.xy[i, 1]), coef), False

    def _nueva_base(self, i: int) -> _Base:
        posicion = self.xy[i] + self.previo[i]
        cx, cy = (int(round(v)) for v in posicion)
        lado = 2 * (self.subset_size // 2) + 1
        plantilla = cv2.getRectSubPix(self.imagen_previa, (lado, lado), (float(cx), float(cy))).astype(np.float64)
        return _Base(plantilla, self._plantilla(i)[1], posicion - (cx, cy), float(self.angulos[i]))

    def _continuar(self, imagen: np.ndarray, i: int) -> LecturaNodo | None:
        """Sigue un nodo que ya no se parece a la referencia, comparandolo con su ultima lectura buena.

        La base solo se renueva cuando deja de coincidir, para acumular el menor error posible.
        """
        base = self.bases.get(i)
        for intento in range(2):
            if base is None or abs(self.angulos[i] - base.angulo) > GIRO_MAX_BASE or intento:
                if i not in self.leidos:
                    break
                base = self._nueva_base(i)
            lectura, _ = self._coincidencia(
                imagen, base.plantilla, base.pesos, i, self.xy[i] + self.previo[i], self.search_range,
                max(CORRELACION_CONTINUAR, self.correlacion_minima), base.desfase,
            )
            if lectura:
                self.bases[i] = base
                # Si la referencia vuelve a coincidir en el mismo sitio, manda ella y se borra el error acumulado
                directa, _ = self._buscar(imagen, i, np.array([lectura.u_px, lectura.v_px]), RADIO_CORTO)
                if directa:
                    del self.bases[i]
                    return directa
                return replace(lectura, continuada=True)
        self.bases.pop(i, None)
        return None

    def _propagar(self, imagen: np.ndarray, lecturas: dict[int, LecturaNodo], pendientes: set[int]) -> None:
        """Reintenta los nodos perdidos con el desplazamiento de sus vecinos ya encontrados."""
        while True:
            frontera = [i for i in pendientes if any(j in lecturas for j in self.vecinos[i])]
            if not frontera:
                return
            nuevas = {}
            for i in frontera:
                pendientes.discard(i)
                cerca = [(lecturas[j].u_px, lecturas[j].v_px) for j in self.vecinos[i] if j in lecturas]
                self.previo[i] = np.mean(cerca, axis=0)
                lectura, _ = self._buscar(imagen, i, self.previo[i], self.search_range)
                if lectura:
                    nuevas[i] = lectura
            lecturas.update(nuevas)

    def _recuperar(self, imagen: np.ndarray) -> dict[int, LecturaNodo]:
        """Reencuentra la probeta tras un salto grande.

        Busca unos pocos nodos en todo el alcance del contorno auxiliar y toma el movimiento rigido (giro +
        traslacion) en el que concuerdan mas de ellos, para que una coincidencia falsa no arrastre a la malla. Con
        esa prediccion se busca de nuevo cada nodo.
        """
        candidatos = [i for i in self.geometria.puntos if self.geometria.validos[i]]
        candidatos += self.indices[:: max(1, len(self.indices) // MAX_SEMILLAS)]
        radio = max(self.search_range, math.ceil(self.contorno.offset_px))
        p, q = [], []
        for i in list(dict.fromkeys(candidatos))[:MAX_SEMILLAS]:
            lectura, _ = self._buscar(imagen, i, np.zeros(2), radio)
            if lectura:
                p.append(self.xy[i])
                q.append(self.xy[i] + (lectura.u_px, lectura.v_px))
        p, q = np.array(p), np.array(q)

        mejor = np.zeros(len(p), dtype=bool)
        for a in range(len(p)):
            for b in range(a + 1, len(p)):
                acuerdo = np.hypot(*(_mover(p, *_movimiento_rigido(p[[a, b]], q[[a, b]])) - q).T) < self.search_range / 2
                if acuerdo.sum() > mejor.sum():
                    mejor = acuerdo
        if mejor.sum() < 3:
            return {}
        movimiento = _movimiento_rigido(p[mejor], q[mejor])
        self.angulos[:] = movimiento[0]
        self.previo = _mover(self.xy, *movimiento) - self.xy
        lecturas = {i: self._buscar(imagen, i, self.previo[i], self.search_range)[0] for i in self.indices}
        return {i: l for i, l in lecturas.items() if l}

    def _actualizar_giros(self, lecturas: dict[int, LecturaNodo]) -> None:
        """Rotacion local de cada nodo: el giro que mejor lleva a sus vecinos de la posicion inicial a la actual."""
        nuevos = self.angulos.copy()
        for i in self.indices:
            grupo = [j for j in (i, *self.vecinos[i]) if j in lecturas]
            if len(grupo) < 3:
                continue
            p = self.xy[grupo]
            nuevos[i] = _movimiento_rigido(p, p + [(lecturas[j].u_px, lecturas[j].v_px) for j in grupo])[0]
        self.angulos = nuevos

    def procesar(self, imagen: np.ndarray) -> ResultadoImagen:
        """Rastrea la malla en la siguiente imagen (en grises). Las imagenes deben llegar en orden."""
        lecturas: dict[int, LecturaNodo] = {}
        fuera = set()
        for i in list(self.bases):
            lectura = self._continuar(imagen, i)
            if lectura:
                lecturas[i] = lectura
        for i in self.indices:
            if i in lecturas:
                continue
            lectura, salio = self._buscar(imagen, i, self.previo[i], self.search_range)
            if lectura:
                lecturas[i] = lectura
            elif salio:
                fuera.add(i)

        perdidos = set(self.indices) - set(lecturas) - fuera
        if len(perdidos) > len(self.indices) / 2:
            estado = self.previo.copy(), self.angulos.copy()
            recuperadas = self._recuperar(imagen)
            if len(recuperadas) > len(lecturas):
                lecturas, fuera = recuperadas, set()
                perdidos = set(self.indices) - set(lecturas)
            else:
                self.previo, self.angulos = estado
        ultimo = self.previo.copy()
        self._propagar(imagen, lecturas, perdidos)
        for i in set(self.indices) - set(lecturas) - fuera:
            if i not in self.leidos:
                continue
            prediccion, self.previo[i] = self.previo[i].copy(), ultimo[i]
            lectura = self._continuar(imagen, i)
            if lectura:
                lecturas[i] = lectura
            else:
                self.previo[i] = prediccion

        for i, l in lecturas.items():
            self.previo[i] = l.u_px, l.v_px
        self._actualizar_giros(lecturas)
        self.imagen_previa, self.leidos = imagen, set(lecturas)
        return ResultadoImagen(
            nodos=[lecturas.get(i) for i in range(len(self.xy))],
            coef_correlacion_medio=float(np.mean([l.coef_correlacion for l in lecturas.values()])) if lecturas else math.nan,
            nodos_perdidos=len(self.indices) - len(lecturas),
            nodos_continuados=sum(l.continuada for l in lecturas.values()),
            fuera_del_contorno=len(fuera),
        )
