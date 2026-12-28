import numpy as np
import pytest
import sintetico as s

from dic.rastreo import (
    NIVELES_DETALLE,
    area_poligono,
    construir_malla,
    contorno_auxiliar,
    generar_mascara,
    mallar_delaunay,
    separacion_para,
)

FORMAS = {
    "medio_portico": s.poligono(),
    "triangulo": s.poligono([(100, 100), (500, 130), (250, 420)]),
    "portico": s.poligono(
        [(80, 700), (80, 80), (820, 80), (820, 700), (760, 700), (760, 140), (140, 140), (140, 700)]
    ),
    "entalla_angosta": s.poligono([(100, 100), (600, 100), (600, 400), (352, 400), (350, 150), (348, 400), (100, 400)]),
}


def _area(nodos, tri):
    a, b, c = (np.array(nodos[i], dtype=float) for i in tri)
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2


@pytest.mark.parametrize("forma", FORMAS)
@pytest.mark.parametrize("paso", [15, 31, 90])
def test_la_malla_cubre_exactamente_el_contorno(forma, paso):
    poligono = FORMAS[forma]
    nodos, triangulos, _, _ = mallar_delaunay(poligono, paso)
    assert sum(_area(nodos, t) for t in triangulos) == pytest.approx(area_poligono(poligono), rel=0.005)


def test_mas_detalle_da_mas_nodos():
    nodos = [len(mallar_delaunay(s.poligono(), separacion_para(s.poligono(), n))[0]) for n in NIVELES_DETALLE]
    assert nodos == sorted(set(nodos)) and nodos[-1] > 5 * nodos[0]


def test_cada_punto_elegido_es_un_nodo():
    puntos = [{"x": 300.0, "y": 140.0}, {"x": 660.4, "y": 120.0}]
    geo = construir_malla(s.imagen(0), s.poligono(), 31, 31, puntos)
    assert [geo.nodos[i] for i in geo.puntos] == [{"x": 300.0, "y": 140.0}, {"x": 660.0, "y": 120.0}]
    assert all(geo.validos)  # tambien los del borde y las esquinas


def test_errores_de_marcado():
    with pytest.raises(ValueError, match="punto 1 queda fuera"):
        mallar_delaunay(s.poligono(), 31, [{"x": 500.0, "y": 400.0}])
    with pytest.raises(ValueError, match="se cruza"):
        mallar_delaunay(s.poligono([(100, 100), (400, 400), (400, 100), (100, 400)]), 31)
    with pytest.raises(ValueError, match="textura"):
        construir_malla(np.full((s.ALTO, s.ANCHO), 128, np.uint8), s.poligono(), 31, 31)


def test_contorno_auxiliar_a_la_distancia_pedida():
    aux = contorno_auxiliar(generar_mascara(s.ANCHO, s.ALTO, s.poligono()), 50)
    assert aux.contiene(211, 400) and not aux.contiene(209, 400)  # borde izquierdo de la columna en x = 260
    assert aux.contiene(700 + 35, 100 - 35) and not aux.contiene(700 + 37, 100 - 37)  # esquina redondeada
    assert aux.margenes_px == {"izquierda": 260, "derecha": 199, "arriba": 100, "abajo": 59}
