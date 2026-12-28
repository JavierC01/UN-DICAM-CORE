"""Pasos del asistente sobre la imagen de referencia: contorno, malla, contorno auxiliar y puntos a medir."""

import cv2
import numpy as np

from dic.consola import pedir_float, pedir_opcion, pedir_si_no
from dic.ensayos import Ensayo
from dic.interactivo import confirmar, dibujar_malla, marcar_puntos
from dic.rastreo import (
    NIVELES_DETALLE,
    ContornoAuxiliar,
    GeometriaMalla,
    area_poligono,
    construir_malla,
    contorno_auxiliar,
    mallar_delaunay,
    separacion_para,
)


def _gris(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def pedir_detalle(poligono: list[dict], mm_por_px: float) -> tuple[str, int]:
    """Nivel de detalle de la malla. Devuelve (nivel, separacion entre nodos en px)."""
    print("   Mas detalle ubica mejor la falla y deja mas nodos sanos alrededor, pero el analisis tarda mas:")
    print("   el tiempo crece en proporcion al numero de nodos.")
    opciones = []
    for nivel in NIVELES_DETALLE:
        paso = separacion_para(poligono, nivel)
        nodos = len(mallar_delaunay(poligono, paso)[0])
        opciones.append((nivel, f"{nivel.replace('_', ' ')}: ~{nodos} nodos, uno cada {paso} px ({paso * mm_por_px:.3g} mm)"))
    opciones.append(("personalizado", "personalizado: escribir la separacion en mm"))
    nivel = pedir_opcion("Nivel de detalle de la malla", opciones, 2)
    if nivel != "personalizado":
        return nivel, separacion_para(poligono, nivel)
    minimo = 5 * mm_por_px
    while True:
        separacion = pedir_float(f"Separacion entre nodos (mm, minimo {minimo:.3g})")
        if separacion >= minimo:
            return nivel, round(separacion / mm_por_px)
        print("   Esa separacion es menor que 5 px de la imagen; no aporta mas informacion.")


def identificar_probeta(frame: np.ndarray, subset_size: int, mm_por_px: float) -> tuple[dict, GeometriaMalla]:
    """El usuario contornea la probeta, elige el nivel de detalle y confirma la malla de Delaunay.

    Devuelve ({"poligono_px", "detalle", "separacion_px"}, geometria aceptada).
    """
    alto, ancho = frame.shape[:2]
    poligono = None
    while True:
        if poligono is None:
            print("\n   Contornea la probeta siguiendo su borde (minimo 3 puntos, en orden).")
            poligono = marcar_puntos(frame, "Probeta: contorno inicial", minimo=3, cerrar_poligono=True)
            if area_poligono(poligono) < ancho * alto * 0.002:
                print("   La zona marcada es demasiado pequena; marca un contorno mas amplio.")
                poligono = None
                continue
        try:
            detalle, separacion = pedir_detalle(poligono, mm_por_px)
            geometria = construir_malla(_gris(frame), poligono, separacion, subset_size)
        except ValueError as exc:
            print(f"   No se pudo generar la malla: {exc}")
            poligono = None
            continue
        print(
            f"   Malla de Delaunay: {geometria.validos.count(True)}/{len(geometria.nodos)} nodos rastreables, "
            f"{len(geometria.triangulos)} triangulos"
        )
        if confirmar(dibujar_malla(frame, geometria), "Malla (rojo = no rastreable)"):
            return {"poligono_px": poligono, "detalle": detalle, "separacion_px": separacion}, geometria
        if not pedir_si_no("Conservar el contorno y cambiar solo el detalle", True):
            poligono = None


def definir_contorno_auxiliar(
    frame: np.ndarray, geometria: GeometriaMalla, mm_por_px: float, sugerido_mm: float
) -> tuple[float, ContornoAuxiliar]:
    """Contorno en offset donde se seguira la probeta. Devuelve (desplazamiento maximo en mm, contorno)."""
    print("   El contorno auxiliar amplia el inicial hacia afuera: ahi se busca la probeta mientras se desplaza.")
    while True:
        maximo = pedir_float("Desplazamiento maximo esperado (mm, con algo de margen)", sugerido_mm)
        auxiliar = contorno_auxiliar(geometria.mascara, maximo / mm_por_px)
        for lado, margen in auxiliar.margenes_px.items():
            if margen < auxiliar.offset_px:
                print(f"   AVISO: hacia {lado} solo hay {margen * mm_por_px:.0f} mm de imagen; si la probeta sale por ahi se pierde.")
        if confirmar(dibujar_malla(frame, geometria, auxiliar), "Contorno auxiliar (azul)"):
            return maximo, auxiliar
        sugerido_mm = maximo


def elegir_puntos(
    frame: np.ndarray, malla: dict, geometria: GeometriaMalla, auxiliar: ContornoAuxiliar, subset_size: int, ensayo: Ensayo
) -> list[dict]:
    """Puntos cuyo desplazamiento se mide. Cada uno pasa a ser un nodo de la malla."""
    fondo = dibujar_malla(frame, geometria, auxiliar)
    while True:
        print(f"   Marca los puntos a medir, dentro del contorno amarillo. Sugerencia: {ensayo.puntos}.")
        puntos = marcar_puntos(fondo, "Puntos a medir", minimo=1)
        puntos = [{"nombre": f"P{i}", **p} for i, p in enumerate(puntos, 1)]
        try:
            final = construir_malla(_gris(frame), malla["poligono_px"], malla["separacion_px"], subset_size, puntos)
        except ValueError as exc:
            print(f"   {exc}")
            continue
        malos = [p["nombre"] for p, i in zip(puntos, final.puntos) if not final.validos[i]]
        if malos:
            print(f"   {', '.join(malos)}: no hay textura suficiente alrededor; marcalos en una zona con mas contraste.")
            continue
        if confirmar(dibujar_malla(frame, final, auxiliar, [p["nombre"] for p in puntos]), "Puntos a medir"):
            return puntos
