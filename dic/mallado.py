"""Pasos del asistente sobre la imagen de referencia: contorno, malla, contorno auxiliar y puntos a medir."""

import cv2
import numpy as np

from dic.consola import pedir_float, pedir_int
from dic.ensayos import Ensayo
from dic.interactivo import confirmar, dibujar_malla, marcar_puntos
from dic.rastreo import ContornoAuxiliar, GeometriaMalla, area_poligono, construir_malla, contorno_auxiliar, paso_sugerido


def _gris(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def identificar_probeta(frame: np.ndarray, subset_size: int) -> tuple[dict, GeometriaMalla]:
    """El usuario contornea la probeta, elige la separacion de nodos y confirma la malla de Delaunay.

    Devuelve ({"poligono_px", "separacion_px"}, geometria aceptada).
    """
    alto, ancho = frame.shape[:2]
    while True:
        print("\n   Contornea la probeta siguiendo su borde (minimo 3 puntos, en orden).")
        poligono = marcar_puntos(frame, "Probeta: contorno inicial", minimo=3, cerrar_poligono=True)
        if area_poligono(poligono) < ancho * alto * 0.002:
            print("   La zona marcada es demasiado pequena; marca un contorno mas amplio.")
            continue
        separacion = pedir_int("Separacion entre nodos de la malla (px)", paso_sugerido(poligono, subset_size), 5, 500)
        try:
            geometria = construir_malla(_gris(frame), poligono, separacion, subset_size)
        except ValueError as exc:
            print(f"   No se pudo generar la malla: {exc}")
            continue
        print(
            f"   Malla de Delaunay: {geometria.validos.count(True)}/{len(geometria.nodos)} nodos rastreables, "
            f"{len(geometria.triangulos)} triangulos"
        )
        if confirmar(dibujar_malla(frame, geometria), "Malla (rojo = no rastreable)"):
            return {"poligono_px": poligono, "separacion_px": separacion}, geometria
        print("   Repetir: se vuelve a marcar el contorno.")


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
