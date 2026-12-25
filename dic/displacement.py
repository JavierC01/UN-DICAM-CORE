"""Refinamiento subpixel del pico de correlacion."""

import numpy as np


def lsq_refinement(mapa: np.ndarray, pico: tuple[int, int]) -> tuple[float, float]:
    i, j = pico
    alto, ancho = mapa.shape
    if i <= 0 or j <= 0 or i >= ancho - 1 or j >= alto - 1:
        return 0.0, 0.0

    vecinos = mapa[j - 1 : j + 2, i - 1 : i + 2]
    if not np.all(np.isfinite(vecinos)):
        return 0.0, 0.0

    x, y = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    x, y, z = x.ravel(), y.ravel(), vecinos.astype(np.float64).ravel()

    diseno = np.column_stack([x * x, y * y, x * y, x, y, np.ones_like(x)])
    a, b, c, d, e, _ = np.linalg.lstsq(diseno, z, rcond=None)[0]

    hessiano = np.array([[2 * a, c], [c, 2 * b]])
    if abs(np.linalg.det(hessiano)) < 1e-9:
        return 0.0, 0.0

    delta_x, delta_y = np.linalg.solve(hessiano, [-d, -e])
    if abs(delta_x) > 1 or abs(delta_y) > 1:
        return 0.0, 0.0
    return float(delta_x), float(delta_y)
