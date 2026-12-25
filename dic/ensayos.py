"""Tipos de ensayo. Solo aportan valores sugeridos para el asistente: el resultado siempre es carga vs desplazamiento."""

from dataclasses import dataclass

COMPONENTES = {
    "x": "horizontal (positivo hacia la derecha)",
    "y": "vertical (positivo hacia abajo)",
    "resultante": "resultante (magnitud, siempre positiva)",
}


@dataclass(frozen=True)
class Ensayo:
    tipo: str
    nombre: str
    puntos: str  # que conviene marcar sobre el frame
    componente: str  # componente sugerida para la curva
    desplazamiento_max_mm: float  # offset sugerido para el contorno auxiliar


ENSAYOS: dict[str, Ensayo] = {
    e.tipo: e
    for e in (
        Ensayo("traccion", "traccion", "puntos junto a las mordazas o donde midas el alargamiento", "y", 20.0),
        Ensayo("compresion", "compresion", "puntos junto a los platos de carga", "y", 20.0),
        Ensayo("flexion", "flexion", "centro de la luz, puntos de carga y apoyos", "y", 100.0),
        Ensayo("cortante", "cortante / conexion", "un punto en cada elemento de la conexion", "y", 50.0),
        Ensayo("portico", "portico / medio portico", "punto de aplicacion de la carga, nudo y base", "x", 300.0),
    )
}


def obtener_ensayo(tipo: str) -> Ensayo:
    try:
        return ENSAYOS[tipo]
    except KeyError as exc:
        raise ValueError(f"Tipo de ensayo desconocido: {tipo}. Opciones: {', '.join(ENSAYOS)}") from exc
