"""Analisis DIC completo: seguimiento de la malla, desplazamiento de los puntos elegidos, carga y metadatos.

Version independiente (sin base de datos ni Celery) de la tarea process_full_analysis original.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from dic.cargas.sincronizacion import cargas_en_frames
from dic.ensayos import COMPONENTES, obtener_ensayo
from dic.fuentes import (
    FuenteError,
    capturar_camara,
    contar_muestras,
    descomponer_video,
    info_video,
    paso_frames,
    sha256_archivo,
)
from dic.mapas import guardar_vista
from dic.ocr import extract_load_value
from dic.rastreo import construir_malla, contorno_auxiliar
from dic.seguimiento import Rastreador

VERSION = "2.0.0"
CORRELACION_MINIMA = 0.6  # por debajo, la lectura de un nodo se descarta

Progreso = Callable[[int, int], None]


class AnalisisError(RuntimeError):
    pass


@dataclass
class SerieCarga:
    """Serie de la maquina ya convertida a segundos y newton (ver dic.cargas.importador)."""

    tiempos_s: list[float]
    cargas_n: list[float]
    nombre_archivo: str
    sha256: str
    mapeo: dict
    sincronizacion: dict = field(default_factory=dict)


@dataclass
class ConfigAnalisis:
    fuente: int | str  # indice de camara (int) o ruta de video (str)
    mm_por_px: float
    poligono: list[dict[str, float]]
    puntos: list[dict]  # puntos a medir: {"x", "y"} en px de la imagen de referencia y "nombre" opcional
    desplazamiento_max_mm: float  # offset del contorno auxiliar
    datos_por_segundo: float | None = None  # None: todos los frames del video
    frame_inicio: int = 0  # solo video
    frame_fin: int | None = None  # solo video; None = ultimo frame
    duracion_s: float = 10.0  # solo camara
    paso_malla: float = 30.0  # separacion entre nodos (px)
    subset_size: int = 31
    search_range: int = 20  # movimiento maximo entre dos imagenes analizadas (px)
    correlacion_minima: float = CORRELACION_MINIMA
    tipo_ensayo: str = "portico"
    componente: str | None = None  # x | y | resultante; None = la sugerida para el ensayo
    fuente_carga: str = "ninguna"  # ninguna | ocr | archivo
    roi_carga: dict | None = None
    serie_carga: SerieCarga | None = None


def es_camara(fuente: int | str) -> bool:
    return isinstance(fuente, int)


def sin_nan(valor):
    """JSON no admite NaN: los datos faltantes se guardan como null."""
    if isinstance(valor, float):
        return valor if math.isfinite(valor) else None
    if isinstance(valor, dict):
        return {k: sin_nan(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [sin_nan(v) for v in valor]
    return valor


def _max_absoluto(valores: list[float]) -> float:
    """El valor de mayor magnitud, con su signo."""
    finitos = [v for v in valores if math.isfinite(v)]
    return max(finitos, key=abs) if finitos else math.nan


def _preparar_muestras(cfg: ConfigAnalisis, progreso_captura: Progreso | None):
    """Devuelve (iterador de muestras, total sin la referencia, info para metadatos)."""
    if es_camara(cfg.fuente):
        if not cfg.datos_por_segundo:
            raise AnalisisError("Indica los datos por segundo para capturar desde la camara")
        muestras = capturar_camara(cfg.fuente, cfg.datos_por_segundo, cfg.duracion_s, progreso_captura)
        duracion_real = muestras[-1][1]
        info = {
            "tipo": "camara",
            "indice_camara": cfg.fuente,
            "sha256": None,
            "datos_por_segundo_pedidos": cfg.datos_por_segundo,
            "datos_por_segundo_reales": (len(muestras) - 1) / duracion_real if duracion_real > 0 else math.nan,
            "duracion_s": duracion_real,
            "imagenes": len(muestras),
        }
        return iter(muestras), len(muestras) - 1, info

    video = info_video(cfg.fuente)
    if video.fps <= 0:
        raise AnalisisError("El video no informa fps; no se puede asignar tiempo a los frames")
    ultimo = video.n_frames - 1 if video.n_frames > 0 else None
    frame_fin = cfg.frame_fin if cfg.frame_fin is not None else ultimo
    if frame_fin is None:
        raise AnalisisError("No se pudo determinar el numero de frames del video; indica el frame final")
    if ultimo is not None:
        frame_fin = min(frame_fin, ultimo)
    if frame_fin <= cfg.frame_inicio:
        raise AnalisisError("El frame final debe ser posterior al de referencia")
    paso = paso_frames(video.fps, cfg.datos_por_segundo or video.fps)
    total = contar_muestras(cfg.frame_inicio, frame_fin, paso)
    if total < 1:
        raise AnalisisError("Con esos datos por segundo no queda ninguna imagen despues de la referencia; amplia el rango")
    info = {
        "tipo": "archivo",
        "ruta": str(cfg.fuente),
        "sha256": sha256_archivo(cfg.fuente),
        "fps_video": video.fps,
        "datos_por_segundo_pedidos": cfg.datos_por_segundo or video.fps,
        "datos_por_segundo_reales": video.fps / paso,
        "paso_frames": paso,
        "frame_inicio": cfg.frame_inicio,
        "frame_fin": frame_fin,
        "imagenes": total + 1,
    }
    return descomponer_video(cfg.fuente, cfg.frame_inicio, frame_fin, paso, video.fps), total, info


def ejecutar_analisis(
    cfg: ConfigAnalisis,
    output_dir: Path,
    progreso: Progreso | None = None,
    progreso_captura: Progreso | None = None,
) -> dict:
    """Ejecuta el analisis completo, guarda los mapas en output_dir y devuelve el diccionario de resultados."""
    advertencias: list[str] = []
    try:
        ensayo = obtener_ensayo(cfg.tipo_ensayo)
    except ValueError as exc:
        raise AnalisisError(str(exc)) from exc
    componente = cfg.componente or ensayo.componente
    if componente not in COMPONENTES:
        raise AnalisisError(f"Componente desconocida: {componente}. Opciones: {', '.join(COMPONENTES)}")
    if not cfg.mm_por_px > 0:
        raise AnalisisError("La calibracion debe dar una escala mayor que cero")
    if not cfg.puntos:
        raise AnalisisError("Elige al menos un punto para medir su desplazamiento")
    nombres = [p.get("nombre") or f"P{i}" for i, p in enumerate(cfg.puntos, 1)]
    if len(set(nombres)) != len(nombres):
        raise AnalisisError("Los nombres de los puntos no se pueden repetir")
    if cfg.fuente_carga == "archivo" and cfg.serie_carga is None:
        raise AnalisisError("La fuente de carga es 'archivo' pero no se cargo ningun archivo de la maquina")
    if cfg.fuente_carga == "ocr" and not cfg.roi_carga:
        raise AnalisisError("La fuente de carga es 'ocr' pero no hay roi de la pantalla de carga")
    if cfg.fuente_carga == "ninguna":
        advertencias.append("Sin fuente de carga: se grafica desplazamiento vs tiempo en lugar de carga vs desplazamiento")

    try:
        muestras, total, info_fuente = _preparar_muestras(cfg, progreso_captura)
        indice_ref, _, ref_frame = next(muestras)
    except FuenteError as exc:
        raise AnalisisError(str(exc)) from exc
    except StopIteration as exc:
        raise AnalisisError("No fue posible leer la imagen de referencia") from exc
    imagen_ref = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
    alto, ancho = imagen_ref.shape

    # Malla de Delaunay con un nodo en cada punto elegido, y contorno auxiliar donde se busca la probeta
    try:
        geometria = construir_malla(imagen_ref, cfg.poligono, cfg.paso_malla, cfg.subset_size, cfg.puntos)
        auxiliar = contorno_auxiliar(geometria.mascara, cfg.desplazamiento_max_mm / cfg.mm_por_px)
    except ValueError as exc:
        raise AnalisisError(str(exc)) from exc
    invalidos = geometria.validos.count(False)
    if invalidos:
        advertencias.append(
            f"{invalidos} de {len(geometria.nodos)} nodos no se rastrean: poca textura o poca probeta dentro de un "
            f"subset de {cfg.subset_size} px"
        )
    sin_textura = [n for n, i in zip(nombres, geometria.puntos) if not geometria.validos[i]]
    if len(sin_textura) == len(nombres):
        raise AnalisisError("Ninguno de los puntos elegidos tiene textura suficiente alrededor para rastrearlo")
    if sin_textura:
        advertencias.append(f"Sin textura suficiente para medir en: {', '.join(sin_textura)}")
    cortos = [f"{lado} {m * cfg.mm_por_px:.0f} mm" for lado, m in auxiliar.margenes_px.items() if m < auxiliar.offset_px]
    if cortos:
        advertencias.append(
            f"El contorno auxiliar ({cfg.desplazamiento_max_mm:g} mm) no cabe completo en la imagen. Espacio disponible: "
            f"{', '.join(cortos)}. Si la probeta sale del encuadre por ahi, se pierde la lectura"
        )

    rastreador = Rastreador(
        imagen_ref, geometria, auxiliar, cfg.subset_size, cfg.search_range, cfg.correlacion_minima
    )
    frames: list[dict] = []
    fallos_ocr = 0
    fuera_del_contorno = 0
    ultima = None  # (imagen, resultado) de la ultima imagen con lecturas

    def registrar(indice: int, tiempo_s: float, frame: np.ndarray, resultado) -> None:
        nonlocal fallos_ocr
        carga_n = math.nan
        if cfg.fuente_carga == "ocr":
            try:
                carga_n = extract_load_value(frame, cfg.roi_carga)
            except Exception:
                fallos_ocr += 1  # se descarta el punto; nunca se reemplaza por 0
        puntos = {}
        for nombre, i in zip(nombres, geometria.puntos):
            lectura = resultado.nodos[i] if resultado else None
            ux, uy, coef, tipo = math.nan, math.nan, math.nan, "sin lectura"
            if lectura:
                ux, uy, coef = lectura.u_px * cfg.mm_por_px, lectura.v_px * cfg.mm_por_px, lectura.coef_correlacion
                tipo = "continuada" if lectura.continuada else "directa"
            elif resultado is None and geometria.validos[i]:
                ux, uy, coef, tipo = 0.0, 0.0, 1.0, "directa"  # imagen de referencia: desplazamiento cero por definicion
            puntos[nombre] = {
                "x": ux, "y": uy, "resultante": math.hypot(ux, uy), "coef_correlacion": coef, "lectura": tipo
            }
        frames.append(
            {
                "frame": indice,
                "tiempo_s": tiempo_s,
                "carga_n": carga_n,
                "puntos": puntos,
                "coef_correlacion": resultado.coef_correlacion_medio if resultado else 1.0,
                "nodos_perdidos": resultado.nodos_perdidos if resultado else 0,
                "nodos_continuados": resultado.nodos_continuados if resultado else 0,
            }
        )

    registrar(indice_ref, 0.0, ref_frame, None)
    try:
        for k, (indice, tiempo_s, frame) in enumerate(muestras, 1):
            if progreso:
                progreso(k, total)
            imagen_def = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resultado = rastreador.procesar(imagen_def)
            fuera_del_contorno += bool(resultado.fuera_del_contorno)
            if any(resultado.nodos):
                ultima = imagen_def, resultado
            registrar(indice, tiempo_s, frame, resultado)
    except FuenteError as exc:
        raise AnalisisError(str(exc)) from exc
    if ultima is None:
        raise AnalisisError("No fue posible rastrear ninguna imagen; revisa el subset y el rango de busqueda")
    if fuera_del_contorno:
        advertencias.append(
            f"En {fuera_del_contorno} imagenes parte de la probeta salio del contorno auxiliar y esas lecturas se "
            f"descartaron; repite con un desplazamiento maximo mayor que {cfg.desplazamiento_max_mm:g} mm"
        )
    for nombre in nombres:
        perdidas = sum(1 for f in frames if not math.isfinite(f["puntos"][nombre]["x"]))
        if perdidas and nombre not in sin_textura:
            advertencias.append(f"{nombre}: sin lectura en {perdidas} de {len(frames)} imagenes; quedan vacias en la curva")
        continuadas = [f["tiempo_s"] for f in frames if f["puntos"][nombre]["lectura"] == "continuada"]
        if continuadas:
            advertencias.append(
                f"{nombre}: desde t = {continuadas[0]:.4g} s la superficie cambio (falla cercana) y {len(continuadas)} "
                "lecturas se continuaron con imagenes recientes; son menos precisas"
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Carga
    carga_info: dict = {"fuente": cfg.fuente_carga}
    serie = cfg.serie_carga
    if cfg.fuente_carga == "ocr":
        carga_info["fallos_ocr"] = fallos_ocr
        if fallos_ocr:
            advertencias.append(f"El OCR no pudo leer la carga en {fallos_ocr} de {len(frames)} imagenes; esos puntos se descartan")
    elif cfg.fuente_carga == "archivo":
        sinc = serie.sincronizacion
        try:
            cargas, interpolados, descartados = cargas_en_frames(
                [f["tiempo_s"] for f in frames],
                serie.tiempos_s,
                serie.cargas_n,
                offset_s=float(sinc.get("offset_s", 0.0)),
                evento_inicio=sinc.get("evento_inicio", "ninguno"),
                umbral_n=sinc.get("umbral_n"),
            )
        except ValueError as exc:
            raise AnalisisError(f"No se pudo sincronizar la carga: {exc}") from exc
        for f, c in zip(frames, cargas):
            f["carga_n"] = c
        carga_info.update(interpolados=interpolados, descartados=descartados)
        if descartados:
            advertencias.append(f"{descartados} imagenes caen fuera del registro de la maquina; su carga queda nula")

    carga_info["frames_con_carga"] = sum(1 for f in frames if math.isfinite(f["carga_n"]))

    # Vistas de la malla: inicial y deformada en la ultima imagen con lecturas
    guardar_vista(imagen_ref, geometria, auxiliar, nombres, None, output_dir / "malla_inicial.jpg")
    guardar_vista(ultima[0], geometria, auxiliar, nombres, ultima[1].nodos, output_dir / "malla_final.jpg")

    cargas = [f["carga_n"] for f in frames]
    curvas = []
    maximos = {}
    for nombre in nombres:
        serie_punto = [f["puntos"][nombre] for f in frames]
        curvas.append({"punto": nombre, "x": [p[componente] for p in serie_punto], "y": cargas})
        maximos[nombre] = {c: _max_absoluto([p[c] for p in serie_punto]) for c in COMPONENTES}

    pedidos, reales = info_fuente["datos_por_segundo_pedidos"], info_fuente["datos_por_segundo_reales"]
    if math.isfinite(reales) and reales < 0.9 * pedidos:
        advertencias.append(
            f"La camara solo entrego {reales:.3g} datos/s de los {pedidos:g} pedidos; los tiempos registrados son los reales"
        )
    if info_fuente["sha256"] is None:
        advertencias.append("Fuente en vivo: no hay hash del video para reproducir el analisis")

    return {
        "frames": frames,
        "componente": componente,
        "curvas_carga_desplazamiento": curvas,  # x: desplazamiento de la componente elegida (mm), y: carga (N)
        "desplazamiento_max_mm": maximos,
        "carga_max_n": _max_absoluto(cargas),
        "vistas": ["malla_inicial.jpg", "malla_final.jpg"],
        "coef_correlacion_medio": float(np.nanmean([f["coef_correlacion"] for f in frames[1:]])),
        "carga": carga_info,
        "advertencias": advertencias,
        "metadatos": {
            "fecha_utc": datetime.now(timezone.utc).isoformat(),
            "software": {"version": VERSION},
            "parametros": {
                "subset_size": cfg.subset_size,
                "search_range": cfg.search_range,
                "correlacion_minima": cfg.correlacion_minima,
            },
            "malla": {
                "metodo": "Delaunay ajustada al contorno",
                "separacion_px": cfg.paso_malla,
                "nodos_total": len(geometria.nodos),
                "nodos_validos": geometria.validos.count(True),
                "triangulos": len(geometria.triangulos),
                "poligono_px": cfg.poligono,
            },
            "contorno_auxiliar": {
                "desplazamiento_max_mm": cfg.desplazamiento_max_mm,
                "offset_px": auxiliar.offset_px,
                "margenes_imagen_mm": {k: v * cfg.mm_por_px for k, v in auxiliar.margenes_px.items()},
            },
            "calibracion": {"mm_por_px": cfg.mm_por_px},
            "video": info_fuente,
            "carga": {
                "metodo": cfg.fuente_carga,
                "roi_carga": cfg.roi_carga if cfg.fuente_carga == "ocr" else None,
                "archivo": None
                if serie is None
                else {
                    "nombre": serie.nombre_archivo,
                    "sha256": serie.sha256,
                    "mapeo": serie.mapeo,
                    "sincronizacion": serie.sincronizacion,
                },
            },
            "ensayo": {
                "tipo": ensayo.tipo,
                "nombre": ensayo.nombre,
                "componente": componente,
                "puntos_px": [{"nombre": n, "x": p["x"], "y": p["y"]} for n, p in zip(nombres, cfg.puntos)],
            },
            "signos": "x positivo hacia la derecha, y positivo hacia abajo, respecto a la imagen de referencia",
            "limitacion": "DIC 2D con una camara: el movimiento fuera del plano introduce error",
        },
    }
