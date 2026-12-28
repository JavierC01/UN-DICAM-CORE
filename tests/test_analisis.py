import io
import json
import math

import cv2
import numpy as np
import pandas as pd
import pytest
import sintetico as s
from openpyxl import load_workbook

import main
from dic.analisis import AnalisisError, ConfigAnalisis, SerieCarga, ejecutar_analisis
from dic.excel import exportar_excel
from dic.export import exportar_csv, exportar_jpg, exportar_pdf

PUNTOS = [
    {"nombre": "nudo", "x": 300.0, "y": 140.0},
    {"nombre": "extremo", "x": 660.0, "y": 140.0},
    {"nombre": "base", "x": 300.0, "y": 640.0},
]
MAXIMO = s.angulo_para(250.0, PUNTOS[0])  # el nudo se desplaza 250 mm: ~13 grados de giro


def _config(ruta, **cambios):
    base = dict(
        fuente=str(ruta), mm_por_px=1 / s.PX_POR_MM, poligono=s.poligono(), puntos=PUNTOS, desplazamiento_max_mm=350.0,
        paso_malla=45, tipo_ensayo="portico",
    )
    return ConfigAnalisis(**(base | cambios))


def _errores(data, angulos):
    return [
        math.dist((f["puntos"][p["nombre"]]["x"], f["puntos"][p["nombre"]]["y"]), s.desplazamiento_mm(p, a))
        for f, a in zip(data["frames"], angulos, strict=True)
        for p in PUNTOS
    ]


@pytest.fixture(scope="module")
def ciclo(tmp_path_factory):
    """Portico que va hasta 250 mm y vuelve a cero, con carga lineal en el tiempo hasta 40 kN."""
    carpeta = tmp_path_factory.mktemp("ciclo")
    angulos = [*np.linspace(0, MAXIMO, 15), *np.linspace(MAXIMO, 0, 15)[1:]]
    s.escribir_video(carpeta / "v.avi", angulos)
    serie = SerieCarga([0.0, 1.4, 2.8], [0.0, 40000.0, 0.0], "carga.csv", "", {})
    data = ejecutar_analisis(_config(carpeta / "v.avi", fuente_carga="archivo", serie_carga=serie), carpeta)
    return carpeta, angulos, data


def test_portico_de_250_mm(ciclo):
    _, angulos, data = ciclo
    assert max(_errores(data, angulos)) < 0.3  # mm; 1 px = 2 mm
    assert data["desplazamiento_max_mm"]["nudo"]["x"] == pytest.approx(250, abs=0.3)


def test_curva_carga_desplazamiento(ciclo):
    _, _, data = ciclo
    assert data["componente"] == "x"
    curva = data["curvas_carga_desplazamiento"][0]
    assert curva["punto"] == "nudo"
    assert (curva["x"][0], curva["y"][0]) == (0.0, 0.0)
    assert curva["x"][14] == pytest.approx(250, abs=0.3) and curva["y"][14] == pytest.approx(40000)
    assert not any("eps" in clave or "esfuerzo" in clave for clave in [*data, *data["frames"][0]])


def test_exportacion(ciclo):
    carpeta, _, data = ciclo
    (carpeta / "r.csv").write_text(exportar_csv(data), encoding="utf-8")
    tabla = pd.read_csv(carpeta / "r.csv", comment="#")
    assert len(tabla) == 29 and {"carga_N", "nudo_ux_mm", "nudo_uy_mm", "nudo_resultante_mm"} <= set(tabla)
    assert exportar_jpg(data, carpeta)[:2] == b"\xff\xd8"
    assert exportar_pdf(data, carpeta, "P-01")[:4] == b"%PDF"


def test_recupera_la_probeta_tras_un_salto_mayor_que_el_rango(tmp_path):
    angulos = [0, MAXIMO, MAXIMO]
    s.escribir_video(tmp_path / "v.avi", angulos)
    assert max(_errores(ejecutar_analisis(_config(tmp_path / "v.avi"), tmp_path), angulos)) < 0.3


def test_contorno_auxiliar_insuficiente_avisa_y_no_inventa_datos(tmp_path):
    angulos = np.linspace(0, MAXIMO, 15)
    s.escribir_video(tmp_path / "v.avi", angulos)
    data = ejecutar_analisis(_config(tmp_path / "v.avi", desplazamiento_max_mm=100.0), tmp_path)
    assert any("salio del contorno auxiliar" in a for a in data["advertencias"])
    assert math.isnan(data["frames"][-1]["puntos"]["extremo"]["x"])
    assert max(e for e in _errores(data, angulos) if math.isfinite(e)) < 0.3


def test_probeta_que_desaparece_queda_sin_lectura(tmp_path):
    video = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), s.FPS, (s.ANCHO, s.ALTO))
    otra = np.random.default_rng(9).normal(size=(s.ALTO, s.ANCHO))
    otra = cv2.GaussianBlur(otra, (0, 0), 1.6)
    otra = np.clip(128 + 45 * otra / otra.std(), 0, 255).astype(np.uint8)
    for img in (s.imagen(0), s.imagen(0.01), otra, s.imagen(0.01)):
        video.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    video.release()
    data = ejecutar_analisis(_config(tmp_path / "v.avi"), tmp_path)
    x = [f["puntos"]["nudo"]["x"] for f in data["frames"]]
    assert math.isnan(x[2])
    assert x[3] == pytest.approx(s.desplazamiento_mm(PUNTOS[0], 0.01)[0], abs=0.3)  # la vuelve a encontrar
    assert any("sin lectura en 1 de 4" in a for a in data["advertencias"])


def test_punto_destruido_por_la_falla_queda_sin_lectura(tmp_path):
    angulos = np.linspace(0, MAXIMO / 2, 21)
    video = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), s.FPS, (s.ANCHO, s.ALTO))
    for a, dano in zip(angulos, np.linspace(0, 1, 21)):
        video.write(cv2.cvtColor(s.imagen(a, dano, PUNTOS[0]), cv2.COLOR_GRAY2BGR))
    video.release()
    data = ejecutar_analisis(_config(tmp_path / "v.avi"), tmp_path)
    x = {n: [f["puntos"][n]["x"] for f in data["frames"]] for n in ("nudo", "extremo")}
    assert math.isfinite(x["nudo"][5]) and math.isnan(x["nudo"][-1])
    assert all(map(math.isfinite, x["extremo"]))  # los puntos sanos no se afectan
    assert max(e for e in _errores(data, angulos) if math.isfinite(e)) < 1.0  # mm; medio pixel
    assert any(a.startswith("nudo: sin lectura") for a in data["advertencias"])

    libro = load_workbook(io.BytesIO(exportar_excel(data, "P-01")))
    assert libro.sheetnames == ["Resumen", "nudo", "extremo", "base"]
    assert libro["nudo"].cell(22, 4).value is None


def test_excel_por_punto(ciclo):
    _, _, data = ciclo
    data = data | {"frames": [dict(f) for f in data["frames"]]}
    data["frames"][3]["carga_n"] = math.nan
    libro = load_workbook(io.BytesIO(exportar_excel(data, "P-01")))
    hoja = libro["nudo"]
    assert hoja.max_row == 30 and hoja["C5"].value is None  # dato faltante: celda vacia
    assert hoja["D16"].value == pytest.approx(250, abs=0.3) and hoja["C16"].value == pytest.approx(40000)
    assert len(hoja._charts) == 1 and len(libro["Resumen"]._charts) == 1


def test_configuracion_invalida(tmp_path):
    s.escribir_video(tmp_path / "v.avi", [0, 0])
    for cambios, texto in (({"puntos": []}, "al menos un punto"), ({"componente": "z"}, "Componente desconocida")):
        with pytest.raises(AnalisisError, match=texto):
            ejecutar_analisis(_config(tmp_path / "v.avi", **cambios), tmp_path)


def test_asistente_y_repeticion_con_config(tmp_path, monkeypatch, capsys):
    s.escribir_video(tmp_path / "v.avi", np.linspace(0, MAXIMO / 4, 5))
    (tmp_path / "c.csv").write_text("t,kN\n0,0\n0.4,12\n")
    marcas = iter([[{"x": 100.0, "y": 100.0}, {"x": 200.0, "y": 100.0}], s.poligono(), [{"x": 300.0, "y": 140.0}]])
    marcar = lambda *a, **k: next(marcas)
    for modulo in ("dic.calibracion", "dic.mallado"):
        monkeypatch.setattr(f"{modulo}.marcar_puntos", marcar)
        monkeypatch.setattr(f"{modulo}.confirmar", lambda *a, **k: True)
    monkeypatch.setattr(main, "listar_camaras", lambda: [])
    monkeypatch.setattr(main, "RAIZ", tmp_path)
    respuestas = iter(
        ["P-01", "", "", str(tmp_path / "v.avi"), "", "", ""]  # probeta, fuente, video, inicio, fin, datos/s
        + ["5", "200", "", "3", "", ""]  # portico, 200 mm = 100 px, subset, detalle alto, offset, componente
        + ["2", str(tmp_path / "c.csv"), "", "", "", "", "", "", ""]  # carga por archivo
    )
    monkeypatch.setattr("builtins.input", lambda *_: next(respuestas))
    monkeypatch.setattr("sys.argv", ["main.py"])
    assert main.main() == 0, capsys.readouterr().out
    carpeta = next((tmp_path / "resultados").iterdir())
    assert {p.name for p in carpeta.iterdir()} == {
        "config_usada.json", "resultados.json", "resultados.csv", "resumen.jpg", "reporte.pdf",
        "desplazamientos.xlsx", "malla_inicial.jpg", "malla_final.jpg",
    }
    cfg = json.loads((carpeta / "config_usada.json").read_text(encoding="utf-8"))
    assert cfg["malla"]["detalle"] == "alto"
    primero = json.loads((carpeta / "resultados.json").read_text(encoding="utf-8"))
    assert primero["curvas_carga_desplazamiento"][0]["y"][-1] == pytest.approx(12000)
    repetido = ejecutar_analisis(main.construir_config(cfg), tmp_path / "otra")
    assert repetido["curvas_carga_desplazamiento"] == primero["curvas_carga_desplazamiento"]

    del cfg["version_config"]
    with pytest.raises(ValueError, match="version anterior"):
        main.construir_config(cfg)
