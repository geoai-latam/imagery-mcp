"""Rásteres globales por píxel (rasteres_globales, capas_globales._fraccion): ventana y área, sin red."""

import numpy as np
import pytest
from rasterio.transform import from_origin

from imagery_mcp import auth, rasteres_globales, tools_rasteres
from imagery_mcp.capas_globales import _fraccion
from imagery_mcp.engine import ImageryError

PASO = 0.00025   # el píxel de Hansen (~28 m)
TR = from_origin(-74.0, 5.0, PASO, PASO)


def caja(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def test_ventana_de_un_predio_mas_angosto_que_medio_pixel_no_queda_vacia():
    # 11 m de ancho dentro de un píxel de 28 m: con round_lengths() la ventana salía de ancho 0
    x0 = -74.0 + 10.4 * PASO
    v = rasteres_globales.ventana_afuera((x0, 4.99, x0 + 0.0001, 4.995), TR)
    assert v.width >= 1 and v.height >= 1
    assert v.col_off == 10


def test_ventana_redondea_hacia_afuera_en_los_dos_bordes():
    v = rasteres_globales.ventana_afuera((-74.0 + 2.6 * PASO, 5.0 - 7.2 * PASO, -74.0 + 5.4 * PASO, 5.0 - 3.3 * PASO), TR)
    assert (v.col_off, v.row_off, v.width, v.height) == (2, 3, 4, 5)


def test_ventana_alineada_no_crece():
    v = rasteres_globales.ventana_afuera((-74.0 + 2 * PASO, 5.0 - 6 * PASO, -74.0 + 5 * PASO, 5.0 - 1 * PASO), TR)
    assert (v.col_off, v.row_off, v.width, v.height) == (2, 1, 3, 5)


def test_la_fraccion_suma_el_area_del_poligono():
    # 2,5 × 3,5 píxeles: con el centro serían 2 × 3 o 3 × 4 píxeles enteros
    f = _fraccion(caja(-74.0, 5.0 - 3.5 * PASO, -74.0 + 2.5 * PASO, 5.0), (6, 6), TR)
    assert f.sum() == pytest.approx(2.5 * 3.5, rel=0.01)
    assert f.max() == 1.0 and 0 < f[0, 2] < 1


def test_la_fraccion_de_un_punto_es_todo_el_recuadro():
    assert _fraccion({"type": "Point", "coordinates": [-74.0, 5.0]}, (3, 4), TR).sum() == 12


def test_las_tools_de_zona_piden_un_poligono():
    with pytest.raises(ImageryError, match="polígono"):
        tools_rasteres._poligono({"type": "Point", "coordinates": [-74.0, 5.0]})
    with pytest.raises(ImageryError, match="fuera de rango"):
        tools_rasteres._punto(-200, 5)


def test_hansen_zona_pesa_cada_pixel_por_su_fraccion(monkeypatch):
    forma = (4, 4)
    capas = {"lossyear": np.full(forma, 22, "uint8"), "treecover2000": np.full(forma, 80, "uint8"),
             "datamask": np.ones(forma, "uint8")}
    monkeypatch.setattr(rasteres_globales, "_leer_hansen", lambda bbox: (capas, TR))
    aoi = caja(-74.0, 5.0 - 1.5 * PASO, -74.0 + 1.5 * PASO, 5.0)
    r = rasteres_globales.hansen_zona(aoi, (-74.0, 5.0 - 1.5 * PASO, -74.0 + 1.5 * PASO, 5.0), 30)
    assert r["filas"][0]["anio"] == 2022
    assert r["filas"][0]["perdida_ha"] == pytest.approx(r["area_tierra_ha"], rel=0.01)
    assert r["area_tierra_ha"] == pytest.approx(2.25 * 0.0763, rel=0.05)   # 2,25 píxeles de ~0,076 ha


def test_las_tools_de_rasteres_tienen_scope():
    nombres = {"imagery_dem_point", "imagery_dem_zone", "imagery_tmf_point", "imagery_hansen_point",
               "imagery_hansen_zone", "imagery_gfc2020_zone", "imagery_eudr_loss_in_forest_zone",
               "imagery_surface_water_point", "imagery_gebco_point", "imagery_forest_loss_since_cutoff"}
    assert nombres <= set(auth.TOOL_SCOPES)


def test_jrc_caido_es_fuente_no_disponible(monkeypatch):
    """El FTP del JRC sin responder (2026-12-21) salía `parametro_invalido` y el consumidor lo leía
    como error propio: es la fuente la que no entrega el dato."""
    import rasterio
    from geo_mcp_kit.runner import ToolRunner
    from rasterio.errors import RasterioIOError

    from imagery_mcp import rasteres_globales as rg
    from imagery_mcp.engine import FuenteNoDisponible, ImageryError

    def _caido(*a, **k):
        raise RasterioIOError("'/vsicurl/https://jeodpp.jrc.ec.europa.eu/…' not recognized")

    monkeypatch.setattr(rasterio, "open", _caido)
    aoi = {"type": "Polygon", "coordinates": [[[-74.305, 1.795], [-74.295, 1.795], [-74.295, 1.805],
                                               [-74.305, 1.805], [-74.305, 1.795]]]}
    bbox = (-74.305, 1.795, -74.295, 1.805)
    with pytest.raises(FuenteNoDisponible):
        rg.gfc2020_zona(aoi, bbox)
    r = ToolRunner(timeout_s=30, service="t", expected_errors=(ImageryError,)).run(
        rg.gfc2020_zona, aoi, bbox, timeout_s=30)
    assert r["codigo"] == "fuente_no_disponible"


def test_gfc2020_usa_la_otra_copia_si_una_no_responde(monkeypatch):
    """Si la primera copia del GFC2020 no responde se lee la siguiente (son los mismos bytes)."""
    import numpy as np
    import rasterio
    from affine import Affine
    from rasterio.errors import RasterioIOError

    from imagery_mcp import rasteres_globales as rg

    abiertas = []

    class _Ds:
        transform = Affine(8.333333333333333e-05, 0, -180,
                           0, -8.333333333333333e-05, 80)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a, window=None, **k):
            return np.ones((int(window.height), int(window.width)), dtype="uint8")

        def window_transform(self, v):
            return rasterio.windows.transform(v, self.transform)

    def _abrir(url, *a, **k):
        abiertas.append(url)
        if url == rg.GFC2020_URLS[0]:
            raise RasterioIOError("sin respuesta")
        return _Ds()

    monkeypatch.setattr(rasterio, "open", _abrir)
    aoi = {"type": "Polygon", "coordinates": [[[-74.305, 1.795], [-74.295, 1.795], [-74.295, 1.805],
                                               [-74.305, 1.805], [-74.305, 1.795]]]}
    r = rg.gfc2020_zona(aoi, (-74.305, 1.795, -74.295, 1.805))
    assert abiertas == list(rg.GFC2020_URLS)
    assert r["filas"][0]["pct_bosque_2020"] == 100.0


def test_perdida_desde_corte_usa_la_linea_base_de_la_norma(monkeypatch):
    from imagery_mcp import criterios

    # 4 × 4 píxeles con dosel 80 %: fila 0 perdida en 2010, fila 1 en 2015, fila 2 en 2022, fila 3 intacta
    perdida = np.zeros((4, 4), "uint8")
    perdida[0], perdida[1], perdida[2] = 10, 15, 22
    capas = {"lossyear": perdida, "treecover2000": np.full((4, 4), 80, "uint8"), "datamask": np.ones((4, 4), "uint8")}
    monkeypatch.setattr(rasteres_globales, "_leer_hansen", lambda bbox: (capas, TR))
    bbox = (-74.0, 5.0 - 4 * PASO, -74.0 + 4 * PASO, 5.0)
    r = criterios.perdida_desde_corte(caja(*bbox), bbox, "rainforest")
    px = r["area_poligono_ha"] / 16
    assert r["cuenta_desde"] == "2014-01-01" and r["primer_anio_contado"] == 2014
    assert not r["anio_del_corte_parcial"]
    assert [f["anio"] for f in r["filas"]] == [2015, 2022]           # la de 2010 es anterior al corte
    assert r["bosque_al_corte_ha"] == pytest.approx(12 * px, rel=0.01)  # sin la fila perdida en 2010
    assert r["perdida_desde_corte_en_bosque_ha"] == pytest.approx(8 * px, rel=0.01)
    hcs = criterios.perdida_desde_corte(caja(*bbox), bbox, "rspo_hcs")
    assert hcs["primer_anio_contado"] == 2018 and hcs["anio_del_corte_parcial"]
    assert [f["anio"] for f in hcs["filas"]] == [2022]
    hcv = criterios.perdida_desde_corte(caja(*bbox), bbox, "RSPO_HCV")
    assert hcv["corte_aproximado"] and [f["anio"] for f in hcv["filas"]] == [2010, 2015, 2022]


def test_perdida_desde_corte_rechaza_un_criterio_desconocido():
    from imagery_mcp import criterios

    with pytest.raises(ImageryError, match="criterio desconocido"):
        criterios.perdida_desde_corte(caja(-74.0, 4.99, -73.99, 5.0), (-74.0, 4.99, -73.99, 5.0), "fsc")
