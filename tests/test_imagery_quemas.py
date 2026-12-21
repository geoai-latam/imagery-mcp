"""imagery-mcp: severidad de quema por dNBR (`imagery_burn_severity`). Offline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin

from imagery_mcp import engine, lienzo, quemas, tools_quemas
from imagery_mcp.config import Limits
from imagery_mcp.providers import BandScaling, Scene

AOI = {"type": "Polygon", "coordinates": [[[-74.11, 4.6], [-74.09, 4.6], [-74.09, 4.62], [-74.11, 4.62], [-74.11, 4.6]]]}   # cubre los rasters falsos (600000 E, 510000 N, 18N)
_TR = from_origin(600000, 510000, 10, 10)


def _s2(fecha: str, nubes: float = 5.0, **kw) -> Scene:
    f = fecha.replace("-", "")
    return Scene(id=f"S2B_MSIL2A_{f}T152649_R025_T18NWL_{f}T204206", datetime=f"{fecha}T15:26:49Z",
                 cloud_pct=nubes, bbox=[-75.0, 4.0, -73.0, 6.0], red_href="r", nir_href="n", provider="test",
                 bands={"nir": f"mem://nir/{fecha}", "swir22": f"mem://swir22/{fecha}"}, **kw)


ANTES, DESPUES = _s2("2026-01-10", 3), _s2("2026-03-01", 2)


class _Proveedor:
    name = "test"

    def __init__(self, escenas):
        self.escenas = escenas

    def search(self, aoi, d0, d1, nubes, limit, **kw):
        return [s for s in self.escenas if d0 <= s.datetime[:10] <= d1 and s.cloud_pct < nubes]

    def get_scene(self, sid, **kw):
        return next((s for s in self.escenas if s.id == sid), None)

    def sign(self, h):
        return h


def _nbr_a_bandas(nbr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    swir = np.full_like(nbr, 0.1)
    return swir * (1 + nbr) / (1 - nbr), swir   # (nir, swir22) con NBR exacto


@pytest.fixture
def bandas(monkeypatch, tmp_path):
    monkeypatch.setattr(lienzo, "DIR", str(tmp_path))
    antes = np.full((20, 20), 0.6, "float32")
    despues = antes.copy()
    despues[:10] = 0.6 - 0.8     # 200 px con severidad alta (dNBR 0,8)
    despues[10:15] = 0.6 - 0.3   # 100 px moderada-baja (dNBR 0,3)
    despues[15:, :5] = 0.6 + 0.3  # 25 px de rebrote alto (dNBR −0,3)
    arrays = {"2026-01-10": antes, "2026-03-01": despues}

    def _leer(href, bbox, **kw):
        banda, fecha = href.split("//")[1].split("/")
        nir, swir = _nbr_a_bandas(arrays[fecha])
        return engine.BandWindow((nir if banda == "nir" else swir).astype("float32"), _TR, "EPSG:32618", bbox)

    monkeypatch.setattr(engine, "read_band_window", _leer)


def test_hectareas_por_clase(bandas):
    r = quemas.run_burn_severity(_Proveedor([ANTES, DESPUES]), AOI, Limits(), scene_a=ANTES.id, scene_b=DESPUES.id)
    por_clase = {c["clase"]: c["ha"] for c in r["clases"]}
    assert r["ha_px"] == 0.01   # 10 m × 10 m
    assert por_clase["severidad alta"] == 2.0 and por_clase["moderada-baja"] == 1.0
    assert por_clase["rebrote alto"] == 0.25 and por_clase["sin quemar"] == 0.75
    assert r["ha_quemadas"] == 3.0 and sum(c["pct"] for c in r["clases"]) == pytest.approx(100, abs=0.5)
    assert r["par_elegido_automaticamente"] is None and r["rbr_media_en_quemado"] > 0
    assert r["offset_fenologico"]["dnbr"] == pytest.approx(0.55)   # ardió > 50 %: el supuesto no aplica y se declara
    assert "mitad" in r["offset_fenologico"]["supuesto"]
    geo = tools_quemas.resultado(r)
    assert [a["kind"] for a in geo["artifacts"]] == ["raster_tiles", "feature_collection", "table"]


def test_solo_con_la_fecha_elige_el_par(bandas):
    r = quemas.run_burn_severity(_Proveedor([ANTES, DESPUES]), AOI, Limits(), event_date="2026-02-01",
                                 max_cloud_pct=30)
    assert r["escena_antes"]["id"] == ANTES.id and r["escena_despues"]["id"] == DESPUES.id
    assert r["par_elegido_automaticamente"]["fecha_b"] == "2026-03-01"


def test_errores_honestos(bandas):
    with pytest.raises(engine.ImageryError, match="event_date"):
        quemas.run_burn_severity(_Proveedor([]), AOI, Limits())
    with pytest.raises(engine.ImageryError, match="par"):
        quemas.run_burn_severity(_Proveedor([ANTES]), AOI, Limits(), event_date="2026-02-01", max_cloud_pct=30)
    with pytest.raises(engine.ImageryError, match="misma"):
        quemas.run_burn_severity(_Proveedor([ANTES]), AOI, Limits(), scene_a=ANTES.id, scene_b=ANTES.id)
    dn = _s2("2021-03-01", scaling={"nir": BandScaling(), "swir22": BandScaling()})
    dn.processing_baseline = "02.14"
    with pytest.raises(engine.ImageryError, match="radiométricamente"):
        quemas.run_burn_severity(_Proveedor([dn, DESPUES]), AOI, Limits(), scene_a=dn.id, scene_b=DESPUES.id)


def test_offset_fenologico_quita_el_secado_de_la_estacion():
    dnbr = np.full((10, 10), 0.12, "float32")   # todo el AOI "baja" 0,12 por la sequía
    dnbr[0] = 0.7                               # 10 % ardió de verdad
    off = quemas._offset_fenologico(dnbr)
    assert off["dnbr"] == pytest.approx(0.12)
    assert int(((dnbr - off["dnbr"]) >= quemas.QUEMADO_DESDE).sum()) == 10   # sin offset serían 100
    assert quemas._offset_fenologico(np.full((2, 2), np.nan)) is None


def test_mide_dentro_del_poligono_no_del_recuadro():
    """Nemocón medía su recuadro (15.800 ha) y no su límite (9.509 ha): fuera del polígono es NaN."""
    from rasterio.warp import transform

    from imagery_mcp.aoi import recortar_al_aoi

    tr = from_origin(600000, 510000, 10, 10)
    (x0, x1), (y0, y1) = transform("EPSG:32618", "EPSG:4326", [600000, 600200], [510000, 509000])
    tri = {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x0, y1], [x0, y0]]]}   # triángulo: mitad
    datos = recortar_al_aoi(np.ones((100, 20), "float32"), tri, tr, "EPSG:32618")
    assert 0.4 < np.isfinite(datos).mean() < 0.6
    assert np.isfinite(recortar_al_aoi(np.ones((5, 5), "float32"), {"type": "Point", "coordinates": [x0, y0]},
                                       tr, "EPSG:32618")).all()


def test_lo_quemado_sale_como_poligonos_para_cruzarlo(bandas):
    """Nemocón 2026-12-16: con solo el ráster el agente no podía medir cuánta quema cayó en el páramo."""
    r = quemas.run_burn_severity(_Proveedor([ANTES, DESPUES]), AOI, Limits(), scene_a=ANTES.id, scene_b=DESPUES.id)
    fc = r["parches_quemados_geojson"]
    assert len(fc["features"]) == 1                       # las filas 0–14 son un solo parche de 3 ha
    f = fc["features"][0]
    assert f["properties"]["ha"] == pytest.approx(3.0) and f["geometry"]["type"] == "Polygon"
    assert f["properties"]["media"] == pytest.approx((200 * 0.8 + 100 * 0.3) / 300, abs=1e-3)
    lon, lat = f["geometry"]["coordinates"][0][0]
    assert -76 < lon < -72 and 3 < lat < 6
    assert r["parches_quemados"]["ha_devueltas"] == pytest.approx(3.0)
    assert "parches_quemados_geojson" not in tools_quemas.resultado(r)["facts"]


def test_con_compuestos_cada_lado_es_la_mediana_sin_nubes(monkeypatch, tmp_path):
    """Nemocón 2026-12-21: antes del fuego ninguna escena estaba despejada (la del 08-01 dejaba 41,7 %
    sin dato). Con periodos, cada lado es la mediana del NBR de varias escenas con la nube enmascarada."""
    monkeypatch.setattr(lienzo, "DIR", str(tmp_path))
    sano, nube = np.full((20, 20), 0.6, "float32"), np.full((20, 20), 0.6, "float32")
    nube[:12] = np.nan                                   # media escena tapada
    quemado = sano.copy()
    quemado[:10] = 0.6 - 0.8                             # 200 px de severidad alta
    arrays = {"2025-12-05": nube, "2025-12-20": sano, "2026-01-04": nube,
              "2026-02-10": quemado, "2026-02-25": quemado}

    def _leer(href, bbox, **kw):
        banda, fecha = href.split("//")[1].split("/")
        nir, swir = _nbr_a_bandas(arrays[fecha])
        return engine.BandWindow((nir if banda == "nir" else swir).astype("float32"), _TR, "EPSG:32618", bbox)

    monkeypatch.setattr(engine, "read_band_window", _leer)
    escenas = [_s2(f, 20) for f in arrays]
    r = quemas.run_burn_severity(_Proveedor(escenas), AOI, Limits(), before_from="2025-12-01",
                                 before_to="2026-01-15", after_from="2026-02-01", after_to="2026-02-28")
    assert r["escena_antes"]["compuesto"] and len(r["escena_antes"]["escenas"]) == 3
    assert r["escena_despues"]["fecha"] == "2026-02-01 a 2026-02-28"
    assert r["px_sin_dato_pct"] == 0.0                   # la escena despejada llena lo que tapan las nubes
    assert r["ha_quemadas"] == 2.0
    assert tools_quemas.resultado(r)["artifacts"][0]["kind"] == "raster_tiles"


def test_compuestos_errores_honestos(bandas):
    with pytest.raises(engine.ImageryError, match="los cuatro"):
        quemas.run_burn_severity(_Proveedor([ANTES, DESPUES]), AOI, Limits(), before_from="2026-01-01")
    with pytest.raises(engine.ImageryError, match="antes de que empiece"):
        quemas.run_burn_severity(_Proveedor([ANTES, DESPUES]), AOI, Limits(), before_from="2026-01-01",
                                 before_to="2026-03-01", after_from="2026-02-01", after_to="2026-03-15")
    with pytest.raises(engine.ImageryError, match="al menos 2 escenas"):
        quemas.run_burn_severity(_Proveedor([ANTES, DESPUES]), AOI, Limits(), before_from="2026-01-01",
                                 before_to="2026-01-31", after_from="2026-02-01", after_to="2026-03-15")
