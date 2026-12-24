"""imagery-mcp: vista previa PNG para modelos con visión (`imagery_preview`). Offline."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin

from imagery_mcp import engine, tools_vista_previa, vista_previa
from imagery_mcp.config import Limits
from imagery_mcp.providers import Scene

AOI = {"type": "Polygon", "coordinates": [[[-74.1, 4.6], [-74.09, 4.6], [-74.09, 4.61], [-74.1, 4.61], [-74.1, 4.6]]]}
ESCENA = Scene(id="S2B_MSIL2A_20260110T152649_R025_T18NWL_20260110T204206", datetime="2026-01-10T15:26:49Z",
               cloud_pct=3, bbox=[-75.0, 4.0, -73.0, 6.0], red_href="r", nir_href="n", provider="test",
               bands={b: f"mem://{b}" for b in ("red", "green", "blue", "nir")})


class _Proveedor:
    name = "test"

    def search(self, *a, **kw):
        return [ESCENA]

    def sign(self, h):
        return h


@pytest.fixture
def bandas(monkeypatch):
    def _leer(href, bbox, max_lado_px=None, **kw):
        lado = min(300, max_lado_px or 300)
        rng = np.random.default_rng(0)
        datos = (rng.random((lado, lado)) * 0.2 + 0.02).astype("float32")
        datos[:10] = 0.0   # franja sin dato
        return engine.BandWindow(datos, from_origin(600000, 510000, 10 * 300 / lado, 10 * 300 / lado),
                                 "EPSG:32618", bbox)

    monkeypatch.setattr(engine, "read_band_window", _leer)


def _imagen(r: dict):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(r["png_b64"])))


@pytest.mark.parametrize("producto", ["true_color", "false_color", "ndvi", "evi"])
def test_png_de_cada_producto(bandas, producto):
    r = vista_previa.run_preview(_Proveedor(), AOI, Limits(), product=producto, max_px=128)
    img = _imagen(r)
    assert img.format == "PNG" and max(img.size) <= 128 and img.mode == "RGB"
    assert r["pct_px_sin_dato"] > 0 and "nube" in r["gris_es"]
    assert np.asarray(img)[0, 0].tolist() == [96, 96, 96]   # lo enmascarado es gris, no suelo


def test_resultado_mcp_trae_imagen_y_hechos(bandas):
    res = tools_vista_previa.resultado(vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=64))
    tipos = [c.type for c in res.content]
    assert tipos == ["image", "text"] and res.content[0].mimeType == "image/png"
    assert res.structuredContent["geo_result"] == "1" and "png_b64" not in res.structuredContent["facts"]
    assert res.structuredContent["facts"]["escena"]["id"] == ESCENA.id


def test_error_queda_como_dato():
    res = tools_vista_previa.resultado({"error": "sin escenas"})
    assert res.content[0].type == "text" and res.structuredContent == {"error": "sin escenas"}


def test_tope_de_lado(bandas):
    r = vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=5000)
    assert max(_imagen(r).size) <= vista_previa.MAX_LADO


def test_escoge_la_escena_con_mas_area_valida_no_la_menos_nublada(monkeypatch):
    """Chocó: la escena «menos nublada» tapaba el AOI entero. Gana la que deja más área válida DENTRO."""
    tapada = Scene(id="S2A_TAPADA", datetime="2024-05-30T15:36:00Z", cloud_pct=2, bbox=[-75.0, 4.0, -73.0, 6.0],
                   red_href="r", nir_href="n", provider="test", bands={b: f"mem://tapada/{b}" for b in ("red", "green", "blue")})
    limpia = Scene(id="S2B_LIMPIA", datetime="2024-08-10T15:36:00Z", cloud_pct=15, bbox=[-75.0, 4.0, -73.0, 6.0],
                   red_href="r", nir_href="n", provider="test", bands={b: f"mem://limpia/{b}" for b in ("red", "green", "blue")})

    class Prov(_Proveedor):
        def search(self, *a, **kw):
            return [tapada, limpia]

    def _leer(href, bbox, max_lado_px=None, **kw):
        lado = min(100, max_lado_px or 100)
        datos = np.full((lado, lado), 0.1, "float32")
        if "tapada" in href:
            datos[: int(lado * 0.9)] = 0.0   # 90 % sin dato en el AOI
        return engine.BandWindow(datos, from_origin(600000, 510000, 10, 10), "EPSG:32618", bbox)

    monkeypatch.setattr(engine, "read_band_window", _leer)
    r = vista_previa.run_preview(Prov(), AOI, Limits(), max_px=64)
    assert r["escena"]["id"] == "S2B_LIMPIA"
    assert {e["id"]: e["valido_en_aoi_pct"] for e in r["escenas_probadas"]}["S2A_TAPADA"] < 20


def test_un_punto_se_mira_en_su_cuadro():
    caja = vista_previa.cuadro_si_es_punto({"type": "Point", "coordinates": [-76.528, 1.030]}, 500)
    (x0, y0), (x1, _), (_, y1) = caja["coordinates"][0][0], caja["coordinates"][0][1], caja["coordinates"][0][2]
    assert abs((x1 - x0) * 111_320 - 1000) < 5 and abs((y1 - y0) * 110_574 - 1000) < 5
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                                                     "geometry": {"type": "Point", "coordinates": [-76.5, 1.0]}}]}
    assert vista_previa.cuadro_si_es_punto(fc, 500)["type"] == "Polygon"
    assert vista_previa.cuadro_si_es_punto(AOI, 500) is AOI            # un polígono queda igual


def test_preview_desde_un_punto(bandas):
    r = vista_previa.run_preview(_Proveedor(), {"type": "Point", "coordinates": [-74.095, 4.605]}, Limits(), max_px=64)
    assert r["png_b64"] and r["bounds"]


def test_vista_chica_se_agranda_y_lleva_el_borde():
    """Un lote de ~30 px se agranda a ≥ 256 px por vecino más cercano y su borde sale amarillo."""
    import numpy as np
    from affine import Affine

    from imagery_mcp.vista_previa import MIN_LADO, agrandar_y_bordear

    rgb = np.full((3, 30, 30), 50, dtype="uint8")
    valido = np.ones((30, 30), dtype=bool)
    tr = Affine(0.0001, 0, -74.0, 0, -0.0001, 5.0)   # 30 × 30 px de ~11 m
    aoi = {"type": "Polygon", "coordinates": [[[-73.9995, 4.9995], [-73.9975, 4.9995], [-73.9975, 4.9975],
                                               [-73.9995, 4.9975], [-73.9995, 4.9995]]]}
    out, val, k = agrandar_y_bordear(rgb.copy(), valido, aoi, tr, "EPSG:4326", con_borde=True)
    assert k == 9 and out.shape == (3, 270, 270) and max(out.shape[1:]) >= MIN_LADO
    amarillo = (out[0] == 255) & (out[1] == 255) & (out[2] == 0)
    assert 0 < amarillo.sum() < 0.1 * amarillo.size   # una línea, no un relleno
    assert not amarillo[135, 135]                     # el centro del lote no se pinta
    _, _, k2 = agrandar_y_bordear(np.zeros((3, 600, 400), "uint8"), np.ones((600, 400), bool), aoi, tr,
                                  "EPSG:4326", con_borde=False)
    assert k2 == 1


def test_perdida_de_hansen_se_pinta_como_borde_magenta(bandas, monkeypatch):
    """Un bloque de pérdida desde 2021 sale como una línea magenta sobre la imagen, no un relleno."""
    from imagery_mcp import bosque

    pedidos = {}

    def _mosaico(plantilla, nombrar, capa, bbox, tr, alto, ancho, crs="EPSG:4326"):
        pedidos.update(capa=capa, crs=crs, forma=(alto, ancho))
        anio = np.zeros((alto, ancho), dtype="uint8")
        anio[40:80, 40:80] = 22     # 2022: entra
        anio[100:120, 100:120] = 15  # 2015: no entra
        return anio

    monkeypatch.setattr(bosque, "mosaico", _mosaico)
    r = vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=128, perdida_desde=2021)
    assert pedidos["capa"] == "lossyear" and pedidos["crs"] == "EPSG:32618"
    p = r["perdida_pintada"]
    assert p["desde"] == 2021 and "magenta" in p["es"] and p["px_pintados"] > 0
    lado = pedidos["forma"][0]
    assert p["ha_aprox_en_la_vista"] == round(40 * 40 * (3000 / lado) ** 2 / 1e4, 2)
    img = np.asarray(_imagen(r))
    magenta = (img[..., 0] == 255) & (img[..., 1] == 0) & (img[..., 2] == 255)
    assert 0 < magenta.sum() < 40 * 4 * 2   # el contorno del bloque, no el bloque


def test_perdida_sin_hansen_no_tumba_la_imagen(bandas, monkeypatch):
    from imagery_mcp import bosque, errores

    def _falla(*a, **kw):
        raise errores.FuenteNoDisponible("no se pudo leer la tesela")

    monkeypatch.setattr(bosque, "mosaico", _falla)
    r = vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=64, perdida_desde=2021)
    assert r["png_b64"] and "no se pudo" in r["perdida_pintada"]["error"]
    monkeypatch.setattr(bosque, "mosaico", lambda *a, **kw: None)
    r = vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=64, perdida_desde=2021)
    assert r["perdida_pintada"]["sin_cobertura"] is True
    with pytest.raises(engine.ImageryError, match="2001 a 2025"):
        vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=64, perdida_desde=1999)
    assert vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=64)["perdida_pintada"] is None


def test_el_marco_de_la_imagen_no_es_borde_de_la_perdida():
    """Una pérdida que sigue fuera de la imagen no dibuja el marco (Guaviare, Landsat 2014)."""
    from imagery_mcp.vista_perdida import borde

    todo = np.ones((6, 6), dtype=bool)
    assert not borde(todo).any()
    media = np.zeros((6, 6), dtype=bool)
    media[:, :3] = True                       # la mitad izquierda, pegada al marco
    linea = borde(media)
    assert linea[:, 2].all() and not linea[:, :2].any()   # solo la línea donde termina la pérdida


def test_el_marco_agranda_el_recuadro_y_no_el_borde(monkeypatch):
    """Un lote chico con `marco_m` se lee con su entorno; el borde amarillo sigue siendo el del lote."""
    caja = vista_previa.con_marco(AOI, 200)["coordinates"][0]
    assert caja[0][0] < -74.1 - 0.0017 and caja[2][1] > 4.61 + 0.0017   # ~200 m por lado (0,0018°)
    assert vista_previa.con_marco(AOI, 0) is AOI
    assert vista_previa.con_marco(AOI, 99_999)["coordinates"][0][0][0] > -74.1 - 0.019   # tope de 2 km
    leidos: list = []

    def _leer(href, bbox, max_lado_px=None, **kw):
        leidos.append(tuple(bbox))
        return engine.BandWindow(np.full((64, 64), 0.1, "float32"), from_origin(600000, 510000, 10, 10),
                                 "EPSG:32618", bbox)

    monkeypatch.setattr(engine, "read_band_window", _leer)
    r = vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=64, marco_m=200)
    assert r["marco_m"] == 200 and r["borde_es"].startswith("amarillo")
    assert min(b[0] for b in leidos) < -74.1 - 0.0017
    assert vista_previa.run_preview(_Proveedor(), AOI, Limits(), max_px=64)["marco_m"] is None
