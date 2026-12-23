"""Tools de rásteres globales por píxel: relieve en un punto o un polígono (Copernicus DEM), bosque
húmedo tropical (JRC TMF), cobertura arbórea y pérdida (Hansen GFC), agua superficial (JRC GSW) y
profundidad del mar (GEBCO).

Van aparte de `server.py` (no pasa de 500 líneas). Cada una devuelve sus filas en `facts.filas`
(una por punto; una por año en la pérdida de una zona) y ninguna fila si el dato no cubre el
lugar: eso es “no encontrado”, no un error.
"""

from __future__ import annotations

from typing import Any

from geo_mcp_kit import geo_meta, geo_result
from mcp.types import ToolAnnotations

from imagery_mcp import criterios, gebco
from imagery_mcp import rasteres_globales as rg
from imagery_mcp.aoi import aoi_bbox
from imagery_mcp.engine import ImageryError


def _punto(lon: float, lat: float) -> tuple[float, float]:
    lon, lat = float(lon), float(lat)
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ImageryError("coordenadas fuera de rango: lon entre -180 y 180, lat entre -90 y 90")
    return lon, lat


def _poligono(aoi_geojson: dict) -> tuple[float, float, float, float]:
    tipo = aoi_geojson.get("type")
    if tipo == "Feature":
        tipo = (aoi_geojson.get("geometry") or {}).get("type")
    if tipo not in ("Polygon", "MultiPolygon"):
        raise ImageryError("se espera un polígono GeoJSON (Polygon o MultiPolygon) en EPSG:4326")
    return aoi_bbox(aoi_geojson)


def _resultado(fn, *args) -> dict[str, Any]:
    return geo_result([], facts=fn(*args))


def registrar(mcp, wrap) -> None:
    """Monta las tools de rásteres globales sobre `mcp`; `wrap` es la ejecución con tiempo máximo."""
    anot = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
    _registrar_puntos(mcp, wrap, geo_meta(inputs={}, outputs=[], cost="low"), anot)
    _registrar_zonas(mcp, wrap, geo_meta(inputs={"aoi_geojson": ["geometry"]}, outputs=[], cost="medium",
                                         geometry_types={"aoi_geojson": ["Polygon", "MultiPolygon"]}), anot)


def _registrar_puntos(mcp, wrap, sin_geo, anot) -> None:
    @mcp.tool(meta=sin_geo, annotations=anot, structured_output=True)
    def imagery_dem_point(lon: float, lat: float) -> dict[str, Any]:
        """ELEVACIÓN de un punto con el modelo digital de superficie Copernicus GLO-30 (30 m): la
        altura del píxel (m sobre el geoide EGM2008) y la pendiente y orientación con sus 8 vecinos.
        Es un modelo de SUPERFICIE: en ciudad y bosque incluye edificios y dosel."""
        return wrap(lambda: _resultado(rg.dem_punto, *_punto(lon, lat)))

    @mcp.tool(meta=sin_geo, annotations=anot, structured_output=True)
    def imagery_tmf_point(lon: float, lat: float) -> dict[str, Any]:
        """BOSQUE HÚMEDO TROPICAL en un punto con JRC TMF v1_2025 (30 m, 1990–2025): la clase de
        transición a finales de 2025 (no perturbado, degradado, deforestado, rebrote…) y el año de la
        primera deforestación y de la primera degradación. Solo cubre el trópico húmedo."""
        return wrap(lambda: _resultado(rg.tmf_punto, *_punto(lon, lat)))

    @mcp.tool(meta=sin_geo, annotations=anot, structured_output=True)
    def imagery_hansen_point(lon: float, lat: float) -> dict[str, Any]:
        """COBERTURA ARBÓREA del año 2000 (%) y AÑO DE PÉRDIDA (2001–2025) de un punto con Hansen
        Global Forest Change v1.13 (UMD/GLAD, ~30 m)."""
        return wrap(lambda: _resultado(rg.hansen_punto, *_punto(lon, lat)))

    @mcp.tool(meta=sin_geo, annotations=anot, structured_output=True)
    def imagery_surface_water_point(lon: float, lat: float) -> dict[str, Any]:
        """OCURRENCIA DE AGUA en un punto con JRC Global Surface Water v1.5 (30 m, 1984–2024): el %
        de las observaciones válidas de Landsat en que el píxel tuvo agua."""
        return wrap(lambda: _resultado(rg.gsw_punto, *_punto(lon, lat)))

    @mcp.tool(meta=sin_geo, annotations=anot, structured_output=True)
    def imagery_gebco_point(lon: float, lat: float) -> dict[str, Any]:
        """PROFUNDIDAD DEL MAR (o altura del terreno) en un punto de Colombia y su mar con la grilla
        GEBCO vigente (15″, ~460 m): la elevación del píxel en metros, negativa bajo el nivel del
        mar. NO sirve para navegar."""
        return wrap(lambda: _resultado(gebco.punto, *_punto(lon, lat)))


def _registrar_zonas(mcp, wrap, zona, anot) -> None:
    @mcp.tool(meta=zona, annotations=anot, structured_output=True)
    def imagery_dem_zone(aoi_geojson: dict) -> dict[str, Any]:
        """RELIEVE de un polígono (hasta 0,25° de lado) con Copernicus GLO-30 a 30 m: elevación
        (mín., p5, media, p95, máx.), pendiente media y p95 y % del área por clase de pendiente."""
        return wrap(lambda: _resultado(rg.dem_zona, aoi_geojson, _poligono(aoi_geojson)))

    @mcp.tool(meta=zona, annotations=anot, structured_output=True)
    def imagery_hansen_zone(aoi_geojson: dict, tree_cover_threshold: int = 30) -> dict[str, Any]:
        """PÉRDIDA DE COBERTURA ARBÓREA por año (2001–2025, ha) en un polígono de hasta 0,1° de lado
        con Hansen GFC v1.13, contando los píxeles con cobertura del 2000 ≥ `tree_cover_threshold` %."""
        return wrap(lambda: _resultado(rg.hansen_zona, aoi_geojson, _poligono(aoi_geojson),
                                       int(tree_cover_threshold)))

    @mcp.tool(meta=zona, annotations=anot, structured_output=True)
    def imagery_gfc2020_zone(aoi_geojson: dict) -> dict[str, Any]:
        """BOSQUE AL 31-12-2020 en un polígono de hasta 0,1° de lado con el mapa de referencia del
        Reglamento (UE) 2023/1115, JRC Global Forest Cover 2020 V4 (~10 m): hectáreas de bosque y
        % del polígono."""
        return wrap(lambda: _resultado(rg.gfc2020_zona, aoi_geojson, _poligono(aoi_geojson)))

    @mcp.tool(meta=zona, annotations=anot, structured_output=True)
    def imagery_eudr_loss_in_forest_zone(aoi_geojson: dict) -> dict[str, Any]:
        """PÉRDIDA DE COPA SOBRE EL BOSQUE DE 2020 en un polígono de hasta 0,1° de lado: Hansen GFC
        (pérdida por año, 30 m) cruzado píxel a píxel con el JRC GFC2020 (bosque al 31-12-2020, 10 m)."""
        return wrap(lambda: _resultado(rg.eudr_perdida_en_bosque, aoi_geojson, _poligono(aoi_geojson)))

    @mcp.tool(meta=zona, annotations=anot, structured_output=True)
    def imagery_forest_loss_since_cutoff(aoi_geojson: dict, criterion: str = "eudr") -> dict[str, Any]:
        """PÉRDIDA DE BOSQUE DESDE EL CORTE DE UNA NORMA de compra en un polígono de hasta 0,1° de
        lado: `criterion` es eudr (31-12-2020, línea base JRC 2020), rainforest (01-01-2014),
        rspo_hcv (11-2005), rspo_hcs (15-11-2018), 4c (01-01-2006) o bonsucro (01-01-2008), con
        línea base Hansen. Pérdida por año desde el corte y la parte sobre el bosque de esa fecha."""
        return wrap(lambda: _resultado(criterios.perdida_desde_corte, aoi_geojson,
                                       _poligono(aoi_geojson), criterion))
