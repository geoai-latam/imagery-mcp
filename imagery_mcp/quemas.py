"""SEVERIDAD DE QUEMA (dNBR): NBR antes − NBR después del fuego, sobre un par de escenas comparables, y
las hectáreas por clase de severidad de USGS (Key & Benson 2006, FIREMON).

El par lo da `imagery_find_pairs` (misma tesela/órbita, poca nube, misma época del año) o el que pase
el agente. Se declaran también el RBR (dNBR relativo, Parks et al. 2014: compara mejor entre
vegetaciones de distinta densidad, como páramo y bosque) y los píxeles sin dato en alguna de las dos.

Con `before_from/before_to` y `after_from/after_to` cada lado es un COMPUESTO SIN NUBES (la mediana
del NBR de varias escenas con la nube enmascarada) en vez de una escena: en los Andes casi nunca hay
una escena despejada justo antes del fuego (Nemocón, enero de 2024: la del 08-01 dejaba 41,7 % sin dato
y la del 23-01 ya era de durante el incendio).

Las clases son las de la literatura, no un juicio: un dNBR alto en un cultivo cosechado o en un
deslizamiento también sale «quemado». El agente lo cruza con focos de calor (NASA FIRMS) o alertas.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from imagery_mcp import lienzo, poligonos
from imagery_mcp.aoi import aoi_bbox, check_aoi, dentro_del_aoi
from imagery_mcp.lectura import leer_bandas

#: (límite inferior, clase) en orden; la última clase va hasta +∞. Key & Benson (2006), tabla de USGS.
CLASES = (
    (-np.inf, "rebrote alto"), (-0.25, "rebrote bajo"), (-0.1, "sin quemar"), (0.1, "severidad baja"),
    (0.27, "moderada-baja"), (0.44, "moderada-alta"), (0.66, "severidad alta"),
)
QUEMADO_DESDE = 0.1
#: parches quemados que salen como polígonos: los mayores, sin el ruido de píxeles sueltos
MAX_PARCHES, MIN_HA_PARCHE = 40, 1.0
REFERENCIA = "Key & Benson (2006), FIREMON Landscape Assessment; RBR: Parks et al. (2014)"


def _eng():
    from imagery_mcp import engine

    return engine


def _nbr(provider: Any, scene: Any, bbox: Any, limits: Any) -> tuple[np.ndarray, Any]:
    leidas = leer_bandas(provider, scene, ["nir", "swir22"], bbox, limits, max_lado_px=2000)
    nir, swir = leidas.valores["nir"], leidas.valores["swir22"]
    with np.errstate(divide="ignore", invalid="ignore"):
        nbr = (nir - swir) / (nir + swir)
    nbr[~np.isfinite(nbr)] = np.nan
    return nbr, _eng().BandWindow(nbr, leidas.transform, leidas.crs, bbox)


def _escena(provider: Any, scene_id: str, collection: str | None) -> Any:
    return _eng()._filter_requested_scene(provider, [], scene_id, collection)[0]


def _par(provider: Any, aoi: dict, limits: Any, event_date: str | None, scene_a: str | None,
         scene_b: str | None, collection: str | None, max_cloud_pct: float | None) -> tuple[Any, Any, dict | None]:
    """Las dos escenas: las pedidas o, con solo la fecha del fuego, el mejor par de imagery_find_pairs."""
    eng = _eng()
    if scene_a and scene_b:
        return _escena(provider, scene_a, collection), _escena(provider, scene_b, collection), None
    if not event_date:
        raise eng.ImageryError("pasa la fecha del incendio (event_date) o las dos escenas (scene_a y scene_b)")
    from imagery_mcp.pares import run_find_pairs

    pares = run_find_pairs(provider, aoi, event_date, limits, days_before=90, days_after=60,
                           max_cloud_pct=max_cloud_pct, collection=collection, n=1)
    if not pares["pares"]:
        raise eng.ImageryError(f"no hay un par de escenas para medir la quema: {pares['sin_pares']}")
    p = pares["pares"][0]
    return _escena(provider, p["scene_a"], collection), _escena(provider, p["scene_b"], collection), p


def _nbr_compuesto(provider: Any, bbox: Any, desde: str, hasta: str, limits: Any, collection: str | None,
                   max_cloud_pct: float | None) -> tuple[np.ndarray, Any, dict]:
    """El NBR mediano de las escenas del periodo (nube enmascarada), su grilla y qué entró."""
    import warnings

    from imagery_mcp import compuesto

    eng = _eng()
    d0, d1 = compuesto._periodo(desde, hasta)
    escenas = compuesto._escenas(provider, bbox, d0, d1, max_cloud_pct or 80.0, collection, compuesto.MAX_ESCENAS)
    if len(escenas) < 2:
        raise eng.ImageryError(f"hacen falta al menos 2 escenas entre {d0} y {d1} para el compuesto (hay "
                               f"{len(escenas)}): amplía el periodo")
    capas, fallidas = compuesto._leer_todas(provider, escenas, "nbr", bbox, limits)
    if not capas:
        raise eng.FuenteNoDisponible(f"no se pudo leer ninguna escena del compuesto: {fallidas[:2]}")
    ref = capas[0][1]
    pila = np.stack([compuesto._alinear(c, ref) for _, c in capas])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # píxel sin ninguna observación despejada → NaN
        nbr = np.nanmedian(pila, axis=0)
    ficha = {"compuesto": True, "fecha": f"{d0.isoformat()} a {d1.isoformat()}",
             "periodo": {"desde": d0.isoformat(), "hasta": d1.isoformat()},
             "escenas": [{"id": s.id, "fecha": str(s.datetime)[:10], "nubes_pct": round(s.cloud_pct, 1)} for s, _ in capas],
             "escenas_fallidas": fallidas or None}
    return nbr, ref, ficha


def _ficha(scene: Any) -> dict:
    return {"id": scene.id, "fecha": str(scene.datetime)[:10], "nubes_pct": round(scene.cloud_pct, 1)}


def _antes_y_despues(provider: Any, aoi: dict, bbox: Any, limits: Any, event_date: str | None,
                     scene_a: str | None, scene_b: str | None, collection: str | None,
                     max_cloud_pct: float | None, periodos: tuple) -> tuple:
    """El NBR de antes y de después, con su grilla y su ficha: de dos compuestos (si vienen los
    periodos) o de un par de escenas. Devuelve también el par elegido solo (o None)."""
    from imagery_mcp.radiometria import radiometry

    eng = _eng()
    if any(periodos):
        b0, b1, a0, a1 = periodos
        if not all(periodos):
            raise eng.ImageryError("para medir con compuestos pasa los cuatro: before_from, before_to, after_from y after_to")
        if b1[:10] >= a0[:10]:
            raise eng.ImageryError("el compuesto de antes debe terminar antes de que empiece el de después")
        return (*_nbr_compuesto(provider, bbox, b0, b1, limits, collection, max_cloud_pct),
                *_nbr_compuesto(provider, bbox, a0, a1, limits, collection, max_cloud_pct), None)
    antes, despues, par = _par(provider, aoi, limits, event_date, scene_a, scene_b, collection, max_cloud_pct)
    if antes.id == despues.id:
        raise eng.ImageryError("las dos escenas son la misma: no hay antes y después")
    if radiometry(antes) != radiometry(despues):
        raise eng.ImageryError("las dos escenas no son radiométricamente comparables (versiones de procesamiento distintas)")
    return (*_nbr(provider, antes, bbox, limits), _ficha(antes), *_nbr(provider, despues, bbox, limits),
            _ficha(despues), par)


def _offset_fenologico(dnbr: np.ndarray) -> dict | None:
    """dNBR típico de lo NO quemado (mediana del AOI): el cambio de la estación (pasto que se seca,
    cosechas) que el dNBR suma a todo el AOI. Restarlo (Key 2006, «dNBR offset») evita contar como
    quema baja lo que es fenología. Sin perímetro del fuego, la mediana solo vale si ardió < 50 %."""
    validos = dnbr[np.isfinite(dnbr)]
    if validos.size == 0:
        return None
    return {"dnbr": round(float(np.median(validos)), 4),
            "supuesto": "la mediana del AOI representa lo no quemado (válido si ardió menos de la mitad)"}


def clases_ha(dnbr: np.ndarray, ha_px: float) -> list[dict]:
    validos = dnbr[np.isfinite(dnbr)]
    limites = [lo for lo, _ in CLASES] + [np.inf]
    filas = []
    for (lo, nombre), hi in zip(CLASES, limites[1:], strict=True):
        n = int(((validos >= lo) & (validos < hi)).sum())
        filas.append({"clase": nombre, "dnbr_desde": None if lo == -np.inf else lo,
                      "dnbr_hasta": None if hi == np.inf else hi, "ha": round(n * ha_px, 2),
                      "pct": round(100.0 * n / max(1, validos.size), 1)})
    return filas


def run_burn_severity(provider: Any, aoi_geojson: dict, limits: Any, *, event_date: str | None = None,
                      scene_a: str | None = None, scene_b: str | None = None, collection: str | None = None,
                      max_cloud_pct: float | None = None, before_from: str | None = None,
                      before_to: str | None = None, after_from: str | None = None,
                      after_to: str | None = None) -> dict:
    eng = _eng()
    bbox = aoi_bbox(aoi_geojson)
    check_aoi(bbox, limits)
    nbr_a, win_a, ficha_a, nbr_b, win_b, ficha_b, par = _antes_y_despues(
        provider, aoi_geojson, bbox, limits, event_date, scene_a, scene_b, collection, max_cloud_pct,
        (before_from, before_to, after_from, after_to))
    if nbr_b.shape != nbr_a.shape or win_b.transform != win_a.transform or win_b.crs != win_a.crs:
        nbr_b = eng.reproject_like(win_b, win_a).data
    dentro = dentro_del_aoi((nbr_a - nbr_b).shape, aoi_geojson, win_a.transform, win_a.crs)
    dnbr = np.where(dentro, nbr_a - nbr_b, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rbr = dnbr / (nbr_a + 1.001)
    ha_px = abs(win_a.transform.a * win_a.transform.e) / 1e4
    clases = clases_ha(dnbr, ha_px)
    quemado = np.isfinite(dnbr) & (dnbr >= QUEMADO_DESDE)
    offset = _offset_fenologico(dnbr)
    ident = lienzo.guardar(dnbr, win_a.transform, win_a.crs)
    capa = poligonos.parches(quemado, win_a.transform, win_a.crs, valores=dnbr, max_n=MAX_PARCHES,
                             min_ha=MIN_HA_PARCHE)
    resumen = capa.pop("resumen")
    return {
        "metodo": "dNBR = NBR(antes) − NBR(después), NBR = (nir − swir22)/(nir + swir22)", "referencia": REFERENCIA,
        "escena_antes": ficha_a, "escena_despues": ficha_b,
        "par_elegido_automaticamente": par,
        "clases": clases,
        "ha_quemadas": round(float(quemado.sum()) * ha_px, 2), "umbral_quemado_dnbr": QUEMADO_DESDE,
        "ha_px": round(ha_px, 4), "px_sin_dato_pct": round(100.0 * float((~np.isfinite(dnbr[dentro])).mean()), 1),   # dentro del polígono
        "dnbr_stats": eng.array_stats(dnbr) if np.isfinite(dnbr).any() else None,
        "offset_fenologico": offset,
        "ha_quemadas_tras_offset": None if offset is None else round(
            float((np.isfinite(dnbr) & (dnbr - offset["dnbr"] >= QUEMADO_DESDE)).sum()) * ha_px, 2),
        "rbr_media_en_quemado": round(float(np.nanmean(rbr[quemado])), 4) if quemado.any() else None,
        "advertencia": "dNBR alto también sale en cosechas, deslizamientos o inundaciones: cruzar con focos de calor",
        "parches_quemados_geojson": capa,
        "parches_quemados": {**resumen, "min_ha": MIN_HA_PARCHE,
                             "significa": "las áreas quemadas (dNBR ≥ umbral, sin offset) como polígonos, de mayor a "
                                          "menor, con su dNBR medio (`media`): crúzalos con páramos, áreas protegidas o "
                                          "predios para medir cuánto ardió dentro; los parches chicos solo están en el "
                                          "ráster"},
        "raster": {"url_template": lienzo.url_teselas(ident, (-0.25, 0.9), "ylorrd"), "rescale": [-0.25, 0.9],
                   "colormap": "ylorrd", "bounds": eng._window_bounds4326(win_a, bbox)},
    }
