"""VISTA PREVIA para que un modelo multimodal MIRE la imagen: un PNG pequeño (≤ 1024 px de lado) del AOI
en color o como índice, con estiramiento p2–p98 (el que haría un analista para verla bien), devuelto
como contenido de imagen del MCP junto con los hechos de la escena.

Mirar sirve para lo que las cifras no dicen: si la «pérdida» es una nube mal enmascarada, si hay
una mina, un río desbordado, un trazado nuevo. El modelo describe; las cifras siguen saliendo de las
tools de medición. La nube enmascarada se pinta transparente (gris en el PNG) para que no se confunda
con suelo desnudo.
"""

from __future__ import annotations

import base64
from dataclasses import replace
from typing import Any

import numpy as np

from imagery_mcp import vista_perdida
from imagery_mcp.lectura import cloud_mask_payload, elegir_escena, leer_bandas
from imagery_mcp.tiles_render import _COMPOSITES

MAX_LADO = 1024
#: Lado mínimo del PNG: un lote de 10 ha a 10 m son ~30 px, que un modelo no alcanza a mirar. Se agranda
#: por vecino más cercano (cada píxel queda como un cuadro: no se inventa detalle).
MIN_LADO = 256
_BORDE = (255, 255, 0)   # el borde del polígono, amarillo: no se confunde con agua, suelo ni vegetación
_GRIS = 96   # lo enmascarado (nube, nodata) en el PNG: gris neutro, no negro ni blanco


def _eng():
    from imagery_mcp import engine

    return engine


def estirar(valores: np.ndarray, valido: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """0–255 con el estiramiento p2–p98 de los píxeles válidos (devuelve también el rango usado)."""
    v = valores[valido]
    lo, hi = (float(np.percentile(v, 2)), float(np.percentile(v, 98))) if v.size else (0.0, 1.0)
    escala = np.clip((np.nan_to_num(valores) - lo) / max(1e-9, hi - lo), 0, 1)
    return (escala * 255).astype("uint8"), [round(lo, 4), round(hi, 4)]


def _color(bandas: dict[str, np.ndarray], nombres: tuple[str, ...], valido: np.ndarray) -> tuple[np.ndarray, list]:
    canales, rangos = zip(*(estirar(bandas[n], valido) for n in nombres), strict=True)
    return np.stack(canales), list(rangos)


def _indice(producto: str, bandas: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict]:
    from rio_tiler.colormap import cmap

    from imagery_mcp import bandmath
    from imagery_mcp.series import expresion_de

    expr, ficha = expresion_de(producto)
    arbol, _ = bandmath.analizar(expr, set(bandas))
    datos = bandmath.evaluar(arbol, bandas)
    bandmath.fuera_de_dominio(datos, ficha.get("dominio"))
    lo, hi = ficha.get("rango", (-1.0, 1.0))
    gris = (np.clip((np.nan_to_num(datos) - lo) / max(1e-9, hi - lo), 0, 1) * 255).astype("uint8")
    paleta = cmap.get(ficha.get("colormap", "rdylgn"))
    tabla = np.array([paleta[i][:3] for i in range(256)], "uint8")
    rgb = np.moveaxis(tabla[gris], -1, 0)
    return rgb, np.isfinite(datos), {"formula": expr, "rango": [lo, hi], "colormap": ficha.get("colormap"),
                                     "lectura": ficha.get("lectura")}


def _png(rgb: np.ndarray, valido: np.ndarray) -> bytes:
    from rio_tiler.models import ImageData

    rgb = np.where(valido[None], rgb, _GRIS).astype("uint8")
    return ImageData(rgb).render(img_format="PNG", add_mask=False)


def _bandas_de(producto: str) -> list[str]:
    if producto in _COMPOSITES:
        return list(_COMPOSITES[producto])
    from imagery_mcp import bandmath
    from imagery_mcp.series import expresion_de
    from imagery_mcp.tools_bandmath import UNIVERSO

    return bandmath.analizar(expresion_de(producto)[0], set(UNIVERSO))[1]


CANDIDATAS = 6   # escenas que se prueban en miniatura
NUBES_CANDIDATAS = 80.0   # sin tope pedido: la nube de la escena ENTERA es mal filtro previo (Chocó: 1 candidata a ≤20 %)
LADO_SONDEO = 96


def _fraccion_valida(provider: Any, escena: Any, nombres: list[str], bbox: Any, limits: Any) -> float:
    try:
        b = leer_bandas(provider, escena, nombres, bbox, limits, max_lado_px=LADO_SONDEO)
    except _eng().ImageryError:
        return -1.0
    return float(np.all([np.isfinite(b.valores[n]) for n in nombres], axis=0).mean())


def mejor_escena_local(provider: Any, el: Any, nombres: list[str], limits: Any) -> tuple[Any, list[dict]]:
    """Entre las escenas menos nubladas, la que deja MÁS área válida DENTRO del AOI. La nubosidad de la escena
    entera engaña: en el Chocó una escena «13 % nubes» tapaba el área completa."""
    from concurrent.futures import ThreadPoolExecutor

    ordenadas = sorted(el.scenes, key=lambda s: getattr(s, "cloud_pct", None) or 0.0)[:CANDIDATAS]
    if el.scene not in ordenadas:
        ordenadas = [el.scene, *ordenadas[: CANDIDATAS - 1]]
    with ThreadPoolExecutor(max_workers=len(ordenadas)) as pool:
        fr = list(pool.map(lambda s: _fraccion_valida(provider, s, nombres, el.bbox, limits), ordenadas))
    sondeo = [{"id": s.id, "valido_en_aoi_pct": round(100 * f, 1) if f >= 0 else None} for s, f in zip(ordenadas, fr, strict=True)]
    mejor = max(range(len(ordenadas)), key=lambda i: fr[i])
    return ordenadas[mejor], sondeo


def agrandar_y_bordear(rgb: np.ndarray, valido: np.ndarray, aoi: dict, transform: Any, crs: Any,
                       con_borde: bool, tope: int = MAX_LADO) -> tuple[np.ndarray, np.ndarray, int]:
    """(rgb, valido, factor): agranda por vecino más cercano hasta MIN_LADO (sin pasar de `tope`, el
    `max_px` pedido) y pinta el borde del polígono de 1 px en la rejilla agrandada, para que se vea qué
    parte de la imagen es el lote."""
    import math

    from affine import Affine
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom

    from imagery_mcp.aoi import geometrias

    alto, ancho = rgb.shape[1:]
    k = max(1, min(math.ceil(min(MIN_LADO, tope) / max(alto, ancho)), tope // max(alto, ancho)))
    if k > 1:
        rgb, valido = rgb.repeat(k, axis=1).repeat(k, axis=2), valido.repeat(k, axis=0).repeat(k, axis=1)
    if con_borde:
        lineas = [{"type": "MultiLineString", "coordinates": g["coordinates"] if g["type"] == "Polygon"
                   else [a for p in g["coordinates"] for a in p]}
                  for g in geometrias(aoi) if g.get("type") in ("Polygon", "MultiPolygon")]
        if lineas:
            fino = transform * Affine.scale(1 / k)
            borde = rasterize([transform_geom("EPSG:4326", crs, g) for g in lineas], out_shape=valido.shape,
                              transform=fino, all_touched=True, dtype="uint8").astype(bool)
            for i, c in enumerate(_BORDE):
                rgb[i][borde] = c
            valido = valido | borde
    return rgb, valido, k


def cuadro_si_es_punto(aoi: dict, radio_m: float) -> dict:
    """Un punto (o puntos) → el cuadro de `radio_m` alrededor: «mira 1 km alrededor de -76.528, 1.030» no
    necesitaba que el agente fabricara un polígono (el mini terminaba pidiendo marcar el mapa)."""
    import math

    from imagery_mcp.aoi import geometrias

    geoms = geometrias(aoi)
    if not geoms or any(g.get("type") not in ("Point", "MultiPoint") for g in geoms):
        return aoi
    pts = [p for g in geoms for p in ([g["coordinates"]] if g["type"] == "Point" else g["coordinates"])]
    r = max(50.0, min(float(radio_m), 25_000.0))
    lat = sum(p[1] for p in pts) / len(pts)
    dy, dx = r / 110_574.0, r / (111_320.0 * max(0.01, math.cos(math.radians(lat))))
    x0, x1 = min(p[0] for p in pts) - dx, max(p[0] for p in pts) + dx
    y0, y1 = min(p[1] for p in pts) - dy, max(p[1] for p in pts) + dy
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def con_marco(aoi: dict, marco_m: float) -> dict:
    """El recuadro del polígono agrandado `marco_m` metros por lado (hasta 2 km): un lote de media
    hectárea son 7 × 7 píxeles y no se ve nada; con su entorno se ve si es potrero, cultivo o pueblo.
    El borde amarillo sigue siendo el del polígono."""
    import math

    from imagery_mcp.aoi import aoi_bbox

    m = max(0.0, min(float(marco_m or 0), 2000.0))
    if not m:
        return aoi
    x0, y0, x1, y1 = aoi_bbox(aoi)
    dy, dx = m / 110_574.0, m / (111_320.0 * max(0.01, math.cos(math.radians((y0 + y1) / 2))))
    x0, x1, y0, y1 = x0 - dx, x1 + dx, y0 - dy, y1 + dy
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def run_preview(provider: Any, aoi_geojson: dict, limits: Any, *, product: str = "true_color",
                date_from: str | None = None, date_to: str | None = None, scene_id: str | None = None,
                max_cloud_pct: float | None = None, collection: str | None = None, max_px: int = 512,
                radius_m: float = 500.0, perdida_desde: int | None = None, marco_m: float = 0.0) -> dict:
    eng = _eng()
    if perdida_desde is not None and not vista_perdida.ANIO_MIN <= int(perdida_desde) <= vista_perdida.ANIO_MAX:
        raise eng.ImageryError(f"perdida_desde va de {vista_perdida.ANIO_MIN} a {vista_perdida.ANIO_MAX} "
                               "(los años de pérdida de Hansen GFC v1.13)")
    es_punto = cuadro_si_es_punto(aoi_geojson, radius_m) is not aoi_geojson
    aoi_geojson = cuadro_si_es_punto(aoi_geojson, radius_m)
    ventana = aoi_geojson if es_punto else con_marco(aoi_geojson, marco_m)
    lado = max(64, min(int(max_px), MAX_LADO))
    nombres = _bandas_de(product)
    nubes = max_cloud_pct if (max_cloud_pct is not None or scene_id) else NUBES_CANDIDATAS
    el = elegir_escena(provider, ventana, date_from, date_to, scene_id, limits, nubes, collection)
    sondeo: list[dict] = []
    if not scene_id and len(el.scenes) > 1:
        escena, sondeo = mejor_escena_local(provider, el, nombres, limits)
        el = replace(el, scene=escena)
    leidas = leer_bandas(provider, el.scene, nombres, el.bbox, limits, max_lado_px=lado)
    valido = np.all([np.isfinite(leidas.valores[n]) for n in nombres], axis=0)
    if product in _COMPOSITES:
        rgb, rangos = _color(leidas.valores, tuple(nombres), valido)
        pintura: dict[str, Any] = {"bandas_rgb": nombres, "estiramiento_p2_p98": rangos}
    else:
        rgb, valido_i, pintura = _indice(product, leidas.valores)
        valido &= valido_i
    if not valido.any():
        raise eng.ImageryError("la vista quedó vacía: todo el AOI está bajo nube o sin dato en esa escena")
    pct_sin_dato = round(100.0 * float((~valido).mean()), 1)
    plano = eng.BandWindow(leidas.valores[nombres[0]], leidas.transform, leidas.crs, el.bbox)
    mascara, perdida = None, None
    if perdida_desde is not None:
        try:
            mascara = vista_perdida.leer(eng._window_bounds4326(plano, el.bbox), leidas.crs, leidas.transform,
                                         *rgb.shape[1:], int(perdida_desde))
            perdida = vista_perdida.ficha(mascara, int(perdida_desde), leidas.transform, leidas.crs)
        except eng.ImageryError as exc:   # sin Hansen, la imagen sale igual y lo dice
            perdida = {"desde": int(perdida_desde), "error": str(exc)[:200]}
    rgb, valido, k = agrandar_y_bordear(rgb.astype("uint8"), valido, aoi_geojson, leidas.transform, leidas.crs,
                                        con_borde=not es_punto, tope=lado)
    if mascara is not None and perdida is not None:
        perdida["px_pintados"] = vista_perdida.pintar(rgb, valido, mascara, k, _BORDE)
    png = _png(rgb, valido)
    return {
        "png_b64": base64.b64encode(png).decode(),
        "producto": product, "pintura": pintura,
        "escena": eng.scene_payload(el.scene, el.bbox, el.contained),
        "pixeles": {"alto": int(rgb.shape[1]), "ancho": int(rgb.shape[2]),
                    "metros_por_pixel": round(abs(leidas.transform.a), 1), "agrandada_x": k},
        "borde_es": None if es_punto else "amarillo: el borde del polígono pedido",
        "marco_m": None if es_punto or ventana is aoi_geojson else round(max(0.0, min(float(marco_m), 2000.0))),
        "cloud_mask": cloud_mask_payload(leidas.cloud_pct_masked),
        "pct_px_sin_dato": pct_sin_dato,
        "gris_es": "nube enmascarada o sin dato (no es suelo)",
        "escenas_probadas": sondeo or None,
        "perdida_pintada": perdida,
        "bounds": eng._window_bounds4326(plano, el.bbox),
    }
