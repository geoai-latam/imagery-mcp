"""Rásteres globales abiertos leídos por píxel: relieve (Copernicus DEM GLO-30), bosque húmedo
tropical (JRC TMF v1_2025), cobertura arbórea y pérdida (Hansen GFC v1.13) y agua superficial
(JRC GSW v1.5).

Todos son GeoTIFF públicos sin cuenta y con rangos HTTP (206): se lee solo la ventana del punto o
de la zona, nunca el archivo. Medido el 2026-11-08:

- DEM: COG de 1°×1°, bloques de 1024 px, `copernicus-dem-30m` en S3 (el mismo que `terreno.py`).
- TMF: el espejo COG de Source Cooperative (`epoch/jrc-tmf`, teselas de 10°, bloques de 512 px,
  ZSTD). El servidor del JRC NO atiende rangos (responde 200 con los 107 MB): por eso el espejo,
  cuyos píxeles son idénticos a los del JRC según su README. El nombre de la tesela es aproximado
  (`N10_W80` va de 0° a 10,04° N): se mira el borde real y, si el punto queda fuera, la vecina.
- Hansen y GSW: GeoTIFF de 10° en Google Cloud Storage, LZW con una fila por tira (40 000 px), sin
  overviews. GDAL lee solo las tiras de la ventana: sirve para un punto y para una zona pequeña.
"""

from __future__ import annotations

import math
from typing import Any

from imagery_mcp import terreno
from imagery_mcp.engine import _GDAL_ENV, FuenteNoDisponible, ImageryError

HANSEN_VERSION = "GFC-2025-v1.13"
HANSEN = ("https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/"
          "Hansen_GFC-2025-v1.13_{capa}_{lat}_{lon}.tif")
GSW = ("https://storage.googleapis.com/water-world/download2024/VER1-5/occurrence/"
       "occurrence_{lon}_{lat}_v1_5_2024.tif")
TMF = "https://data.source.coop/epoch/jrc-tmf/v1_2025/{tesela}/{producto}.tif"
# El mapa de bosque de referencia del Reglamento (UE) 2023/1115: un solo COG global (38 GB, bloques
# de 1024 px, DEFLATE); se lee por rangos. 1 = bosque, 0 = no bosque. Primero el espejo de Epoch en
# source.coop y después el FTP del JRC, como en `bosque.JRC_GFC`: el JRC dejó de responder el 2026-12-21
# (y el 2026-12-08). Son los mismos bytes: igual tamaño (40 491 726 377) e igual sha256 del primer MB.
GFC2020_URLS = ("https://data.source.coop/epoch/jrc-global-forest-cover-2020/v4/JRC_GFC2020_V4_COG.tif",
                "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/FOREST/GFC2020/LATEST/single-cog/"
                "JRC_GFC2020_V4_COG.tif")
GFC2020 = GFC2020_URLS[-1]
GFC2020_VERSION = "JRC GFC2020 V4"

#: Lado máximo (°) de la zona del relieve (~28 km): ≤ 900 px de 30 m por lado.
LADO_MAX_DEM = 0.25
#: Lado máximo (°) de la zona de Hansen (~11 km): 400 tiras de 40 000 px por capa.
LADO_MAX_HANSEN = 0.1

#: JRC TMF, TransitionMap_MainClasses (estado a finales de 2025)
TMF_CLASES = {
    10: "Bosque húmedo tropical no perturbado",
    20: "Bosque húmedo tropical degradado",
    30: "Rebrote de bosque húmedo tropical",
    41: "Deforestado: convertido en plantación forestal",
    42: "Deforestado: convertido en agua",
    43: "Deforestado: convertido en otra cobertura",
    50: "Deforestación o degradación en curso (2023–2025)",
    60: "Agua permanente o estacional",
    70: "Otra cobertura (incluye forestación)",
}
#: Hansen, datamask
HANSEN_MASCARA = {0: "sin datos", 1: "tierra cartografiada", 2: "agua permanente (2000–2012)"}



def ventana_afuera(bbox, transform):
    """La ventana de píxeles que toca el bbox, redondeada hacia afuera y de 1 píxel o más.

    round_offsets().round_lengths() redondea al píxel más cercano: un predio más angosto que medio
    píxel (11 m de ancho contra los 30 m de Hansen) daba una ventana de ancho 0, y en los bordes se
    quedaba fuera parte de un píxel tocado.
    """
    from rasterio.windows import Window, from_bounds

    w = from_bounds(*bbox, transform)
    c0, r0 = math.floor(w.col_off + 1e-9), math.floor(w.row_off + 1e-9)
    c1, r1 = math.ceil(w.col_off + w.width - 1e-9), math.ceil(w.row_off + w.height - 1e-9)
    return Window(c0, r0, max(1, c1 - c0), max(1, r1 - r0))


def _es_404(exc: Exception) -> bool:
    texto = str(exc)
    return "404" in texto or "does not exist" in texto.lower() or "No such file" in texto


def _ventana(url: str, lon: float, lat: float, radio: int = 0):
    """(valores (2r+1)², transform, res) alrededor del píxel que contiene (lon, lat); None si el
    archivo no existe (mar abierto, fuera de la cobertura) o el punto cae fuera de sus bordes."""
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window

    with rasterio.Env(**_GDAL_ENV):
        try:
            ds = rasterio.open(url)
        except RasterioIOError as exc:
            if _es_404(exc):
                return None
            raise FuenteNoDisponible(f"no se pudo leer {url.rsplit('/', 1)[-1]}: {exc}") from exc
        with ds:
            b = ds.bounds
            if not (b.left <= lon < b.right and b.bottom < lat <= b.top):
                return None
            fila, col = ds.index(lon, lat)
            v = Window(col - radio, fila - radio, 2 * radio + 1, 2 * radio + 1)
            datos = ds.read(1, window=v, boundless=True, fill_value=ds.nodata or 0)
            return datos, ds.window_transform(v), (abs(ds.res[0]), abs(ds.res[1])), ds.nodata


def _centro(transform, radio: int) -> tuple[float, float]:
    x, y = transform * (radio + 0.5, radio + 0.5)
    return round(x, 6), round(y, 6)


def _tesela_10(lon: float, lat: float) -> tuple[int, int]:
    """Esquina NO de la celda nominal de 10° que contiene el punto."""
    return math.floor(lat / 10) * 10 + 10, math.floor(lon / 10) * 10


# ── Copernicus DEM GLO-30 ─────────────────────────────────────────────────────────────────────


def dem_punto(lon: float, lat: float) -> dict[str, Any]:
    """Elevación del píxel de 30 m del punto y la pendiente y orientación con sus 8 vecinos."""
    leido = _ventana(terreno.celda_url(math.floor(lat), math.floor(lon)), lon, lat, radio=1)
    if leido is None:
        return {"filas": [], "nota": "el modelo de elevación no tiene celda aquí (mar abierto)"}
    datos, transform, (rx, ry), _ = leido
    dem = datos.astype("float64")
    dx = rx * 111_320.0 * math.cos(math.radians(lat))
    dy = ry * 110_574.0
    lon_c, lat_c = _centro(transform, 1)
    fila = {
        "elevacion_m": round(float(dem[1, 1]), 1),
        "pendiente_grados": round(float(terreno.pendiente(dem, dx, dy)[1, 1]), 1),
        "orientacion_grados": round(float(terreno.orientacion(dem, dx, dy)[1, 1]), 0),
        "lon_pixel": lon_c, "lat_pixel": lat_c,
        "resolucion_m": round(max(dx, dy), 1),
    }
    return {"filas": [fila]}


def dem_zona(aoi_geojson: dict, bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Estadística del relieve de un polígono (hasta LADO_MAX_DEM de lado), a resolución nativa."""
    if max(bbox[2] - bbox[0], bbox[3] - bbox[1]) > LADO_MAX_DEM + 1e-9:
        raise ImageryError(f"la zona pasa de {LADO_MAX_DEM:g}° de lado (~28 km): pida un área más pequeña")
    try:
        h = terreno.hechos_zona(aoi_geojson, bbox)
    except ImageryError as exc:
        if "mar abierto" in str(exc):
            return {"filas": [], "nota": str(exc)}
        raise
    e, p, c = h["elevacion_m"], h["pendiente_grados"], h["area_por_pendiente_pct"]
    lat = (bbox[1] + bbox[3]) / 2
    # con el tope de lado, leer_zona lee a resolución nativa (1″): el área de un píxel a esta latitud
    area_px = (111_320.0 * math.cos(math.radians(lat)) / 3600) * (110_574.0 / 3600)
    fila = {
        "elevacion_min_m": e["min"], "elevacion_media_m": e["media"], "elevacion_max_m": e["max"],
        "elevacion_p5_m": e["p5"], "elevacion_p95_m": e["p95"],
        "pendiente_media_grados": p["media"], "pendiente_p95_grados": p["p95"],
        "pct_llano": c["llano_<3°"], "pct_suave": c["suave_3-12°"], "pct_moderada": c["moderada_12-25°"],
        "pct_fuerte": c["fuerte_25-45°"], "pct_escarpada": c["escarpada_>45°"],
        "pixeles": h["pixeles"], "area_km2": round(h["pixeles"] * area_px / 1e6, 3),
        "resolucion_m": h["resolucion_m"], "lat_centro": round(lat, 4),
    }
    return {"filas": [fila]}


# ── JRC Tropical Moist Forest ─────────────────────────────────────────────────────────────────


def _nombre_tesela_tmf(norte: int, oeste: int) -> str:
    return f"{'N' if norte >= 0 else 'S'}{abs(norte)}_{'E' if oeste >= 0 else 'W'}{abs(oeste)}"


def _teselas_tmf(lon: float, lat: float) -> list[str]:
    """La tesela nominal y, si el punto está cerca de su borde, las vecinas (los bordes reales del
    JRC no coinciden con el nombre)."""
    norte, oeste = _tesela_10(lon, lat)
    filas = [0] + ([10] if norte - lat < 0.1 else []) + ([-10] if lat - (norte - 10) < 0.1 else [])
    cols = [0] + ([-10] if lon - oeste < 0.1 else []) + ([10] if oeste + 10 - lon < 0.1 else [])
    return [_nombre_tesela_tmf(norte + dn, oeste + do) for dn in filas for do in cols]


def tmf_punto(lon: float, lat: float) -> dict[str, Any]:
    """Clase de transición 1990–2025 del píxel y los años de la primera deforestación y degradación."""
    for tesela in _teselas_tmf(lon, lat):
        clase = _ventana(TMF.format(tesela=tesela, producto="TransitionMap_MainClasses"), lon, lat)
        if clase is not None:
            break
    else:
        return {"filas": [], "nota": "el punto está fuera de la cobertura del TMF (trópico húmedo)"}
    datos, transform, (rx, _), _ = clase
    codigo = int(datos[0, 0])
    if codigo == 0:
        return {"filas": [], "nota": "el TMF no tiene dato en este píxel (fuera del trópico húmedo)"}
    anios = {}
    for producto in ("DeforestationYear", "DegradationYear"):
        leido = _ventana(TMF.format(tesela=tesela, producto=producto), lon, lat)
        valor = int(leido[0][0, 0]) if leido is not None else 0
        anios[producto] = valor if valor > 0 else None
    lon_c, lat_c = _centro(transform, 0)
    fila = {
        "codigo_clase": codigo, "clase": TMF_CLASES.get(codigo, f"código {codigo}"),
        "anio_deforestacion": anios["DeforestationYear"], "anio_degradacion": anios["DegradationYear"],
        "tesela": tesela, "lon_pixel": lon_c, "lat_pixel": lat_c,
        "resolucion_m": round(rx * 111_320.0, 1),
    }
    return {"filas": [fila]}


# ── Hansen Global Forest Change ───────────────────────────────────────────────────────────────


def _url_hansen(capa: str, lon: float, lat: float) -> str:
    norte, oeste = _tesela_10(lon, lat)
    return HANSEN.format(capa=capa, lat=f"{abs(norte):02d}{'N' if norte >= 0 else 'S'}",
                         lon=f"{abs(oeste):03d}{'E' if oeste >= 0 else 'W'}")


def hansen_punto(lon: float, lat: float) -> dict[str, Any]:
    """Cobertura arbórea del año 2000 (%), año de pérdida y máscara de datos del píxel."""
    valores = {}
    for capa in ("datamask", "treecover2000", "lossyear"):
        leido = _ventana(_url_hansen(capa, lon, lat), lon, lat)
        if leido is None:
            return {"filas": [], "nota": "Hansen no tiene tesela aquí"}
        valores[capa] = int(leido[0][0, 0])
        if capa == "datamask":
            transform, (rx, _) = leido[1], leido[2]
            if valores[capa] == 0:
                return {"filas": [], "nota": "Hansen no tiene datos en este píxel (mar o sin datos)"}
    perdida = valores["lossyear"]
    lon_c, lat_c = _centro(transform, 0)
    fila = {
        "cobertura_arborea_2000_pct": valores["treecover2000"],
        "anio_perdida": 2000 + perdida if perdida > 0 else None,
        "codigo_mascara": valores["datamask"], "mascara": HANSEN_MASCARA.get(valores["datamask"]),
        "lon_pixel": lon_c, "lat_pixel": lat_c, "resolucion_m": round(rx * 111_320.0, 1),
        "version": HANSEN_VERSION,
    }
    return {"filas": [fila]}


def _leer_hansen(bbox: tuple[float, float, float, float]) -> tuple[dict[str, Any], Any] | None:
    """Las tres capas de Hansen en la ventana de `bbox` y su transformación; None sin tesela."""
    import numpy as np
    import rasterio
    from rasterio.errors import RasterioIOError

    # una zona sobre el borde de 10° (María La Baja, a 10° N) toca dos o cuatro teselas: las teselas
    # comparten la rejilla de 1″, así que cada una llena su parte de la misma ventana y fuera de ella
    # deja 0 (sin datos); el máximo las junta
    esquinas = {_tesela_10(x, y): (x, y) for x in (bbox[0], bbox[2] - 1e-9) for y in (bbox[1], bbox[3] - 1e-9)}
    capas: dict[str, Any] = {}
    sin_tesela = 0
    with rasterio.Env(**_GDAL_ENV):
        for x, y in esquinas.values():
            leidas = {}
            for capa in ("datamask", "treecover2000", "lossyear"):
                try:
                    with rasterio.open(_url_hansen(capa, x, y)) as ds:
                        v = ventana_afuera(bbox, ds.transform)
                        leidas[capa] = ds.read(1, window=v, boundless=True, fill_value=0)
                        transform = ds.window_transform(v)
                except RasterioIOError as exc:
                    if _es_404(exc):
                        break
                    raise FuenteNoDisponible(f"no se pudo leer Hansen ({capa}): {exc}") from exc
            if len(leidas) < 3:
                sin_tesela += 1
                continue
            for capa, a in leidas.items():
                capas[capa] = a if capa not in capas else np.maximum(capas[capa], a)
    if sin_tesela == len(esquinas):
        return None
    return capas, transform


def hansen_zona(aoi_geojson: dict, bbox: tuple[float, float, float, float], umbral: int) -> dict[str, Any]:
    """Hectáreas de pérdida por año (2001–2025) dentro del polígono, contando solo los píxeles con
    cobertura arbórea del 2000 ≥ `umbral` %, y el área con esa cobertura en el 2000."""
    from imagery_mcp.capas_globales import _area_px_km2, _fraccion

    if max(bbox[2] - bbox[0], bbox[3] - bbox[1]) > LADO_MAX_HANSEN + 1e-9:
        raise ImageryError(f"la zona pasa de {LADO_MAX_HANSEN:g}° de lado (~11 km): pida un área más pequeña")
    if not 0 <= umbral <= 100:
        raise ImageryError("el umbral de cobertura arbórea va de 0 a 100 %")
    leido = _leer_hansen(bbox)
    if leido is None:
        return {"filas": [], "nota": "Hansen no tiene tesela aquí"}
    capas, transform = leido
    # cada píxel pesa por la parte que cae en el polígono: en un lote pequeño, contar píxeles enteros
    # por su centro daba más cobertura que área
    fraccion = _fraccion(aoi_geojson, capas["lossyear"].shape, transform) * (capas["datamask"] == 1)
    dentro = fraccion > 0
    area = _area_px_km2(transform, capas["lossyear"].shape[0])[:, None] * fraccion
    bosque = dentro & (capas["treecover2000"] >= max(umbral, 1))
    filas = []
    for codigo in range(1, 26):
        km2 = float(area[bosque & (capas["lossyear"] == codigo)].sum())
        if km2 > 0:
            filas.append({"anio": 2000 + codigo, "perdida_ha": round(km2 * 100, 2)})
    return {
        "filas": filas,
        "area_tierra_ha": round(float(area[dentro].sum()) * 100, 2),
        "cobertura_2000_ha": round(float(area[bosque].sum()) * 100, 2),
        "umbral_cobertura_pct": umbral,
        "version": HANSEN_VERSION,
    }



def _leer_gfc2020(bbox: tuple[float, float, float, float]):
    """(datos, transform) del GFC2020 en la ventana del bbox; prueba cada copia de `GFC2020_URLS` y, si
    ninguna responde, la fuente no está disponible (no es un error de quien pregunta)."""
    import rasterio
    from rasterio.errors import RasterioIOError

    ultimo: Exception | None = None
    with rasterio.Env(**_GDAL_ENV):
        for url in GFC2020_URLS:
            try:
                with rasterio.open(url) as ds:
                    v = ventana_afuera(bbox, ds.transform)
                    return ds.read(1, window=v, boundless=True, fill_value=0), ds.window_transform(v)
            except RasterioIOError as exc:
                ultimo = exc
    raise FuenteNoDisponible(f"no se pudo leer el GFC2020 del JRC ni de su espejo: {str(ultimo)[:160]}")

def gfc2020_zona(aoi_geojson: dict, bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Hectáreas de bosque al 31-12-2020 (JRC GFC2020, ~10 m) dentro del polígono, con cada píxel
    pesado por la parte que cae dentro."""
    from imagery_mcp.capas_globales import _area_px_km2, _fraccion

    if max(bbox[2] - bbox[0], bbox[3] - bbox[1]) > LADO_MAX_HANSEN + 1e-9:
        raise ImageryError(f"la zona pasa de {LADO_MAX_HANSEN:g}° de lado (~11 km): pida un área más pequeña")
    datos, transform = _leer_gfc2020(bbox)
    # a 10 m una zona de 0,1° son 1200 × 1200 píxeles: la subrejilla se achica para no pasar de ~12 M
    sub = max(2, min(10, 3500 // max(datos.shape)))
    fraccion = _fraccion(aoi_geojson, datos.shape, transform, sub=sub)
    area = _area_px_km2(transform, datos.shape[0])[:, None] * fraccion
    total = float(area.sum()) * 100
    bosque = float(area[datos == 1].sum()) * 100
    return {
        "filas": [{"bosque_2020_ha": round(bosque, 2), "area_poligono_ha": round(total, 2),
                   "pct_bosque_2020": round(100 * bosque / total, 1) if total else 0.0,
                   "version": GFC2020_VERSION}],
    }


def eudr_perdida_en_bosque(aoi_geojson: dict, bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Pérdida de copa de Hansen por año dentro del polígono, solo sobre lo que el JRC GFC2020 marca
    como bosque al 31-12-2020: el cruce píxel a píxel que pide el Reglamento (UE) 2023/1115.

    Las rejillas encajan: un píxel de Hansen (1″ = 0,00025°) son 3 × 3 del JRC (0,3″) y los dos
    orígenes caen en múltiplos de 10°. Cada píxel de Hansen pesa por la parte que cae en el polígono
    y por la parte que el JRC marca como bosque."""

    from imagery_mcp.capas_globales import _area_px_km2, _fraccion

    if max(bbox[2] - bbox[0], bbox[3] - bbox[1]) > LADO_MAX_HANSEN + 1e-9:
        raise ImageryError(f"la zona pasa de {LADO_MAX_HANSEN:g}° de lado (~11 km): pida un área más pequeña")
    leido = _leer_hansen(bbox)
    if leido is None:
        return {"filas": [], "nota": "Hansen no tiene tesela aquí"}
    capas, transform = leido
    alto, ancho = capas["lossyear"].shape
    oeste, norte = transform.c, transform.f
    sur, este = norte + transform.e * alto, oeste + transform.a * ancho
    jrc, _ = _leer_gfc2020((oeste, sur, este, norte))
    if jrc.shape != (alto * 3, ancho * 3):
        raise ImageryError("las rejillas de Hansen y del JRC no encajan en esta zona")
    bosque_jrc = (jrc == 1).reshape(alto, 3, ancho, 3).mean(axis=(1, 3))
    fraccion = _fraccion(aoi_geojson, (alto, ancho), transform) * (capas["datamask"] == 1)
    area = _area_px_km2(transform, alto)[:, None] * fraccion
    en_bosque = area * bosque_jrc
    filas = []
    for codigo in range(1, 26):
        perdida = capas["lossyear"] == codigo
        total = float(area[perdida].sum()) * 100
        if total > 0:
            filas.append({"anio": 2000 + codigo, "perdida_ha": round(total, 2),
                          "perdida_en_bosque_2020_ha": round(float(en_bosque[perdida].sum()) * 100, 2)})
    tras = capas["lossyear"] > 20
    return {
        "filas": filas,
        "area_poligono_ha": round(float(area.sum()) * 100, 2),
        "bosque_2020_ha": round(float(en_bosque.sum()) * 100, 2),
        "perdida_despues_2020_ha": round(float(area[tras].sum()) * 100, 2),
        "perdida_despues_2020_en_bosque_ha": round(float(en_bosque[tras].sum()) * 100, 2),
        "version": f"{HANSEN_VERSION} y {GFC2020_VERSION}",
    }


# ── JRC Global Surface Water ──────────────────────────────────────────────────────────────────


def gsw_punto(lon: float, lat: float) -> dict[str, Any]:
    """Ocurrencia del agua (1984–2024, % de las observaciones válidas con agua) en el píxel."""
    norte, oeste = _tesela_10(lon, lat)
    url = GSW.format(lon=f"{abs(oeste)}{'E' if oeste >= 0 else 'W'}", lat=f"{abs(norte)}{'N' if norte >= 0 else 'S'}")
    leido = _ventana(url, lon, lat)
    if leido is None:
        return {"filas": [], "nota": "Global Surface Water no tiene tesela aquí"}
    datos, transform, (rx, _), _ = leido
    valor = int(datos[0, 0])
    lon_c, lat_c = _centro(transform, 0)
    if valor > 100:   # 255: sin datos (fuera de la máscara de tierra y agua)
        return {"filas": [], "nota": "Global Surface Water no tiene dato en este píxel"}
    fila = {"ocurrencia_agua_pct": valor, "lon_pixel": lon_c, "lat_pixel": lat_c,
            "resolucion_m": round(rx * 111_320.0, 1), "version": "v1.5 (1984–2024)"}
    return {"filas": [fila]}
