"""Profundidad del mar y altura del terreno en un punto con la grilla GEBCO (15″, ~460 m).

GEBCO no publica la grilla como COG: el archivo global es un NetCDF de 7,5 GB. Su app de descarga
(download.gebco.net, sin cuenta ni captcha; el correo es opcional) recorta una caja y la entrega en
GeoTIFF por una cola: `POST /api/queue` con la caja, `GET /api/queue/status/<id>` hasta
«finished» y `GET /api/queue/download/<id>` (un zip). Medido el 2026-12-02: la caja de Colombia y
su mar (82,5° W a 66,5° W, 4,5° S a 16,5° N) sale en segundos y pesa 39 MB; la grilla vigente es
la GEBCO 2026 (publicada en abril de 2026). Se baja una vez a disco, como WorldPop, y se lee en
local. Cada grilla nueva (una por año) es otro archivo.

Términos de GEBCO: dominio público, uso comercial permitido con la cita; no sirve para navegar.
"""

from __future__ import annotations

import io
import os
import time
import zipfile
from typing import Any

from imagery_mcp.capas_globales import CACHE, _cerrojo_descarga
from imagery_mcp.engine import ImageryError

API = "https://download.gebco.net/api"
DOMINIOS = ["download.gebco.net"]
#: Colombia y su mar territorial y zona económica (San Andrés, Serranilla, Malpelo): oeste, sur,
#: este, norte
CAJA = (-82.5, -4.5, -66.5, 16.5)
ESPERA_MAX_S = 600


def _red() -> Any:
    from geo_mcp_kit import red

    return red


def _json(r: Any) -> Any:
    if not 200 <= r.status_code < 300:  # la cola responde 201 al aceptar la cesta
        raise ImageryError(f"GEBCO respondió HTTP {r.status_code}")
    return r.json()


def grilla_vigente() -> tuple[int, int, str]:
    """(id de la grilla global más reciente, id de su batimetría, nombre), de /api/grids."""
    red = _red()
    grillas = _json(red.get(f"{API}/grids", dominios=DOMINIOS, user_agent="terranova-imagery/1"))
    globales = [g for g in grillas if str(g.get("name", "")).endswith("_global")]
    if not globales:
        raise ImageryError("GEBCO no lista una grilla global")
    g = max(globales, key=lambda x: str(x["name"]))
    nombre = str(g["name"]).removesuffix("_global")  # gebco_2026
    fuentes = [d for d in g.get("data_sources") or [] if d.get("name") == nombre]
    if not fuentes:
        raise ImageryError(f"la grilla {g['name']} no trae la batimetría «{nombre}»")
    return int(g["id"]), int(fuentes[0]["id"]), nombre


def _formato_geotiff() -> int:
    formatos = _json(_red().get(f"{API}/formats", dominios=DOMINIOS, user_agent="terranova-imagery/1"))
    for f in formatos:
        if f.get("name") == "geotiff":
            return int(f["id"])
    raise ImageryError("GEBCO no ofrece GeoTIFF")


def _post_json(red: Any, url: str, cuerpo: Any) -> Any:
    """POST con cuerpo JSON; un `geo_mcp_kit` anterior a `red.post_json` va por su cliente validado."""
    if hasattr(red, "post_json"):
        return red.post_json(url, cuerpo, dominios=DOMINIOS, user_agent="terranova-imagery/1")
    with red.cliente(url, dominios=DOMINIOS, timeout=60.0, user_agent="terranova-imagery/1") as c:
        return c.post(url, json=cuerpo)


def _descargar(grilla: int, fuente: int, ruta: str) -> None:
    red = _red()
    oeste, sur, este, norte = CAJA
    cesta = {"id": "0", "email": None, "processing_status": "new",
             "items": [{"id": 0, "grid_id": grilla, "data_source_ids": [fuente],
                        "formats": [_formato_geotiff()],
                        "left": oeste, "right": este, "top": norte, "bottom": sur}]}
    respuesta = _json(_post_json(red, f"{API}/queue", cesta))
    cesta_id = str(respuesta.get("basketId") or "")
    if not cesta_id.replace("_", "").isalnum():
        raise ImageryError(f"GEBCO no dio una cesta válida: {respuesta}")
    limite = time.monotonic() + ESPERA_MAX_S
    while True:
        estado = _json(red.get(f"{API}/queue/status/{cesta_id}", dominios=DOMINIOS,
                               user_agent="terranova-imagery/1")).get("status")
        if estado == "finished":
            break
        if estado not in ("new", "processing") or time.monotonic() > limite:
            raise ImageryError(f"la cesta {cesta_id} de GEBCO quedó en «{estado}»")
        time.sleep(5)
    r = red.get(f"{API}/queue/download/{cesta_id}", dominios=DOMINIOS, timeout=300,
                user_agent="terranova-imagery/1", max_bytes=200_000_000)
    if r.status_code != 200:
        raise ImageryError(f"la descarga de GEBCO respondió HTTP {r.status_code}")
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        tifs = [n for n in z.namelist() if n.lower().endswith(".tif")]
        if len(tifs) != 1:
            raise ImageryError(f"el zip de GEBCO trae {len(tifs)} GeoTIFF")
        temporal = ruta + ".parcial"
        with open(temporal, "wb") as fh:
            fh.write(z.read(tifs[0]))
    os.replace(temporal, ruta)


def archivo() -> tuple[str, str]:
    """(ruta local del GeoTIFF de Colombia de la grilla vigente, nombre de la grilla). Se baja una
    vez; si GEBCO no responde y ya hay una grilla en disco, se usa esa."""
    os.makedirs(CACHE, exist_ok=True)
    try:
        grilla, fuente, nombre = grilla_vigente()
    except Exception:
        guardadas = sorted(n for n in os.listdir(CACHE) if n.startswith("gebco_") and n.endswith("_col.tif"))
        if not guardadas:
            raise
        n = guardadas[-1]
        return os.path.join(CACHE, n), n.removesuffix("_col.tif")
    ruta = os.path.join(CACHE, f"{nombre}_col.tif")
    with _cerrojo_descarga:
        if not os.path.exists(ruta):
            _descargar(grilla, fuente, ruta)
    return ruta, nombre


def punto(lon: float, lat: float) -> dict[str, Any]:
    """Elevación (m; negativa bajo el nivel del mar: en el mar es la profundidad) del píxel de la
    grilla en el punto."""
    import rasterio

    oeste, sur, este, norte = CAJA
    if not (oeste <= lon <= este and sur <= lat <= norte):
        return {"filas": [], "nota": "fuera de la caja de Colombia y su mar (82,5° W a 66,5° W, 4,5° S a 16,5° N)"}
    ruta, nombre = archivo()
    with rasterio.open(ruta) as ds:
        fila, col = ds.index(lon, lat)
        if not (0 <= fila < ds.height and 0 <= col < ds.width):
            return {"filas": [], "nota": "el punto cae fuera de la grilla descargada"}
        valor = ds.read(1, window=((fila, fila + 1), (col, col + 1)))[0, 0]
        if ds.nodata is not None and valor == ds.nodata:
            return {"filas": [], "nota": "la grilla no tiene dato en este píxel"}
        lon_c, lat_c = ds.xy(fila, col)
        resolucion = abs(ds.transform.a)
    elevacion = int(valor)
    return {"filas": [{
        "elevacion_m": elevacion,
        "profundidad_m": -elevacion if elevacion < 0 else None,
        "bajo_nivel_del_mar": elevacion < 0,
        "lon_pixel": round(float(lon_c), 6),
        "lat_pixel": round(float(lat_c), 6),
        "resolucion_m": round(resolucion * 111_320.0, 1),
        "grilla": nombre.replace("gebco_", "GEBCO "),
    }]}
