"""La pérdida de copa de Hansen pintada sobre la vista previa.

Los evaluadores de los informes de lote pedían ver la pérdida encima de la imagen: sin ella, «la
de 2020 tiene claros y la de 2026 se ve más verde» no dice dónde están las hectáreas. Se lee el
`lossyear` de Hansen GFC en la rejilla de la escena (vecino más cercano, el píxel de 30 m queda en
bloques de 10 m) y se pinta en magenta solo el borde de lo perdido desde un año, para que la imagen
se siga viendo debajo. Pintar no es medir: las hectáreas salen del cruce de bosque.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MAGENTA = (255, 0, 255)
ANIO_MIN, ANIO_MAX = 2001, 2025   # GFC-2025 v1.13: lossyear 1 a 25


def leer(bounds4326: list, crs: Any, transform: Any, alto: int, ancho: int, desde: int) -> np.ndarray | None:
    """Máscara (alto × ancho) de los píxeles con pérdida en `desde` o después; None sin cobertura."""
    from imagery_mcp import bosque

    anio = bosque.mosaico(bosque.HANSEN, bosque.nombre_hansen, "lossyear", tuple(bounds4326), transform,
                          alto, ancho, crs=crs)
    if anio is None:
        return None
    return (anio >= desde - 2000) & (anio > 0)


def borde(mascara: np.ndarray) -> np.ndarray:
    """Los píxeles de la máscara que tocan uno de afuera (vecindad de 4): una línea, no un relleno.
    El marco de la imagen no es un borde: se rellena con el valor del píxel de al lado, para que la
    pérdida que sigue fuera de la imagen no dibuje el marco."""
    m = np.pad(mascara, 1, mode="edge")
    adentro = m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return mascara & ~adentro


def pintar(rgb: np.ndarray, valido: np.ndarray, mascara: np.ndarray, k: int,
           respetar: tuple[int, int, int]) -> int:
    """Pinta el borde de `mascara` (en la rejilla sin agrandar) sobre `rgb` agrandado `k` veces, sin
    tapar los píxeles del color `respetar` (el borde del lote). Devuelve los píxeles pintados."""
    if k > 1:
        mascara = mascara.repeat(k, axis=0).repeat(k, axis=1)
    linea = borde(mascara)
    linea &= ~((rgb[0] == respetar[0]) & (rgb[1] == respetar[1]) & (rgb[2] == respetar[2]))
    for i, c in enumerate(MAGENTA):
        rgb[i][linea] = c
    valido |= linea
    return int(linea.sum())


def ficha(mascara: np.ndarray | None, desde: int, transform: Any, crs: Any) -> dict:
    """Lo que acompaña la imagen: de dónde sale el magenta y cuánto se ve (aproximado)."""
    if mascara is None:
        return {"desde": desde, "sin_cobertura": True, "es": "Hansen no tiene tesela para esta zona"}
    import rasterio.crs

    proyectada = rasterio.crs.CRS.from_user_input(crs).is_projected
    ha = round(float(mascara.sum()) * abs(transform.a * transform.e) / 1e4, 2) if proyectada else None
    return {"desde": desde, "fuente": "Hansen/UMD/Google/USGS/NASA, Global Forest Change 2000-2025 v1.13 (lossyear)",
            "licencia": "CC BY 4.0",
            "es": f"magenta: borde de la pérdida de copa de Hansen desde {desde}, en el lote y su entorno",
            "ha_aprox_en_la_vista": ha,
            "nota": "píxel de 30 m remuestreado a la rejilla de la escena; pérdida de copa no es deforestación; "
                    "las hectáreas del lote salen del cruce de bosque, no de esta imagen"}
