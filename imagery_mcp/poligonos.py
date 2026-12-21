"""Una máscara de un ráster como polígonos (EPSG:4326): los parches contiguos mayores, con sus cifras.

Para que un resultado de imagen se pueda CRUZAR con capas vectoriales (títulos de la ANM, páramos, áreas
protegidas, territorios colectivos). Demo 2026-12-16: con solo el ráster, el agente no podía medir cuánta
minería caía fuera de un título (Río Quito) ni cuánta quema dentro de un páramo (Nemocón)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _area(anillo: np.ndarray) -> float:
    """Área (unidades del CRS al cuadrado) de un anillo por la fórmula del zapato."""
    x, y = anillo[:, 0], anillo[:, 1]
    return abs(float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum())) / 2


def parches(mascara: np.ndarray, transform: Any, crs: Any, *, valores: np.ndarray | None = None,
            max_n: int = 30, min_ha: float = 0.0) -> dict:
    """FeatureCollection de los `max_n` parches mayores de `mascara` (8-conexos) con `ha` (área en el CRS del
    ráster, que es métrico en las rejillas de Sentinel-2 y AlphaEarth: UTM) y, con
    `valores`, su media. Declara cuántos parches y hectáreas quedaron fuera del tope."""
    from rasterio.features import rasterize, shapes
    from rasterio.warp import transform_geom

    cand = []
    for geom, _ in shapes(mascara.astype("uint8"), mask=mascara.astype(bool), transform=transform, connectivity=8):
        anillos = [np.asarray(r, dtype="float64") for r in geom["coordinates"]]
        m2 = _area(anillos[0]) - sum(_area(h) for h in anillos[1:])   # sin rasterizar: miles de parches
        cand.append((m2 / 1e4, geom))
    cand.sort(key=lambda c: -c[0])
    elegidos = [c for c in cand if c[0] >= min_ha][:max_n]
    feats = []
    for i, (ha, geom) in enumerate(elegidos, 1):
        props: dict[str, Any] = {"parche": i, "ha": round(float(ha), 2)}
        if valores is not None:
            dentro = rasterize([geom], out_shape=mascara.shape, transform=transform).astype(bool)
            props["media"] = round(float(np.nanmean(valores[dentro])), 3)
        feats.append({"type": "Feature", "geometry": transform_geom(crs, "EPSG:4326", geom, precision=6),
                      "properties": props})
    total = sum(c[0] for c in cand)
    return {"type": "FeatureCollection", "features": feats,
            "resumen": {"parches_total": len(cand), "parches_devueltos": len(feats),
                        "ha_total": round(float(total), 2),
                        "ha_devueltas": round(float(sum(c[0] for c in elegidos)), 2)}}
