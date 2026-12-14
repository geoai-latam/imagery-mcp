"""Calibración del umbral de agua de imagery_flood_sar contra una delineación oficial (Copernicus EMS,
UNOSAT). Ver docs/CALIBRACION_INUNDACION.md.

Corre dentro de la imagen (lee Sentinel-1 y el DEM como la herramienta):

    docker run --rm -v $PWD/cal:/cal -e PYTHONPATH=/srv \
        -e OBS=/cal/obs.json -e AOI=/cal/aoi.json -e TESELAS=/cal/teselas.json \
        -e FECHA=2026-02-02 -e ORBITA=ascending -e ANTES_MAX=2026-01-24 -e DESDE=2025-12-15 -e HASTA=2026-02-16 \
        --entrypoint python ghcr.io/geoai-latam/imagery-mcp:main /cal/calibrar_inundacion.py

OBS: GeoJSON de la delineación (observedEvent de EMS o WaterExtent de UNOSAT). AOI: su área analizada.
TESELAS: [[bbox, fracción inundada], ...] (cajas de ~0,2°, como un municipio). FECHA: la pasada S1 que se
compara; ANTES_MAX: la escena «antes» es la última de la misma órbita anterior a esa fecha.
"""

import json
import os
import time

import numpy as np
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from imagery_mcp import hand
from imagery_mcp import inundacion as inund

UMBRALES: list[float | str] = [-14, -15, -16, -17, -18, -19, -20, -21, -22, "otsu", "regla_anterior"]
#: la regla hasta 2026-12: Otsu si caía en (−26, −12) dB y si no −18 dB
REGLA_ANTERIOR_RANGO, REGLA_ANTERIOR_RESPALDO = (-26.0, -12.0), -18.0


def _leer(ruta: str) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def _metricas(c: dict, p: str) -> tuple[float, float, float, float]:
    tp, fp, fn = c[f"tp_{p}"], c[f"fp_{p}"], c[f"fn_{p}"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1, tp / max(1, tp + fp + fn)


def _tesela(bbox: tuple, frac: float, aoi: dict, obs: list[dict], fecha: str, acum: dict) -> dict | None:
    esc = inund.buscar(bbox, os.environ["DESDE"], os.environ["HASTA"])
    # ORBITA («ascending»/«descending»): la de la imagen oficial. El mismo día UTC puede haber dos pasadas
    # (Sinú 2026-02-02: 142 desc. de mañana, 150 asc. a las 23:14) que cubren el 100 %: sin fijarla, el
    # empate lo decidía el orden de un set y las cifras cambiaban entre ejecuciones.
    desp = [e for e in esc if e["fecha"] == fecha and os.environ.get("ORBITA", e["orbita"][1]) == e["orbita"][1]]
    if not desp:
        return None
    orb = max(sorted({e["orbita"] for e in desp}, key=str),
              key=lambda o: sum(e["cobertura"] for e in desp if e["orbita"] == o))
    desp = [e for e in desp if e["orbita"] == orb]
    previas = sorted({e["fecha"] for e in esc if e["orbita"] == orb and e["fecha"] < os.environ["ANTES_MAX"]})
    if not previas:
        return None
    antes = [e for e in esc if e["orbita"] == orb and e["fecha"] == previas[-1]]
    rej = inund.rejilla_de(antes[0]["vv"], bbox)
    a = inund.leer_pasada(antes, bbox)
    d = inund.leer_pasada(desp, bbox, rej)
    pend, alto = hand.relieve_en(rej, bbox)
    forma = {"out_shape": a.data.shape, "transform": a.transform, "fill": 0, "default_value": 1}
    dentro = rasterize([transform_geom("EPSG:4326", a.crs, aoi)], **forma).astype(bool)
    verdad = rasterize([transform_geom("EPSG:4326", a.crs, g) for g in obs], **forma).astype(bool) & dentro
    valido = dentro & np.isfinite(a.data) & np.isfinite(d.data)
    ha = abs(a.transform.a * a.transform.e) / 1e4
    otsu = inund.otsu(d.data[valido])
    fila = {"tesela": [round(v, 3) for v in bbox], "frac_oficial": round(frac, 3), "antes": previas[-1],
            "orbita": list(orb), "ha_px": round(ha, 4), "oficial_ha": round(float(verdad[valido].sum()) * ha, 1),
            "otsu_db": round(float(otsu), 2)}
    anterior = otsu if REGLA_ANTERIOR_RANGO[0] < otsu < REGLA_ANTERIOR_RANGO[1] else REGLA_ANTERIOR_RESPALDO
    fila["regla_anterior_db"] = round(float(anterior), 2)
    for u in UMBRALES:
        valor = otsu if u == "otsu" else anterior if u == "regla_anterior" else float(u)
        m = inund._clasificar(a.data, d.data, valor, pend, alto)
        nueva = (m == inund.NUEVA) & valido
        total = ((m == inund.NUEVA) | (m == inund.PERMANENTE)) & valido
        for p, n in (("n", nueva), ("t", total)):
            acum[str(u)][f"tp_{p}"] += int((n & verdad).sum())
            acum[str(u)][f"fp_{p}"] += int((n & ~verdad).sum())
            acum[str(u)][f"fn_{p}"] += int((~n & verdad & valido).sum())
        fila[f"nueva_ha_{u}"] = round(float(nueva.sum()) * ha, 1)
    return fila


def main() -> None:
    obs = [f["geometry"] for f in _leer(os.environ["OBS"])["features"]]
    aoi = _leer(os.environ["AOI"])["features"][0]["geometry"]
    fecha = os.environ["FECHA"]
    acum = {str(u): {f"{k}_{p}": 0 for k in ("tp", "fp", "fn") for p in ("n", "t")} for u in UMBRALES}
    filas = []
    for bbox, frac in _leer(os.environ["TESELAS"]):
        t0 = time.time()
        fila = _tesela(tuple(bbox), frac, aoi, obs, fecha, acum)
        if fila is None:
            print("sin par de escenas en", bbox, flush=True)
            continue
        filas.append(fila)
        print(json.dumps(fila), f"{time.time() - t0:.0f}s", flush=True)
    print("\nUMBRAL | NUEVA: precision recall F1 IoU | NUEVA+PERM: precision recall F1")
    res = {}
    for u, c in acum.items():
        n, t = _metricas(c, "n"), _metricas(c, "t")
        res[u] = {"nueva": n, "total": t}
        print(f"{u:>14} | {n[0]:.3f} {n[1]:.3f} {n[2]:.3f} {n[3]:.3f} | {t[0]:.3f} {t[1]:.3f} {t[2]:.3f}")
    print(json.dumps({"filas": filas, "metricas": res}))


if __name__ == "__main__":
    main()
