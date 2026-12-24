"""Pérdida de bosque desde la fecha de corte de una norma de compra (EUDR, Rainforest Alliance,
RSPO, 4C, Bonsucro), en un polígono.

Cada norma pide «sin deforestación después de» una fecha distinta. La EUDR trae su mapa de
referencia del bosque al 31-12-2020 (JRC GFC2020): se usa ese cruce. Para los cortes anteriores no
hay mapa oficial del bosque en esa fecha, así que la línea base es la de Hansen: dosel del 2000 de
al menos `umbral` % que no se perdió antes del corte. Hansen da la pérdida por año, no por día: si
el corte no cae el 1 de enero, el año del corte se cuenta entero y se marca como parcial.

Los cortes se tomaron del texto de cada norma (2026-12-22). Las normas que dependen de una
evaluación en campo (HCV, HCS, turba) solo quedan marcadas: la pérdida de copa no las decide.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from imagery_mcp.engine import ImageryError

CRITERIOS: dict[str, dict[str, Any]] = {
    "eudr": {
        "norma": "Reglamento (UE) 2023/1115, art. 2(13): sin deforestación después del 31-12-2020",
        "corte": date(2020, 12, 31), "aproximado": False, "linea_base": "jrc",
        "advertencia": "El JRC dice que su mapa es una referencia, no una prueba: lo que se ve en "
                       "imágenes y en campo manda.",
    },
    "rainforest": {
        "norma": "Rainforest Alliance, Farm Requirements v1.4, req. 6.1.1: sin conversión de bosque "
                 "natural ni de otros ecosistemas naturales desde el 01-01-2014",
        "corte": date(2013, 12, 31), "aproximado": False, "linea_base": "hansen",
        "advertencia": "La norma también protege ecosistemas naturales que no son bosque (sabana, "
                       "humedal): la pérdida de copa no los ve. Para café y cacao vale además el "
                       "corte de la EUDR.",
    },
    "rspo_hcv": {
        "norma": "RSPO P&C 2024 v4.2, criterio 7.7 (en los P&C 2018 era el 7.12): bosque primario y "
                 "altos valores de conservación "
                 "(HCV) desde noviembre de 2005",
        "corte": date(2005, 10, 31), "aproximado": True, "linea_base": "hansen",
        "advertencia": "La norma dice noviembre de 2005, sin día: se toma el 01-11-2005. Lo primario y "
                       "lo HCV salen de una evaluación HCV; la pérdida de copa solo la marca.",
    },
    "rspo_hcs": {
        "norma": "RSPO P&C 2024 v4.2, criterio 7.7 (en los P&C 2018 era el 7.12): alto stock de "
                 "carbono (HCS) desde el 15-11-2018",
        "corte": date(2018, 11, 14), "aproximado": False, "linea_base": "hansen",
        "advertencia": "Lo HCS sale de una evaluación HCV-HCS integrada; la pérdida de copa solo la "
                       "marca. La turba es otro criterio (7.4, sin desmonte desde el mismo corte) y "
                       "pide un inventario de turba: la copa no la ve. Hansen da el año, no el día: "
                       "2018 se cuenta entero.",
    },
    "4c": {
        "norma": "4C v4.1, criterio 3.1.1: sin deforestación de bosque primario ni de áreas "
                 "protegidas desde el 01-01-2006",
        "corte": date(2005, 12, 31), "aproximado": False, "linea_base": "hansen",
        "advertencia": "Para «4C certified EUDR Coffee» vale el corte de la EUDR (criterio eudr).",
    },
    "bonsucro": {
        "norma": "Bonsucro v5.2: áreas protegidas y altos valores de conservación desde el "
                 "01-01-2008",
        "corte": date(2007, 12, 31), "aproximado": False, "linea_base": "hansen",
        "advertencia": "Desde el 01-01-2021 Bonsucro tampoco admite convertir ningún ecosistema "
                       "natural: para eso, el criterio eudr.",
    },
}

#: La línea base de Hansen cuenta como bosque el dosel del 2000 de al menos este % (FAO y EUDR: 10 %).
UMBRAL_DOSEL = 10


def _fechas(corte: date) -> tuple[int, bool]:
    """El primer año de Hansen que cae después del corte y si ese año empieza antes del corte."""
    siguiente = corte + timedelta(days=1)
    return siguiente.year, (siguiente.month, siguiente.day) != (1, 1)


def perdida_desde_corte(aoi_geojson: dict, bbox: tuple[float, float, float, float],
                        criterio: str) -> dict[str, Any]:
    """La pérdida de copa por año desde el corte de `criterio`, y la parte que cae sobre el bosque
    que había en esa fecha (la línea base de la norma: JRC 2020 en la EUDR, Hansen en las demás)."""
    from imagery_mcp import rasteres_globales as rg

    regla = CRITERIOS.get(str(criterio).lower())
    if regla is None:
        raise ImageryError(f"criterio desconocido: use uno de {', '.join(CRITERIOS)}")
    primero, parcial = _fechas(regla["corte"])
    comun = {
        "criterio": str(criterio).lower(), "norma": regla["norma"],
        "cuenta_desde": (regla["corte"] + timedelta(days=1)).isoformat(),
        "corte_aproximado": regla["aproximado"], "primer_anio_contado": primero,
        "anio_del_corte_parcial": parcial, "advertencia": regla["advertencia"],
    }
    if regla["linea_base"] == "jrc":
        r = rg.eudr_perdida_en_bosque(aoi_geojson, bbox)
        filas = [{"anio": f["anio"], "perdida_ha": f["perdida_ha"],
                  "perdida_en_bosque_ha": f["perdida_en_bosque_2020_ha"]}
                 for f in r["filas"] if f["anio"] >= primero]
        return {**comun, "filas": filas, "nota": r.get("nota"),
                "linea_base": "JRC Global Forest Cover 2020 V4 (bosque al 31-12-2020)",
                "area_poligono_ha": r.get("area_poligono_ha"),
                "bosque_al_corte_ha": r.get("bosque_2020_ha"),
                "perdida_desde_corte_ha": r.get("perdida_despues_2020_ha"),
                "perdida_desde_corte_en_bosque_ha": r.get("perdida_despues_2020_en_bosque_ha"),
                "version": r.get("version")}
    return {**comun, **_hansen_desde(aoi_geojson, bbox, primero)}


def _hansen_desde(aoi_geojson: dict, bbox: tuple[float, float, float, float], primero: int) -> dict[str, Any]:
    from imagery_mcp import rasteres_globales as rg
    from imagery_mcp.capas_globales import _area_px_km2, _fraccion

    if max(bbox[2] - bbox[0], bbox[3] - bbox[1]) > rg.LADO_MAX_HANSEN + 1e-9:
        raise ImageryError(f"la zona pasa de {rg.LADO_MAX_HANSEN:g}° de lado (~11 km): pida un área más pequeña")
    leido = rg._leer_hansen(bbox)
    if leido is None:
        return {"filas": [], "nota": "Hansen no tiene tesela aquí"}
    capas, transform = leido
    alto = capas["lossyear"].shape[0]
    area = (_area_px_km2(transform, alto)[:, None] * 100
            * _fraccion(aoi_geojson, capas["lossyear"].shape, transform) * (capas["datamask"] == 1))
    codigo = primero - 2000
    perdida = capas["lossyear"]
    bosque = (capas["treecover2000"] >= UMBRAL_DOSEL) & ((perdida == 0) | (perdida >= codigo))
    filas = []
    for c in range(max(codigo, 1), 26):
        este = perdida == c
        total = float(area[este].sum())
        if total > 0:
            filas.append({"anio": 2000 + c, "perdida_ha": round(total, 2),
                          "perdida_en_bosque_ha": round(float(area[este & bosque].sum()), 2)})
    desde = perdida >= codigo
    return {
        "filas": filas,
        "linea_base": f"Hansen GFC: dosel del 2000 de {UMBRAL_DOSEL} % o más sin pérdida antes del corte",
        "area_poligono_ha": round(float(area.sum()), 2),
        "bosque_al_corte_ha": round(float(area[bosque].sum()), 2),
        "perdida_desde_corte_ha": round(float(area[desde].sum()), 2),
        "perdida_desde_corte_en_bosque_ha": round(float(area[desde & bosque].sum()), 2),
        "version": rg.HANSEN_VERSION,
    }
