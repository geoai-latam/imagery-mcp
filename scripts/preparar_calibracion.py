"""Baja las delineaciones oficiales y arma las entradas de scripts/calibrar_inundacion.py.

    python scripts/preparar_calibracion.py cal/        # necesita geopandas y shapely (no la imagen)

Escribe en cal/:
- obs_sinu_0202.json, obs_sinu_0208.json, obs_sinu_0214.json, aoi_sinu.json: Copernicus EMS EMSR865,
  observedEvent (no la capa modelada);
- obs_bojaya.json, aoi_bojaya.json, obs_riosucio.json, aoi_riosucio.json: UNOSAT FL20241112COL, producto
  4030, TanDEM-X del 17-nov-2024 (WaterExtent y AnalysisExtent);
- teselas_*.json: cajas de 0,2° dentro del área analizada, con su fracción inundada. Sinú: las 6 más
  inundadas y las 2 más secas, según el 02-feb; Chocó: todas. Deben salir iguales a docs/calibracion/.

Licencias: «© Copernicus Emergency Management Service (EMSR865)»; UNOSAT CC BY-SA «UNITAR-UNOSAT,
FL20241112COL». Por eso los datos se bajan y no se versionan.
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import httpx
from shapely.geometry import box

EMS = "https://rapidmapping.emergency.copernicus.eu/backend/EMSR865/AOI01/"
EMS_PRODUCTOS = {  # fecha de la imagen S1 → (zip, prefijo de las capas)
    "0202": ("DEL_PRODUCT/EMSR865_AOI01_DEL_PRODUCT_v2.zip", "EMSR865_AOI01_DEL_PRODUCT_{}_v2.json"),
    "0208": ("DEL_MONIT01/EMSR865_AOI01_DEL_MONIT01_v1.zip", "EMSR865_AOI01_DEL_MONIT01_{}_v1.json"),
    "0214": ("DEL_MONIT02/EMSR865_AOI01_DEL_MONIT02_v1.zip", "EMSR865_AOI01_DEL_MONIT02_{}_v1.json"),
}
UNOSAT = "https://unosat.org/static/unosat_filesystem/4030/FL20241112COL_SHP.zip"
PASO = 0.2


def _zip(url: str) -> zipfile.ZipFile:
    r = httpx.get(url, timeout=300, follow_redirects=True)
    r.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(r.content))


def _capa(z: zipfile.ZipFile, nombre: str, destino: Path) -> gpd.GeoDataFrame:
    """Extrae la capa (y sus archivos hermanos, si es shapefile) y la lee en EPSG:4326."""
    base = nombre.rsplit(".", 1)[0]
    for n in z.namelist():
        if Path(n).name.startswith(Path(base).name + "."):
            (destino / Path(n).name).write_bytes(z.read(n))
    return gpd.read_file(destino / Path(nombre).name).to_crs(4326)


def _teselas(aoi, agua, todas: bool) -> list:
    x0, y0, x1, y1 = aoi.bounds
    out, y = [], y0
    while y < y1:
        x = x0
        while x < x1:
            t = box(x, y, x + PASO, y + PASO).intersection(aoi)
            if t.area > 0.25 * PASO * PASO:
                out.append((list(box(x, y, x + PASO, y + PASO).bounds), t.intersection(agua).area / t.area))
            x += PASO
        y += PASO
    out.sort(key=lambda z: -z[1])
    return out if todas else out[:6] + out[-2:]


def main(destino: Path) -> None:
    crudo = destino / "crudo"
    crudo.mkdir(parents=True, exist_ok=True)
    for fecha, (zipname, patron) in EMS_PRODUCTOS.items():
        z = _zip(EMS + zipname)
        obs = _capa(z, patron.format("observedEventA"), crudo)
        obs.to_file(destino / f"obs_sinu_{fecha}.json", driver="GeoJSON")
        if fecha == "0202":
            aoi = _capa(z, patron.format("areaOfInterestA"), crudo)
            aoi.to_file(destino / "aoi_sinu.json", driver="GeoJSON")
            sel = _teselas(aoi.geometry.iloc[0], obs.geometry.union_all(), todas=False)
            (destino / "teselas_sinu.json").write_text(json.dumps(sel))
    z = _zip(UNOSAT)
    raiz = "FL20241112COL_SHP/TDX_20241117_"
    for nombre in ("Bojaya", "Riosucio"):
        aoi = _capa(z, f"{raiz}AnalysisExtent_{nombre}Municipality.shp", crudo)
        obs = _capa(z, f"{raiz}WaterExtent_{nombre}Municipality.shp", crudo)
        aoi.to_file(destino / f"aoi_{nombre.lower()}.json", driver="GeoJSON")
        obs.to_file(destino / f"obs_{nombre.lower()}.json", driver="GeoJSON")
        sel = _teselas(aoi.geometry.iloc[0], obs.geometry.union_all(), todas=True)
        (destino / f"teselas_{nombre.lower()}.json").write_text(json.dumps(sel))
    print("listo:", sorted(p.name for p in destino.glob("*.json")))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "cal"))
