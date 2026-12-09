"""Un AOI que se sale del raster de la escena (borde de tesela MGRS) no se recorta en silencio."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from imagery_mcp.engine import read_band_window

pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")


@pytest.fixture
def tesela(tmp_path):
    """Raster 100×100 de 10 m en UTM 18N con valor 7 en todo; su borde oeste en x = 700 000."""
    ruta = tmp_path / "t.tif"
    with rasterio.open(ruta, "w", driver="GTiff", width=100, height=100, count=1, dtype="uint16",
                       crs="EPSG:32618", transform=from_origin(700_000, 420_000, 10, 10)) as ds:
        ds.write(np.full((1, 100, 100), 7, dtype="uint16"))
    return str(ruta)


def _bbox4326(x0, y0, x1, y1):
    from rasterio.warp import transform_bounds
    return transform_bounds("EPSG:32618", "EPSG:4326", x0, y0, x1, y1)


@pytest.mark.parametrize("max_lado", [None, 20])
def test_lo_que_queda_fuera_de_la_tesela_es_nodata_y_no_corre_la_imagen(tesela, max_lado):
    # AOI de 600 m: los 300 m del oeste caen FUERA del raster, los 300 m del este dentro
    win = read_band_window(tesela, _bbox4326(699_700, 419_400, 700_300, 419_990), max_lado_px=max_lado)
    d = win.data
    assert d.shape[1] >= d.shape[0] * 0.9          # no es una franja: cubre el ancho entero del AOI
    mitad = d.shape[1] // 2
    assert (d[:, : mitad - 2] == 0).all()          # oeste: sin dato
    assert (d[:, mitad + 2:] > 0).all()            # este: el dato, en su sitio
    assert win.transform.c == pytest.approx(699_700, abs=60)   # el origen es el del AOI


def test_aoi_dentro_de_la_tesela_se_lee_igual(tesela):
    d = read_band_window(tesela, _bbox4326(700_100, 419_400, 700_500, 419_900)).data
    assert (d == 7).all()
