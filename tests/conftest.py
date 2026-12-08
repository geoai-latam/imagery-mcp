"""Configuración común de las pruebas de imagery-mcp."""

import os
import sys

# Windows dev: el instalador de PostgreSQL/PostGIS deja un PROJ_LIB GLOBAL apuntando a su proj.db (más viejo).
# La primera librería que inicializa PROJ (pyproj, rasterio) lo toma y rasterio deja de resolver EPSG
# (CRSError «EPSG code is unknown»). Sin esas variables, cada wheel usa sus datos PROJ.
if os.name == "nt":
    for _var in ("PROJ_LIB", "PROJ_DATA"):
        _valor = os.environ.get(_var)
        if _valor and not os.path.normcase(os.path.abspath(_valor)).startswith(
                os.path.normcase(os.path.abspath(sys.prefix))):
            del os.environ[_var]
