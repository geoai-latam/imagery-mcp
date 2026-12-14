#!/bin/sh
# Las 5 comparaciones de docs/CALIBRACION_INUNDACION.md. Antes: python scripts/preparar_calibracion.py cal/
# Uso: sh scripts/calibrar_todo.sh [imagen]   (por defecto la de main)
set -e
IMAGEN=${1:-ghcr.io/geoai-latam/imagery-mcp:main}
ruta() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }   # pwd -W: Git Bash en Windows
CAL=$(ruta cal)
SCRIPTS=$(ruta scripts)
correr() {  # nombre obs aoi teselas fecha orbita antes_max desde hasta
  echo "######## $1"
  MSYS_NO_PATHCONV=1 docker run --rm -v "$CAL:/cal" -v "$SCRIPTS:/scripts" -e PYTHONPATH=/srv \
    -e OBS=/cal/$2 -e AOI=/cal/$3 -e TESELAS=/cal/$4 -e FECHA=$5 -e ORBITA=$6 -e ANTES_MAX=$7 \
    -e DESDE=$8 -e HASTA=$9 --entrypoint python "$IMAGEN" /scripts/calibrar_inundacion.py | grep '|'
}
correr sinu_0202 obs_sinu_0202.json aoi_sinu.json teselas_sinu.json 2026-02-02 ascending 2026-01-24 2025-12-15 2026-02-16
# la imagen oficial del 08-feb (23:14 UTC) no está en Planetary Computer: se usa la pasada de 12 h antes
correr sinu_0208 obs_sinu_0208.json aoi_sinu.json teselas_sinu.json 2026-02-08 descending 2026-01-24 2025-12-15 2026-02-16
correr sinu_0214 obs_sinu_0214.json aoi_sinu.json teselas_sinu.json 2026-02-14 descending 2026-01-24 2025-12-15 2026-02-16
correr bojaya obs_bojaya.json aoi_bojaya.json teselas_bojaya.json 2024-11-15 descending 2024-11-01 2024-09-15 2024-11-25
correr riosucio obs_riosucio.json aoi_riosucio.json teselas_riosucio.json 2024-11-20 ascending 2024-11-01 2024-09-15 2024-11-25
