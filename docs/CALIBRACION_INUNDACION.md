# Calibración del umbral de agua de `imagery_flood_sar` (2026-12-13)

**Decisión:** el umbral de agua por defecto en VV pasa a ser **−15 dB**, fijo. Antes era Otsu sobre la
escena «después» y, si Otsu caía fuera de (−26, −12) dB, −18 dB. Otsu se sigue informando (`otsu_db`)
pero ya no decide. La sensibilidad se entrega con los umbrales vecinos, −14 y −17 dB. El agente puede
seguir pidiendo otro umbral con `water_threshold_db`.

## Por qué

Hasta ahora no había una verdad con la que fijar el umbral: no existe una cifra oficial de hectáreas
inundadas por municipio. Las delineaciones de los servicios de emergencia sirven para eso. Son
polígonos de agua sacados de una imagen satelital con fecha, hechos por analistas y publicados con
licencia abierta.

| Referencia | Evento | Imagen | Sensor | Qué se compara |
|---|---|---|---|---|
| Copernicus EMS **EMSR865** DEL_PRODUCT v2 | Río Sinú, Córdoba | 2026‑02‑02 23:14 UTC | Sentinel‑1 (órbita 150 asc.) | `observedEvent` (26.076 ha) contra la inundación **nueva** |
| EMSR865 DEL_MONIT01 v1 | ídem | 2026‑02‑08 23:14 UTC* | Sentinel‑1 | ídem (35.175 ha) |
| EMSR865 DEL_MONIT02 v1 | ídem | 2026‑02‑14 10:50 UTC | Sentinel‑1 (142 desc.) | ídem (19.882 ha) |
| UNOSAT **FL20241112COL** (producto 4030) | Atrato, Bojayá (Chocó) | 2024‑11‑17 | TanDEM‑X | `WaterExtent` (9.867 ha) contra el agua **total** |
| UNOSAT FL20241112COL (producto 4030) | Atrato, Riosucio (Chocó) | 2024‑11‑17 | TanDEM‑X | ídem (3.251 ha) |

\* La escena de las 23:14 del 8 de febrero no está en Planetary Computer, posiblemente porque es de
Sentinel‑1D. Se usó la pasada de ese día de las 10:49 UTC (142 desc.), 12 h antes. Es la comparación
menos estricta de las cinco.

Ojo con EMSR865: la cifra de «Flooded area» que publica el producto (66.557 ha el 2 de febrero) es la
capa *modelada*. La que se compara es `observedEvent`, extraída del SAR. UNOSAT es una verdad de **otro
sensor** (TanDEM‑X, banda X); las de Copernicus salen también de Sentinel‑1 y no son del todo independientes.

## Cómo se midió

`scripts/calibrar_inundacion.py` usa las funciones de la herramienta (`buscar`, `leer_pasada`,
`hand.relieve_en`, `_clasificar`), con su misma resolución (~20 m) y las mismas máscaras: laderas de
más de 5°, HAND mayor de 15 m y caída de más de 3 dB. Compara píxel a píxel, en la rejilla de la escena:

- Se usan cajas de 0,2° (unos 22 km, como un municipio) dentro del área analizada.
  - Sinú: las 6 más inundadas y las 2 más secas, para medir también los falsos positivos.
  - Chocó: las 4 de cada municipio.
- La escena «después» es la de la referencia, con la órbita fijada. El mismo día UTC puede haber dos
  pasadas que cubren el 100 %; sin fijarla, el empate cambiaba entre ejecuciones.
- La escena «antes» es la última de la misma órbita anterior al evento.
- Se miden precisión, recall y F1, sobre la inundación nueva (Copernicus) o el agua nueva más la
  permanente (UNOSAT).

## Resultado (F1)

| Umbral | Sinú 02‑feb | Sinú 08‑feb* | Sinú 14‑feb | Bojayá | Riosucio | **Peor caso** | Media |
|---|---|---|---|---|---|---|---|
| −14 dB | 0,70 | 0,62 | 0,59 | 0,85 | 0,91 | 0,59 | 0,73 |
| **−15 dB** | 0,66 | 0,62 | 0,64 | 0,85 | 0,89 | **0,62** | 0,73 |
| −16 dB | 0,57 | 0,59 | 0,68 | 0,84 | 0,84 | 0,57 | 0,70 |
| −17 dB | 0,44 | 0,56 | 0,70 | 0,82 | 0,72 | 0,44 | 0,65 |
| −18 dB | 0,29 | 0,51 | 0,68 | 0,77 | 0,50 | 0,29 | 0,55 |
| Otsu (siempre) | 0,60 | 0,58 | 0,45 | 0,85 | 0,38 | 0,38 | 0,57 |
| **Regla anterior** | 0,31 | 0,61 | 0,55 | 0,84 | 0,50 | 0,31 | 0,56 |

Precisión y recall de −15 dB:

| | Sinú 02‑feb | Sinú 08‑feb* | Sinú 14‑feb | Bojayá | Riosucio |
|---|---|---|---|---|---|
| precisión | 0,85 | 0,73 | 0,59 | 0,93 | 0,98 |
| recall | 0,54 | 0,53 | 0,70 | 0,77 | 0,82 |

Con la regla anterior, en el Sinú el 2 de febrero Otsu salió del rango en 7 de 8 teselas (−8 a −12 dB).
En esas teselas el respaldo de −18 dB solo vio el 17 % de lo que mapeó Copernicus: 1 de cada 6
hectáreas. −14 dB tiene una media apenas mayor, pero su precisión baja a 0,51 el 14 de febrero. Se
eligió −15 dB por el peor caso, y además está dentro del rango de la literatura.

## Límites

- Son dos eventos (el Sinú en 2026 y el Atrato en 2024), en llanuras de la costa Caribe y del Pacífico.
  No se probó en la Orinoquía, ni en zonas urbanas, ni en arrozales.
- El recall de la inundación nueva ronda el 0,5–0,7. Esa parte no la arregla ningún umbral: el radar no
  ve agua bajo bosque cerrado, y el requisito de caída de 3 dB deja fuera lo que ya estaba encharcado
  en la escena «antes». En el Chocó el agua total da F1 de 0,85–0,89, pero la nueva casi no se ve
  porque la escena «antes» ya estaba inundada.
- UNOSAT marca sus dos capas con confianza «Uncertain», «posible suelo saturado» y «sin validar en
  campo». Son la mejor referencia que hay para ese evento, pero no son una verdad de campo.
- El orden de las teselas no cambia las métricas (se suman).

## Reproducirlo (en cualquier PC)

Hace falta Docker, y Python con geopandas solo para el primer paso.

```sh
python scripts/preparar_calibracion.py cal/   # baja EMS y UNOSAT (~150 MB) y arma obs/aoi/teselas en cal/
sh scripts/calibrar_todo.sh                   # las 5 comparaciones con ghcr.io/geoai-latam/imagery-mcp:main
```

- **Teselas:** `docs/calibracion/teselas_*.json` son las que se usaron. `preparar_calibracion.py` debe
  producir las mismas (en el Chocó, en otro orden).
- **Tiempo:** unos 10 minutos. Lee Sentinel‑1 de Planetary Computer y el DEM, así que necesita internet.
- **Variaciones esperables:** si Planetary Computer reprocesa escenas, las cifras pueden moverse unas
  centésimas.
- **Recalibrar con otra delineación:** `scripts/calibrar_inundacion.py` con las variables de su
  encabezado.

## Licencias de las referencias

- Copernicus EMS: uso libre con atribución «© Copernicus Emergency Management Service (EMSR865)».
- UNOSAT: CC BY-SA, «UNITAR-UNOSAT, FL20241112COL».

Por las licencias y el tamaño, las delineaciones no se versionan: las baja `preparar_calibracion.py`.
