# INSAR_OKADA

Código y datos auxiliares de un estudio de la deformación asociada al sismo de Maca
(2 de junio de 2023, M 5.2, valle del Colca, Arequipa, Perú) con InSAR Sentinel-1 y un
modelo de dislocación elástica de Okada.

Estado: trabajo en curso. Los resultados son preliminares y no deben citarse como finales.

## Contenido

```
figuras/
  mapa_area_estudio.py        Figura 1 del artículo: mapa de ubicación
  datos/
    falla_AR43d_colihuire_huatajcucho.geojson   Traza de la falla AR-43-d
    fallas_cercanas_epicentro.geojson           Otras fallas a < 7.5 km del epicentro
    naturalearth/ne_50m_admin_0_countries.geojson   Límites de países (mapa de Perú)
  dem/                        (no incluido) DEM Copernicus GLO-30
  salida/                     (se crea sola) PNG y PDF generados
desplazamiento/
  mapas_los_sin_gacos.py      Mapas LOS ascendente y descendente (sin GACOS) y tablas estadisticas
descomposicion/
  descomposicion_2p5d.py      Descomposicion 2.5D (vertical y Este-Oeste), perfil A-A' y tablas
okada_pyrocko/
  inversion_okada_pyrocko.py  Inversion conjunta asc+desc con el modelo de Okada (pyrocko)
correccion_troposferica/
  tabla_gacos.py              Efecto de GACOS en una zona estable (Tabla 5 del articulo)
datos_insar/                  (no incluido) productos InSAR de SNAP; ver abajo
```

## Cómo generar el mapa

Requisitos: Python 3 con `numpy` y `matplotlib`. Opcionales: `rasterio` (relieve del DEM) y
`obspy` (mecanismo focal).

```
pip install numpy matplotlib rasterio obspy
python figuras/mapa_area_estudio.py
```

El script usa rutas relativas a su propia carpeta. También se puede abrir como notebook
(formato `py:percent`, con marcadores `# %%`) en VS Code o con `jupytext`.

Si no encuentra el DEM, avisa y dibuja el mapa con fondo liso. Las figuras se guardan en
`figuras/salida/`.

## Scripts de resultados (InSAR, descomposición y Okada)

Todos están en formato `py:percent` (se pueden abrir como notebook) y guardan sus resultados (PNG, PDF, CSV y
fragmentos `.tex`) en una subcarpeta `salida/` junto al script. Leen los GeoJSON y el DEM de `figuras/`.

| Script | Requisitos adicionales |
|---|---|
| `desplazamiento/mapas_los_sin_gacos.py` | `numpy pandas rasterio matplotlib` |
| `descomposicion/descomposicion_2p5d.py` | `numpy pandas rasterio matplotlib` |
| `okada_pyrocko/inversion_okada_pyrocko.py` | además `scipy` y `pyrocko` (la inversión con multiarranque tarda varios minutos) |
| `correccion_troposferica/tabla_gacos.py` | `numpy pandas rasterio matplotlib` |

Necesitan los productos InSAR (ver abajo). Si faltan, el script lo avisa y se detiene; si falta solo el DEM, dibuja
los mapas sin relieve sombreado. Ejemplo (PowerShell), con los productos en `D:\`:

```
$env:INSAR_DATOS = 'D:\'
python desplazamiento/mapas_los_sin_gacos.py
```

Por defecto buscan los productos en `datos_insar/` (hermana de las carpetas de scripts); la variable de entorno
`INSAR_DATOS` indica otra carpeta. Dentro deben estar `A_BD_DESC_SIN_CORR_GACOS` y `A_BD_ASC_SIN_CORR_GACOS`
(`tabla_gacos.py` usa además `A_BD_DESC_CORR_GACOS`), con la estructura que escribe SNAP.

## Datos que no están en el repositorio

**DEM (relieve sombreado).** Copernicus GLO-30 (30 m). Descargue las teselas
`Copernicus_DSM_COG_10_S16_00_W072_00_DEM` y `Copernicus_DSM_COG_10_S16_00_W073_00_DEM`,
únalas en un mosaico GeoTIFF (EPSG:4326) y guárdelo como
`figuras/dem/dem_copernicus_glo30_colca.tif`.

**Imágenes Sentinel-1 y productos InSAR.** No se incluyen por su tamaño. Las escenas SLC se
descargan de Alaska Satellite Facility (ASF Vertex). Pares procesados: descendente 24 mayo–17 junio 2023
(ruta 127, marco 643) y ascendente 18 mayo–11 junio 2023 (ruta 47, marco 1128). Los productos (SNAP 14.0.0,
desplazamiento LOS en WGS84, coherencia y elevación) se generaron con el flujo de la Sección 3 del artículo y no
se publican; para reproducir los resultados hay que procesar esos pares con los mismos parámetros.

## Advertencias sobre los datos

- **Resultados preliminares:** los pares ascendente y descendente no son simultáneos y no tienen corrección GACOS;
  los dos mapas LOS no comparten referencia (se refieren a la mediana de su zona estable). La inversión de Okada
  fija el rake y no usa covarianza de datos; su geometría no está restringida por los datos.

- **Trazas de fallas:** digitalizadas a mano del Mapa Neotectónico de la Región Arequipa
  (INGEMMET, 2015), con una precisión aproximada de 1 km. El tipo de cada falla se lee de los
  símbolos de la leyenda del mapa y debe confirmarse con la fuente original.
- **Coordenadas de poblados, volcanes y del epicentro del USGS:** aproximadas. Verifíquelas
  antes de usarlas en un trabajo posterior.
- **Epicentro del IGP:** −15.80°, −71.75°, 11 km, según la Tabla 1 del informe técnico del IGP
  (el texto del mismo informe da valores ligeramente distintos).

## Fuentes de los datos

- Mapa Neotectónico de la Región Arequipa, INGEMMET (2015).
- Informe técnico N.º 011-2023, Instituto Geofísico del Perú.
- Mecanismo focal y evento us7000k5zj, USGS.
- Relieve: Copernicus GLO-30 DEM (ESA).
- Límites de países: Natural Earth (dominio público).

## Licencia

Pendiente de definir. Hasta entonces, todos los derechos reservados.
