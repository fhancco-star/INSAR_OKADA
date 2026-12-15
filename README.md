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

## Datos que no están en el repositorio

**DEM (relieve sombreado).** Copernicus GLO-30 (30 m). Descargue las teselas
`Copernicus_DSM_COG_10_S16_00_W072_00_DEM` y `Copernicus_DSM_COG_10_S16_00_W073_00_DEM`,
únalas en un mosaico GeoTIFF (EPSG:4326) y guárdelo como
`figuras/dem/dem_copernicus_glo30_colca.tif`.

**Imágenes Sentinel-1 y productos InSAR.** No se incluyen por su tamaño. Las escenas SLC se
descargan de Alaska Satellite Facility (ASF Vertex): par descendente 24 mayo–5 junio 2023
(ruta 127, marco 643) y par ascendente 30 mayo–11 junio 2023 (ruta 47, marco 1128).

## Advertencias sobre los datos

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
