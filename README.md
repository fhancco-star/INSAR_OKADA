# INSAR_OKADA

Código y datos auxiliares de un estudio de la deformación asociada al sismo de Maca
(2 de junio de 2023, M 5.2, valle del Colca, Arequipa, Perú) con InSAR Sentinel-1 y un
modelo de dislocación elástica de Okada.

Estado: trabajo en curso. Los resultados son preliminares y no deben citarse como finales.

## Contenido

```
requirements.txt              Versiones de Python y de las bibliotecas usadas en el artículo
figuras/
  mapa_area_estudio.py        Figura 1 del artículo: mapa de ubicación
  datos/
    falla_AR43d_colihuire_huatajcucho.geojson   Traza de la falla AR-43-d
    fallas_cercanas_epicentro.geojson           Otras fallas a < 7.5 km del epicentro
    naturalearth/ne_50m_admin_0_countries.geojson   Límites de países (mapa de Perú)
    cobertura_los_sentinel1.geojson             Cobertura de los interferogramas ascendente y descendente
  dem/                        (no incluido) DEM Copernicus GLO-30
  salida/                     (se crea sola) PNG y PDF generados
desplazamiento/
  mapas_los_sin_gacos.py      Mapas LOS ascendente y descendente (sin GACOS) y tablas estadisticas
descomposicion/
  descomposicion_2p5d.py      Descomposicion 2.5D (vertical y Este-Oeste), perfiles A-A' y B-B', secciones y tablas
  este_oeste_control.py       Componente Este-Oeste con sismo, sin sismo (pares de control) y según el modelo (Figura 7 del artículo);
                              ejecutar después de pares_control/pares_control.py
okada_pyrocko/
  inversion_okada_pyrocko.py  Inversion conjunta asc+desc con el modelo de Okada (pyrocko)
  inversion_covarianza.py     La misma inversión con la covarianza espacial completa del ruido (resultado principal del artículo),
                              incertidumbres, pruebas nulas y BIC; ejecutar después de pares_control/covarianza_ruido.py.
                              Escenarios del artículo: rumbos N115° (falla Colihuire–Huatajcucho) y N131°
                              (falla Hualca Hualca–Jatun Rumi), con la Figura 8 y la
                              comprobación con un plano de 5.2 × 5.0 km (tamaño de Wells y Coppersmith)
  consistencia_detectabilidad.py  Ajuste con una sola geometría y modelos directos por profundidad (Secciones 3.7, 4.5 y 4.6);
                              ejecutar después de la anterior y de pares_control/prueba_nula.py
  compatibilidad_trazas.py    Buzamiento que uniría el centroide con cada traza cartografiada (Tabla 13 del artículo);
                              ejecutar después de inversion_covarianza.py
correccion_troposferica/
  tabla_gacos.py              Efecto de GACOS en una zona estable (Tabla 7 del artículo)
pares_control/
  pares_control.py            Pares sin sismo frente a pares cosísmicos: estadísticas, bloques y figura (Figura 4 del artículo)
  prueba_nula.py              Contraste local en el par de control y en el cosísmico; ejecutar después del anterior
  covarianza_ruido.py         Semivariograma y covarianza exponencial del ruido en la zona estable; ejecutar después de pares_control.py
  tabla_lobulo.py             LOS dentro y fuera del lóbulo epicentral (Tabla 6 del artículo); ejecutar después de pares_control.py
  rangos_lobulos.py           Rangos de los lóbulos citados en las Secciones 4.1 y 4.3 (LOS y 2.5D); ejecutar después de pares_control.py
  dispersion_coherencia.py    Dispersión del LOS según la coherencia en la zona estable (umbral de 0.6, Tabla 5 del artículo);
                              ejecutar después de pares_control.py
licsar/
  licsar_datos.py             Lista de pares LiCSAR y descarga recortada (alrededor del epicentro) de los productos a resolución completa
  analisis_licsar.py          Verificación con LiCSAR: contraste local, serie acumulada, escalón y comprobaciones (Tabla 16 y Figura 11
                              del artículo); ejecutar después de licsar_datos.py, okada_pyrocko/inversion_covarianza.py y
                              pares_control/pares_control.py
  inversion_licsar.py         Inversión de los datos LiCSAR con planos libres y obligados a contener las trazas (Tabla 17 del artículo);
                              ejecutar después de licsar_datos.py y okada_pyrocko/inversion_covarianza.py
  datos_licsar/               (se crea al descargar; no incluido) recortes de los productos LiCSAR
sismicidad/
  comcat_ver.py               Sismicidad durante los pares InSAR según el IGP, el USGS (ComCat) y el ISC (tensores GCMT), réplica
                              de Mww 5.1, suma de momentos y distancias entre epicentros (Secciones 2.1, 2.3, 4.4 y 5.2);
                              necesita conexión a internet
datos_insar/                  (no incluido) productos InSAR de SNAP; ver abajo
```

## Versiones

Los resultados se obtuvieron con Python 3.14.6 y las versiones de `requirements.txt`. Para instalarlas todas:

```
pip install -r requirements.txt
```

El procesamiento InSAR se hizo en SNAP 14.0.0 y SNAPHU v1.4.2.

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
`figuras/salida/`. Con el DEM, el relieve se colorea según la elevación y se añade su barra de color.

Todos los mapas usan coordenadas geográficas WGS84 (EPSG:4326). En los mapas de desplazamiento
(Figuras 3 a 5), fuera de la cobertura de los interferogramas solo se dibuja el relieve en gris y se omite,
solo en el dibujo, el borde de la franja con valores espurios de SNAP; los estadísticos no cambian.

## Scripts de resultados (InSAR, descomposición y Okada)

Todos están en formato `py:percent` (se pueden abrir como notebook) y guardan sus resultados (PNG, PDF, CSV y
fragmentos `.tex`) en una subcarpeta `salida/` junto al script. Leen los GeoJSON y el DEM de `figuras/`.

| Script | Requisitos adicionales |
|---|---|
| `desplazamiento/mapas_los_sin_gacos.py` | `numpy pandas rasterio matplotlib` |
| `descomposicion/descomposicion_2p5d.py` | `numpy pandas rasterio matplotlib` |
| `descomposicion/este_oeste_control.py` | `numpy scipy matplotlib` (lee `pares_control/salida/bloques_control.npz`, que escribe `pares_control.py`) |
| `okada_pyrocko/inversion_okada_pyrocko.py` | además `scipy` y `pyrocko` (la inversión con multiarranque tarda varios minutos) |
| `okada_pyrocko/inversion_covarianza.py` | los mismos que el anterior (la primera vez lee los productos InSAR); tarda cerca de una hora y usa hasta 8 GB de memoria |
| `okada_pyrocko/consistencia_detectabilidad.py` | los mismos que el anterior; dibuja también el mapa de consistencia y la gráfica de detectabilidad según la profundidad (`python consistencia_detectabilidad.py figura` las rehace sin repetir los ajustes) |
| `okada_pyrocko/compatibilidad_trazas.py` | `numpy pandas` (lee `salida/covarianza_inversion.csv` y `salida/covarianza_muestras.npz`, que escribe `inversion_covarianza.py`, y las trazas de `figuras/datos/`) |
| `correccion_troposferica/tabla_gacos.py` | `numpy pandas rasterio matplotlib` |
| `pares_control/pares_control.py` | `numpy pandas rasterio matplotlib scipy` |
| `pares_control/prueba_nula.py` | `numpy pandas` (lee `salida/bloques_control.npz`, que escribe el script anterior) |
| `pares_control/covarianza_ruido.py` | `numpy pandas scipy matplotlib` (lee el mismo `bloques_control.npz`) |
| `pares_control/tabla_lobulo.py` | `numpy pandas` (lee el mismo `bloques_control.npz`) |
| `pares_control/dispersion_coherencia.py` | `numpy pandas` (lee el mismo `bloques_control.npz`) |
| `pares_control/rangos_lobulos.py` | `numpy pandas scipy rasterio` (lee el mismo `bloques_control.npz` y los productos InSAR cosísmicos; escribe `salida/rangos_lobulos.txt`) |
| `licsar/licsar_datos.py` | `numpy rasterio`; necesita conexión a internet. Descarga 54 archivos ya recortados (unos 100 MB) en `licsar/datos_licsar/` (la variable de entorno `LICSAR_DATOS` indica otra carpeta) |
| `licsar/analisis_licsar.py` | `numpy pandas scipy rasterio matplotlib pyrocko` (lee `okada_pyrocko/salida/covarianza_inversion.csv` y `pares_control/salida/bloques_control.npz`) |
| `licsar/inversion_licsar.py` | los mismos que el anterior (lee `okada_pyrocko/salida/covarianza_inversion.csv`); tarda unos minutos. `python inversion_licsar.py prueba` recupera una fuente sintética y comprueba la geometría de los planos ligados a las trazas |
| `sismicidad/comcat_ver.py` | ninguno (solo la biblioteca estándar); consulta el catálogo público del IGP y los servicios FDSN del USGS y del ISC, y escribe en `salida/` `comcat_eventos.csv`, `igp_eventos.csv`, `isc_tensores.csv` y `sismicidad_resumen.txt`. Los catálogos pueden cambiar si las agencias revisan los eventos (consulta del artículo: 20 dic 2026) |

Necesitan los productos InSAR (ver abajo). Si faltan, el script lo avisa y se detiene; si falta solo el DEM, dibuja
los mapas sin relieve sombreado. Ejemplo (PowerShell), con los productos en `D:\`:

```
$env:INSAR_DATOS = 'D:\'
python desplazamiento/mapas_los_sin_gacos.py
```

Por defecto buscan los productos en `datos_insar/` (hermana de las carpetas de scripts); la variable de entorno
`INSAR_DATOS` indica otra carpeta. Dentro deben estar las carpetas de los pares cosísmicos, con la estructura que escribe SNAP:
`A_BD_DESC_CORR_GACOSS` (descendente) y `A_BD_ASC_CORR_GACOS` (ascendente). En cada una, el subset sin corrección
(`subset_4` en el descendente, `subset_1` en el ascendente) es el desplazamiento «sin GACOS»; los demás subsets son
variantes con GACOS, que usa `tabla_gacos.py`. La coherencia procede de `…_ML_flt_TC.data` de la misma carpeta.
Los scripts de `pares_control/` necesitan además `A_BD_DESC_PAR_CONTROL` y `A_BD_ASC_PAR_CONTROL` (pares de control, sin GACOS).

## Datos que no están en el repositorio

**DEM (relieve sombreado).** Copernicus GLO-30 (30 m). Descargue las teselas
`Copernicus_DSM_COG_10_S16_00_W072_00_DEM` y `Copernicus_DSM_COG_10_S16_00_W073_00_DEM`,
únalas en un mosaico GeoTIFF (EPSG:4326) y guárdelo como
`figuras/dem/dem_copernicus_glo30_colca.tif` (lo usan los scripts de las Figuras 3 a 5 y de Okada).
La Figura 1 abarca las dos escenas completas y necesita además las teselas
`Copernicus_DSM_COG_10_S17_00_W072_00_DEM` y `Copernicus_DSM_COG_10_S17_00_W073_00_DEM`: con las cuatro,
haga un mosaico de longitud −72.52 a −71.03 y latitud −16.17 a −15.00, remuestreado (media) a 2″, y guárdelo como
`figuras/dem/dem_copernicus_glo30_colca_amplio.tif`.

**Imágenes Sentinel-1 y productos InSAR.** No se incluyen por su tamaño. Las escenas SLC se
descargan de Alaska Satellite Facility (ASF Vertex). Pares procesados: descendente 24 mayo–17 junio 2023
(ruta 127, marco 643) y ascendente 18 mayo–11 junio 2023 (ruta 47, marco 1128). Pares de control, anteriores al sismo:
descendente 30 abril–24 mayo 2023 y ascendente 24 abril–18 mayo 2023 (mismas rutas). Los productos (SNAP 14.0.0,
desplazamiento LOS en WGS84, coherencia y elevación) se generaron con el flujo de la Sección 3 del artículo y no
se publican; para reproducir los resultados hay que procesar esos pares con los mismos parámetros.

**Productos LiCSAR.** Los interferogramas de LiCSAR (COMET) son de acceso libre en el archivo CEDA
(https://data.ceda.ac.uk/neodc/comet/data/licsar_products) y no se copian al repositorio: `licsar/licsar_datos.py` los descarga.
Tramas 127D_10619_131313 (descendente) y 047A_10580_131313 (ascendente); por geometría, los 11 pares consecutivos entre marzo y
agosto de 2023 y el par cosísmico de 24 días. Se usan la fase desenrollada (`geo.unw.tif`), la coherencia (`geo.cc.tif`) y el
vector LOS (`metadata/*.geo.E/N/U.tif`). Algunos interferogramas reprocesados por LiCSAR tienen un píxel algo distinto (0.0010003°
en vez de 0.001°); los scripts los remuestrean a la malla común de la trama.

## Advertencias sobre los datos

- **Resultados preliminares:** los pares ascendente y descendente no son simultáneos y no tienen corrección GACOS;
  los dos mapas LOS no comparten referencia (se refieren a la mediana de su zona estable). La inversión de Okada
  fija el rake; la covarianza del ruido se estima en la zona estable y la del par ascendente no está bien definida. El rumbo y el
  tamaño del plano no están restringidos por los datos.

- **Pares de control:** la esclava de cada par de control es la maestra de su par cosísmico, así que comparten la
  atmósfera de esa fecha con signo opuesto; no son medidas independientes. Las ventanas de `prueba_nula.py` se
  solapan y sus porcentajes no son valores p.
- **Relleno en el LOS ascendente:** el producto de SNAP tiene al este una franja de unos 6-7 km con un valor constante y
  coherencia 0. No es una medición: `mapas_los_sin_gacos.py`, `descomposicion_2p5d.py` y `rangos_lobulos.py` descartan los píxeles
  sin coherencia, y la cobertura de la Figura 1 tampoco los incluye.
- **Trazas de fallas:** digitalizadas a mano del Mapa Neotectónico de la Región Arequipa
  (INGEMMET, 2015), con una precisión aproximada de 1 km. El tipo de cada falla se lee de los
  símbolos de la leyenda del mapa y debe confirmarse con la fuente original.
- **Coordenadas de poblados, volcanes y del epicentro del USGS:** aproximadas. Verifíquelas
  antes de usarlas en un trabajo posterior.
- **Epicentro del IGP:** −15.80°, −71.75°, 11 km, según la Tabla 1 del informe técnico del IGP
  (el texto del mismo informe da valores ligeramente distintos).

## Fuentes de los datos

- Mapa Neotectónico de la Región Arequipa, INGEMMET (2015).
- Informe técnico N.º 011-2023 y catálogo público de sismos reportados, Instituto Geofísico del Perú.
- Boletín en línea del International Seismological Centre (https://doi.org/10.31905/D808B830), con los tensores del proyecto Global CMT.
- Mecanismo focal y evento us7000k5zj, USGS; réplica us7000k603 y catálogo ComCat (servicio FDSN de eventos), USGS.
- Relieve: Copernicus GLO-30 DEM (ESA).
- Interferogramas LiCSAR (COMET), archivo CEDA: contienen datos modificados de Copernicus Sentinel (2023).
- Límites de países: Natural Earth (dominio público).

## Licencia

Pendiente de definir. Hasta entonces, todos los derechos reservados.
