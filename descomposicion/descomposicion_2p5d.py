# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Descomposición 2.5D (vertical y Este-Oeste) a partir de los LOS ascendente y descendente SIN GACOS
# Sismo de Maca (2 jun 2023). Resuelve, píxel a píxel, el sistema 2x2 de la Ecuación (descomposición) del artículo:
#
#     d_A = lE_A * uE + lU_A * uU
#     d_D = lE_D * uE + lU_D * uU        (se desprecia la componente Norte)
#
# con el vector unitario de observación de la Ecuación (los): lE = -sin(theta)*cos(alpha), lN = sin(theta)*sin(alpha),
# lU = cos(theta), y la convención "positivo = acercamiento al satélite". Positivo en uU = hacia arriba; en uE = hacia el este.
#
# IMPORTANTE (no es un resultado físico por sí mismo):
# * Los dos LOS NO tienen referencia común (mediana de la escena: asc. -18.8 mm, desc. -5.8 mm). Antes de resolver se resta a cada
#   uno la mediana de SU zona estable (> 15 km del epicentro y coherencia > 0.6). Sin ese paso la solución no tiene sentido.
# * Los pares no coinciden en el tiempo (asc. 18 may-11 jun; desc. 24 may-17 jun) y no tienen corrección GACOS.
# * theta y alpha son los del epicentro (maestra, Tabla 4 del artículo), constantes en toda la escena. theta varía de verdad
#   unos 36-46 grados dentro de la escena; esto es una aproximación.
# Salidas (en la subcarpeta salida/): mapas PNG/PDF, `estadisticas_2p5d.csv`, `estadisticas_2p5d_detalle.csv`, `estadisticas_2p5d_filas.tex`,
# `perfil_2p5d.csv` (A-A'), `perfil_2p5d_B.csv` (B-B'), `perfil_2p5d_filas.tex`, `secciones_2p5d.csv` y `secciones_2p5d.png/pdf`.

# %%
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import LightSource, LinearSegmentedColormap
from scipy.ndimage import binary_erosion
import sys as _sys
_sys.path.insert(0, str((Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()).parent))
import idioma_figuras  # noqa: F401  IDIOMA=en: figuras en inglés, con sufijo _en (ver idioma_figuras.py)

import os
try:
    BASE = Path(__file__).resolve().parent
except NameError:                        # se ejecuta como notebook
    BASE = Path.cwd()
SALIDA = BASE / "salida"                 # se crea sola
SALIDA.mkdir(exist_ok=True)
# Datos pequeños compartidos (GeoJSON de fallas y países) y DEM, en la carpeta figuras/ del repositorio
AREA = BASE.parent / "figuras" / "datos"
DEM_PATH = BASE.parent / "figuras" / "dem" / "dem_copernicus_glo30_colca.tif"   # no incluido (ver README)
# Productos InSAR (GeoTIFF/ENVI de SNAP): NO están en el repositorio. Carpeta que contiene A_BD_DESC_CORR_GACOSS y A_BD_ASC_CORR_GACOS.
# Se puede fijar con la variable de entorno INSAR_DATOS (p. ej. INSAR_DATOS=D:\).
DATOS_INSAR = Path(os.environ.get("INSAR_DATOS", BASE.parent / "datos_insar"))


def verificar_datos(rutas):
    """Avisa con claridad si faltan los productos InSAR (pesados, fuera del repositorio) y detiene el script."""
    faltan = [Path(r) for r in rutas if not Path(r).exists()]
    if faltan:
        print("FALTAN DATOS InSAR (no incluidos en el repositorio por su tamaño):")
        for r in faltan:
            print("  -", r)
        print(f"Se buscaron dentro de: {DATOS_INSAR}\n"
              "Coloque allí las carpetas de productos SNAP (ver README) o indique su ubicación con la variable de entorno INSAR_DATOS.")
        raise SystemExit(1)
DPI = 300

# ----------------------- CONFIGURACIÓN -----------------------
# Solo se usan las carpetas CORR_GACOS. Se toma el desplazamiento SIN corrección GACOS:
# desc = subset_4 y asc = subset_1 (versiones sin corregir dentro de esas carpetas).
D_SIN = DATOS_INSAR / "A_BD_DESC_CORR_GACOSS"      # descendente (doble S)
D_ASC = DATOS_INSAR / "A_BD_ASC_CORR_GACOS"        # ascendente
TC_DESC = D_SIN / "subset_4_of_collocatet_fase_con_gacos_desc_dsp_TC.data"
TC_ASC = D_ASC / "S1A_IW_SLC__1SDV_20230518T231700_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data"
LOS = {
    "A": dict(nombre="Ascendente",
              los=D_ASC / "subset_1_of_collocatet_fase_con_gacos_asc_dsp_TC.data" / "displacement_VV.img",
              coh=TC_ASC / "coh_IW2_VV_18May2023_11Jun2023.img",
              theta=40.22, alpha=347.64),     # Tabla 4 del artículo (SNAP 14.0.0, epicentro, maestra)
    "D": dict(nombre="Descendente",
              los=TC_DESC / "displacement_VV.img",
              coh=D_SIN / "S1A_IW_SLC__1SDV_20230524T101558_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data" / "coh_IW3_VV_24May2023_17Jun2023.img",
              theta=45.04, alpha=192.93),
}
verificar_datos([d[k] for d in LOS.values() for k in ("los", "coh")])
FACTOR_A_MM = 1000.0
NODATA_EXTRA = [0.0]
MALLA_REF = "D"                  # la malla común es la de este producto (la asc. se remuestrea, bilineal)

EXTENT = (-72.47, -71.07, -16.11, -15.02)
PERCENTIL_COLOR = (2, 98)        # el límite de color es simétrico: max(|P2|, |P98|)
# Paleta divergente fluorescente, a medida y centrada en 0: magenta-naranja-amarillo (negativo), blanco (0), cian-azul (positivo).
CMAP = LinearSegmentedColormap.from_list("fluor", ["#e6007e", "#ff2a2a", "#ff9100", "#fff000", "#ffffff",
                                                   "#7dffef", "#00e5ff", "#0090ff", "#3d00ff"], N=512)
BORDE_PX = 20                    # píxeles que se recortan en el borde de la franja (solo en el dibujo); la banda espuria del borde sur mide ~15
ALPHA_LOS = 0.85                 # opacidad sobre el relieve sombreado (como la Fig. 3)

EPI_IGP = (-71.75, -15.80)
EPI_USGS = (-71.5943, -15.6647)
CENTROIDE_USGS = (-71.7242, -15.7752)
RADIO_EXCLUSION_KM = 15.0
COH_MIN = 0.6
RADIOS_EPICENTRO_KM = (5.0, 10.0)

# Perfiles de 20 km centrados en el epicentro del IGP: A-A' es perpendicular a la falla AR-43-d (tramo más cercano al epicentro)
# y B-B', a la AR-43-h Hualca Hualca-Jatun Rumi (rumbo medio de toda la traza)
SEMILARGO_PERFIL_KM = 10.0       # el perfil mide 2 x 10 = 20 km
PASO_PERFIL_KM = 2.0             # separación de las filas de la tabla
VENTANA_KM = 1.0                 # cada valor es el promedio de una ventana de +-1 km a lo largo y a lo ancho del perfil
RUMBO_FALLA_MANUAL = None        # grados desde el norte; None = se calcula de la traza digitalizada más cercana al epicentro
POBLADOS = [("Maca", -71.770, -15.640), ("Achoma", -71.695, -15.650), ("Yanque", -71.657, -15.660),
            ("Chivay", -71.600, -15.640), ("Cabanaconde", -71.977, -15.619)]
VOLCANES = [("Hualca Hualca", -71.872, -15.725), ("Sabancaya", -71.857, -15.787), ("Ampato", -71.878, -15.828)]
COLOR_FALLA = {"AR-43-h": "#7b2cbf", "AR-43-g": "darkorange"}
FALLAS_EN_MAPA = {"AR-43-h"}      # de fallas_cercanas solo se dibuja la AR-43-h (la AR-43-d va aparte); sin AR-43-g ni trazas sin código
TRAZA_AR43D = AREA / "falla_AR43d_colihuire_huatajcucho.geojson"
FALLAS_CERCANAS = AREA / "fallas_cercanas_epicentro.geojson"
PAISES = AREA / "naturalearth" / "ne_50m_admin_0_countries.geojson"

# %%
# ----------------------- LECTURA Y GEOMETRÍA -----------------------
def leer(ruta):
    with rasterio.open(ruta) as src:
        a = src.read(1).astype("float64")
        perfil = dict(transform=src.transform, crs=src.crs, shape=src.shape, bounds=src.bounds)
        nodata = src.nodata
    a[~np.isfinite(a)] = np.nan
    if nodata is not None:
        a[a == nodata] = np.nan
    for v in NODATA_EXTRA:
        a[a == v] = np.nan
    return a, perfil


def a_malla(ruta, ref):
    """Lee `ruta` en la malla de `ref` (remuestrea bilineal si es distinta); aplica nodata."""
    with rasterio.open(ruta) as src:
        if src.crs == ref["crs"] and src.transform == ref["transform"] and src.shape == ref["shape"]:
            a = src.read(1).astype("float64"); nodata = src.nodata
        else:
            a = np.full(ref["shape"], np.nan)
            reproject(rasterio.band(src, 1), a, src_transform=src.transform, src_crs=src.crs,
                      dst_transform=ref["transform"], dst_crs=ref["crs"], resampling=Resampling.bilinear,
                      src_nodata=src.nodata, dst_nodata=np.nan)
            nodata = None
    a[~np.isfinite(a)] = np.nan
    if nodata is not None:
        a[a == nodata] = np.nan
    for v in NODATA_EXTRA:
        a[a == v] = np.nan
    return a


def los_a_malla(d, ref):
    """LOS (m) en la malla de `ref`. Antes de remuestrear se descarta lo que no tiene coherencia: es relleno de SNAP
    (en el ascendente, una franja oriental de ~6-7 km con un valor constante)."""
    a, p = leer(d["los"]); c = leer(d["coh"])[0]
    assert a.shape == c.shape; a[~(np.isfinite(c) & (c > 0))] = np.nan
    if p["crs"] == ref["crs"] and p["transform"] == ref["transform"] and p["shape"] == ref["shape"]: return a
    s = np.full(ref["shape"], np.nan)
    reproject(a, s, src_transform=p["transform"], src_crs=p["crs"], dst_transform=ref["transform"], dst_crs=ref["crs"],
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return s


def malla_lonlat(ref):
    h, w = ref["shape"]; t = ref["transform"]
    return np.meshgrid(t.c + t.a * (np.arange(w) + 0.5), t.f + t.e * (np.arange(h) + 0.5))


def dist_km(lon, lat, pos):
    lon0, lat0 = map(math.radians, pos)
    lo, la = np.radians(lon), np.radians(lat)
    a = np.sin((la - lat0) / 2) ** 2 + math.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def vector_los(theta_deg, alpha_deg):
    """(lE, lN, lU) hacia el satélite: Ecuación del vector unitario de observación del artículo."""
    th, al = np.radians(theta_deg), np.radians(alpha_deg)
    return -np.sin(th) * np.cos(al), np.sin(th) * np.sin(al), np.cos(th)


# %%
# ----------------------- DESCOMPOSICIÓN -----------------------
ref_perfil = leer(LOS[MALLA_REF]["los"])[1]
lon, lat = malla_lonlat(ref_perfil)
r_epi = dist_km(lon, lat, EPI_IGP)

los_mm, estable_ref = {}, {}
for k, d in LOS.items():
    a = los_a_malla(d, ref_perfil) * FACTOR_A_MM
    coh = a_malla(d["coh"], ref_perfil)
    est = np.isfinite(a) & np.isfinite(coh) & (coh > COH_MIN) & (r_epi > RADIO_EXCLUSION_KM)
    estable_ref[k] = float(np.median(a[est]))
    los_mm[k] = a - estable_ref[k]                 # referido a la mediana de su zona estable
    print(f"{d['nombre']}: mediana de la zona estable = {estable_ref[k]:.2f} mm (n = {int(est.sum())})")

lE_A, lN_A, lU_A = vector_los(LOS["A"]["theta"], LOS["A"]["alpha"])
lE_D, lN_D, lU_D = vector_los(LOS["D"]["theta"], LOS["D"]["alpha"])
M = np.array([[lE_A, lU_A], [lE_D, lU_D]])
print("Matriz de observación (columnas: Este, Vertical):\n", np.round(M, 4), "| det =", round(np.linalg.det(M), 4),
      "| número de condición =", round(np.linalg.cond(M), 2))
Minv = np.linalg.inv(M)

valido = np.isfinite(los_mm["A"]) & np.isfinite(los_mm["D"])
uE = np.full(ref_perfil["shape"], np.nan); uU = np.full(ref_perfil["shape"], np.nan)
uE[valido] = Minv[0, 0] * los_mm["A"][valido] + Minv[0, 1] * los_mm["D"][valido]
uU[valido] = Minv[1, 0] * los_mm["A"][valido] + Minv[1, 1] * los_mm["D"][valido]
print("Píxeles con ambas geometrías:", int(valido.sum()))
# amplificación del ruido (por cada mm de ruido independiente en A y en D): sqrt(suma de cuadrados de la fila de la inversa)
print("Ganancia de ruido (ruido igual en ambas geometrías): uE =", round(float(np.hypot(*Minv[0])), 2),
      "| uU =", round(float(np.hypot(*Minv[1])), 2))

COMPONENTES = {
    "vertical": dict(u=uU, etiqueta="Desplazamiento vertical (mm), positivo hacia arriba", archivo="descomposicion_vertical",
                     titulo="Vertical"),
    "este_oeste": dict(u=uE, etiqueta="Desplazamiento Este-Oeste (mm), positivo hacia el este",
                       archivo="descomposicion_este_oeste", titulo="Este-Oeste"),
}

# %%
# ----------------------- ESTADÍSTICAS -----------------------
def fila_stats(v):
    p = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    return dict(n=int(v.size), min=float(v.min()), p1=p[0], p5=p[1], p25=p[2], mediana=p[3], p75=p[4], p95=p[5],
                p99=p[6], max=float(v.max()), media=float(v.mean()), sigma=float(v.std(ddof=1)))

coh_ref = {k: a_malla(LOS[k]["coh"], ref_perfil) for k in LOS}
estable = valido & np.isfinite(coh_ref["A"]) & np.isfinite(coh_ref["D"]) & (coh_ref["A"] > COH_MIN) \
    & (coh_ref["D"] > COH_MIN) & (r_epi > RADIO_EXCLUSION_KM)
print("Píxeles de la zona estable (ambas coherencias > 0.6, > 15 km):", int(estable.sum()))

detalle = []
for nombre, c in COMPONENTES.items():
    u = c["u"]
    conj = {"Superposición completa": valido, "Zona estable (>15 km, coh. >0.6 en ambas)": estable}
    for r in RADIOS_EPICENTRO_KM:
        conj[f"Epicentro (≤{r:g} km)"] = valido & (r_epi <= r)
    for zona, m in conj.items():
        detalle.append(dict(componente=nombre, zona=zona, **fila_stats(u[m])))
det = pd.DataFrame(detalle)
det.to_csv(SALIDA / "estadisticas_2p5d_detalle.csv", index=False, float_format="%.3f", encoding="utf-8-sig")

filas = []
for nombre in COMPONENTES:
    e = det[(det.componente == nombre) & (det.zona == "Superposición completa")].iloc[0]
    z = det[(det.componente == nombre) & det.zona.str.startswith("Zona estable")].iloc[0]
    c10 = det[(det.componente == nombre) & (det.zona == f"Epicentro (≤{RADIOS_EPICENTRO_KM[-1]:g} km)")].iloc[0]
    filas.append(dict(componente=nombre, n_pixeles=e.n, min_mm=e["min"], p5_mm=e.p5, mediana_mm=e.mediana,
                      media_mm=e.media, p95_mm=e.p95, max_mm=e["max"], sigma_mm=e.sigma,
                      mediana_estable_mm=z.mediana, sigma_estable_mm=z.sigma,
                      mediana_epic10_mm=c10.mediana, min_epic10_mm=c10["min"], max_epic10_mm=c10["max"]))
tab = pd.DataFrame(filas)
tab.to_csv(SALIDA / "estadisticas_2p5d.csv", index=False, float_format="%.2f", encoding="utf-8-sig")
print(tab.round(2).T.to_string())

nombres_tex = {"vertical": "Vertical", "este_oeste": "Este-Oeste"}
with open(SALIDA / "estadisticas_2p5d_filas.tex", "w", encoding="utf-8") as f:
    for _, r in tab.iterrows():
        f.write(f"{nombres_tex[r.componente]} & {r.n_pixeles/1e6:.2f} & {r.min_mm:.1f} & {r.p5_mm:.1f} & "
                f"{r.mediana_mm:.1f} & {r.p95_mm:.1f} & {r.max_mm:.1f} & {r.sigma_mm:.1f} & "
                f"{r.mediana_estable_mm:.1f} & {r.sigma_estable_mm:.1f} \\\\\n")

# %%
# ----------------------- MAPAS -----------------------
KM_LAT = 110.54
def km_lon(lat_): return 111.32 * np.cos(np.radians(lat_))

def cargar_geojson(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

traza = [np.array(ft["geometry"]["coordinates"]) for ft in cargar_geojson(TRAZA_AR43D)["features"]]
cercanas = [(ft["properties"], np.array(ft["geometry"]["coordinates"])) for ft in cargar_geojson(FALLAS_CERCANAS)["features"]]
paises = []
for ft in cargar_geojson(PAISES)["features"]:
    g = ft["geometry"]
    polis = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    paises.append((ft["properties"]["ADMIN"], [np.array(p[0]) for p in polis]))


def cargar_dem():
    if not DEM_PATH.exists():
        print(f"AVISO: no se encontró el DEM ({DEM_PATH}). Los mapas se dibujan sin relieve sombreado; ver README para descargarlo.")
        return None
    from rasterio.windows import from_bounds, bounds as wbounds
    with rasterio.open(DEM_PATH) as src:
        win = from_bounds(EXTENT[0], EXTENT[2], EXTENT[1], EXTENT[3], src.transform)
        z = src.read(1, window=win, masked=True).astype(float)
        l, b, r, tp = wbounds(win, src.transform)
    z = z.filled(np.nan); z[z <= 0] = np.nan
    vacio = np.isnan(z); z = np.where(vacio, np.nanmin(z), z)
    lat_m = 0.5 * (EXTENT[2] + EXTENT[3])
    dx = (r - l) / z.shape[1] * km_lon(lat_m) * 1000
    dy = (tp - b) / z.shape[0] * KM_LAT * 1000
    # relieve sombreado en gris: fuera de la cobertura del interferograma no debe confundirse con los datos
    hs = LightSource(azdeg=315, altdeg=40).hillshade(z, vert_exag=2, dx=dx, dy=dy)
    g = 0.45 + 0.5 * hs
    rgb = np.dstack([g, g, g, np.ones_like(g)])
    rgb[vacio, :3] = (0.93, 0.94, 0.93)
    return rgb, (l, r, b, tp)


DEM_RGB = cargar_dem()


# %%
# ----------------------- PERFIL PERPENDICULAR A LA FALLA -----------------------
def rumbo_cp(t_):
    """Rumbo (grados desde el norte, 0-180) de una traza (ajuste por componentes principales)."""
    x = (t_[:, 0] - EPI_IGP[0]) * km_lon(EPI_IGP[1]); y = (t_[:, 1] - EPI_IGP[1]) * KM_LAT
    w, v = np.linalg.eigh(np.cov(np.vstack([x, y])))
    ve, vn = v[:, np.argmax(w)]
    return math.degrees(math.atan2(ve, vn)) % 180.0


def rumbo_traza_cercana():
    """Rumbo (grados desde el norte, 0-180) de la traza AR-43-d más cercana al epicentro (ajuste por componentes principales)."""
    mejor, dmin = None, 1e9
    for t_ in traza:
        d_ = dist_km(t_[:, 0], t_[:, 1], EPI_IGP).min()
        if d_ < dmin:
            mejor, dmin = t_, d_
    return rumbo_cp(mejor), dmin

if RUMBO_FALLA_MANUAL is None:
    RUMBO_FALLA, DIST_TRAZA = rumbo_traza_cercana()
else:
    RUMBO_FALLA, DIST_TRAZA = RUMBO_FALLA_MANUAL, float("nan")
AZ_PERFIL = (RUMBO_FALLA + 90.0) % 180.0        # dirección del perfil: de A (SSO, extremo negativo) a A' (NNE, positivo)
print(f"Rumbo de la traza más cercana: N{RUMBO_FALLA:.0f}° (a {DIST_TRAZA:.1f} km del epicentro); perfil en azimut {AZ_PERFIL:.0f}°")
RUMBO_H = rumbo_cp(next(t_ for p_, t_ in cercanas if p_["codigo"] == "AR-43-h"))
AZ_PERFILES = {"A": AZ_PERFIL, "B": (RUMBO_H + 90.0) % 180.0}     # de A/B (SO, distancias negativas) a A'/B' (NE, positivas)
print(f"Rumbo medio de la AR-43-h: N{RUMBO_H:.0f}°; perfil B-B' en azimut {AZ_PERFILES['B']:.0f}°")


def desplazar(lo, la, az_deg, d_km):
    az = math.radians(az_deg)
    return lo + d_km * math.sin(az) / km_lon(la), la + d_km * math.cos(az) / KM_LAT

EXTREMOS = {p: (desplazar(*EPI_IGP, az + 180.0, SEMILARGO_PERFIL_KM), desplazar(*EPI_IGP, az, SEMILARGO_PERFIL_KM))
            for p, az in AZ_PERFILES.items()}

# coordenadas locales de cada píxel (este, norte, km) respecto al epicentro
E_km = (lon - EPI_IGP[0]) * km_lon(EPI_IGP[1]); N_km = (lat - EPI_IGP[1]) * KM_LAT


def girar(e, n, az):
    """Coordenadas en el perfil: s, a lo largo (positivo hacia A' o B'); t, a lo ancho (paralelo a la falla)."""
    a = math.radians(az)
    return e * math.sin(a) + n * math.cos(a), e * math.cos(a) - n * math.sin(a)


def promediar_perfil(az, paso):
    """Media y desviación estándar de cada componente en una ventana de 2x2 km que avanza `paso` km a lo largo del perfil."""
    s, t = girar(E_km, N_km, az)
    banda = valido & (np.abs(t) <= VENTANA_KM) & (np.abs(s) <= SEMILARGO_PERFIL_KM + VENTANA_KM + 0.1)
    s = s[banda]; val = {k: c["u"][banda] for k, c in COMPONENTES.items()}
    filas_ = []
    for s0 in np.arange(-SEMILARGO_PERFIL_KM, SEMILARGO_PERFIL_KM + 1e-9, paso):
        m = np.abs(s - s0) <= VENTANA_KM
        fila = dict(distancia_km=round(float(s0), 2), n_pixeles=int(m.sum()))
        for nombre in COMPONENTES:
            v = val[nombre][m]
            fila[f"{nombre}_media_mm"] = float(v.mean()) if v.size >= 30 else np.nan
            fila[f"{nombre}_std_mm"] = float(v.std(ddof=1)) if v.size >= 30 else np.nan
        filas_.append(fila)
    return pd.DataFrame(filas_)


perfiles = {p: promediar_perfil(az, PASO_PERFIL_KM) for p, az in AZ_PERFILES.items()}
for p, tabla in perfiles.items():
    tabla.to_csv(SALIDA / ("perfil_2p5d.csv" if p == "A" else f"perfil_2p5d_{p}.csv"), index=False, float_format="%.2f", encoding="utf-8-sig")
    print(f"Perfil {p}-{p}'\n", tabla.round(2).to_string(index=False))


def celda(m_, s_):
    return "--" if not np.isfinite(m_) else f"{m_:.1f} $\\pm$ {s_:.1f}".replace("-", "\\(-\\)", 1) if m_ < 0 else f"{m_:.1f} $\\pm$ {s_:.1f}"

with open(SALIDA / "perfil_2p5d_filas.tex", "w", encoding="utf-8") as f:      # columnas: vertical y E-O de A-A', vertical y E-O de B-B'
    for (_, r), (_, q) in zip(perfiles["A"].iterrows(), perfiles["B"].iterrows()):
        d_ = f"{r.distancia_km:+.0f}".replace("-", "\\(-\\)") if r.distancia_km != 0 else "0"
        f.write(" & ".join([d_] + [celda(x_[f"{n_}_media_mm"], x_[f"{n_}_std_mm"]) for x_ in (r, q) for n_ in COMPONENTES]) + " \\\\\n")

# %%
# ----------------------- SECCIONES 2D A LO LARGO DE LOS PERFILES -----------------------
PASO_SECCION_KM = 0.25           # avance de la ventana de 2x2 km (la misma de la tabla) en las curvas


def cruces(az):
    """Trazas que cruzan el perfil o terminan a menos de 1 km de él: (código, s en km, cruza, distancia al perfil en km)."""
    sal = []
    # solo las dos fallas candidatas (sin la AR-43-g ni las trazas sin código)
    for cod, t_ in [("AR-43-d", q) for q in traza] + [(p_["codigo"], q) for p_, q in cercanas if p_["codigo"] == "AR-43-h"]:
        s, t = girar((t_[:, 0] - EPI_IGP[0]) * km_lon(EPI_IGP[1]), (t_[:, 1] - EPI_IGP[1]) * KM_LAT, az)
        i = np.flatnonzero(np.sign(t[:-1]) != np.sign(t[1:]))
        c = [s[k] - t[k] * (s[k + 1] - s[k]) / (t[k + 1] - t[k]) for k in i]
        c = [x for x in c if abs(x) <= SEMILARGO_PERFIL_KM]
        if c:
            sal += [(cod, float(x), True, 0.0) for x in c]
        else:
            k = int(np.argmin(np.abs(t)))
            if abs(t[k]) <= VENTANA_KM and abs(s[k]) <= SEMILARGO_PERFIL_KM:
                sal.append((cod, float(s[k]), False, float(abs(t[k]))))
    return sorted(sal, key=lambda q: q[1])


def secciones():
    """Figura de las secciones: fila superior, desplazamiento vertical; fila inferior, Este-Oeste; una columna por perfil.
    Sin topografía."""
    color = {"AR-43-d": "firebrick", "AR-43-h": COLOR_FALLA["AR-43-h"]}
    filas_ = [("vertical", "#1c5cab", "Vertical (mm)", (-18.0, 5.0)), ("este_oeste", "#00836b", "Este-Oeste (mm)", (-6.0, 5.0))]
    altos = [y1 - y0 for _, _, _, (y0, y1) in filas_]        # alto proporcional al rango: los mismos mm por cm en las dos filas
    fig, ax = plt.subplots(2, 2, figsize=(7.6, 6.0), sharex=True, sharey="row",
                           gridspec_kw=dict(height_ratios=altos, hspace=0.20, wspace=0.10))
    curvas = []
    for j, (p, az) in enumerate(AZ_PERFILES.items()):
        c = promediar_perfil(az, PASO_SECCION_KM); c.insert(0, "perfil", p); curvas.append(c)
        trazas_ = cruces(az)
        for cod, x, cruza, dist in trazas_:
            print(f"  {p}-{p}': {cod} a {x:+.1f} km" + ("" if cruza else f" (no cruza: termina a {dist:.1f} km del perfil)"))
        for i, (n_, col, et, lim) in enumerate(filas_):
            a = ax[i, j]
            m_, d_ = c[f"{n_}_media_mm"], c[f"{n_}_std_mm"]
            assert (m_ - d_).min() > lim[0] and (m_ + d_).max() < lim[1], "la banda se sale del eje"
            a.axhline(0, color="0.35", lw=0.8, zorder=1)
            for cod, x, _, _ in trazas_:
                a.axvline(x, color=color[cod], lw=1.4, zorder=1.5)
            a.fill_between(c.distancia_km, m_ - d_, m_ + d_, color=col, alpha=0.18, lw=0, zorder=2)
            a.plot(c.distancia_km, m_, color=col, lw=2, zorder=4)
            a.plot(0, 0, marker="*", ms=12, mfc="gold", mec="k", ls="", zorder=6)
            a.set_title(f"({'abcd'[2 * i + j]})" + (f" Perfil {p}–{p}′ (azimut {az:.0f}°),\nperpendicular a la falla {dict(A='AR-43-d', B='AR-43-h')[p]}"
                                                    if i == 0 else f" Perfil {p}–{p}′"), fontsize=9.5)
            for x, t_, ha in ((0.02, p, "left"), (0.98, f"{p}′", "right")):
                a.text(x, 0.04, t_, transform=a.transAxes, ha=ha, va="bottom", fontsize=9.5, fontweight="bold", zorder=8,
                       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="k", lw=0.6))
            a.set_xlim(-SEMILARGO_PERFIL_KM, SEMILARGO_PERFIL_KM); a.set_xticks(range(-10, 11, 5))
            a.set_ylim(*lim); a.set_yticks(range(-15 if i == 0 else -5, 6, 5))
            a.grid(True, ls=":", lw=0.5, alpha=0.6); a.tick_params(labelsize=9)
            for q in ("top", "right"): a.spines[q].set_visible(False)
            if j == 0: a.set_ylabel(et)
        ax[1, j].set_xlabel("Distancia al epicentro del IGP (km)")
    fig.align_ylabels(ax[:, 0])
    pd.concat(curvas, ignore_index=True).to_csv(SALIDA / "secciones_2p5d.csv", index=False, float_format="%.2f", encoding="utf-8-sig")
    h = [Line2D([], [], marker="*", ms=11, mfc="gold", mec="k", ls="", label="Epicentro IGP"),
         Line2D([], [], color="firebrick", lw=1.6, label="Falla Colihuire–Huatajcucho (AR-43-d)"),
         Line2D([], [], color=COLOR_FALLA["AR-43-h"], lw=1.6, label="AR-43-h Hualca Hualca–Jatun Rumi")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.51, 0.03), ncol=3, fontsize=8.5, borderpad=0.5, columnspacing=1.2, handletextpad=0.5)
    for ext in ("png", "pdf"):
        fig.savefig(SALIDA / f"secciones_2p5d.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


secciones()

# %%

def flecha_norte(ax, tam, loc="upper right", ancla=None):
    """Símbolo del norte, el mismo en todos los mapas del artículo: «N» y flecha negras con contorno blanco, sin caja.
    tam: letra de la «N» en puntos (~6 pt una vez reducida la figura); ancla: posición en fracciones del mapa (opcional)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
    from matplotlib.patches import FancyArrow
    from matplotlib.patheffects import withStroke
    borde_b = [withStroke(linewidth=0.36 * tam, foreground="white", joinstyle="round")]
    da = DrawingArea(0.9 * tam, 2.2 * tam, 0, 0)
    da.add_artist(FancyArrow(0.45 * tam, 0, 0, 2.2 * tam, width=0.18 * tam, head_width=0.89 * tam, head_length=0.89 * tam,
                             length_includes_head=True, color="k", lw=0, path_effects=borde_b))
    letra = TextArea("N", textprops=dict(fontsize=tam, fontweight="bold", path_effects=borde_b))
    extra = {} if ancla is None else dict(bbox_to_anchor=ancla, bbox_transform=ax.transAxes)
    ax.add_artist(AnchoredOffsetbox(loc=loc, child=VPacker(children=[letra, da], align="center", pad=0, sep=0.12 * tam), pad=0,
                                    borderpad=0.7 if ancla is None else 0, prop=dict(size=tam), frameon=False, zorder=9, **extra))


def dibujar_caracteristicas(ax, leyenda=True):
    """Mismos elementos y símbolos que la Figura 1 (leyenda, escala, norte y mapa de ubicación)."""
    borde = lambda lw: [pe.withStroke(linewidth=lw + 1.8, foreground="white")]   # borde blanco: las trazas se leen sobre colores intensos
    for t in traza:
        ax.plot(t[:, 0], t[:, 1], color="firebrick", lw=2.0, zorder=4, path_effects=borde(2.0))
    for prop, tr in cercanas:
        cod = prop["codigo"]
        if cod not in FALLAS_EN_MAPA:
            continue
        ax.plot(tr[:, 0], tr[:, 1], color=COLOR_FALLA.get(cod, "darkorange"), lw=1.6, zorder=3,
                ls="-" if cod != "sin código" else (0, (4, 2)), path_effects=borde(1.6))
    for nombre, lo, la in VOLCANES:
        ax.plot(lo, la, marker="^", ms=8, mfc="saddlebrown", mec="k", ls="", zorder=5)
        izq = True   # todos los nombres de volcanes a la izquierda de su triángulo
        ax.annotate(nombre, (lo, la), xytext=(-8, -3) if izq else (7, -10), textcoords="offset points",
                    ha="right" if izq else "left", fontsize=7, style="italic", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    OFFS = {"Maca": ((-4, 5), "right"), "Achoma": ((0, 15), "center"), "Yanque": ((0, -13), "center"),
            "Chivay": ((5, 5), "left"), "Cabanaconde": ((6, -3), "left")}
    for nombre, lo, la in POBLADOS:
        ax.plot(lo, la, marker="s", ms=4.5, mfc="w", mec="k", ls="", zorder=5)
        off, ha = OFFS[nombre]
        ax.annotate(nombre, (lo, la), xytext=off, textcoords="offset points", ha=ha, fontsize=6.8, fontweight="bold",
                    zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    for p, (e0, e1) in EXTREMOS.items():
        ax.plot([e0[0], e1[0]], [e0[1], e1[1]], color="k", lw=1.6, ls="--", zorder=6,
                path_effects=[pe.withStroke(linewidth=3.2, foreground="w")])
        for txt, (xx, yy) in ((p, e0), (f"{p}′", e1)):
            ax.text(xx, yy, txt, ha="center", va="center", fontsize=8, fontweight="bold", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="k", lw=0.6))
    ax.plot(*EPI_IGP, marker="*", ms=15, mfc="gold", mec="k", ls="", zorder=7)
    ax.plot(*EPI_USGS, marker="*", ms=12, mfc="deepskyblue", mec="k", ls="", zorder=7)
    ax.plot(*CENTROIDE_USGS, marker="D", ms=5.5, mfc="deepskyblue", mec="k", ls="", zorder=8)

    MARGEN_IZQ, MARGEN_INF = 0.045, 0.015   # fracciones del mapa: ~3.3 y ~1.1 mm impresos, como en la Figura 4 (la base es común con el mapa de Perú)
    x0, y0 = EXTENT[0] + MARGEN_IZQ * (EXTENT[1] - EXTENT[0]), EXTENT[2] + MARGEN_INF * (EXTENT[3] - EXTENT[2])
    dx10 = 10 / km_lon(y0); dy = 0.01
    for k, c in enumerate(("k", "w")):
        ax.add_patch(Rectangle((x0 + k * dx10, y0), dx10, dy, fc=c, ec="k", lw=0.8, zorder=8))
    for k, t in enumerate(("0", "10", "20 km")):
        ax.text(x0 + k * dx10, y0 + dy + 0.008, t, ha="center", fontsize=7, zorder=8,
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.7))
    xn = EXTENT[1] - (0.032 if EXTENT[1] - EXTENT[0] < 1.0 else 0.07)
    flecha_norte(ax, 11, "upper center", ((xn - EXTENT[0]) / (EXTENT[1] - EXTENT[0]), 0.74))

    axi = ax.inset_axes([0.80, MARGEN_INF, 0.18, 0.27], zorder=9)
    axi.set_anchor("S")                # el aspecto fijo lo encoge: se apoya en la base, no en el centro
    for nombre, rings in paises:
        for r_ in rings:
            axi.fill(r_[:, 0], r_[:, 1], fc="#d9d9d9" if nombre != "Peru" else "white", ec="0.35", lw=0.4)
    axi.add_patch(Rectangle((EXTENT[0], EXTENT[2]), EXTENT[1] - EXTENT[0], EXTENT[3] - EXTENT[2],
                            fc="none", ec="red", lw=1.2))
    axi.text(-75.5, -7.5, "PERÚ", ha="center", fontsize=6, fontweight="bold")
    axi.set_xlim(-82.0, -68.0); axi.set_ylim(-18.8, 0.5)
    axi.set_aspect(1 / np.cos(np.radians(9)))
    axi.set_xticks([]); axi.set_yticks([]); axi.set_facecolor("#cfe3f0")

    h = [Line2D([], [], marker="*", ms=12, mfc="gold", mec="k", ls="", label="Epicentro IGP"),
         Line2D([], [], marker="*", ms=10, mfc="deepskyblue", mec="k", ls="", label="Epicentro USGS"),
         Line2D([], [], marker="D", ms=5.5, mfc="deepskyblue", mec="k", ls="", label="Centroide USGS"),
         Line2D([], [], color="firebrick", lw=2.0, label="Falla Colihuire–Huatajcucho (AR-43-d)"),
         Line2D([], [], color=COLOR_FALLA["AR-43-h"], lw=1.6, label="AR-43-h Hualca Hualca–Jatun Rumi"),
         Line2D([], [], color="k", lw=1.6, ls="--", label=("Perfiles (20 km)" if EXTENT[1] - EXTENT[0] < 1.0 else "Perfiles A–A′ y B–B′, perpendiculares a las fallas (20 km)")),
         Line2D([], [], marker="^", ms=7, mfc="saddlebrown", mec="k", ls="", label="Volcán"),
         Line2D([], [], marker="s", ms=4.5, mfc="w", mec="k", ls="", label="Poblado")]
    if EXTENT[1] - EXTENT[0] < 1.0:   # ventana acercada: una sola leyenda por figura, debajo del panel (b)
        h.insert(3, h.pop(5))            # perfiles en la primera columna
        if leyenda:
            lg = ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.55, -0.10), fontsize=9, ncol=3, borderpad=0.5,
                           labelspacing=0.4, columnspacing=1.2, handletextpad=0.5)
            lg.set_in_layout(False)      # que no encoja el mapa en tight_layout
    else:
        ax.legend(handles=h, loc="upper left", fontsize=6.8, framealpha=0.92, borderpad=0.5, labelspacing=0.35)


def mapa(nombre, sufijo=""):
    c = COMPONENTES[nombre]
    u = c["u"]
    lim = float(max(abs(np.nanpercentile(u, PERCENTIL_COLOR[0])), abs(np.nanpercentile(u, PERCENTIL_COLOR[1]))))
    b = ref_perfil["bounds"]
    u = np.where(binary_erosion(np.isfinite(u), iterations=BORDE_PX), u, np.nan)   # solo para el dibujo (la escala ya está fijada)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    if DEM_RGB is not None:
        ax.imshow(DEM_RGB[0], extent=DEM_RGB[1], origin="upper", zorder=0)
    im = ax.imshow(np.ma.masked_invalid(u), extent=(b.left, b.right, b.bottom, b.top), origin="upper",
                   cmap=CMAP, vmin=-lim, vmax=lim, interpolation="nearest", alpha=ALPHA_LOS, zorder=1)
    dibujar_caracteristicas(ax, leyenda=nombre == "este_oeste" or not sufijo)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)   # rectangular, sin puntas (el recorte se indica en el pie)
    cb.set_label(c["etiqueta"])
    ax.text(0.985, 0.985, f"Sentinel-1A, 2023 | Descomposición 2.5D\n{c['titulo']}\nAscendente: 18 de mayo–11 de junio\nDescendente: 24 de mayo–17 de junio\n"
            "Sin GACOS; referido a la zona estable", transform=ax.transAxes, ha="right", va="top", fontsize=7, zorder=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="k", alpha=0.92))
    ax.set_xlim(EXTENT[0], EXTENT[1]); ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect(1 / np.cos(np.radians(0.5 * (EXTENT[2] + EXTENT[3]))))
    ax.set_xlabel("Longitud (°)"); ax.set_ylabel("Latitud (°)")
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    if EXTENT[1] - EXTENT[0] < 1.0:   # letra legible al imprimir la figura a ~11 cm de ancho
        for tx in ax.texts + [q for a_ in ax.child_axes for q in a_.texts]:
            tx.set_fontsize(tx.get_fontsize() * 1.35)
        for e_ in (ax, cb.ax):
            e_.tick_params(labelsize=11.5); e_.yaxis.label.set_size(12); e_.xaxis.label.set_size(12)
    fig.tight_layout()
    if ax.get_legend() is not None:
        ax.get_legend().set_in_layout(True)
    for ext in ("png", "pdf"):
        fig.savefig(SALIDA / f"{c['archivo']}{sufijo}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Guardado:", SALIDA / f"{c['archivo']}{sufijo}.png", f"(escala ±{lim:.1f} mm)")


for nombre in COMPONENTES:
    mapa(nombre)

# Versión acercada al entorno epicentral (misma escala de color; archivos *_zoom.png/pdf)
VENTANA_ZOOM = (-72.0, -71.5, -16.0, -15.5)   # lon_min, lon_max, lat_min, lat_max
EXTENT_COMPLETO, DEM_COMPLETO = EXTENT, DEM_RGB
EXTENT = VENTANA_ZOOM
DEM_RGB = cargar_dem()
for nombre in COMPONENTES:
    mapa(nombre, sufijo="_zoom")
EXTENT, DEM_RGB = EXTENT_COMPLETO, DEM_COMPLETO
