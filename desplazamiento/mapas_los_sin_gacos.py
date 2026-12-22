# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Desplazamiento LOS sin GACOS: mapas y estadísticas (ascendente y descendente)
# Sismo de Maca (2 jun 2023). Productos SNAP en WGS84 (displacement_VV, en metros; positivo = acercamiento al satélite).
# Salidas (en la subcarpeta salida/): mapas PNG/PDF, `estadisticas_los.csv`, `estadisticas_los_filas.tex` y `estadisticas_los_detalle.csv`.
# Los rásters NO tienen referencia común (cada interferograma queda referido a su propio píxel de referencia), por eso
# los valores absolutos de ambos mapas no son comparables; ver las estadísticas "relativas a la zona estable".

# %%
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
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

PRODUCTOS = {
    "Descendente": dict(
        los=TC_DESC / "displacement_VV.img",
        coh=D_SIN / "S1A_IW_SLC__1SDV_20230524T101558_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data" / "coh_IW3_VV_24May2023_17Jun2023.img",
        maestra="24 de mayo de 2023", esclava="17 de junio de 2023", archivo="los_descendente_sin_gacos"),
    "Ascendente": dict(
        los=D_ASC / "subset_1_of_collocatet_fase_con_gacos_asc_dsp_TC.data" / "displacement_VV.img",
        coh=TC_ASC / "coh_IW2_VV_18May2023_11Jun2023.img",
        maestra="18 de mayo de 2023", esclava="11 de junio de 2023", archivo="los_ascendente_sin_gacos"),
}
verificar_datos([d[k] for d in PRODUCTOS.values() for k in ("los", "coh")])
FACTOR_A_MM = 1000.0          # SNAP escribe metros
NODATA_EXTRA = [0.0]          # SNAP escribe 0.0 fuera de la escena

EXTENT = (-72.47, -71.07, -16.11, -15.02)   # mapa común a ambas geometrías (lon_min, lon_max, lat_min, lat_max)
PERCENTIL_COLOR = (2, 98)     # la escala de color recorta en estos percentiles (cada mapa la suya)
CMAP = "turbo"               # arcoíris
BORDE_PX = 20                 # píxeles que se recortan en el borde de la franja (solo en el dibujo): quita el borde espurio de SNAP (~15 px en el borde sur del ascendente)

# Zona estable (la misma de la Sección 3.2 del artículo) y zona epicentral para las estadísticas
EPI_IGP = (-71.75, -15.80)                    # Tavera (2023), Tabla 1
EPI_USGS = (-71.5943, -15.6647)               # origen USGS (us7000k5zj)
CENTROIDE_USGS = (-71.7242, -15.7752)         # centroide del tensor de momento (USGS)
RADIO_EXCLUSION_KM = 15.0
COH_MIN = 0.6
RADIOS_EPICENTRO_KM = (5.0, 10.0)

POBLADOS = [("Maca", -71.770, -15.640), ("Achoma", -71.695, -15.650), ("Yanque", -71.657, -15.660),
            ("Chivay", -71.600, -15.640), ("Cabanaconde", -71.977, -15.619)]
VOLCANES = [("Hualca Hualca", -71.872, -15.725), ("Sabancaya", -71.857, -15.787), ("Ampato", -71.878, -15.828)]
COLOR_FALLA = {"AR-43-h": "#7b2cbf", "AR-43-g": "darkorange"}
FALLAS_EN_MAPA = {"AR-43-h"}      # de fallas_cercanas solo se dibuja la AR-43-h (la AR-43-d va aparte); sin AR-43-g ni trazas sin código
TRAZA_AR43D = AREA / "falla_AR43d_colihuire_huatajcucho.geojson"
FALLAS_CERCANAS = AREA / "fallas_cercanas_epicentro.geojson"
ALPHA_LOS = 0.85              # opacidad del LOS sobre el relieve sombreado
PAISES = AREA / "naturalearth" / "ne_50m_admin_0_countries.geojson"

# %%
# ----------------------- LECTURA -----------------------
def leer(ruta):
    """(array float64 con NaN en los sin dato, perfil de rasterio)."""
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
    """Lee `ruta` en la malla de `ref` (remuestrea si hace falta)."""
    with rasterio.open(ruta) as src:
        if src.crs == ref["crs"] and src.transform == ref["transform"] and src.shape == ref["shape"]:
            a = src.read(1).astype("float64")
            nodata = src.nodata
        else:
            a = np.full(ref["shape"], np.nan)
            reproject(rasterio.band(src, 1), a, src_transform=src.transform, src_crs=src.crs,
                      dst_transform=ref["transform"], dst_crs=ref["crs"], resampling=Resampling.bilinear,
                      src_nodata=src.nodata, dst_nodata=np.nan)
            nodata = None
    a[~np.isfinite(a)] = np.nan
    if nodata is not None:
        a[a == nodata] = np.nan
    return a


def malla_lonlat(ref):
    h, w = ref["shape"]; t = ref["transform"]
    x = t.c + t.a * (np.arange(w) + 0.5)
    y = t.f + t.e * (np.arange(h) + 0.5)
    return np.meshgrid(x, y)


def dist_km(lon, lat, pos):
    lon0, lat0 = map(math.radians, pos)
    lo, la = np.radians(lon), np.radians(lat)
    a = np.sin((la - lat0) / 2) ** 2 + math.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


# %%
# ----------------------- ESTADÍSTICAS -----------------------
def fila_stats(v):
    """Estadísticos de un vector en mm."""
    p = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    return dict(n=int(v.size), min=float(v.min()), p1=p[0], p5=p[1], p25=p[2], mediana=p[3], p75=p[4],
                p95=p[5], p99=p[6], max=float(v.max()), media=float(v.mean()), sigma=float(v.std(ddof=1)),
                mad=float(1.4826 * np.median(np.abs(v - p[3]))))


datos, detalle = {}, []
for nombre, d in PRODUCTOS.items():
    los, ref = leer(d["los"])
    los *= FACTOR_A_MM
    coh = a_malla(d["coh"], ref)
    los[~(np.isfinite(coh) & (coh > 0))] = np.nan      # sin coherencia: relleno de SNAP (franja oriental de ~6-7 km del ascendente)
    lon, lat = malla_lonlat(ref)
    r_epi = dist_km(lon, lat, EPI_IGP)
    valido = np.isfinite(los)
    estable = valido & np.isfinite(coh) & (coh > COH_MIN) & (r_epi > RADIO_EXCLUSION_KM)
    ref_est = float(np.median(los[estable]))           # referencia: mediana de la zona estable
    datos[nombre] = dict(los=los, ref=ref, ref_est=ref_est, coh=coh)

    conj = {"Escena completa": valido, "Zona estable (>15 km, coh. >0.6)": estable}
    for r in RADIOS_EPICENTRO_KM:
        conj[f"Epicentro (≤{r:g} km)"] = valido & (r_epi <= r)
    for zona, m in conj.items():
        s = fila_stats(los[m])
        s_rel = fila_stats(los[m] - ref_est)
        detalle.append(dict(geometria=nombre, zona=zona, **s,
                            mediana_rel=s_rel["mediana"], min_rel=s_rel["min"], max_rel=s_rel["max"]))
    print(nombre, "píxeles válidos:", int(valido.sum()), "| mediana zona estable (mm):", round(ref_est, 2))

det = pd.DataFrame(detalle)
det.to_csv(SALIDA / "estadisticas_los_detalle.csv", index=False, float_format="%.3f", encoding="utf-8-sig")

# Tabla compacta (artículo): por geometría, escena completa y epicentro ≤10 km
filas = []
for nombre in PRODUCTOS:
    e = det[(det.geometria == nombre) & (det.zona == "Escena completa")].iloc[0]
    z = det[(det.geometria == nombre) & (det.zona.str.startswith("Zona estable"))].iloc[0]
    c = det[(det.geometria == nombre) & (det.zona == f"Epicentro (≤{RADIOS_EPICENTRO_KM[-1]:g} km)")].iloc[0]
    filas.append(dict(geometria=nombre, n_pixeles=e.n, min_mm=e["min"], p5_mm=e.p5, mediana_mm=e.mediana,
                      media_mm=e.media, p95_mm=e.p95, max_mm=e["max"], sigma_mm=e.sigma,
                      mediana_estable_mm=z.mediana, sigma_estable_mm=z.sigma,
                      mediana_epic_rel_mm=c.mediana_rel, min_epic_rel_mm=c.min_rel))
tab = pd.DataFrame(filas)
tab.to_csv(SALIDA / "estadisticas_los.csv", index=False, float_format="%.2f", encoding="utf-8-sig")
print(tab.round(2).T.to_string())

# fragmento LaTeX con las filas de la tabla del artículo
with open(SALIDA / "estadisticas_los_filas.tex", "w", encoding="utf-8") as f:
    for _, r in tab.iterrows():
        f.write(f"{r.geometria} & {r.n_pixeles/1e6:.2f} & {r.min_mm:.1f} & {r.p5_mm:.1f} & {r.mediana_mm:.1f} & "
                f"{r.p95_mm:.1f} & {r.max_mm:.1f} & {r.sigma_mm:.1f} \\\\\n")
    f.write("%% zona estable y epicentro (relativos a la mediana de la zona estable):\n")
    for _, r in tab.iterrows():
        f.write(f"%% {r.geometria} & {r.mediana_estable_mm:.1f} & {r.sigma_estable_mm:.1f} & "
                f"{r.mediana_epic_rel_mm:.1f} & {r.min_epic_rel_mm:.1f} \\\\\n")

# %%
# ----------------------- MAPAS -----------------------
KM_LAT = 110.54
def km_lon(lat): return 111.32 * np.cos(np.radians(lat))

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
    """Relieve sombreado (RGB) y su extensión, como en la Fig. 1."""
    from rasterio.windows import from_bounds, bounds as wbounds
    from matplotlib.colors import LightSource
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


RUMBO = {"Ascendente": 347.64, "Descendente": 192.93}   # rumbo de vuelo alpha (°), Tabla 4 del artículo (SNAP, epicentro, maestra)


def caja_los(rumbo, L=34, fs=8, titulo=None):
    """Símbolo de geometría radar, dibujado en puntos (no depende de la escala del mapa; norte hacia arriba).
    Flecha larga: dirección de vuelo del satélite (rumbo, en grados desde el norte en sentido horario).
    Flecha corta: dirección de observación (LOS), 90° a la derecha del vuelo (Sentinel-1 mira a la derecha)."""
    from matplotlib.offsetbox import DrawingArea, TextArea, VPacker
    from matplotlib.patches import FancyArrow
    from matplotlib.text import Text
    a = math.radians(rumbo)
    v = (math.sin(a), math.cos(a))          # vuelo (este, norte)
    n = (math.cos(a), -math.sin(a))         # derecha del vuelo = LOS proyectada en el plano horizontal
    s = 1 if n[0] >= 0 else -1               # lado hacia el que mira el radar (este u oeste)
    ll, hw = 0.55 * L, 0.24 * L               # largo de la flecha LOS y ancho de la punta de la de vuelo
    d = 0.12 * L + 0.65 * fs                  # distancia de la etiqueta «Vuelo» a la traza
    pv = (-n[0] * d - v[0] * 0.08 * L, -n[1] * d - v[1] * 0.08 * L)   # centro de «Vuelo» (lado opuesto a la LOS)
    # puntos extremos (respecto del centro) para ajustar la caja al dibujo
    pts = [(e * v[0] * L / 2 + k * n[0] * hw / 2, e * v[1] * L / 2 + k * n[1] * hw / 2) for e in (-1, 1) for k in (-1, 1)]
    pts += [(n[0] * (ll + 2) + s * 2.1 * fs, n[1] * (ll + 2) + q * 0.6 * fs) for q in (-1, 1)]
    pts += [(pv[0] + e * v[0] * 1.45 * fs + k * n[0] * 0.6 * fs, pv[1] + e * v[1] * 1.45 * fs + k * n[1] * 0.6 * fs)
            for e in (-1, 1) for k in (-1, 1)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    m = 2
    W, H = max(xs) - min(xs) + 2 * m, max(ys) - min(ys) + 2 * m
    cx, cy = m - min(xs), m - min(ys)
    da = DrawingArea(W, H, 0, 0)
    da.add_artist(FancyArrow(cx - v[0] * L / 2, cy - v[1] * L / 2, v[0] * L, v[1] * L, width=0.05 * L,
                             head_width=hw, head_length=0.28 * L, length_includes_head=True, color="k"))
    da.add_artist(FancyArrow(cx, cy, n[0] * ll, n[1] * ll, width=0.09 * L, head_width=0.27 * L,
                             head_length=0.24 * L, length_includes_head=True, color="firebrick"))
    da.add_artist(Text(cx + n[0] * (ll + 2), cy + n[1] * (ll + 2), "LOS", fontsize=fs, fontweight="bold", color="firebrick",
                       ha="left" if s > 0 else "right", va="center"))
    rot = ((90 - rumbo + 90) % 180) - 90    # texto a lo largo de la traza, siempre legible
    da.add_artist(Text(cx + pv[0], cy + pv[1], "Vuelo", fontsize=fs, ha="center", va="center",
                       rotation=rot, rotation_mode="anchor"))
    if titulo:
        return VPacker(children=[TextArea(titulo, textprops=dict(fontsize=fs)), da], align="center", pad=0, sep=2)
    return da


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


def simbolo_los(ax, rumbos, titulos=None, loc="upper left", L=34, fs=8, borderpad=0.5):
    """Añade al mapa una caja con el símbolo de una o varias geometrías (lado a lado)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker
    titulos = titulos or [None] * len(rumbos)
    hijos = [caja_los(r, L, fs, t) for r, t in zip(rumbos, titulos)]
    hijo = hijos[0] if len(hijos) == 1 else HPacker(children=hijos, align="top", pad=0, sep=1.5 * fs)
    caja = AnchoredOffsetbox(loc=loc, child=hijo, pad=0.3, borderpad=borderpad, frameon=True)
    caja.zorder = 9
    ax.add_artist(caja)
    return caja


def dibujar_caracteristicas(ax, leyenda=True):
    """Mismos elementos y símbolos que la Figura 1 (leyenda, escala, norte y mapa de ubicación)."""
    lat_medio = 0.5 * (EXTENT[2] + EXTENT[3])
    borde = lambda lw: [withStroke(linewidth=lw + 1.8, foreground="white")]   # borde blanco: las trazas se leen sobre colores intensos
    for t in traza:
        ax.plot(t[:, 0], t[:, 1], color="firebrick", lw=2.0, zorder=4, path_effects=borde(2.0))
    for prop, tr in cercanas:
        cod = prop["codigo"]
        if cod not in FALLAS_EN_MAPA:
            continue
        ax.plot(tr[:, 0], tr[:, 1], color=COLOR_FALLA.get(cod, "darkorange"), lw=1.6, zorder=3,
                ls="-" if cod != "sin código" else (0, (4, 2)), path_effects=borde(1.6))
    for nombre, lon, lat in VOLCANES:
        ax.plot(lon, lat, marker="^", ms=8, mfc="saddlebrown", mec="k", ls="", zorder=5)
        izq = True   # todos los nombres de volcanes a la izquierda de su triángulo
        ax.annotate(nombre, (lon, lat), xytext=(-8, -3) if izq else (7, -10), textcoords="offset points",
                    ha="right" if izq else "left", fontsize=7, style="italic", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    OFFS = {"Maca": ((-4, 5), "right"), "Achoma": ((0, 15), "center"), "Yanque": ((0, -13), "center"),
            "Chivay": ((5, 5), "left"), "Cabanaconde": ((6, -3), "left")}   # evita que se pisen las etiquetas
    for nombre, lon, lat in POBLADOS:
        ax.plot(lon, lat, marker="s", ms=4.5, mfc="w", mec="k", ls="", zorder=5)
        off, ha = OFFS[nombre]
        ax.annotate(nombre, (lon, lat), xytext=off, textcoords="offset points", ha=ha,
                    fontsize=6.8, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    ax.plot(*EPI_IGP, marker="*", ms=15, mfc="gold", mec="k", ls="", zorder=7)
    ax.plot(*EPI_USGS, marker="*", ms=12, mfc="deepskyblue", mec="k", ls="", zorder=7)
    ax.plot(*CENTROIDE_USGS, marker="D", ms=5.5, mfc="deepskyblue", mec="k", ls="", zorder=8)

    # escala gráfica de 20 km (0, 10, 20 km) y flecha del norte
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
    # mapa de ubicación de Perú (abajo a la derecha)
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
         Line2D([], [], marker="^", ms=7, mfc="saddlebrown", mec="k", ls="", label="Volcán"),
         Line2D([], [], marker="s", ms=4.5, mfc="w", mec="k", ls="", label="Poblado")]
    if EXTENT[1] - EXTENT[0] < 1.0:   # ventana acercada: una sola leyenda por figura, debajo del panel (b)
        if leyenda:
            lg = ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.55, -0.10), fontsize=9, ncol=3, borderpad=0.5,
                           labelspacing=0.4, columnspacing=1.2, handletextpad=0.5)
            lg.set_in_layout(False)      # que no encoja el mapa en tight_layout
    else:
        ax.legend(handles=h, loc="upper left", fontsize=6.8, framealpha=0.92, borderpad=0.5, labelspacing=0.35)


def mapa(nombre, relativo=False, sufijo=""):
    d = datos[nombre]; p = PRODUCTOS[nombre]
    a = d["los"] - (d["ref_est"] if relativo else 0.0)
    b = d["ref"]["bounds"]
    lo, hi = np.nanpercentile(a, PERCENTIL_COLOR)
    a = np.where(binary_erosion(np.isfinite(a), iterations=BORDE_PX), a, np.nan)   # solo para el dibujo
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    if DEM_RGB is not None:
        ax.imshow(DEM_RGB[0], extent=DEM_RGB[1], origin="upper", zorder=0)   # relieve sombreado Copernicus GLO-30
    im = ax.imshow(np.ma.masked_invalid(a), extent=(b.left, b.right, b.bottom, b.top), origin="upper",
                   cmap=CMAP, vmin=lo, vmax=hi, interpolation="nearest", alpha=ALPHA_LOS, zorder=1)
    dibujar_caracteristicas(ax, leyenda=nombre == "Descendente" or not sufijo)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)   # rectangular, sin puntas (el recorte se indica en el pie)
    cb.set_label("Desplazamiento LOS (mm)" + (", relativo a la zona estable" if relativo else ""))
    ax.text(0.985, 0.985, f"Sentinel-1A | {nombre}\nMaestra: {p['maestra']}\nEsclava: {p['esclava']}\nSin corrección GACOS",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, zorder=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="k", alpha=0.92))
    zoom = EXTENT[1] - EXTENT[0] < 1.0     # en el mapa completo la leyenda ocupa la esquina superior izquierda
    simbolo_los(ax, [RUMBO[nombre]], loc="upper left" if zoom else "center left",
                L=40 if zoom else 30, fs=10 if zoom else 7.5)   # dirección de vuelo y de observación (LOS)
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
    suf = ("_relativo" if relativo else "") + sufijo
    for ext in ("png", "pdf"):
        fig.savefig(SALIDA / f"{p['archivo']}{suf}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Guardado:", SALIDA / f"{p['archivo']}{suf}.png", f"(escala {lo:.1f} a {hi:.1f} mm)")


for nombre in PRODUCTOS:
    mapa(nombre)                    # valores del producto (sin referencia común): los del artículo
    mapa(nombre, relativo=True)     # extra: restada la mediana de la zona estable (misma referencia en ambos)

# Acercamiento al área epicentral: mismos elementos y misma escala de color que el mapa completo
VENTANA_ZOOM = (-72.0, -71.5, -16.0, -15.5)   # lon_min, lon_max, lat_min, lat_max
EXTENT_COMPLETO, DEM_COMPLETO = EXTENT, DEM_RGB
EXTENT = VENTANA_ZOOM
DEM_RGB = cargar_dem()
for nombre in PRODUCTOS:
    mapa(nombre, sufijo="_zoom")    # archivos *_zoom.png / *_zoom.pdf
EXTENT, DEM_RGB = EXTENT_COMPLETO, DEM_COMPLETO

# %%
# Histogramas (escena completa), para ver la distribución de cada geometría
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
for ax, nombre in zip(axs, PRODUCTOS):
    v = datos[nombre]["los"][np.isfinite(datos[nombre]["los"])]
    lo, hi = np.percentile(v, [0.5, 99.5])
    ax.hist(v, bins=200, range=(lo, hi), color="0.4")
    ax.axvline(np.median(v), color="r", lw=1.2, label=f"mediana = {np.median(v):.1f} mm")
    ax.set_title(nombre); ax.set_xlabel("LOS (mm)"); ax.set_ylabel("Píxeles"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(SALIDA / "histogramas_los_sin_gacos.png", dpi=200)
plt.close(fig)
