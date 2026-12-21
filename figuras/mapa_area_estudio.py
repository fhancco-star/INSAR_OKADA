# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Mapa del área de estudio: sismo de Maca (2 de junio de 2023)
#
# Genera la Figura 1 del artículo (mapa de ubicación) con:
# - relieve sombreado (si se indica un DEM) o fondo liso,
# - poblados en su orden correcto de oeste a este: Maca, Achoma, Yanque, Chivay,
# - volcanes Hualca Hualca, Sabancaya y Ampato (al sur del valle),
# - epicentros del IGP y del USGS,
# - traza de la falla Colihuire–Huatajcucho (AR-43-d) y de las demás fallas del Mapa Neotectónico de INGEMMET a menos de 7.5 km del epicentro IGP,
# - mecanismo focal del USGS, contornos de las escenas Sentinel-1, escala, norte y barra de color de la elevación.
# Coordenadas geográficas WGS84 (EPSG:4326).
#
# **Antes de usarlo:** las coordenadas de poblados, volcanes y del epicentro USGS son aproximadas.
# Verifíquelas (ComCat del USGS, INGEMMET, Google Earth) y edite la celda de datos.
# La traza de la falla es esquemática hasta que se cargue la digitalizada de Benavente et al. (2017).
#
# Dependencias: `numpy`, `matplotlib`. Opcionales: `rasterio` (DEM), `geopandas` (traza), `obspy` (mecanismo focal).

# %%
from pathlib import Path

# ----------------------- CONFIGURACIÓN -----------------------
# Rutas relativas a la carpeta de este script (o a la carpeta de trabajo, si se ejecuta como notebook).
try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()
DATOS = BASE / "datos"      # GeoJSON de fallas y límites de países
DEM_DIR = BASE / "dem"      # GeoTIFF del DEM (no incluido en el repositorio; ver README)
SALIDA = BASE / "salida"    # aquí se guardan el PNG y el PDF
NOMBRE = "mapa_area_estudio"          # nombre base de los archivos de salida
DPI = 300

# Extensión del mapa: (lon_min, lon_max, lat_min, lat_max)
EXTENT = (-72.05, -71.35, -16.00, -15.45)

# DEM opcional (GeoTIFF en EPSG:4326, p. ej. Copernicus 30 m). None = fondo liso.
DEM_PATH = DEM_DIR / "dem_copernicus_glo30_colca.tif"   # Copernicus GLO-30 (30 m); None = fondo liso

# Traza digitalizada (GeoJSON en EPSG:4326) del Mapa Neotectónico de Arequipa (INGEMMET, 2015).
TRAZA_PATH = DATOS / "falla_AR43d_colihuire_huatajcucho.geojson"   # AR-43-d, INGEMMET (2015); None = traza esquemática

# Otras fallas del mismo mapa a < 7.5 km del epicentro IGP (GeoJSON propio, digitalizado del PDF).
# Límites de países (Natural Earth 1:50m, dominio público) para el mapa de ubicación de Perú.
PAISES_PATH = DATOS / "naturalearth" / "ne_50m_admin_0_countries.geojson"   # None = sin inset
COLOR_FALLA = {"AR-43-h": "#7b2cbf", "AR-43-g": "darkorange"}   # el resto ("sin código") en naranja discontinuo
FALLAS_CERCANAS_PATH = DATOS / "fallas_cercanas_epicentro.geojson"   # None = no dibujar

# Contornos de las escenas Sentinel-1 (opcional), 4 vértices (lon, lat) por escena.
ESCENAS = {
    # "Descendente": [(-72.6,-15.2), (-70.9,-15.2), (-70.9,-16.8), (-72.6,-16.8)],
    # "Ascendente":  [(...), (...), (...), (...)],
}
# -------------------------------------------------------------
SALIDA.mkdir(parents=True, exist_ok=True)

# %%
# ----------------------- DATOS (editar/verificar) -----------------------
# Poblados (nombre, lon, lat) - coordenadas aproximadas
POBLADOS = [
    ("Maca",     -71.770, -15.640),
    ("Achoma",   -71.695, -15.650),
    ("Yanque",   -71.657, -15.660),
    ("Chivay",   -71.600, -15.640),
    ("Cabanaconde", -71.977, -15.619),
]

# Volcanes (nombre, lon, lat) - al sur del valle
VOLCANES = [
    ("Hualca Hualca", -71.872, -15.725),
    ("Sabancaya",     -71.857, -15.787),
    ("Ampato",        -71.878, -15.828),
]

# Epicentros
EPI_IGP  = (-71.75, -15.80)     # Tavera (2023), Tabla 1 (evento M5.2): -15.80, -71.75, 11 km
EPI_USGS = (-71.5943, -15.6647)   # origen USGS (ComCat, us7000k5zj): 3 km al SSE de Chivay, prof. 10 km, Mww 5.4
CENTROIDE_USGS = (-71.7242, -15.7752)   # centroide del tensor de momento (ComCat, derived-*): prof. 17.5 km
POS_MECANISMO = (-71.600, -15.855)      # dónde se dibuja el mecanismo focal (se une al centroide con una línea)

# Mecanismo focal USGS (rumbo, buzamiento, rake): planos nodales (ComCat: 255.79/41.78/-106.81 y 97.84/50.37/-75.51)
USGS_PLANOS = [(256, 42, -107), (98, 50, -76)]
USGS_MECANISMO = USGS_PLANOS[0]

# Falla Colihuire-Huatajcucho (AR-43-d). Traza: ver TRAZA_PATH. Solo se usan estos valores si TRAZA_PATH = None (traza esquemática).
FALLA_RUMBO = 165.0
FALLA_LONG_KM = 27.0
FALLA_CENTRO = EPI_IGP          # la traza esquemática se centra aquí hasta cargar la digitalizada
# No se dibujan marcas de bloque hundido: el mapa de INGEMMET da como normal solo el tramo occidental de la AR-43-d
# (el oriental, el más cercano al epicentro, es sinestral) y la dirección de buzamiento no está verificada.

# Relieve: paleta de elevación sin los azules de "terrain" (que parecen agua) y barra de color con la elevación.
RELIEVE_TRAMO = (0.25, 1.0)     # tramo de plt.cm.terrain que se usa (verdes, amarillos, marrones y blanco)

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

KM_LAT = 110.54
def km_lon(lat): return 111.32*np.cos(np.radians(lat))

def desplazar(lon, lat, azimut_deg, dist_km):
    """Punto a dist_km en la dirección azimut (grados desde el norte, horario)."""
    az = np.radians(azimut_deg)
    return lon + dist_km*np.sin(az)/km_lon(lat), lat + dist_km*np.cos(az)/KM_LAT

def traza_esquematica():
    lon0, lat0 = FALLA_CENTRO
    mitad = FALLA_LONG_KM/2
    p1 = desplazar(lon0, lat0, FALLA_RUMBO, mitad)
    p2 = desplazar(lon0, lat0, FALLA_RUMBO+180, mitad)
    return np.array([p2, p1])

def cargar_traza():
    if TRAZA_PATH:
        import json
        with open(TRAZA_PATH, encoding='utf-8') as f:
            gj = json.load(f)
        return [np.array(ft['geometry']['coordinates']) for ft in gj['features']]
    return [traza_esquematica()]

def cargar_fallas_cercanas():
    if not FALLAS_CERCANAS_PATH:
        return []
    import json
    with open(FALLAS_CERCANAS_PATH, encoding='utf-8') as f:
        gj = json.load(f)
    return [(ft['properties'], np.array(ft['geometry']['coordinates'])) for ft in gj['features']]

def anillos(geom):
    """Lista de anillos exteriores (arrays lon-lat) de un Polygon/MultiPolygon GeoJSON."""
    polis = [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']
    return [np.array(p[0]) for p in polis]

def cargar_paises():
    import json
    with open(PAISES_PATH, encoding='utf-8') as f:
        gj = json.load(f)
    return [(ft['properties']['ADMIN'], anillos(ft['geometry'])) for ft in gj['features']]

def cargar_dem():
    if not DEM_PATH:
        return None
    if not Path(DEM_PATH).exists():
        print("AVISO: no se encontró el DEM en", DEM_PATH,
              "\n  El mapa se dibujará con fondo liso, sin relieve sombreado."
              "\n  Para el relieve, descargue las teselas Copernicus GLO-30 S16_00_W072_00 y S16_00_W073_00,"
              "\n  únalas en un mosaico (GeoTIFF, EPSG:4326) y guárdelo con ese nombre en la carpeta 'dem'.")
        return None
    import rasterio
    from rasterio.windows import from_bounds, bounds as wbounds
    with rasterio.open(DEM_PATH) as src:
        win = from_bounds(EXTENT[0], EXTENT[2], EXTENT[1], EXTENT[3], src.transform)
        z = src.read(1, window=win, masked=True).astype(float)
        l, b, r, t = wbounds(win, src.transform)
    z = z.filled(np.nan)
    z[z <= 0] = np.nan                      # vacíos del DEM
    vacio = np.isnan(z)
    z = np.where(vacio, np.nanmin(z), z)
    return z, vacio, (l, r, b, t)


# %%
fig, ax = plt.subplots(figsize=(9.2, 7.2))   # más ancho que antes para la barra de color de la elevación
lat_medio = 0.5*(EXTENT[2]+EXTENT[3])

# --- fondo ---
dem = cargar_dem()
if dem is not None:
    z, vacio, (l, r, b, t) = dem
    dx = (r-l)/z.shape[1]*km_lon(lat_medio)*1000
    dy = (t-b)/z.shape[0]*KM_LAT*1000
    ls = LightSource(azdeg=315, altdeg=40)
    cmap_relieve = LinearSegmentedColormap.from_list("relieve", plt.cm.terrain(np.linspace(*RELIEVE_TRAMO, 256)))
    zmin, zmax = float(np.min(z[~vacio])), float(np.max(z[~vacio]))
    rgb = ls.shade(z, cmap=cmap_relieve, blend_mode="overlay", vert_exag=2, dx=dx, dy=dy, vmin=zmin, vmax=zmax)
    rgb[vacio, :3] = (0.93, 0.94, 0.93)
    ax.imshow(rgb, extent=(l, r, b, t), origin="upper", zorder=0)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(zmin, zmax), cmap=cmap_relieve), ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Elevación (m s. n. m.)")
else:
    ax.set_facecolor("#eef1ee")

# --- escenas Sentinel-1 ---
colores_escena = {"Descendente": "tab:blue", "Ascendente": "tab:red"}
for nombre, vert in ESCENAS.items():
    ax.add_patch(Polygon(vert, closed=True, fill=False, lw=1.4, ls="--",
                         ec=colores_escena.get(nombre, "k"), zorder=2))

# --- falla ---
for traza in cargar_traza():
    ax.plot(traza[:, 0], traza[:, 1], color="firebrick", lw=2.2, zorder=4)

# --- etiqueta AR-43-d (tramo oriental, el más cercano al epicentro) ---
_t = cargar_traza()[-1]
ax.annotate("AR-43-d", (_t[2, 0], _t[2, 1]), xytext=(-8, 9), textcoords="offset points", ha="center",
            fontsize=7, color="firebrick", fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

# --- otras fallas cercanas (INGEMMET) ---
for prop, tr in cargar_fallas_cercanas():
    ax.plot(tr[:, 0], tr[:, 1], color=COLOR_FALLA.get(prop["codigo"], "darkorange"), lw=1.8, zorder=3,
            ls="-" if prop["codigo"] != "sin código" else (0, (4, 2)))
    if prop["codigo"] != "sin código":
        k = int((0.85 if tr[-1, 0] > tr[0, 0] else 0.15)*(len(tr)-1)) if prop["codigo"] == "AR-43-h" else len(tr)//2   # AR-43-h: extremo SE, lejos del epicentro
        m = tr[k]
        ax.annotate(prop["codigo"], (m[0], m[1]), xytext=(14, -9) if prop["codigo"] == "AR-43-h" else (0, 5),
                    textcoords="offset points",
                    ha="center", fontsize=7, color=COLOR_FALLA.get(prop["codigo"], "saddlebrown"), fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

# --- volcanes ---
for nombre, lon, lat in VOLCANES:
    ax.plot(lon, lat, marker="^", ms=9, mfc="saddlebrown", mec="k", ls="", zorder=5)
    izq = nombre == "Sabancaya"   # etiqueta a la izquierda del triángulo
    ax.annotate(nombre, (lon, lat), xytext=(-9, -3) if izq else (6, -10), textcoords="offset points",
                ha="right" if izq else "left", fontsize=8, style="italic", zorder=6)

# --- poblados ---
for nombre, lon, lat in POBLADOS:
    ax.plot(lon, lat, marker="s", ms=5, mfc="w", mec="k", ls="", zorder=5)
    ax.annotate(nombre, (lon, lat), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=8, fontweight="bold", zorder=6)

# --- epicentros ---
ax.plot(*EPI_IGP, marker="*", ms=17, mfc="gold", mec="k", ls="", zorder=7)
ax.plot(*EPI_USGS, marker="*", ms=14, mfc="deepskyblue", mec="k", ls="", zorder=7)

# --- centroide USGS y mecanismo focal (dibujado aparte y unido al centroide por una línea) ---
ax.plot([CENTROIDE_USGS[0], POS_MECANISMO[0]], [CENTROIDE_USGS[1], POS_MECANISMO[1]],
        color="k", lw=0.8, ls=(0, (2, 2)), zorder=7)
ax.plot(*CENTROIDE_USGS, marker="D", ms=6, mfc="deepskyblue", mec="k", ls="", zorder=8)
try:
    from obspy.imaging.beachball import beach
    bx, by = POS_MECANISMO
    bb = beach(USGS_MECANISMO, xy=(bx, by), width=0.045, linewidth=0.8,
               facecolor="k", edgecolor="k", zorder=8)
    ax.add_collection(bb)
    ax.annotate("Mecanismo USGS\n(centroide, 17.5 km)", (bx, by), xytext=(0, -24), textcoords="offset points",
                zorder=9, ha="center", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
except ImportError:
    print("obspy no está instalado: se omite el mecanismo focal (pip install obspy).")

# --- escala gráfica (10 km, dos divisiones de 5 km) y norte ---
x0, y0 = EXTENT[1]-0.35, EXTENT[2]+0.04   # abajo, a la izquierda del recuadro de Perú
dx5 = 5/km_lon(y0); dy = 0.007
for k, c in enumerate(("k", "w")):
    ax.add_patch(Rectangle((x0+k*dx5, y0), dx5, dy, fc=c, ec="k", lw=0.8, zorder=8))
for k, t in enumerate(("0", "5", "10 km")):
    ax.text(x0+k*dx5, y0+dy+0.006, t, ha="center", fontsize=7.5, zorder=8)
ax.annotate("N", xy=(EXTENT[1]-0.05, EXTENT[3]-0.06), xytext=(EXTENT[1]-0.05, EXTENT[3]-0.125),
            ha="center", fontsize=9, fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2), zorder=8)

# --- mapa de ubicación de Perú (inset, abajo a la derecha) ---
if PAISES_PATH:
    axi = ax.inset_axes([0.775, 0.025, 0.205, 0.33], zorder=9)
    LIM = (-82.0, -68.0, -18.8, 0.5)
    for nombre, rings in cargar_paises():
        for r_ in rings:
            axi.fill(r_[:, 0], r_[:, 1], fc="#d9d9d9" if nombre != "Peru" else "white", ec="0.35", lw=0.4)
    axi.add_patch(Rectangle((EXTENT[0], EXTENT[2]), EXTENT[1]-EXTENT[0], EXTENT[3]-EXTENT[2],
                            fc="none", ec="red", lw=1.2))
    axi.text(-75.5, -7.5, "PERÚ", ha="center", fontsize=7, fontweight="bold")
    axi.set_xlim(LIM[0], LIM[1]); axi.set_ylim(LIM[2], LIM[3])
    axi.set_aspect(1/np.cos(np.radians(9)))
    axi.set_xticks([]); axi.set_yticks([]); axi.set_facecolor("#cfe3f0")
    for sp_ in axi.spines.values(): sp_.set_linewidth(1.0)

# --- leyenda ---
h = [Line2D([], [], marker="*", ms=13, mfc="gold", mec="k", ls="", label="Epicentro IGP"),
     Line2D([], [], marker="*", ms=11, mfc="deepskyblue", mec="k", ls="", label="Epicentro USGS"),
     Line2D([], [], marker="D", ms=6, mfc="deepskyblue", mec="k", ls="", label="Centroide USGS"),
     Line2D([], [], color="firebrick", lw=2.2,
            label="Falla Colihuire–Huatajcucho (AR-43-d)" + ("" if TRAZA_PATH else " (esquemática)")),
     Line2D([], [], color=COLOR_FALLA["AR-43-h"], lw=1.8, label="AR-43-h Hualca Hualca–Jatun Rumi"),
     Line2D([], [], color=COLOR_FALLA["AR-43-g"], lw=1.8, label="AR-43-g Pungo–Hornillo"),
     Line2D([], [], color="darkorange", lw=1.8, ls=(0, (4, 2)), label="Traza sin código en el mapa INGEMMET"),
     Line2D([], [], marker="^", ms=8, mfc="saddlebrown", mec="k", ls="", label="Volcán"),
     Line2D([], [], marker="s", ms=5, mfc="w", mec="k", ls="", label="Poblado")]
for nombre in ESCENAS:
    h.append(Line2D([], [], color=colores_escena.get(nombre, "k"), lw=1.4, ls="--",
                    label=f"Escena {nombre.lower()}"))
ax.legend(handles=h, loc="lower left", fontsize=8, framealpha=0.92)

# --- ejes ---
ax.set_xlim(EXTENT[0], EXTENT[1]); ax.set_ylim(EXTENT[2], EXTENT[3])
ax.set_aspect(1/np.cos(np.radians(lat_medio)))
ax.set_xlabel("Longitud (°)"); ax.set_ylabel("Latitud (°)")
ax.grid(True, ls=":", lw=0.5, alpha=0.6)
plt.tight_layout()

# %%
for ext in ("png", "pdf"):
    destino = SALIDA / f"{NOMBRE}.{ext}"
    fig.savefig(destino, dpi=DPI, bbox_inches="tight")
    print("Guardado:", destino)
plt.show()
