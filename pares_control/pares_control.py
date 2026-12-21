# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Pares de control sin sismo frente a pares cosísmicos (LOS sin GACOS)
# Control: desc. 30-abr→24-may-2023 y asc. 24-abr→18-may-2023 (24 días, antes del sismo del 2-jun-2023).
# Mismo criterio que el artículo: zona estable (>15 km del epicentro IGP, coherencia >0.6), bloques de 16x16 px y gaussiana
# de 2 bloques para los mínimos, a ≤12 km del epicentro y a >5 km de los volcanes.
# Salidas (en la subcarpeta salida/): `control_estadisticas.csv`, `bloques_control.npz` y `los_control_vs_cosismico.png/pdf`.
# Después se ejecuta prueba_nula.py, que lee `bloques_control.npz`.
# OJO: la esclava de cada control es la maestra de su cosísmico, así que la atmósfera de esa fecha entra en ambos con signo opuesto.

# %%
from pathlib import Path
import json, math, os
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from scipy.ndimage import gaussian_filter, binary_erosion, binary_fill_holes, label, uniform_filter
from scipy.interpolate import griddata

try:
    BASE = Path(__file__).resolve().parent
except NameError:                        # se ejecuta como notebook
    BASE = Path.cwd()
SALIDA = BASE / "salida"                 # se crea sola
SALIDA.mkdir(exist_ok=True)
# Datos pequeños compartidos (GeoJSON de la falla) y DEM, en la carpeta figuras/ del repositorio
AREA = BASE.parent / "figuras" / "datos"
DEM_PATH = BASE.parent / "figuras" / "dem" / "dem_copernicus_glo30_colca.tif"   # solo si falta elevation.img
# Productos InSAR (SNAP): NO están en el repositorio. Carpeta que contiene las cuatro carpetas A_BD_* (ver README).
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


DC, AC = DATOS_INSAR / "A_BD_DESC_CORR_GACOSS", DATOS_INSAR / "A_BD_ASC_CORR_GACOS"          # cosísmicos (subset sin GACOS)
DK, AK = DATOS_INSAR / "A_BD_DESC_PAR_CONTROL", DATOS_INSAR / "A_BD_ASC_PAR_CONTROL"         # control (sin GACOS)
SUF = "_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt"
PROD = {
 ("Descendente", "cosísmico"): dict(los=DC / "subset_4_of_collocatet_fase_con_gacos_desc_dsp_TC.data" / "displacement_VV.img",
    tc=DC / f"S1A_IW_SLC__1SDV_20230524T101558{SUF}_TC.data", coh="coh_IW3_VV_24May2023_17Jun2023.img"),
 ("Descendente", "control"): dict(los=DK / f"S1A_IW_SLC__1SDV_20230430T101557{SUF}_Unw_dsp_TC.data" / "displacement_VV.img",
    tc=DK / f"S1A_IW_SLC__1SDV_20230430T101557{SUF}_TC.data", coh="coh_IW3_VV_30Apr2023_24May2023.img"),
 ("Ascendente", "cosísmico"): dict(los=AC / "subset_1_of_collocatet_fase_con_gacos_asc_dsp_TC.data" / "displacement_VV.img",
    tc=AC / f"S1A_IW_SLC__1SDV_20230518T231700{SUF}_TC.data", coh="coh_IW2_VV_18May2023_11Jun2023.img"),
 ("Ascendente", "control"): dict(los=AK / f"S1A_IW_SLC__1SDV_20230424T231659{SUF}_Unw_dsp_TC.data" / "displacement_VV.img",
    tc=AK / f"S1A_IW_SLC__1SDV_20230424T231659{SUF}_TC.data", coh="coh_IW2_VV_24Apr2023_18May2023.img"),
}
verificar_datos([r for d in PROD.values() for r in (d["los"], d["tc"] / d["coh"])])
EPI = (-71.75, -15.80)
VOLC = [(-71.872, -15.725), (-71.857, -15.787), (-71.878, -15.828)]
B = 16

def a_malla(ruta, ref):
    with rasterio.open(ruta) as s:
        if s.transform == ref["t"] and s.shape == ref["sh"]:
            a = s.read(1).astype("float64")
        else:
            a = np.full(ref["sh"], np.nan)
            reproject(rasterio.band(s, 1), a, dst_transform=ref["t"], dst_crs=ref["crs"], resampling=Resampling.bilinear,
                      src_nodata=s.nodata, dst_nodata=np.nan)
    a[~np.isfinite(a)] = np.nan
    return a

def bloques(a, minimo=0.5):
    h, w = a.shape; hh, ww = h // B * B, w // B * B
    q = a[:hh, :ww].reshape(hh // B, B, ww // B, B)
    n = np.isfinite(q).sum((1, 3)); s = np.nansum(q, (1, 3))
    return np.where(n >= minimo * B * B, s / np.maximum(n, 1), np.nan)

def suavizar(m, s=2):
    f = np.isfinite(m).astype(float)
    g = gaussian_filter(f, s)
    return np.where(g >= 0.5, gaussian_filter(np.where(f > 0, m, 0.0), s) / np.maximum(g, 1e-6), np.nan)

def plano(x, y, v):
    A = np.c_[x, y, np.ones_like(x)]
    return np.linalg.lstsq(A, v, rcond=None)[0]

# %%
R, PLANO, filas = {}, {}, []
for (geo, tipo), d in PROD.items():
    with rasterio.open(d["los"]) as s:
        los = s.read(1).astype("float64"); ref = dict(t=s.transform, sh=s.shape, crs=s.crs)
    los[~np.isfinite(los) | (los == 0)] = np.nan; los *= 1000
    coh = a_malla(d["tc"] / d["coh"], ref)
    elev = d["tc"] / "elevation.img"
    if not elev.exists():
        elev = DEM_PATH; verificar_datos([elev])
    z = a_malla(elev, ref)
    t = ref["t"]; h, w = ref["sh"]
    lon, lat = np.meshgrid(t.c + t.a * (np.arange(w) + .5), t.f + t.e * (np.arange(h) + .5))
    E = (lon - EPI[0]) * 111.32 * math.cos(math.radians(EPI[1])); N = (lat - EPI[1]) * 110.54; r = np.hypot(E, N)
    val = np.isfinite(los); est = val & (coh > .6) & (r > 15)
    med = np.median(los[est])
    p = plano(E[est], N[est], los[est]); sinr = los - (p[0] * E + p[1] * N + p[2])
    ez = est & np.isfinite(z)
    pend = np.polyfit(z[ez] / 1000, sinr[ez], 1)[0]
    e5 = val & (r <= 5)
    b = dict(E=bloques(E), N=bloques(N), coh=bloques(coh), los=bloques(los - med), sinr=bloques(sinr), lon=bloques(lon), lat=bloques(lat))
    b["dv"] = np.min([np.hypot((b["lon"] - a) * 111.32 * math.cos(math.radians(c)), (b["lat"] - c) * 110.54) for a, c in VOLC], axis=0)
    b["sm"], b["smr"] = suavizar(b["los"]), suavizar(b["sinr"])
    R[geo, tipo] = b; PLANO[geo, tipo] = p
    rb = np.hypot(b["E"], b["N"]); ok = (rb <= 12) & (b["dv"] > 5)
    f = dict(geometria=geo, par=tipo, n_est=int(est.sum()), coh_med=float(np.nanmedian(coh[val])), coh_epi5=float(np.nanmedian(coh[e5])),
             pct_coh06=100 * float((coh[val] > .6).mean()), med_est=med, sig=float(los[est].std(ddof=1)), sig_rampa=float(sinr[est].std(ddof=1)),
             pend=pend, med_epi5=float(np.median(los[e5]) - med), med_epi5_rampa=float(np.median(sinr[e5])))
    for k, c in (("min", "sm"), ("min_rampa", "smr")):
        q = np.where(ok, b[c], np.nan); i = np.unravel_index(np.nanargmin(q), q.shape)
        f[k] = q[i]; f[k + "_E"] = b["E"][i]; f[k + "_N"] = b["N"][i]; f[k + "_max"] = np.nanmax(q)
    filas.append(f); print("leído", geo, tipo, flush=True)
T = pd.DataFrame(filas); T.to_csv(SALIDA / "control_estadisticas.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
print(T.set_index(["geometria", "par"]).round(2).T.to_string())

# La prueba nula (contraste local) está en prueba_nula.py, que lee bloques_control.npz.

# %%  Correlación espacial control-cosísmico (comparten una fecha: atmósfera común -> correlación negativa esperada) y suma de ambos
for geo in ("Descendente", "Ascendente"):
    c, k = R[geo, "cosísmico"], R[geo, "control"]
    ok = np.isfinite(k["smr"]); K = griddata((k["E"][ok], k["N"][ok]), k["smr"][ok], (c["E"], c["N"]), method="nearest")
    m = np.isfinite(c["smr"]) & (c["coh"] > .6) & (np.hypot(c["E"], c["N"]) > 15)
    m12 = np.isfinite(c["smr"]) & (np.hypot(c["E"], c["N"]) < 12) & (c["dv"] > 5)
    print(geo, "r zona estable = %.2f | r a <12 km = %.2f" % (np.corrcoef(c["smr"][m], K[m])[0, 1], np.corrcoef(c["smr"][m12], K[m12])[0, 1]))
np.savez_compressed(SALIDA / "bloques_control.npz", **{f"{g[0]}_{t[:4]}_{n}": v for (g, t), b in R.items() for n, v in b.items()})

# %%  Figura: 2x2, misma escala, tras restar el plano ajustado a la zona estable de cada par
import matplotlib.pyplot as plt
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


fig, ax = plt.subplots(2, 2, figsize=(9.2, 8.6), sharex=True, sharey=True)
fechas = {("Ascendente", "cosísmico"): "18 de mayo–11 de junio de 2023", ("Ascendente", "control"): "24 de abril–18 de mayo de 2023",
          ("Descendente", "cosísmico"): "24 de mayo–17 de junio de 2023", ("Descendente", "control"): "30 de abril–24 de mayo de 2023"}
traza = [np.array(q["geometry"]["coordinates"]) for q in json.load(open(AREA / "falla_AR43d_colihuire_huatajcucho.geojson", encoding="utf-8"))["features"]]
for i, geo in enumerate(("Ascendente", "Descendente")):
    for j, tipo in enumerate(("cosísmico", "control")):
        a = ax[i, j]; d = PROD[geo, tipo]
        with rasterio.open(d["los"]) as s:
            v = s.read(1, out_shape=(s.height // 3, s.width // 3), resampling=Resampling.nearest).astype(float); bb = s.bounds
        v[(v == 0) | ~np.isfinite(v)] = np.nan
        p = PLANO[geo, tipo]
        x = (np.linspace(bb.left, bb.right, v.shape[1]) - EPI[0]) * 111.32 * math.cos(math.radians(EPI[1]))
        y = (np.linspace(bb.top, bb.bottom, v.shape[0])[:, None] - EPI[1]) * 110.54
        # solo para el dibujo (no cambia ningún estadístico): quita los rellenos constantes de SNAP fuera de la franja
        # (desviación local < 0.01 mm; coherencia <= 0.07), recorta el borde exterior (7 px diezmados ~ 21 px originales)
        # y deja la mayor región conexa
        f = np.isfinite(v); v0 = np.where(f, v, 0.0)
        f &= ~(uniform_filter(v0 ** 2, 3) - uniform_filter(v0, 3) ** 2 < 1e-10)
        m = binary_erosion(binary_fill_holes(f), iterations=7) & f; etq, n_etq = label(m)
        if n_etq > 1: m = etq == (np.argmax(np.bincount(etq.ravel())[1:]) + 1)
        v = v * 1000 - (p[0] * x + p[1] * y + p[2])
        v = np.where(m, v, np.nan)
        im = a.imshow(v, extent=(bb.left, bb.right, bb.bottom, bb.top), cmap="RdBu", vmin=-25, vmax=25, interpolation="nearest")
        for q in traza: a.plot(q[:, 0], q[:, 1], color="k", lw=1.5)
        a.plot(*EPI, marker="*", ms=14, mfc="gold", mec="k", ls="")
        for q in VOLC: a.plot(*q, marker="^", ms=7, mfc="saddlebrown", mec="k", ls="")
        a.set_xlim(-72.0, -71.5); a.set_ylim(-16.0, -15.5); a.set_facecolor("0.85"); a.set_aspect(1 / math.cos(math.radians(15.75)))
        a.set_title(f"({'abcd'[2*i+j]}) {geo}, {tipo}\n{fechas[geo, tipo]}", fontsize=9.5)
        # dirección de vuelo y de observación (LOS), en la zona sin datos de cada geometría
        simbolo_los(a, [RUMBO[geo]], loc="lower right" if geo == "Ascendente" else "upper left", L=26, fs=7.5)
        a.grid(True, ls=":", lw=.5, alpha=.6); a.set_xticks([-72, -71.9, -71.8, -71.7, -71.6, -71.5])
for a in ax[1]: a.set_xlabel("Longitud (°)")
for a in ax[:, 0]: a.set_ylabel("Latitud (°)")
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
from matplotlib.patches import FancyArrow
for a in ax.flat:   # flecha del norte y barra de escala en cada panel (ejes en longitud/latitud: el norte es hacia arriba)
    da = DrawingArea(10, 14.4, 0, 0)
    da.add_artist(FancyArrow(5, 0, 0, 14.4, width=1.2, head_width=6, head_length=6, length_includes_head=True, color="k"))
    a.add_artist(AnchoredOffsetbox(loc="upper right", pad=0.3, borderpad=0.5, frameon=True, child=VPacker(
        children=[TextArea("N", textprops=dict(fontsize=8, fontweight="bold")), da], align="center", pad=0, sep=1)))
    a.add_artist(AnchoredSizeBar(a.transData, 10 / (111.32 * math.cos(math.radians(15.75))), "10 km", "lower left", pad=0.35,
                                 borderpad=0.5, sep=3, size_vertical=0.004, frameon=True, fontproperties={"size": 8}))
fig.colorbar(im, ax=ax, fraction=.035, pad=.02, extend="both", label="Desplazamiento LOS relativo a la zona estable, sin rampa (mm)")
fig.savefig(SALIDA / "los_control_vs_cosismico.png", dpi=250, bbox_inches="tight"); fig.savefig(SALIDA / "los_control_vs_cosismico.pdf", dpi=250, bbox_inches="tight")
print("listo")