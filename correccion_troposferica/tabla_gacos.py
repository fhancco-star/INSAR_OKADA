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
# # Efecto de la corrección GACOS en una zona estable (Tabla 7 del manuscrito)
#
# Calcula, para cada par interferométrico, la **desviación estándar de la señal LOS en una zona estable**
# (lejos del epicentro y de alta coherencia) **antes y después de la corrección GACOS**, y la
# **pendiente fase–elevación** (Doin et al., 2009) en la misma zona. Con eso rellena la Tabla 7 del artículo:
#
# | Producto | σ zona estable sin GACOS (mm) | σ zona estable con GACOS (mm) | Pendiente fase–elevación (mm/km) |
# |---|---|---|---|
# | Par descendente cosísmico | | | |
# | Par ascendente cosísmico | | | |
# | Pares de control (media) | | | |
#
# ## Qué necesita (por par)
# 1. **LOS sin GACOS**: raster del desplazamiento LOS **antes** de aplicar GACOS (GeoTIFF o `.img` de SNAP/ENVI, en metros).
# 2. **LOS con GACOS**: el mismo producto **después** de aplicar GACOS.
# 3. **Coherencia** del par.
# 4. **Elevación** en la misma malla (la banda `elevation` que SNAP escribe en la corrección de terreno);
#    opcionalmente `DEM` como respaldo, en cualquier malla.
#
# Las rutas se escriben en la celda de configuración. Si las mallas difieren, el cuaderno remuestrea coherencia,
# elevación y LOS con GACOS a la malla del LOS sin GACOS. Los productos con todas las rutas vacías se omiten.
# `COMPARACION` permite analizar variantes extra de la corrección (solo van al archivo de detalle).
#
# ## Definiciones usadas (las del manuscrito, Secciones 3.2 y 3.3)
# - **Zona estable**: píxeles a más de `RADIO_EXCLUSION_KM` del epicentro y con coherencia mayor que `COH_MIN`.
#   Es la **misma máscara** para los valores sin y con GACOS, para que sean comparables.
# - **σ**: desviación estándar muestral (ddof = 1) de la señal LOS en la zona estable, en mm. Se resta la mediana
#   de la zona (referencia común); no cambia σ, pero se informa.
# - **Pendiente fase–elevación**: regresión lineal de la señal LOS contra la elevación en la zona estable, en mm/km.
#   Se calcula antes y después; la tabla usa la de `PENDIENTE_EN_TABLA`.
#
# ## Salidas (en la subcarpeta salida/)
# `tabla_gacos.csv`, `tabla_gacos_detalle.csv`, `tabla_gacos_filas.tex` (filas para pegar en la tabla de LaTeX) y
# `gacos_fase_elevacion.png`.
#
# > No hay valores por defecto: si una ruta queda vacía el cuaderno lo avisa y no calcula nada.

# %%
from pathlib import Path
import math
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling, transform as warp_transform
import matplotlib.pyplot as plt

import os
try:
    BASE = Path(__file__).resolve().parent
except NameError:                        # se ejecuta como notebook
    BASE = Path.cwd()
CARPETA_SALIDA = BASE / "salida"         # se crea sola
CARPETA_SALIDA.mkdir(exist_ok=True)
# Productos InSAR de SNAP/GACOS: NO están en el repositorio. Carpeta que contiene A_BD_DESC_CORR_GACOSS y A_BD_ASC_CORR_GACOS.
# Se puede fijar con la variable de entorno INSAR_DATOS (p. ej. INSAR_DATOS=D:\).
DATOS_INSAR = Path(os.environ.get("INSAR_DATOS", BASE.parent / "datos_insar"))

# %%
# ================== CONFIGURACIÓN ==================
# Epicentro (lon, lat): Tabla 1 del informe del IGP (la usada en la Fig. 1 del artículo)
EPICENTRO = (-71.75, -15.80)

RADIO_EXCLUSION_KM = 15.0   # zona estable: más lejos que esto del epicentro (Sección 3.2)
COH_MIN = 0.6               # zona estable: coherencia mayor que este valor (Sección 3.2)

# Unidades de los LOS: factor para pasar a mm.
#   metros (SNAP: displacement_VV) -> 1000.0 ; milímetros -> 1.0
FACTOR_A_MM = 1000.0

# Valores que se tratan como "sin dato" además del nodata del archivo (SNAP escribe 0.0 fuera de la escena)
NODATA_EXTRA = [0.0]

MIN_PIXELES = 1000          # aviso si la zona estable tiene menos píxeles
PENDIENTE_EN_TABLA = "con"  # "sin" o "con": cuál pendiente fase-elevación va en la tabla

# Volcanes (lon, lat), los de la Fig. 1: se pueden excluir de la zona estable (señal volcánica, nieve, relieve extremo)
VOLCANES = {"Hualca Hualca": (-71.872, -15.725), "Sabancaya": (-71.857, -15.787), "Ampato": (-71.878, -15.828)}
RADIO_VOLCAN_KM = 10.0

# Escenarios de cálculo: rampa = se ajusta y resta un plano (a + b*x + c*y) a la señal de la zona estable
# (por separado sin y con GACOS) antes de calcular sigma y la pendiente; volcanes = se excluyen los píxeles
# a menos de RADIO_VOLCAN_KM de los volcanes.
ESCENARIOS = {
    "base":                 dict(rampa=False, volcanes=False),
    "rampa":                dict(rampa=True,  volcanes=False),
    "sin_volcanes":         dict(rampa=False, volcanes=True),
    "rampa_y_sin_volcanes": dict(rampa=True,  volcanes=True),
}
ESCENARIO_TABLA = "rampa"    # escenario que va a la tabla (los demás van solo al archivo de detalle)

DEM = r""                   # opcional: DEM de respaldo si un producto no trae su propia elevación

# Cada producto: LOS sin GACOS, LOS con GACOS, coherencia y (opcional) elevación en la misma malla.
# Un producto con todas las rutas vacías se omite (su fila de la tabla queda con [ ]).
# Solo se usan las carpetas CORR_GACOS (la del descendente lleva doble S). En cada una, el subset sin corrección
# es el desplazamiento "sin GACOS" (desc = subset_4, asc = subset_1) y los demás subsets son variantes con GACOS.
D_SIN = DATOS_INSAR / "A_BD_DESC_CORR_GACOSS"
D_CON = D_SIN
TC_SIN = D_SIN / "subset_4_of_collocatet_fase_con_gacos_desc_dsp_TC.data"
D_ASC = DATOS_INSAR / "A_BD_ASC_CORR_GACOS"
ASC_SUB = lambda n: D_ASC / f"subset_{n}_of_collocatet_fase_con_gacos_asc_dsp_TC.data"
TC_ASC = D_ASC / "S1A_IW_SLC__1SDV_20230518T231700_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data"
COH_DESC = D_SIN / "S1A_IW_SLC__1SDV_20230524T101558_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data" / "coh_IW3_VV_24May2023_17Jun2023.img"

# Filas de la Tabla 7 (cosísmicos). El nombre debe ser exactamente el de la fila.
COSISMICOS = {
    "Par descendente cosísmico": dict(
        sin_gacos=TC_SIN / "displacement_VV.img",
        con_gacos=D_CON / "subset_5_of_collocatet_fase_con_gacos_desc_dsp_TC.data" / "displacement_VV.img",   # subset_5 = signo correcto (pend. ~0)
        coherencia=COH_DESC,
        elevacion=TC_SIN / "elevation.img"),
    # Ascendente: con_gacos vacío a propósito (la corrección lo empeora; ver COMPARACION) -> columnas "con GACOS" en NaN
    "Par ascendente cosísmico": dict(
        sin_gacos=ASC_SUB(1) / "displacement_VV.img",
        con_gacos=r"",
        coherencia=TC_ASC / "coh_IW2_VV_18May2023_11Jun2023.img",
        elevacion=ASC_SUB(1) / "elevation.img"),
}

# Pares de control (puede dejarse vacío {}); se promedian en la fila "Pares de control (media)"
CONTROLES = {
    # "Control descendente": dict(sin_gacos=r"", con_gacos=r"", coherencia=r"", elevacion=r""),
}

# Variantes extra del descendente con GACOS: solo van al archivo de detalle (no a la tabla),
# para comparar versiones de la corrección.
COMPARACION = {
    "Desc. con GACOS (subset_3, signo invertido)": dict(
        sin_gacos=COSISMICOS["Par descendente cosísmico"]["sin_gacos"],
        con_gacos=D_CON / "subset_3_of_collocatet_fase_con_gacos_desc_dsp_TC.data" / "displacement_VV.img",
        coherencia=COH_DESC, elevacion=TC_SIN / "elevation.img"),
    "Asc. con GACOS (subset_0)": dict(
        sin_gacos=COSISMICOS["Par ascendente cosísmico"]["sin_gacos"],
        con_gacos=ASC_SUB(0) / "displacement_VV.img",
        coherencia=TC_ASC / "coh_IW2_VV_18May2023_11Jun2023.img", elevacion=ASC_SUB(1) / "elevation.img"),
    "Asc. con GACOS (subset_2, suma)": dict(
        sin_gacos=COSISMICOS["Par ascendente cosísmico"]["sin_gacos"],
        con_gacos=ASC_SUB(2) / "displacement_VV.img",
        coherencia=TC_ASC / "coh_IW2_VV_18May2023_11Jun2023.img", elevacion=ASC_SUB(1) / "elevation.img"),
}

# %%
CLAVES = ("sin_gacos", "con_gacos", "coherencia")


def esta_vacio(d):
    """Un producto sin ninguna ruta se omite."""
    return not any(d.get(k) for k in CLAVES + ("elevacion",))


def verificar_rutas():
    faltan, omitidos = [], []
    for grupo in (COSISMICOS, CONTROLES, COMPARACION):
        for nombre, d in grupo.items():
            if esta_vacio(d):
                omitidos.append(nombre)
                continue
            for clave in CLAVES:
                if clave == "con_gacos" and not d.get(clave):
                    continue          # opcional: solo se calcula la parte "sin GACOS"
                if not d.get(clave) or not Path(d[clave]).is_file():
                    faltan.append((f"{nombre} / {clave}", d.get(clave)))
            elev = d.get("elevacion") or DEM
            if not elev or not Path(elev).is_file():
                faltan.append((f"{nombre} / elevacion (o DEM)", elev))
    if faltan:
        msg = "\n".join(f"  - {a}: {b!r}" for a, b in faltan)
        raise FileNotFoundError("Faltan rutas o los archivos no existen (los productos InSAR no están en el repositorio; "
                            f"se buscaron dentro de {DATOS_INSAR}; fije INSAR_DATOS o vea el README):\n" + msg)
    if omitidos:
        print("Omitidos (sin rutas):", ", ".join(omitidos))
    print("Rutas correctas.")


def leer_raster(ruta):
    """Devuelve (array float64 con NaN en los sin dato, perfil de rasterio)."""
    with rasterio.open(ruta) as src:
        a = src.read(1).astype("float64")
        nodata = src.nodata
        perfil = dict(transform=src.transform, crs=src.crs, shape=src.shape, nodata=nodata)
    a[~np.isfinite(a)] = np.nan
    if nodata is not None:
        a[a == nodata] = np.nan
    for v in NODATA_EXTRA:
        a[a == v] = np.nan
    return a, perfil


def a_malla(ruta, ref, metodo=Resampling.bilinear):
    """Lee `ruta` en la malla de `ref` (remuestrea si la malla es distinta)."""
    with rasterio.open(ruta) as src:
        misma = (src.crs == ref["crs"] and src.transform == ref["transform"] and src.shape == ref["shape"])
        if misma:
            a = src.read(1).astype("float64")
            nodata = src.nodata
        else:
            a = np.full(ref["shape"], np.nan, dtype="float64")
            reproject(source=rasterio.band(src, 1), destination=a,
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=ref["transform"], dst_crs=ref["crs"],
                      resampling=metodo, src_nodata=src.nodata, dst_nodata=np.nan)
            nodata = None
    a[~np.isfinite(a)] = np.nan
    if nodata is not None:
        a[a == nodata] = np.nan
    return a


def distancia_km(ref, epic):
    """Distancia (km) de cada píxel al epicentro (lon, lat). Malla alineada con los ejes."""
    h, w = ref["shape"]
    t = ref["transform"]
    cols = np.arange(w) + 0.5
    filas = np.arange(h) + 0.5
    x = t.c + t.a * cols            # x del centro de cada columna
    y = t.f + t.e * filas           # y del centro de cada fila
    X, Y = np.meshgrid(x, y)
    if ref["crs"] is not None and ref["crs"].is_geographic:
        lon0, lat0 = map(math.radians, epic)
        lon, lat = np.radians(X), np.radians(Y)
        dlon, dlat = lon - lon0, lat - lat0
        a = np.sin(dlat / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin(dlon / 2) ** 2
        return 2 * 6371.0088 * np.arcsin(np.sqrt(a))
    ex, ey = warp_transform("EPSG:4326", ref["crs"], [epic[0]], [epic[1]])
    return np.hypot(X - ex[0], Y - ey[0]) / 1000.0   # asume CRS en metros


def pendiente_mm_km(los_mm, elev_m):
    """Regresión lineal LOS(mm) = p * h(km) + c. Devuelve (p, r2)."""
    h_km = elev_m / 1000.0
    p, c = np.polyfit(h_km, los_mm, 1)
    pred = p * h_km + c
    ss_res = np.sum((los_mm - pred) ** 2)
    ss_tot = np.sum((los_mm - los_mm.mean()) ** 2)
    return p, (1 - ss_res / ss_tot if ss_tot > 0 else np.nan)


def coords_km(ref, epic):
    """Coordenadas locales (este, norte) en km de cada píxel respecto al epicentro."""
    h, w = ref["shape"]
    t = ref["transform"]
    x = t.c + t.a * (np.arange(w) + 0.5)
    y = t.f + t.e * (np.arange(h) + 0.5)
    X, Y = np.meshgrid(x, y)
    if ref["crs"] is not None and ref["crs"].is_geographic:
        R = 6371.0088
        return (np.radians(X - epic[0]) * R * math.cos(math.radians(epic[1])),
                np.radians(Y - epic[1]) * R)
    ex, ey = warp_transform("EPSG:4326", ref["crs"], [epic[0]], [epic[1]])
    return (X - ex[0]) / 1000.0, (Y - ey[0]) / 1000.0


def quitar_rampa(valores, x, y):
    """Resta el plano a + b*x + c*y ajustado por mínimos cuadrados."""
    A = np.column_stack([np.ones_like(x), x, y])
    coef, *_ = np.linalg.lstsq(A, valores, rcond=None)
    return valores - A @ coef


def analizar(nombre, d, rampa=False, volcanes=False, etiqueta="base"):
    sin, ref = leer_raster(d["sin_gacos"])
    hay_con = bool(d.get("con_gacos"))
    if hay_con:
        con = a_malla(d["con_gacos"], ref)
        for v in NODATA_EXTRA:
            con[con == v] = np.nan
    else:
        con = np.zeros_like(sin)      # marcador; no se usa
    coh = a_malla(d["coherencia"], ref)
    dem = a_malla(d.get("elevacion") or DEM, ref)
    for v in NODATA_EXTRA:      # la elevación 0.0 de SNAP fuera de la escena es "sin dato"
        dem[dem == v] = np.nan
    dist = distancia_km(ref, EPICENTRO)

    mask = (np.isfinite(sin) & (np.isfinite(con) if hay_con else True) & np.isfinite(coh) & np.isfinite(dem)
            & (coh > COH_MIN) & (dist > RADIO_EXCLUSION_KM))
    if volcanes:
        for _, pos in VOLCANES.items():
            mask &= distancia_km(ref, pos) > RADIO_VOLCAN_KM
    n = int(mask.sum())
    if n == 0:
        raise ValueError(f"{nombre}: la zona estable no tiene píxeles (revise coherencia, radio y mallas).")
    if n < MIN_PIXELES:
        print(f"AVISO {nombre}: solo {n} píxeles en la zona estable.")

    s = sin[mask] * FACTOR_A_MM
    c = con[mask] * FACTOR_A_MM if hay_con else None
    h = dem[mask]
    if rampa:
        xk, yk = coords_km(ref, EPICENTRO)
        xm, ym = xk[mask], yk[mask]
        s = quitar_rampa(s, xm, ym)
        if hay_con:
            c = quitar_rampa(c, xm, ym)
    p_sin, r2_sin = pendiente_mm_km(s, h)
    p_con, r2_con = pendiente_mm_km(c, h) if hay_con else (np.nan, np.nan)
    return dict(
        producto=nombre, escenario=etiqueta, n_pixeles=n,
        mediana_sin_mm=float(np.median(s)), mediana_con_mm=float(np.median(c)) if hay_con else np.nan,
        sigma_sin_mm=float(np.std(s, ddof=1)), sigma_con_mm=float(np.std(c, ddof=1)) if hay_con else np.nan,
        pend_sin_mm_km=float(p_sin), r2_sin=float(r2_sin),
        pend_con_mm_km=float(p_con), r2_con=float(r2_con),
        _s=s, _c=c, _h=h,
    )


# %%
verificar_rutas()

cfg_t = ESCENARIOS[ESCENARIO_TABLA]
res_cos = [analizar(n, d, **cfg_t, etiqueta=ESCENARIO_TABLA) for n, d in COSISMICOS.items() if not esta_vacio(d)]
res_ctl = [analizar(n, d, **cfg_t, etiqueta=ESCENARIO_TABLA) for n, d in CONTROLES.items() if not esta_vacio(d)]
res_cmp = [analizar(n, d, **cfg_t, etiqueta=ESCENARIO_TABLA) for n, d in COMPARACION.items() if not esta_vacio(d)]
# los demás escenarios (solo para el archivo de detalle)
res_esc = [analizar(n, d, **cfg, etiqueta=e)
           for e, cfg in ESCENARIOS.items() if e != ESCENARIO_TABLA
           for n, d in {**COSISMICOS, **CONTROLES}.items() if not esta_vacio(d)]

cols_det = ["producto", "escenario", "n_pixeles", "mediana_sin_mm", "mediana_con_mm", "sigma_sin_mm", "sigma_con_mm",
            "pend_sin_mm_km", "r2_sin", "pend_con_mm_km", "r2_con"]
detalle = pd.DataFrame([{k: r[k] for k in cols_det} for r in res_cos + res_ctl + res_cmp + res_esc])
detalle["mejora_sigma_%"] = 100 * (1 - detalle["sigma_con_mm"] / detalle["sigma_sin_mm"])
detalle.to_csv(CARPETA_SALIDA / "tabla_gacos_detalle.csv", index=False)
detalle.round(3)

# %%
clave_p = "pend_con_mm_km" if PENDIENTE_EN_TABLA == "con" else "pend_sin_mm_km"

filas = []
por_nombre = {r["producto"]: r for r in res_cos}
for nombre in COSISMICOS:           # una fila por producto de la tabla; los omitidos quedan con [ ]
    r = por_nombre.get(nombre)
    if r is None:
        filas.append((nombre, np.nan, np.nan, np.nan))
    else:
        filas.append((nombre, r["sigma_sin_mm"], r["sigma_con_mm"], r[clave_p]))

if res_ctl:
    filas.append(("Pares de control (media)",
                  np.mean([r["sigma_sin_mm"] for r in res_ctl]),
                  np.mean([r["sigma_con_mm"] for r in res_ctl]),
                  np.mean([r[clave_p] for r in res_ctl])))
else:
    filas.append(("Pares de control (media)", np.nan, np.nan, np.nan))

tabla = pd.DataFrame(filas, columns=["Producto",
                                     "σ zona estable sin GACOS (mm)",
                                     "σ zona estable con GACOS (mm)",
                                     "Pendiente fase–elevación (mm/km)"])
tabla.to_csv(CARPETA_SALIDA / "tabla_gacos.csv", index=False)


def f(x, nd=1):
    return "[\\ ]" if (x is None or not np.isfinite(x)) else f"{x:.{nd}f}"


lineas = [f"{p} & {f(a)} & {f(b)} & {f(c, 2)} \\\\" for p, a, b, c in filas]
(CARPETA_SALIDA / "tabla_gacos_filas.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")
print("\n".join(lineas))
tabla.round(2)

# %%
# Control visual: señal LOS contra elevación en la zona estable, sin y con GACOS
todos = res_cos + res_ctl + res_cmp
fig, axes = plt.subplots(len(todos), 2, figsize=(9, 3.2 * len(todos)), squeeze=False)
rng = np.random.default_rng(0)
for fila, r in zip(axes, todos):
    n = len(r["_h"])
    idx = rng.choice(n, size=min(n, 20000), replace=False)
    for ax, clave, etiqueta in ((fila[0], "_s", "sin GACOS"), (fila[1], "_c", "con GACOS")):
        if r[clave] is None:
            ax.axis("off")
            continue
        ax.scatter(r["_h"][idx], r[clave][idx], s=2, alpha=0.3, color="0.4", rasterized=True)
        p, c0 = np.polyfit(r["_h"] / 1000.0, r[clave], 1)
        hh = np.array([r["_h"].min(), r["_h"].max()])
        ax.plot(hh, p * hh / 1000.0 + c0, color="crimson", lw=1.5)
        ax.set_title(f"{r['producto']} — {etiqueta}\n"
                     f"pend. {p:.2f} mm/km, σ = {np.std(r[clave], ddof=1):.1f} mm", fontsize=9)
        ax.set_xlabel("Elevación (m)")
        ax.set_ylabel("LOS (mm)")
fig.tight_layout()
fig.savefig(CARPETA_SALIDA / "gacos_fase_elevacion.png", dpi=150)
plt.show()

# %% [markdown]
# ## Cómo llevarlo al artículo
# Pegue el contenido de `tabla_gacos_filas.tex` en las filas de la Tabla 7 (`tab:gacos`) del `.tex`
# (sustituye los `[\ ]`). Las cifras de σ y de pendiente dependen de la máscara (`RADIO_EXCLUSION_KM`, `COH_MIN`):
# cítelas en el pie de la tabla junto con el número de píxeles (columna `n_pixeles` de `tabla_gacos_detalle.csv`).
#
# ## Cautelas
# - σ en una zona estable incluye también la señal de gran longitud de onda real (órbitas, ionosfera, deformación regional);
#   es una cota superior del ruido atmosférico, no su valor exacto.
# - La pendiente fase–elevación es una regresión global. Con relieve fuerte (Colca) puede ser distinta por vertiente;
#   si interesa, ajuste por subzonas.
# - Los valores de los pares de control solo tienen sentido si se procesaron con la misma cadena y la misma corrección GACOS.
