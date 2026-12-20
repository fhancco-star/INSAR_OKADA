# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Inversión de una dislocación rectangular (Okada) con pyrocko: sismo de Maca, 2 jun 2023
# Ajusta, de forma conjunta, los mapas LOS ascendente y descendente SIN GACOS (los de la Figura de los mapas LOS del artículo).
#
# * Modelo directo: `pyrocko.modelling.okada_ext.okada` (Okada, 1985, 1992). Validado el 16 dic 2026 contra el caso de prueba de
#   Okada (1985, Tabla 2: ux = -8.689e-3, uy = -4.298e-3, uz = -2.747e-3 en el caso de rumbo; ux = -4.682e-3, uy = -3.527e-2,
#   uz = -3.564e-2 en el de buzamiento): coincide en las seis cifras. Convención de pyrocko: salida (N, E, Abajo); rake 0 =
#   lateral izquierdo, +90 = inverso, -90 = normal.
# * Parámetros no lineales (por multiarranque + mínimos cuadrados con cotas): centro (E, N), profundidad del tope, rumbo,
#   buzamiento, longitud L y ancho W. El deslizamiento y una rampa plana (a + b*E + c*N) por geometría son lineales: se resuelven
#   en cada evaluación (mínimos cuadrados con cota slip >= 0). Rake fijo (-90, normal) = supuesto, no un resultado.
# * Pesos: 1/sigma^2 con sigma = desviación estándar de la zona estable de cada geometría (tras restar un plano). El ruido
#   atmosférico está correlacionado en el espacio: no se modela la covarianza; las incertidumbres son APROXIMADAS (Jacobiano en
#   el óptimo, escaladas por chi^2 reducido) y probablemente optimistas.
# * Limitaciones heredadas: pares no simultáneos; sin GACOS; theta y alpha constantes por geometría (Tabla 4); referencia = mediana
#   de la zona estable de cada mapa; se desprecia la acoplada con volcanes salvo el radio excluido (EXCLUIR_VOLCANES_KM).
# Salidas (en la subcarpeta salida/): `resultados_okada.csv`, `resultados_okada_filas.tex`, `okada_modelo_<escenario>.{png,pdf}`.

# %%
from pathlib import Path
import math, json, time
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from scipy.optimize import least_squares, lsq_linear
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from pyrocko.modelling import okada_ext, okada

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
GEOM = {
    "A": dict(nombre="Ascendente",
              los=D_ASC / "subset_1_of_collocatet_fase_con_gacos_asc_dsp_TC.data" / "displacement_VV.img",
              coh=TC_ASC / "coh_IW2_VV_18May2023_11Jun2023.img", theta=40.22, alpha=347.64),
    "D": dict(nombre="Descendente",
              los=TC_DESC / "displacement_VV.img",
              coh=D_SIN / "S1A_IW_SLC__1SDV_20230524T101558_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data" / "coh_IW3_VV_24May2023_17Jun2023.img",
              theta=45.04, alpha=192.93),
}
verificar_datos([d[k] for d in GEOM.values() for k in ("los", "coh")])
FACTOR_A_MM = 1000.0
NODATA_EXTRA = [0.0]
MALLA_REF = "D"

EPI_IGP = (-71.75, -15.80)             # Tavera (2023), Tabla 1; origen del sistema local (E, N) en km
VOLCANES = {"Hualca Hualca": (-71.872, -15.725), "Sabancaya": (-71.857, -15.787), "Ampato": (-71.878, -15.828)}
EXCLUIR_VOLCANES_KM = 5.0              # radio excluido alrededor de cada volcán (0 = no excluir)
RADIO_DATOS_KM = 30.0                  # datos a menos de esta distancia del epicentro
RADIO_ESTABLE_KM = 15.0                # zona estable (para referencia y sigma): más lejos que esto y coherencia > COH_MIN
COH_MIN = 0.6
BLOQUE_PX = 16                         # promedio por bloques de 16x16 píxeles (~450 m) para reducir los datos
MIN_FRAC_BLOQUE = 0.5                  # fracción mínima de píxeles válidos de un bloque

MU, NU = 32e9, 0.25                    # rigidez y Poisson (los del artículo)
RAKE = -90.0                           # normal (supuesto)
SLIP_MAX_M = 3.0
N_ARRANQUES = {"supuesto_N165": 40, "cartografiado_N115": 40, "rumbo_libre": 150}
SEMILLA = 20261216

# Escenarios: (mín, máx) de cada parámetro; si mín == máx el parámetro queda fijo. Unidades: km y grados.
#   dE, dN: desplazamiento del centro del plano respecto al epicentro; ztop: profundidad del borde superior.
ESCENARIOS = {
    # lo que se supuso en la inversión previa del artículo: rumbo N165 fijo, buzamiento 45-65, L 3-27 km, base 7-10 km
    "supuesto_N165": dict(strike=(165, 165), dip=(45, 65), L=(3, 27), W=(1, 12), ztop=(0.1, 8), dE=(-10, 10), dN=(-10, 10),
                          base=(7, 10)),
    # rumbo fijo al medido sobre el mapa de INGEMMET (tramo de la AR-43-d más cercano al epicentro)
    "cartografiado_N115": dict(strike=(115, 115), dip=(30, 80), L=(1, 27), W=(1, 12), ztop=(0.1, 8), dE=(-10, 10),
                               dN=(-10, 10), base=None),
    # rumbo libre (cualquier azimut): el buzamiento es hacia la derecha del rumbo
    "rumbo_libre": dict(strike=(0, 360), dip=(30, 80), L=(1, 27), W=(1, 12), ztop=(0.1, 8), dE=(-10, 10), dN=(-10, 10),
                        base=None),
}
ESCENARIO_FIGURA = "cartografiado_N115"   # escenario principal (rumbo cartografiado N115, fijo); None = el de menor chi^2

# %%
# ----------------------- LECTURA Y DATOS -----------------------
def leer(ruta):
    with rasterio.open(ruta) as src:
        a = src.read(1).astype("float64")
        perfil = dict(transform=src.transform, crs=src.crs, shape=src.shape)
        nodata = src.nodata
    a[~np.isfinite(a)] = np.nan
    if nodata is not None:
        a[a == nodata] = np.nan
    for v in NODATA_EXTRA:
        a[a == v] = np.nan
    return a, perfil


def a_malla(ruta, ref):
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


KM_LAT = 110.54
def km_lon(lat_): return 111.32 * np.cos(np.radians(lat_))

def dist_km(lon, lat, pos):
    lon0, lat0 = map(math.radians, pos)
    lo, la = np.radians(lon), np.radians(lat)
    a = np.sin((la - lat0) / 2) ** 2 + math.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))

def vector_los(theta_deg, alpha_deg):
    th, al = np.radians(theta_deg), np.radians(alpha_deg)
    return -np.sin(th) * np.cos(al), np.sin(th) * np.sin(al), np.cos(th)      # (lE, lN, lU), hacia el satélite


def plano_ajustado(v, x, y):
    A = np.column_stack([np.ones_like(x), x, y])
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return A @ c


perfil = leer(GEOM[MALLA_REF]["los"])[1]
h, w = perfil["shape"]; t = perfil["transform"]
lon, lat = np.meshgrid(t.c + t.a * (np.arange(w) + 0.5), t.f + t.e * (np.arange(h) + 0.5))
E_km = (lon - EPI_IGP[0]) * km_lon(EPI_IGP[1]); N_km = (lat - EPI_IGP[1]) * KM_LAT
r_epi = np.hypot(E_km, N_km)
r_vol = np.full(r_epi.shape, np.inf)
for _, pos in VOLCANES.items():
    r_vol = np.minimum(r_vol, dist_km(lon, lat, pos))

DATOS = {}
for k, g in GEOM.items():
    a = a_malla(g["los"], perfil) * FACTOR_A_MM
    coh = a_malla(g["coh"], perfil)
    ok = np.isfinite(a) & np.isfinite(coh) & (coh > COH_MIN)
    est = ok & (r_epi > RADIO_ESTABLE_KM)
    ref = float(np.median(a[est]))
    a = a - ref
    sigma = float(np.std(a[est] - plano_ajustado(a[est], E_km[est], N_km[est]), ddof=1))   # sigma tras restar un plano
    # promedio por bloques sobre píxeles aceptados (coherencia y distancia al epicentro/volcanes)
    m = ok & (r_epi <= RADIO_DATOS_KM)
    if EXCLUIR_VOLCANES_KM > 0:
        m &= r_vol > EXCLUIR_VOLCANES_KM
    b = BLOQUE_PX
    hh, ww = (h // b) * b, (w // b) * b
    def bloques(x):
        return x[:hh, :ww].reshape(hh // b, b, ww // b, b)
    mv = bloques(np.where(m, a, np.nan))
    cuenta = np.sum(np.isfinite(mv), axis=(1, 3))
    with np.errstate(all="ignore"):
        d_b = np.nanmean(mv, axis=(1, 3))
        e_b = np.nanmean(bloques(E_km), axis=(1, 3)); n_b = np.nanmean(bloques(N_km), axis=(1, 3))
    buenos = (cuenta >= MIN_FRAC_BLOQUE * b * b) & np.isfinite(d_b)
    DATOS[k] = dict(d=d_b[buenos], E=e_b[buenos], N=n_b[buenos], sigma=sigma, ref=ref,
                    malla=(d_b, buenos), lE_lN_lU=vector_los(g["theta"], g["alpha"]), nombre=g["nombre"],
                    extent_km=(e_b[buenos].min(), e_b[buenos].max(), n_b[buenos].min(), n_b[buenos].max()))
    print(f"{g['nombre']}: referencia (mediana zona estable) = {ref:.2f} mm | sigma (zona estable, tras plano) = {sigma:.2f} mm "
          f"| bloques = {int(buenos.sum())}")

# vectores concatenados (asc primero, luego desc)
orden = ["A", "D"]
dd = np.concatenate([DATOS[k]["d"] for k in orden])
EE = np.concatenate([DATOS[k]["E"] for k in orden]); NN = np.concatenate([DATOS[k]["N"] for k in orden])
geom_id = np.concatenate([np.full(DATOS[k]["d"].size, i) for i, k in enumerate(orden)])
sig = np.concatenate([np.full(DATOS[k]["d"].size, DATOS[k]["sigma"]) for k in orden])
lEv = np.array([DATOS[k]["lE_lN_lU"] for k in orden])[geom_id]            # (n, 3)
recs = np.column_stack([NN * 1e3, EE * 1e3, np.zeros_like(EE)])           # (N, E, z) en m
rampas = np.zeros((dd.size, 6))
for i in range(2):
    s = geom_id == i
    rampas[s, 3 * i:3 * i + 3] = np.column_stack([np.ones(s.sum()), EE[s], NN[s]])
print("Puntos de datos:", dd.size)

# %%
# ----------------------- MODELO DIRECTO Y AJUSTE -----------------------
def fuente(p, slip=1.0):
    """OkadaSource a partir de (dE, dN, ztop, strike, dip, L, W) en km y grados."""
    dE, dN, ztop, strike, dip, L, W = p
    zc = ztop + 0.5 * W * math.sin(math.radians(dip))
    # el centro del rectángulo se desplaza en horizontal con el buzamiento: (dE, dN) es el centro del plano (no del tope)
    return okada.OkadaSource(north_shift=dN * 1e3, east_shift=dE * 1e3, depth=zc * 1e3, strike=strike, dip=dip, rake=RAKE,
                             al1=-L * 5e2, al2=L * 5e2, aw1=-W * 5e2, aw2=W * 5e2, slip=slip, shearmod=MU, poisson=NU)


def los_unitario(p):
    """LOS (mm por metro de deslizamiento) en todos los puntos, para deslizamiento unitario."""
    src = fuente(p, 1.0)
    out = okada_ext.okada(np.array([src.source_patch()]), np.array([src.source_disloc()]), recs, src.lamb, src.shearmod, 4, 0)
    N, E, D = out[:, 0], out[:, 1], out[:, 2]          # (N, E, Abajo) en m; con una sola fuente la forma es (n_receptores, 12)
    return (lEv[:, 0] * E + lEv[:, 1] * N + lEv[:, 2] * (-D)) * 1e3      # m -> mm


def resolver_lineales(g):
    """Deslizamiento (>=0) y rampas por mínimos cuadrados ponderados con g = LOS unitario."""
    A = np.column_stack([g, rampas]) / sig[:, None]
    b = dd / sig
    lb = np.r_[0.0, np.full(6, -np.inf)]; ub = np.r_[SLIP_MAX_M, np.full(6, np.inf)]
    r = lsq_linear(A, b, bounds=(lb, ub), method="bvls")
    return r.x, A, b


NOMBRES = ["dE", "dN", "ztop", "strike", "dip", "L", "W"]

def ajustar(nombre, esc, n_arr, semilla):
    lim = np.array([esc[n] for n in NOMBRES], dtype=float)           # (7, 2)
    libres = lim[:, 0] < lim[:, 1]
    fijo = lim[:, 0].copy()
    rng = np.random.default_rng(semilla)
    base_lim = esc.get("base")

    def completo(x):
        p = fijo.copy(); p[libres] = x; return p

    def resid(x):
        p = completo(x)
        theta, A, b = resolver_lineales(los_unitario(p))
        r = A @ theta - b
        if base_lim is not None:            # penalización si la base queda fuera del intervalo permitido
            base = p[2] + p[6] * math.sin(math.radians(p[4]))
            falta = max(0.0, base_lim[0] - base) + max(0.0, base - base_lim[1])
            r = np.r_[r, 1e3 * falta]
        return r

    lo, hi = lim[libres, 0], lim[libres, 1]
    mejor = None
    t0 = time.time()
    for i in range(n_arr):
        x0 = rng.uniform(lo, hi)
        try:
            s = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=80)
        except Exception as e:                                          # arranque que no converge: se descarta
            continue
        if mejor is None or s.cost < mejor.cost:
            mejor = s
    print(f"{nombre}: {n_arr} arranques en {time.time() - t0:.0f} s; chi2 = {2 * mejor.cost:.1f}")
    p = completo(mejor.x)
    theta, A, b = resolver_lineales(los_unitario(p))
    pred = A @ theta * sig
    chi2 = float(np.sum(((dd - pred) / sig) ** 2))
    npar = int(libres.sum()) + 1 + 6
    chi2_red = chi2 / (dd.size - npar)
    # incertidumbres aproximadas: Jacobiano de los parámetros no lineales y matriz de diseño para el deslizamiento
    J = mejor.jac[:dd.size] if mejor.jac.shape[0] >= dd.size else mejor.jac
    try:
        cov = np.linalg.inv(J.T @ J) * chi2_red
        err = np.full(7, np.nan); err[libres] = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(7, np.nan)
    try:
        err_slip = float(np.sqrt(np.diag(np.linalg.inv(A.T @ A))[0] * chi2_red))
    except np.linalg.LinAlgError:
        err_slip = np.nan
    en_limite = [n for n, v, (a_, b_), l in zip(NOMBRES, p, lim, libres)
                 if l and (abs(v - a_) < 1e-3 * (b_ - a_) or abs(v - b_) < 1e-3 * (b_ - a_))]
    return dict(p=p, err=err, slip=float(theta[0]), err_slip=err_slip, rampas=theta[1:], pred=pred, chi2=chi2,
                chi2_red=chi2_red, npar=npar, en_limite=en_limite, libres=libres)


def solo_rampa():
    A = rampas / sig[:, None]
    th, *_ = np.linalg.lstsq(A, dd / sig, rcond=None)
    return A @ th * sig


def rms(res, m):
    return float(np.sqrt(np.mean(res[m] ** 2)))


# %%
# ----------------------- EJECUCIÓN -----------------------
base_pred = solo_rampa()
rms_ramp = {k: rms(dd - base_pred, geom_id == i) for i, k in enumerate(orden)}
rms_ramp_tot = rms(dd - base_pred, np.ones_like(geom_id, bool))
print("RMS solo rampa (mm): asc %.2f | desc %.2f | total %.2f" % (rms_ramp["A"], rms_ramp["D"], rms_ramp_tot))

RES = {}
for nombre, esc in ESCENARIOS.items():
    RES[nombre] = ajustar(nombre, esc, N_ARRANQUES[nombre], SEMILLA)

filas = []
for nombre, r in RES.items():
    p = r["p"]; dE, dN, ztop, strike, dip, L, W = p
    res = dd - r["pred"]
    lon_c = EPI_IGP[0] + dE / km_lon(EPI_IGP[1]); lat_c = EPI_IGP[1] + dN / KM_LAT
    base = ztop + W * math.sin(math.radians(dip))
    M0 = MU * (L * 1e3) * (W * 1e3) * r["slip"]
    Mw = 2.0 / 3.0 * (math.log10(M0) - 9.1) if M0 > 0 else float("nan")
    fila = dict(escenario=nombre, lon_centro=lon_c, lat_centro=lat_c, dE_km=dE, dN_km=dN, rumbo=strike, buzamiento=dip,
                L_km=L, W_km=W, ztop_km=ztop, zbase_km=base, slip_m=r["slip"], err_slip_m=r["err_slip"], M0_Nm=M0, Mw=Mw,
                rms_asc_mm=rms(res, geom_id == 0), rms_desc_mm=rms(res, geom_id == 1), rms_total_mm=rms(res, np.ones_like(geom_id, bool)),
                rms_rampa_asc_mm=rms_ramp["A"], rms_rampa_desc_mm=rms_ramp["D"], rms_rampa_total_mm=rms_ramp_tot,
                chi2=r["chi2"], chi2_red=r["chi2_red"], n_datos=int(dd.size), n_parametros=r["npar"],
                en_limite=";".join(r["en_limite"]),
                err_rumbo=r["err"][3], err_buzamiento=r["err"][4], err_L=r["err"][5], err_W=r["err"][6],
                err_ztop=r["err"][2], err_dE=r["err"][0], err_dN=r["err"][1])
    filas.append(fila)
    print(f"\n[{nombre}] centro ({lon_c:.4f}, {lat_c:.4f}) | rumbo {strike:.0f} | buz {dip:.0f} | L {L:.1f} km | W {W:.1f} km | "
          f"tope {ztop:.1f} km | base {base:.1f} km | slip {r['slip'] * 100:.1f} cm | M0 {M0:.2e} N m | Mw {Mw:.2f} | "
          f"RMS asc {fila['rms_asc_mm']:.2f} desc {fila['rms_desc_mm']:.2f} total {fila['rms_total_mm']:.2f} mm | "
          f"chi2_red {r['chi2_red']:.2f} | en límite: {fila['en_limite'] or '-'}")
tab = pd.DataFrame(filas)
tab.to_csv(SALIDA / "resultados_okada.csv", index=False, float_format="%.4g", encoding="utf-8-sig")

# %%
# ----------------------- FIGURA Y FILAS PARA EL ARTÍCULO -----------------------
def rectangulo_superficie(p):
    """Esquinas (E, N en km) de la proyección en superficie del plano y extremos de la traza del borde superior."""
    dE, dN, ztop, strike, dip, L, W = p
    s, d = math.radians(strike), math.radians(dip)
    u_s = np.array([math.sin(s), math.cos(s)])                    # dirección del rumbo (E, N)
    u_d = np.array([math.sin(s + math.pi / 2), math.cos(s + math.pi / 2)])    # dirección horizontal de buzamiento
    centro = np.array([dE, dN])
    h = W * math.cos(d)                                          # extensión horizontal del ancho
    top_c = centro - 0.5 * h * u_d; bot_c = centro + 0.5 * h * u_d
    esq = [top_c - 0.5 * L * u_s, top_c + 0.5 * L * u_s, bot_c + 0.5 * L * u_s, bot_c - 0.5 * L * u_s]
    return np.array(esq)


def figura(nombre):
    r = RES[nombre]; p = r["p"]
    pred_f = r["pred"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    for i, k in enumerate(orden):
        s = geom_id == i
        lim = float(np.percentile(np.abs(dd[s]), 98))
        for j, (titulo, val) in enumerate((("Observado", dd[s]), ("Modelo (con rampa)", pred_f[s]), ("Residual", dd[s] - pred_f[s]))):
            ax = axs[i, j]
            sc = ax.scatter(EE[s], NN[s], c=val, s=5, cmap="RdBu", vmin=-lim, vmax=lim, marker="s", linewidths=0)
            esq = rectangulo_superficie(p)
            ax.add_patch(Polygon(esq, closed=True, fill=False, ec="k", lw=1.0))
            ax.plot(esq[:2, 0], esq[:2, 1], color="k", lw=2.2)               # borde superior (traza proyectada)
            ax.plot(0, 0, marker="*", ms=11, mfc="gold", mec="k", ls="")     # epicentro IGP
            ax.set_title(f"{DATOS[k]['nombre']}: {titulo}", fontsize=9)
            ax.set_aspect("equal"); ax.grid(ls=":", lw=0.4, alpha=0.6)
            if i == 1: ax.set_xlabel("Este respecto al epicentro (km)")
            if j == 0: ax.set_ylabel("Norte respecto al epicentro (km)")
        fig.colorbar(sc, ax=axs[i, :], fraction=0.015, pad=0.01, label="LOS (mm)")
    etiqueta = {"supuesto_N165": "escenario supuesto (N165° fijo)", "cartografiado_N115": "escenario cartografiado (N115° fijo)",
                "rumbo_libre": "escenario de rumbo libre"}.get(nombre, nombre)
    fig.suptitle(f"Inversión Okada (pyrocko), {etiqueta}: rumbo {p[3]:.0f}°, buzamiento {p[4]:.0f}°, "
                 f"L = {p[5]:.1f} km, W = {p[6]:.1f} km, deslizamiento {r['slip'] * 100:.1f} cm", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(SALIDA / f"okada_modelo_{nombre}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Figura:", SALIDA / f"okada_modelo_{nombre}.png")


elegido = ESCENARIO_FIGURA or min(RES, key=lambda n: RES[n]["chi2"])
print("Escenario de la figura principal:", elegido)
for nombre in RES:
    figura(nombre)

with open(SALIDA / "resultados_okada_filas.tex", "w", encoding="utf-8") as f:
    def num_(v, fmt):
        return (fmt % v).replace("-", "\\(-\\)")
    for etiqueta, clave, fmt in (("Rumbo (°)", "rumbo", "%.0f"), ("Buzamiento (°)", "buzamiento", "%.0f"), ("$L$ (km)", "L_km", "%.1f"),
                                 ("$W$ (km)", "W_km", "%.1f"), ("Profundidad del tope (km)", "ztop_km", "%.1f"),
                                 ("Profundidad de la base (km)", "zbase_km", "%.1f"), ("Deslizamiento (cm)", "slip_m", "%.1f"),
                                 ("$M_w$", "Mw", "%.2f"), ("RMS ascendente (mm)", "rms_asc_mm", "%.1f"),
                                 ("RMS descendente (mm)", "rms_desc_mm", "%.1f")):
        vals = []
        for _, r_ in tab.iterrows():
            v = r_[clave] * (100 if clave == "slip_m" else 1)
            vals.append(num_(v, fmt))
        f.write(f"{etiqueta} & " + " & ".join(vals) + " \\\\\n")
    f.write("%% RMS solo rampa (asc / desc / total): %.1f / %.1f / %.1f mm\n" % (rms_ramp["A"], rms_ramp["D"], rms_ramp_tot))
