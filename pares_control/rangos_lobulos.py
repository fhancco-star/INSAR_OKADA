# %% [markdown]
# # Rangos de los lóbulos de las Secciones 4.1 (LOS) y 4.3 (2.5D) calculados con los datos
# LOS: bloques de 16x16 px (~450 m) de `salida/bloques_control.npz` (escrito por pares_control.py); `los` es relativo a la mediana de la
# zona estable y el valor "crudo" (el de los mapas de la Figura 3) es `los` + `med_est` de `control_estadisticas.csv`.
# 2.5D: misma descomposición que descomposicion/descomposicion_2p5d.py (malla desc., asc. remuestreada) y luego bloques de 16x16 px.
# Suavizado: gaussiana de 2 bloques (como pares_control.py y la Tabla 6). Ventana: la de las figuras acercadas (lon -72.0/-71.5, lat -16.0/-15.5).
# Ejecutar tras pares_control.py. Necesita además los productos InSAR cosísmicos (ver README). Salida: `salida/rangos_lobulos.txt`.

# %%
import builtins, math, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.warp import reproject, Resampling
from scipy.ndimage import gaussian_filter, minimum_filter

try:
    BASE = Path(__file__).resolve().parent
except NameError:                        # se ejecuta como notebook
    BASE = Path.cwd()
SALIDA = BASE / "salida"
DATOS_INSAR = Path(os.environ.get("INSAR_DATOS", BASE.parent / "datos_insar"))
for r in (SALIDA / "bloques_control.npz", SALIDA / "control_estadisticas.csv"):
    if not r.exists(): raise SystemExit(f"Falta {r}: ejecute antes pares_control/pares_control.py")
_REGISTRO = open(SALIDA / "rangos_lobulos.txt", "w", encoding="utf-8")


def print(*a, **k):                      # muestra en pantalla y guarda en salida/rangos_lobulos.txt
    builtins.print(*a, **k); builtins.print(*a, **k, file=_REGISTRO, flush=True)


EPI = (-71.75, -15.80); KL = 111.32 * math.cos(math.radians(EPI[1])); KN = 110.54
VOLC = {"Hualca Hualca": (-71.872, -15.725), "Sabancaya": (-71.857, -15.787), "Ampato": (-71.878, -15.828)}
VENT = (-72.0, -71.5, -16.0, -15.5); B = 16


def suavizar(m, s=2):
    f = np.isfinite(m).astype(float); g = gaussian_filter(f, s)
    return np.where(g >= 0.5, gaussian_filter(np.where(f > 0, m, 0.0), s) / np.maximum(g, 1e-6), np.nan)


def bloques(a, minimo=0.5):
    h, w = a.shape; hh, ww = h // B * B, w // B * B; q = a[:hh, :ww].reshape(hh // B, B, ww // B, B)
    n = np.isfinite(q).sum((1, 3)); s = np.nansum(q, (1, 3)); return np.where(n >= minimo * B * B, s / np.maximum(n, 1), np.nan)


def az(e, n): return (math.degrees(math.atan2(e, n)) + 360) % 360


def rumbo(a):
    return ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"][int((a + 11.25) // 22.5) % 16]


def pct(v, qs=(5, 10, 50, 90, 95)):
    v = v[np.isfinite(v)]
    return "n=%d " % v.size + " ".join(f"p{q}={np.percentile(v, q):.1f}" for q in qs) + f" media={v.mean():.1f}" if v.size else "n=0"


def dvolc(lon, lat, nombres=VOLC):
    return np.min([np.hypot((lon - VOLC[k][0]) * KL, (lat - VOLC[k][1]) * KN) for k in nombres], axis=0)


def ventana(lon, lat): return (lon >= VENT[0]) & (lon <= VENT[1]) & (lat >= VENT[2]) & (lat <= VENT[3])


def minimos_locales(sm, E, N, msk, k=3):
    q = np.where(msk, sm, np.nan); loc = (q == minimum_filter(np.nan_to_num(q, nan=1e9), size=5)) & np.isfinite(q)
    idx = np.argwhere(loc); idx = sorted(idx, key=lambda i: q[tuple(i)])[:k]
    return [(q[tuple(i)], E[tuple(i)], N[tuple(i)]) for i in idx]


# ======================= 4.1: LOS =======================
z = np.load(SALIDA / "bloques_control.npz"); est = pd.read_csv(SALIDA / "control_estadisticas.csv", encoding="utf-8-sig")
for g, nom in (("A", "Ascendente"), ("D", "Descendente")):
    b = {q.split("_", 2)[2]: z[q] for q in z.files if q.startswith(f"{g}_cos")}
    med = float(est[(est.geometria == nom) & (est.par == "cosísmico")].med_est.iloc[0])
    E, N, lon, lat = b["E"], b["N"], b["lon"], b["lat"]; rel, sm = b["los"], b["sm"]; cru, smc = rel + med, sm + med
    r = np.hypot(E, N); dv = b["dv"]; w = ventana(lon, lat)
    i = np.nanargmin(np.where((r < 12) & (dv > 5), sm, np.nan)); e0, n0 = E.flat[i], N.flat[i]; d = np.hypot(E - e0, N - n0)
    print(f"\n===== {nom} (mediana zona estable {med:.2f} mm; valores CRUDOS = como en la Figura 3, salvo 'rel') =====")
    print(f"mínimo suavizado: crudo {smc.flat[i]:.1f}  rel {sm.flat[i]:.1f}  en E={e0:.1f} N={n0:.1f} km ({np.hypot(e0, n0):.1f} km al {rumbo(az(e0, n0))} del epicentro)")
    print("lóbulo (<4 km del mínimo), bloques crudos:", pct(cru[d < 4]))
    for umbral in ((-30, -25) if g == "A" else (-10, -8)):
        m = (smc < umbral) & (d < 8)
        print(f"  área suavizada < {umbral} mm conectada (<8 km del mínimo): {m.sum() * 0.2025:.1f} km2 (diámetro equivalente {2 * math.sqrt(m.sum() * 0.2025 / math.pi):.1f} km)")
    for sect, (a0, a1) in {"N": (315, 45), "E": (45, 135), "S": (135, 225), "O": (225, 315)}.items():
        azs = (np.degrees(np.arctan2(E - e0, N - n0)) + 360) % 360; s = ((azs >= a0) | (azs < a1)) if a0 > a1 else ((azs >= a0) & (azs < a1))
        print(f"  entorno {sect} (4-8 km del mínimo, >5 km de volcanes), crudo:", pct(cru[s & (d >= 4) & (d < 8) & (dv > 5)], (10, 50, 90)))
    print("volcanes (<5 km de los tres), crudo:", pct(cru[dv < 5]))
    print("volcanes Hualca Hualca y Sabancaya (<5 km), crudo:", pct(cru[dvolc(lon, lat, ("Hualca Hualca", "Sabancaya")) < 5]))
    print("ventana completa, crudo:", pct(cru[w], (2, 5, 50, 95, 98)))
    alto = w & (cru > (-10 if g == "A" else 0))
    if alto.any(): print(f"  bloques de la ventana > {-10 if g == 'A' else 0} mm: {alto.sum()} ; mediana E={np.median(E[alto]):.1f} N={np.median(N[alto]):.1f}; % al NO (E<0,N>0): {100 * ((E[alto] < 0) & (N[alto] > 0)).mean():.0f}; coh mediana {np.nanmedian(b['coh'][alto]):.2f}")
    print("mínimos locales suavizados en la ventana a >15 km del epicentro (crudo, E, N):")
    for v, e, n in minimos_locales(smc, E, N, w & (r > 15)):
        print(f"   {v:.1f} mm en E={e:.1f} N={n:.1f} -> {np.hypot(e, n):.0f} km al {rumbo(az(e, n))}")
    print("mínimo suavizado del lóbulo (rel) y posición, para 4.1 párr. 2:", round(float(sm.flat[i]), 1), (round(float(e0), 2), round(float(n0), 2)))
    if g == "A": pA = (e0, n0)
    else: print(f"separación de los mínimos suavizados A-D: {math.hypot(e0 - pA[0], n0 - pA[1]):.1f} km")

# ======================= 4.3: 2.5D =======================
DS, DA = str(DATOS_INSAR / "A_BD_DESC_CORR_GACOSS"), str(DATOS_INSAR / "A_BD_ASC_CORR_GACOS")
TCD = DS + r"\S1A_IW_SLC__1SDV_20230524T101558_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data"
TCA = DA + r"\S1A_IW_SLC__1SDV_20230518T231700_split_Orb_Stack_esd_ifg_deb_dinsar_ML_flt_TC.data"
LOS = {"A": (DA + r"\subset_1_of_collocatet_fase_con_gacos_asc_dsp_TC.data\displacement_VV.img", TCA + r"\coh_IW2_VV_18May2023_11Jun2023.img", 40.22, 347.64),
       "D": (DS + r"\subset_4_of_collocatet_fase_con_gacos_desc_dsp_TC.data\displacement_VV.img", TCD + r"\coh_IW3_VV_24May2023_17Jun2023.img", 45.04, 192.93)}
faltan = [p for v in LOS.values() for p in v[:2] if not Path(p).exists()]
if faltan: raise SystemExit("FALTAN DATOS InSAR (ver README; variable de entorno INSAR_DATOS):\n  " + "\n  ".join(faltan))
with rasterio.open(LOS["D"][0]) as s: ref = dict(t=s.transform, crs=s.crs, sh=s.shape)


def a_malla(ruta):
    with rasterio.open(ruta) as s:
        if s.crs == ref["crs"] and s.transform == ref["t"] and s.shape == ref["sh"]:
            a = s.read(1).astype("float64"); nd = s.nodata
        else:
            a = np.full(ref["sh"], np.nan); nd = None
            reproject(rasterio.band(s, 1), a, src_transform=s.transform, src_crs=s.crs, dst_transform=ref["t"], dst_crs=ref["crs"],
                      resampling=Resampling.bilinear, src_nodata=s.nodata, dst_nodata=np.nan)
    a[~np.isfinite(a)] = np.nan
    if nd is not None: a[a == nd] = np.nan
    a[a == 0.0] = np.nan; return a


t = ref["t"]; h, wd = ref["sh"]; lon, lat = np.meshgrid(t.c + t.a * (np.arange(wd) + .5), t.f + t.e * (np.arange(h) + .5))
E, N = (lon - EPI[0]) * KL, (lat - EPI[1]) * KN; r = np.hypot(E, N); L = {}
for k, (fl, fc, th, al) in LOS.items():
    a = a_malla(fl) * 1000; c = a_malla(fc); a[~(np.isfinite(c) & (c > 0))] = np.nan   # sin coherencia: relleno de SNAP
    e = np.isfinite(a) & np.isfinite(c) & (c > .6) & (r > 15); L[k] = a - np.median(a[e])
    print(f"\n2.5D: mediana zona estable {k} = {np.median(a[e]):.2f} mm")
vl = lambda th, al: (-math.sin(math.radians(th)) * math.cos(math.radians(al)), math.cos(math.radians(th)))
Mi = np.linalg.inv(np.array([vl(*LOS["A"][2:]), vl(*LOS["D"][2:])])); ok = np.isfinite(L["A"]) & np.isfinite(L["D"])
uE = np.where(ok, Mi[0, 0] * L["A"] + Mi[0, 1] * L["D"], np.nan); uU = np.where(ok, Mi[1, 0] * L["A"] + Mi[1, 1] * L["D"], np.nan)
print("comprobación con estadisticas_2p5d: p2/p98 escena uU =", np.nanpercentile(uU, [2, 98]).round(1), "uE =", np.nanpercentile(uE, [2, 98]).round(1))
bE, bN, blo, bla = bloques(E), bloques(N), bloques(lon), bloques(lat); br = np.hypot(bE, bN); bw = ventana(blo, bla); bdv = dvolc(blo, bla)
for nom, u in (("VERTICAL", uU), ("ESTE-OESTE", uE)):
    bu = bloques(u); sm = suavizar(bu); azs = (np.degrees(np.arctan2(bE, bN)) + 360) % 360
    print(f"\n===== {nom} (bloques de 450 m) =====")
    print("ventana, bloques:", pct(bu[bw], (2, 5, 50, 95, 98)))
    print("epicentro <2 km:", pct(bu[br < 2]), "| <4 km:", pct(bu[br < 4]))
    print("mínimo suavizado <8 km:", round(float(np.nanmin(np.where(br < 8, sm, np.nan))), 1))
    colca = (blo > -71.78) & (blo < -71.58) & (bla > -15.68) & (bla < -15.61)
    print("valle del Colca entre Maca y Chivay (lon -71.78/-71.58, lat -15.68/-15.61):", pct(bu[colca]))
    for sect, (a0, a1) in {"N": (337.5, 22.5), "NNE": (0, 45), "SSO": (180, 225), "S": (157.5, 202.5), "E": (67.5, 112.5), "O": (247.5, 292.5), "SO": (202.5, 247.5)}.items():
        s = ((azs >= a0) | (azs < a1)) if a0 > a1 else ((azs >= a0) & (azs < a1))
        print(f"  sector {sect}, 6-15 km del epicentro, >5 km de volcanes:", pct(bu[s & (br >= 6) & (br < 15) & (bdv > 5) & bw], (5, 10, 50, 90, 95)))
    print("volcanes Hualca Hualca y Sabancaya (<5 km):", pct(bu[dvolc(blo, bla, ("Hualca Hualca", "Sabancaya")) < 5]))
    print("volcanes (<5 km de los tres):", pct(bu[bdv < 5]))
    # bordes de la cobertura: bloques válidos de la ventana con algún vecino sin dato a <=3 bloques
    vacio = ~np.isfinite(bu); borde = np.isfinite(bu) & (minimum_filter(vacio.astype(int) * -1, size=7) < 0) & bw
    for nb, m in (("borde oriental (E>10 km)", borde & (bE > 10)), ("borde sur (N<-12 km)", borde & (bN < -12))):
        print(f"  {nb}:", pct(bu[m], (5, 10, 50, 90, 95)))
    print("  extremos de la ventana: 5 bloques más bajos/altos (valor, E, N):")
    v = np.where(bw, bu, np.nan); o = np.argsort(np.nan_to_num(v, nan=np.inf).ravel())[:5]; p = np.argsort(np.nan_to_num(-v, nan=np.inf).ravel())[:5]
    print("   bajos:", [(round(float(v.flat[i]), 1), round(float(bE.flat[i]), 1), round(float(bN.flat[i]), 1)) for i in o])
    print("   altos:", [(round(float(v.flat[i]), 1), round(float(bE.flat[i]), 1), round(float(bN.flat[i]), 1)) for i in p])
_REGISTRO.close()
