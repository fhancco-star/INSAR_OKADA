# %% [markdown]
# # Verificación con LiCSAR: fuente y fallas (Secciones 3.8 y 4.8 del artículo; Tabla 17)
# Datos (cuatro conjuntos, las dos geometrías a la vez):
#   3+3 : mapa del escalón, media de las tres fechas posteriores al sismo menos media de las tres anteriores (Ecuación 13), que es una
#         suma ponderada de los pares consecutivos (licsar_datos.pesos_escalon); 5+5: lo mismo con cinco fechas por lado;
#   24d : pares cosísmicos de 24 días (las fechas de la Tabla 4); 12d: pares cosísmicos de 12 días.
# Bloques de 10x10 píxeles (~1.07 x 1.11 km) a menos de 25 km del epicentro, sin el cañón del Colca (más de 13 km al norte) ni los 5 km
# en torno a los volcanes. Vector LOS de cada bloque: el de LiCSAR (metadata E, N, U).
# Covarianza: C(r) = s2 exp(-r/a) por geometría y conjunto, ajustada al semivariograma de los bloques a más de 12 km del epicentro (con
# las mismas exclusiones y sin un plano), como en pares_control/covarianza_ruido.py. Una rampa (constante + plano) por geometría,
# proyectada fuera de los datos blanqueados, y deslizamiento lineal, como en okada_pyrocko/inversion_covarianza.py.
# Plano fijo de 5.2 x 5.0 km (Wells y Coppersmith, 1994, Mw 5.35). Rake fijo en -90° o libre (dos componentes lineales del deslizamiento).
# Modelos: rumbo libre; N115 con buzamiento al SO (115) y al NE (295); planos obligados a contener la traza media de la AR-43-d (tramo
# oriental) y de la AR-43-h, con los dos sentidos de buzamiento. Traza media: recta con el rumbo de la falla (N115 y N131) a la
# distancia media perpendicular de los vértices de la traza a menos de 4 km del centroide del escenario principal (como en la Tabla 13).
# Comprobación con las dimensiones libres (límites del artículo) en los pares de 24 días: N115 y rumbo libre (comparables a la Sección 4.4).
# Salidas (en la subcarpeta salida/): licsar_inversion.csv, licsar_covarianza.csv y la tabla resumida en pantalla.
# Ejecutar tras licsar_datos.py y okada_pyrocko/inversion_covarianza.py. Uso: python inversion_licsar.py [prueba]

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import curve_fit, least_squares
from scipy.spatial.distance import cdist, pdist

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "salida"                 # se crea sola
SALIDA.mkdir(exist_ok=True)
sys.path.insert(0, str(BASE.parent / "okada_pyrocko"))
from consistencia_detectabilidad import desplazamiento, NOMBRES, LIM, MU, SEMILLA, SALIDA as OKADA      # noqa: E402
from licsar_datos import FECHAS, COS24, EVENTO, EPI, KL, KN, tipo, leer, bloques, combinar, pesos_escalon  # noqa: E402

N_BLOQUE, R_DATOS, N_CANON, DV, R_COV = 10, 25.0, 13.0, 5.0, 12.0
L_WC, W_WC = 10 ** (-2.44 + .59 * 5.35), 10 ** (-1.01 + .32 * 5.35)     # 5.2 y 5.0 km
SLIP_MAX = 3.0
CONJUNTOS = ("3+3", "24d", "12d", "5+5")
FALLAS = BASE.parent / "figuras" / "datos"      # trazas digitalizadas de INGEMMET (2015)
TRAZA = {"AR-43-d": ("falla_AR43d_colihuire_huatajcucho.geojson", 115.0), "AR-43-h": ("fallas_cercanas_epicentro.geojson", 131.0)}
B_LIBRE = [(-10, 10), (-10, 10), (0.1, 8), None, (10, 89)]         # dE, dN, ztop, (rumbo), buzamiento
MODELOS = {   # nombre: (tipo, rumbo, falla, rake libre)
    "Rumbo libre": ("libre", None, None, False),
    "Rumbo y rake libres": ("libre", None, None, True),
    "N115, hacia el SO": ("libre", 115.0, None, False),
    "N115, hacia el NE": ("libre", 295.0, None, False),
    "AR-43-d en traza, NE": ("traza", 295.0, "AR-43-d", False),
    "AR-43-d en traza, NE, rake libre": ("traza", 295.0, "AR-43-d", True),
    "AR-43-d en traza, SO, rake libre": ("traza", 115.0, "AR-43-d", True),
    "AR-43-h en traza, NE, rake libre": ("traza", 311.0, "AR-43-h", True),
    "AR-43-h en traza, SO, rake libre": ("traza", 131.0, "AR-43-h", True),
}
ARRANQUES = {"libre": 40, "traza": 24}


# ----------------------- datos
def mapa(k, conj):
    """Mapa LOS (mm) del conjunto en la geometría k."""
    if conj in ("3+3", "5+5"): return combinar(k, pesos_escalon(k, int(conj[0])))
    if conj == "24d": return leer(k, COS24[k])
    p = next((a, b) for a, b in zip(FECHAS[k][:-1], FECHAS[k][1:]) if tipo((a, b)) == "cosísmico"); return leer(k, p)


def semivariograma(E, N, v, rmax=30.0, paso=0.5):          # ajuste hasta 30 km, como el caso C30 del artículo
    """Semivariograma isótropo de bloques dispersos (todos los pares) y ajuste de s2 (1 - exp(-r/a))."""
    r = pdist(np.column_stack([E, N])); g = .5 * pdist(v[:, None], "sqeuclidean"); m = r <= rmax
    c = (r[m] / paso).astype(int); n = np.bincount(c); q = n > 0
    rm, gm = np.bincount(c, r[m])[q] / n[q], np.bincount(c, g[m])[q] / n[q]
    (s2, a), _ = curve_fit(lambda x, s2, a: s2 * (1 - np.exp(-x / a)), rm, gm, p0=(np.var(v), 5.0), bounds=((0, .1), (np.inf, 500)))
    return float(math.sqrt(s2)), float(a)


def preparar(conj):
    """Bloques de datos (a menos de 25 km) y covarianza (a más de 12 km) de cada geometría."""
    out = {}
    for k in "AD":
        m, t = mapa(k, conj); b = bloques(k, m, N_BLOQUE, t); r = np.hypot(b["E"], b["N"])
        base = np.isfinite(b["los"]) & (b["dv"] > DV) & (b["N"] <= N_CANON)
        f = lambda x: x[base & (r < R_DATOS)].ravel(); e = base & (r > R_COV)
        R = np.column_stack([np.ones(e.sum()), b["E"][e], b["N"][e]]); y = b["los"][e]; y = y - R @ np.linalg.lstsq(R, y, rcond=None)[0]
        sig, a = semivariograma(b["E"][e], b["N"][e], y)
        out[k] = dict(d=f(b["los"]), E=f(b["E"]), N=f(b["N"]), l=np.column_stack([f(b["lE"]), f(b["lN"]), f(b["lU"])]), sigma=sig, a=a, n_cov=int(e.sum()))
    return out


class Problema:
    """Datos blanqueados con C_d = s2 exp(-r/a) y proyectados fuera de la rampa de cada geometría (como en inversion_covarianza.py)."""
    def __init__(s, D):
        s.g = {}
        for k, x in D.items():
            C = cdist(np.column_stack([x["E"], x["N"]]), np.column_stack([x["E"], x["N"]])); C = x["sigma"] ** 2 * np.exp(-C / x["a"])
            L = cholesky(C, lower=True); g = dict(E=x["E"], N=x["N"], l=x["l"], L=L)
            g["Q"] = np.linalg.qr(s.blanco(g, np.column_stack([np.ones_like(x["E"]), x["E"], x["N"]])))[0]
            g["d"] = s.proy(g, s.blanco(g, x["d"])); s.g[k] = g
        s.d = np.concatenate([g["d"] for g in s.g.values()]); s.chi2_rampa = float(s.d @ s.d)

    @staticmethod
    def blanco(g, x): return solve_triangular(g["L"], x, lower=True, check_finite=False)

    @staticmethod
    def proy(g, x): return x - g["Q"] @ (g["Q"].T @ x)

    def respuesta(s, p, rake):
        """Respuesta blanqueada y proyectada a 1 m de deslizamiento con el rake dado."""
        return np.concatenate([s.proy(g, s.blanco(g, np.einsum("ij,ij->i", desplazamiento(p, rake, g["E"], g["N"]), g["l"]))) for g in s.g.values()])

    def ajuste_lineal(s, p, rake_libre):
        """Deslizamiento (m), rake (°) y residuo para la geometría p."""
        if not rake_libre:
            u = s.respuesta(p, -90.0); sl = min(max(float(u @ s.d) / float(u @ u), 0.0), SLIP_MAX); return sl, -90.0, sl * u - s.d
        U = np.column_stack([s.respuesta(p, 0.0), s.respuesta(p, 90.0)]); c = np.linalg.lstsq(U, s.d, rcond=None)[0]
        sl = float(np.hypot(*c))
        if sl > SLIP_MAX: c *= SLIP_MAX / sl; sl = SLIP_MAX
        return sl, math.degrees(math.atan2(c[1], c[0])), U @ c - s.d


# ----------------------- geometría de los modelos
def trazas():
    """Recta media de cada traza: (punto en km respecto al epicentro, rumbo) y separación respecto al centroide del escenario principal."""
    T = pd.read_csv(OKADA / "covarianza_inversion.csv", encoding="utf-8-sig"); q = T[(T.caso == "C30") & (T.escenario == "N115")].iloc[0]
    c = np.array([q.dE, q.dN]); out = {}
    for cod, (arch, rumbo) in TRAZA.items():
        P = []
        for f in json.loads((FALLAS / arch).read_text("utf-8"))["features"]:
            h = f["geometry"]
            if f["properties"].get("codigo") != cod: continue
            for x in (h["coordinates"] if h["type"] == "MultiLineString" else [h["coordinates"]]):
                x = np.array(x)[:, :2]; x = np.column_stack([(x[:, 0] - EPI[0]) * KL, (x[:, 1] - EPI[1]) * KN])
                for a, b in zip(x[:-1], x[1:]):                         # vértices cada ~0.1 km
                    n = max(int(np.hypot(*(b - a)) / .1), 1); P += [a + (b - a) * i / n for i in range(n)]
                P.append(x[-1])
        P = np.array(P); P = P[np.hypot(*(P - c).T) < 4.0]
        s_ = math.radians(rumbo); us, ud = np.array([math.sin(s_), math.cos(s_)]), np.array([math.cos(s_), -math.sin(s_)])   # rumbo y buzamiento (SO)
        o = float(np.mean((P - c) @ ud)); out[cod] = dict(punto=c + o * ud, rumbo=rumbo, separacion_km=abs(o), lado="SO" if o > 0 else "NE", n_vertices=len(P))
    return out


def parametros(modelo, x, tr):
    """(dE, dN, ztop, rumbo, buzamiento, L, W) a partir de las variables libres x."""
    t_, rumbo, falla, _ = MODELOS[modelo]
    if t_ == "libre":
        if rumbo is None: dE, dN, zt, st, di = x
        else: (dE, dN, zt, di), st = x, rumbo
        return np.array([dE, dN, zt, st, di, L_WC, W_WC])
    a, zt, di = x; s_ = math.radians(rumbo); us, ud = np.array([math.sin(s_), math.cos(s_)]), np.array([math.cos(s_), -math.sin(s_)])
    zc = zt + .5 * W_WC * math.sin(math.radians(di))                      # el plano prolongado corta la superficie en la traza media
    c = tr[falla]["punto"] + a * us + zc / math.tan(math.radians(di)) * ud
    return np.array([c[0], c[1], zt, rumbo, di, L_WC, W_WC])


def limites(modelo):
    t_, rumbo, _, _ = MODELOS[modelo]
    if t_ == "traza": return [(-8, 8), (0.1, 8), (10, 89)]
    return [B_LIBRE[0], B_LIBRE[1], B_LIBRE[2]] + ([(0, 360)] if rumbo is None else []) + [B_LIBRE[4]]


# ----------------------- tareas
_CACHE = {}
def problema(conj):
    if conj not in _CACHE:
        D = preparar(conj); _CACHE[conj] = (Problema(D), D)
    return _CACHE[conj]


def tarea(conj, modelo):
    t0 = time.time(); P, D = problema(conj); tr = trazas(); rk = MODELOS[modelo][3]
    lim = np.array(limites(modelo), float); lo, hi = lim[:, 0], lim[:, 1]; rng = np.random.default_rng(SEMILLA)
    res = lambda x: P.ajuste_lineal(parametros(modelo, x, tr), rk)[2]
    S = sorted((least_squares(res, rng.uniform(lo, hi), bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=80)
                for _ in range(ARRANQUES[MODELOS[modelo][0]])), key=lambda q: q.cost)
    p = parametros(modelo, S[0].x, tr); sl, rake, r = P.ajuste_lineal(p, rk); chi2 = float(r @ r); M0 = MU * p[5] * p[6] * 1e6 * sl
    return dict(conjunto=conj, modelo=modelo, **dict(zip(NOMBRES, p)), rake=rake, slip_m=sl, z_centroide=p[2] + .5 * p[6] * math.sin(math.radians(p[4])),
                Mw=2 / 3 * (math.log10(M0) - 9.1) if M0 > 0 else np.nan, chi2_rampa=P.chi2_rampa, chi2=chi2, dchi2=P.chi2_rampa - chi2,
                n_A=D["A"]["d"].size, n_D=D["D"]["d"].size, en_limite=";".join(n for n, v, a, b in zip(("x1", "x2", "x3", "x4", "x5"), S[0].x, lo, hi) if min(v - a, b - v) < 1e-3 * (b - a)),
                arranques_cerca=float(np.mean([q.cost < 1.01 * S[0].cost for q in S])), t_s=time.time() - t0)


def tarea_tamano(conj, esc):
    """Comprobación con las dimensiones del plano libres y los límites del artículo (LIM de consistencia_detectabilidad.py), rake -90."""
    t0 = time.time(); P, D = problema(conj); lim = np.array(LIM[esc], float); lib = lim[:, 0] < lim[:, 1]; lo, hi = lim[lib, 0], lim[lib, 1]
    def comp(x):
        v = lim[:, 0].copy(); v[lib] = x; return v
    rng = np.random.default_rng(SEMILLA)
    S = sorted((least_squares(lambda x: P.ajuste_lineal(comp(x), False)[2], rng.uniform(lo, hi), bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=80)
                for _ in range(40)), key=lambda q: q.cost)
    p = comp(S[0].x); sl, rake, r = P.ajuste_lineal(p, False); M0 = MU * p[5] * p[6] * 1e6 * sl
    return dict(conjunto=conj, modelo=f"{esc}, dimensiones libres", **dict(zip(NOMBRES, p)), rake=rake, slip_m=sl, z_centroide=p[2] + .5 * p[6] * math.sin(math.radians(p[4])),
                Mw=2 / 3 * (math.log10(M0) - 9.1) if M0 > 0 else np.nan, chi2_rampa=P.chi2_rampa, chi2=float(r @ r), dchi2=P.chi2_rampa - float(r @ r),
                n_A=D["A"]["d"].size, n_D=D["D"]["d"].size, t_s=time.time() - t0)


def tarea_cov(conj):
    _, D = problema(conj)
    return [dict(conjunto=conj, geometria=k, sigma_mm=x["sigma"], a_km=x["a"], n_bloques_cov=x["n_cov"], n_bloques_datos=x["d"].size) for k, x in D.items()]


def prueba():
    """Recuperación de una fuente sintética sin ruido (con la covarianza del conjunto 3+3)."""
    P, _ = problema("3+3"); v = np.array([-1.0, 1.5, 3.5, 295.0, 60.0, L_WC, W_WC]); d0 = P.d
    for rk in (-90.0, -45.0):
        P.d = .3 * (P.respuesta(v, rk)) if rk == -90 else .3 * (math.cos(math.radians(rk)) * P.respuesta(v, 0.0) + math.sin(math.radians(rk)) * P.respuesta(v, 90.0))
        lo, hi = np.array(limites("Rumbo y rake libres")).T; rng = np.random.default_rng(1)
        S = min((least_squares(lambda x: P.ajuste_lineal(parametros("Rumbo y rake libres", x, None), True)[2], rng.uniform(lo, hi), bounds=(lo, hi),
                               x_scale="jac", diff_step=1e-3, max_nfev=80) for _ in range(12)), key=lambda q: q.cost)
        p = parametros("Rumbo y rake libres", S.x, None); print("sintética rake", rk, "->", p[:5].round(2), [round(q, 2) for q in P.ajuste_lineal(p, True)[:2]])
    P.d = d0; tr = trazas(); print({k: {q: (np.round(v, 2) if isinstance(v, np.ndarray) else v) for q, v in x.items()} for k, x in tr.items()})
    for m in ("AR-43-d en traza, NE", "AR-43-d en traza, SO, rake libre"):          # el plano prolongado debe pasar por la traza media
        p = parametros(m, np.array([0.0, 2.0, 60.0]), tr); s_ = math.radians(p[3]); ud = np.array([math.cos(s_), -math.sin(s_)])
        zc = p[2] + .5 * p[6] * math.sin(math.radians(p[4])); sup = p[:2] - zc / math.tan(math.radians(p[4])) * ud
        print(m, "corte con la superficie a", round(float(np.hypot(*(sup - tr["AR-43-d"]["punto"]))), 4), "km de la traza media (en el rumbo)")


def resumen(T):
    """Tabla 17: parámetros del 3+3 y mejora de chi2 en los cuatro conjuntos; % de la mejora del rumbo libre."""
    q = T[T.modelo.isin(MODELOS)].copy(); q["pct_libre"] = 100 * q.dchi2 / q.conjunto.map(q[q.modelo == "Rumbo libre"].set_index("conjunto").dchi2)
    A = q[q.conjunto == "3+3"].set_index("modelo").loc[list(MODELOS), ["strike", "dip", "rake", "z_centroide", "Mw"]]
    B = q.pivot(index="modelo", columns="conjunto", values="dchi2").loc[list(MODELOS), list(CONJUNTOS)]
    C = q.pivot(index="modelo", columns="conjunto", values="pct_libre").loc[list(MODELOS), list(CONJUNTOS)].add_prefix("% ")
    with pd.option_context("display.width", 220): print(pd.concat([A.round(1), B.round(0), C.round(0)], axis=1).to_string())


if __name__ == "__main__":
    if not (OKADA / "covarianza_inversion.csv").exists(): raise SystemExit(f"Falta {OKADA / 'covarianza_inversion.csv'}: ejecute antes okada_pyrocko/inversion_covarianza.py")
    if "prueba" in sys.argv: prueba(); sys.exit()
    t0 = time.time(); filas, cov = [], []
    with ProcessPoolExecutor(4) as ex:
        F = [ex.submit(tarea, c, m) for c in CONJUNTOS for m in MODELOS] + [ex.submit(tarea_tamano, "24d", e) for e in ("N115", "libre")] \
            + [ex.submit(tarea_cov, c) for c in CONJUNTOS]
        for f in as_completed(F):
            r = f.result()
            if isinstance(r, list): cov += r
            else: filas.append(r); print(f"[{time.time() - t0:.0f} s] {r['conjunto']} {r['modelo']}: dchi2 = {r['dchi2']:.0f}", flush=True)
    T = pd.DataFrame(filas).sort_values(["conjunto", "modelo"]); T.to_csv(SALIDA / "licsar_inversion.csv", index=False, float_format="%.4g", encoding="utf-8-sig")
    K = pd.DataFrame(cov).sort_values(["conjunto", "geometria"]); K.to_csv(SALIDA / "licsar_covarianza.csv", index=False, float_format="%.4g", encoding="utf-8-sig")
    print(K.round(2).to_string()); print(T[~T.modelo.isin(MODELOS)].round(2).T.to_string()); resumen(T)
    print({k: (round(v["separacion_km"], 2), v["lado"], v["n_vertices"]) for k, v in trazas().items()}, "(separación de la traza media, km)")
