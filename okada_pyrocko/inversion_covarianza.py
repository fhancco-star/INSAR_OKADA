# %% [markdown]
# # Inversión de Okada con la covarianza espacial completa del ruido
# Mismos datos, límites, rake (-90) y rampas que inversion_okada_pyrocko.py; solo cambia C_d en (d - Gm)^T C_d^-1 (d - Gm):
#   diagonal : sigma^2 de la zona estable (la del artículo; sirve de control, debe reproducir resultados_okada.csv)
#   C30      : C(r) = s2 exp(-r/a) del par cosísmico de cada geometría, ajuste hasta 30 km (Tabla 9 del artículo)
#   C20, C40 : lo mismo con el semivariograma ajustado hasta 20 y 40 km (sensibilidad)
#   control  : covarianza de los pares de control (asc.: ajuste hasta 40 km, porque hasta 30 km no tiene meseta)
# Los dos pares se tratan como independientes entre sí. Búsqueda multiarranque con bloques de ~0.9 km (covarianza agregada exacta) y
# ajuste final con los bloques de ~0.45 km del artículo. El deslizamiento y las rampas se resuelven linealmente en cada evaluación.
# Incertidumbre (C30): muestreo de conjunto (stretch move; Goodman y Weare, 2010) con temperaturas en paralelo, para poder pasar de una
# solución a otra, y distribuciones previas uniformes dentro de los límites; dos corridas independientes por escenario.
# Escenarios del artículo: N115 (AR-43-d Colihuire-Huatajcucho, principal) y N131 (AR-43-h Hualca Hualca-Jatun Rumi), los dos con buzamiento
# hacia el suroeste. Solo en los CSV: N295 y N311 (los mismos rumbos con buzamiento contrario), N165 (supuesto anterior) y rumbo libre.
# N115_WC y N131_WC: los dos escenarios con el tamaño de plano de Wells y Coppersmith (1994).
# Pruebas nulas, sobre una biblioteca de fuentes N115: (a) ruido sintético sin fuente con la covarianza supuesta; (b) ruido real: pares de
# control y ventanas del par cosísmico a más de 30 km del epicentro, con los dos signos.
# Salidas (en la subcarpeta salida/): covarianza_inversion.csv, covarianza_nula.csv, covarianza_muestreo.csv, covarianza_muestras.npz, covarianza_modos.csv, covarianza_nula_real.csv,
#   covarianza_nula_cerca.csv, covarianza_bic.csv, covarianza_lobulo.csv,
#   okada_covarianza_escenarios.{png,pdf} (Figura 8 del artículo)
# Ejecutar tras inversion_okada_pyrocko.py y pares_control/{pares_control,covarianza_ruido}.py; antes de consistencia_detectabilidad.py.
# Uso: python inversion_covarianza.py [ajustes | bic | figura | reales | muestreo | prueba]   (sin argumento: las cuatro primeras)

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, math, time, json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from consistencia_detectabilidad import datos, vector_los, desplazamiento, rms_con, preparar, LIM, NOMBRES, MU, SEMILLA, SALIDA, BASE as CARPETA
import sys as _sys
_sys.path.insert(0, str((Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()).parent))
import idioma_figuras  # noqa: F401  IDIOMA=en: figuras en inglés, con sufijo _en (ver idioma_figuras.py)

CONTROL = CARPETA.parent / "pares_control" / "salida"
COV = CONTROL / "covarianza_ruido_detalle.csv"
LIMITES = {"N165": [(-10, 10), (-10, 10), (0.1, 8), (165, 165), (45, 65), (3, 27), (1, 12)], **LIM}
LIMITES["libre_S"] = [*LIM["libre"][:3], (0, 180), *LIM["libre"][4:]]      # buzamiento hacia el sur
LIMITES["libre_N"] = [*LIM["libre"][:3], (180, 360), *LIM["libre"][4:]]    # buzamiento hacia el norte
LIMITES["N131"] = [*LIM["N115"][:3], (131, 131), *LIM["N115"][4:]]         # rumbo de la AR-43-h, buzamiento hacia el SO
LIMITES["N295"] = [*LIM["N115"][:3], (295, 295), *LIM["N115"][4:]]         # los mismos rumbos con buzamiento contrario (sensibilidad):
LIMITES["N311"] = [*LIM["N115"][:3], (311, 311), *LIM["N115"][4:]]         # el mapa no indica hacia dónde buza la AR-43-h
L_WC, W_WC = 10 ** (-2.44 + .59 * 5.35), 10 ** (-1.01 + .32 * 5.35)       # 5.2 y 5.0 km: Wells y Coppersmith (1994), todos los tipos, Mw 5.35
for _e in ("N115", "N131"): LIMITES[_e + "_WC"] = [*LIMITES[_e][:5], (L_WC, L_WC), (W_WC, W_WC)]      # comprobación: tamaño del plano fijo
BASE = {"N165": (7, 10)}
FALLAS = CARPETA.parent / "figuras" / "datos"      # trazas digitalizadas de INGEMMET (2015)
ARRANQUES = {"N165": 40, "N115": 40, "N131": 40, "N295": 40, "N311": 40, "N115_WC": 40, "N131_WC": 40, "libre": 120}
SLIP_MAX = 3.0
CASOS = {"diagonal": None, "C30": ("cosísmico", 30, 30), "C20": ("cosísmico", 20, 20), "C40": ("cosísmico", 40, 40), "control": ("control", 40, 30)}


def covarianza(caso, k):
    """(sigma mm, a km) de la geometría k; None si diagonal."""
    if CASOS[caso] is None: return None
    tipo, ra, rd = CASOS[caso]; T = pd.read_csv(COV, encoding="utf-8-sig")
    f = T[(T.geometria == {"A": "Ascendente", "D": "Descendente"}[k]) & (T.par == tipo) & (T.r_max_km == (ra if k == "A" else rd))].iloc[0]
    return float(f.sigma_mm), float(f.a_km)


class Problema:
    """Datos blanqueados con C_d y proyectados fuera de la rampa; gruesa=True agrega los bloques de 2x2 (gruesa=n, de nxn)."""
    def __init__(s, caso, gruesa, bloques=None, geos="AD"):
        s.g = {}; n_ag = 2 if gruesa is True else int(gruesa)
        for k in geos:
            d, E, N, sg = datos(k) if bloques is None else bloques[k]; cv = covarianza(caso, k)
            if gruesa:
                ix = np.round((E - E.min()) / .433).astype(int) // n_ag; iy = np.round((N - N.min()) / .447).astype(int) // n_ag
                id_ = iy * 10000 + ix; o = np.argsort(id_, kind="stable"); ini = np.unique(id_[o], return_index=True)[1]; c = np.diff(np.r_[ini, d.size])
                ag = lambda x: np.add.reduceat(x[o], ini) / c
            if cv is None:
                L = sg / np.sqrt(c) if gruesa else np.full(d.size, sg)
            else:
                C = cdist(np.column_stack([E, N]), np.column_stack([E, N])); C /= -cv[1]; np.exp(C, out=C); C *= cv[0] ** 2
                if gruesa:
                    C = np.add.reduceat(np.add.reduceat(C[np.ix_(o, o)], ini, axis=0), ini, axis=1) / np.outer(c, c)
                L = np.asfortranarray(cholesky(C, lower=True, overwrite_a=True, check_finite=False)); del C
            if gruesa: d, E, N = ag(d), ag(E), ag(N)
            g = dict(E=E, N=N, L=L, l=vector_los(k), n=d.size)
            g["Q"] = np.linalg.qr(s.blanco(g, np.column_stack([np.ones_like(E), E, N])))[0]
            g["d"] = s.proy(g, s.blanco(g, d)); s.g[k] = g
        s.d = np.concatenate([g["d"] for g in s.g.values()]); s.chi2_rampa = float(s.d @ s.d)

    @staticmethod
    def blanco(g, x):
        L = g["L"]
        if L.ndim == 1: return (x.T / L).T
        return solve_triangular(L, x, lower=True, check_finite=False)

    @staticmethod
    def proy(g, x): return x - g["Q"] @ (g["Q"].T @ x)

    def unitario(s, p):
        return np.concatenate([s.proy(g, s.blanco(g, desplazamiento(p, -90.0, g["E"], g["N"]) @ g["l"])) for g in s.g.values()])

    def unitarios(s, M):
        """Como unitario(), para varias fuentes a la vez (columnas)."""
        return np.concatenate([s.proy(g, s.blanco(g, np.column_stack([desplazamiento(p, -90.0, g["E"], g["N"]) @ g["l"] for p in M]))) for g in s.g.values()])

    def slip(s, u): return min(max(float(u @ s.d) / float(u @ u), 0.0), SLIP_MAX)


def ajustar(caso, esc, n_arr, grueso, fino=None, d=None):
    """Multiarranque en la malla gruesa y ajuste final (4 mejores) en la fina."""
    lim = np.array(LIMITES[esc], float); lib = lim[:, 0] < lim[:, 1]; b = BASE.get(esc)
    def comp(x): p = lim[:, 0].copy(); p[lib] = x; return p
    def resid(x, P):
        p = comp(x); u = P.unitario(p); r = P.slip(u) * u - P.d
        if b: z = p[2] + p[6] * math.sin(math.radians(p[4])); r = np.r_[r, 1e3 * (max(0., b[0] - z) + max(0., z - b[1]))]
        return r
    lo, hi = lim[lib, 0], lim[lib, 1]; rng = np.random.default_rng(SEMILLA); S = []
    for _ in range(n_arr):
        S.append(least_squares(resid, rng.uniform(lo, hi), args=(grueso,), bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=80))
    S.sort(key=lambda q: q.cost)
    if fino is None: return comp(S[0].x), S
    sel = []
    for q in S:                                   # mejores soluciones distintas
        if all(np.abs((q.x - w.x) / (hi - lo)).max() > .02 for w in sel): sel.append(q)
        if len(sel) == 4: break
    F = [least_squares(resid, np.clip(q.x, lo, hi), args=(fino,), bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=60) for q in sel]
    m = min(F, key=lambda q: q.cost); return comp(m.x), S


def tarea_ajuste(caso, esc, n_arr, geos="AD"):
    """Ajuste con las geometrías de `geos`; los RMS se calculan en las dos, con la fuente fija y una rampa por mínimos cuadrados ordinarios."""
    t = time.time(); G = Problema(caso, True, geos=geos); F = Problema(caso, False, geos=geos)
    p, S = ajustar(caso, esc, n_arr, G, F)
    u = F.unitario(p); s = F.slip(u); r = s * u - F.d; chi2 = float(r @ r); M0 = MU * p[5] * p[6] * 1e6 * s
    lim = np.array(LIMITES[esc], float); lib = lim[:, 0] < lim[:, 1]
    npar = int(lib.sum()) + 1 + 3 * len(geos); i = F.g["A"]["n"] if "A" in geos else 0
    cerca = np.mean([q.cost < 1.01 * S[0].cost for q in S])
    return "ajuste", dict(caso=caso, escenario=esc, geometrias=geos, **dict(zip(NOMBRES, p)), zbase=p[2] + p[6] * math.sin(math.radians(p[4])),
                z_centroide=p[2] + .5 * p[6] * math.sin(math.radians(p[4])), slip_m=s, err_slip_m=1 / math.sqrt(u @ u), M0=M0,
                Mw=2 / 3 * (math.log10(M0) - 9.1) if M0 > 0 else np.nan, rampa_A=rms_con("A"), rms_A=rms_con("A", p, s), rampa_D=rms_con("D"),
                rms_D=rms_con("D", p, s), chi2_rampa=F.chi2_rampa, chi2=chi2, dchi2=F.chi2_rampa - chi2, chi2_red=chi2 / (F.d.size - npar),
                chi2_red_A=float(r[:i] @ r[:i]) / i if i else np.nan, chi2_red_D=float(r[i:] @ r[i:]) / (r.size - i) if r.size > i else np.nan,
                en_limite=";".join([n for n, v, (a, c), f in zip(NOMBRES, p, lim, lib) if f and min(v - a, c - v) < 1e-3 * (c - a)] + ["slip"] * (s > .999 * SLIP_MAX)),
                arranques_cerca=cerca, t_s=time.time() - t)


def tarea_muestreo(caso, esc, corrida, pasos, n_cam=20, n_temp=10, razon=1.75):
    """Muestreo de conjunto con temperaturas en paralelo de (parámetros libres, deslizamiento); devuelve la segunda mitad (T = 1)."""
    t = time.time(); P = Problema(caso, 4); lim = np.array(LIMITES[esc], float); lib = lim[:, 0] < lim[:, 1]      # bloques de ~1.8 km
    lo, hi = np.r_[lim[lib, 0], 0.0], np.r_[lim[lib, 1], SLIP_MAX]; rng = np.random.default_rng(SEMILLA + corrida); nd = lo.size
    circ = np.r_[np.array(NOMBRES)[lib] == "strike", False]; beta = razon ** -np.arange(n_temp); dd = float(P.d @ P.d)
    def ll(Y):
        """log-verosimilitud de las filas de Y (-inf fuera de los límites)."""
        v = np.full(len(Y), -np.inf); ok = np.all((Y >= lo) & (Y <= hi), axis=1)
        if ok.any():
            M = np.tile(lim[:, 0], (ok.sum(), 1)); M[:, lib] = Y[ok, :-1]; U = P.unitarios(M); a = Y[ok, -1]
            v[ok] = -.5 * (dd - 2 * a * (P.d @ U) + a ** 2 * np.einsum("ij,ij->j", U, U))
        return v
    X = rng.uniform(lo, hi, (n_temp, n_cam, nd)); V = ll(X.reshape(-1, nd)).reshape(n_temp, n_cam)      # arranque disperso en toda la caja
    cad = np.empty((pasos, n_cam, nd)); vc = np.empty((pasos, n_cam)); acep = 0; camb = np.zeros(n_temp - 1); mit = n_cam // 2
    for i in range(pasos):
        for a, b in ((slice(0, mit), slice(mit, None)), (slice(mit, None), slice(0, mit))):
            z = (rng.random((n_temp, mit)) + 1) ** 2 / 2; o = X[:, b][np.arange(n_temp)[:, None], rng.integers(mit, size=(n_temp, mit))]
            Y = o + z[..., None] * (X[:, a] - o); Y[..., circ] %= 360; W = ll(Y.reshape(-1, nd)).reshape(n_temp, mit)
            si = np.log(rng.random((n_temp, mit))) < (nd - 1) * np.log(z) + beta[:, None] * (W - V[:, a])
            X[:, a] = np.where(si[..., None], Y, X[:, a]); V[:, a] = np.where(si, W, V[:, a]); acep += si[0].sum()
        for q in range(n_temp - 1, 0, -1):                        # intercambio entre temperaturas vecinas
            pm = rng.permutation(n_cam); si = np.log(rng.random(n_cam)) < (beta[q - 1] - beta[q]) * (V[q, pm] - V[q - 1]); camb[q - 1] += si.mean()
            x, v = X[q - 1, si].copy(), V[q - 1, si].copy(); X[q - 1, si], V[q - 1, si] = X[q, pm[si]], V[q, pm[si]]; X[q, pm[si]], V[q, pm[si]] = x, v
        cad[i] = X[0]; vc[i] = V[0]
        if i == 99: print(f"   {esc} {corrida}: 100 pasos en {time.time() - t:.0f} s", flush=True)
    print(f"   muestreo {caso} {esc} corrida {corrida}: aceptación {acep / pasos / n_cam:.2f}, intercambios {np.round(camb / pasos, 2)}, {time.time() - t:.0f} s", flush=True)
    return "muestras", (esc, corrida, cad[pasos // 2:], vc[pasos // 2:])


def ventana(tipo, c0, c1):
    """Bloques a menos de 30 km de (c0, c1), con las máscaras del artículo (coherencia > 0.6, a más de 5 km de los volcanes)."""
    z = np.load(CONTROL / "bloques_control.npz"); out = {}
    for k in "AD":
        b = {q.split("_")[2]: z[q] for q in z.files if q.startswith(f"{k}_{tipo[:3]}")}
        m = np.isfinite(b["los"]) & (b["coh"] > .6) & (b["dv"] > 5) & (np.hypot(b["E"] - c0, b["N"] - c1) < 30)
        out[k] = (b["los"][m], b["E"][m] - c0, b["N"][m] - c1, 1.0)
    return out


def tarea_real(tipo, caso, c0, c1, n_fuentes=3000, cerca=None):
    """Mayor mejora de chi2 de la biblioteca N115 en una ventana de datos reales, con hundimiento (+) y con el signo invertido (-), y posición
    de la fuente que la da (km al este y al norte del epicentro del IGP). cerca = (E, N, radio): solo fuentes con el centro en ese círculo."""
    P = Problema(caso, True, ventana(tipo, c0, c1)); lim = np.array(LIMITES["N115"], float); rng = np.random.default_rng(SEMILLA + 77)
    M = lim[:, 0] + rng.random((n_fuentes, 7)) * (lim[:, 1] - lim[:, 0]); r = []
    if cerca:
        q, w = cerca[2] * np.sqrt(rng.random(n_fuentes)), 2 * np.pi * rng.random(n_fuentes); M[:, 0], M[:, 1] = cerca[0] - c0 + q * np.sin(w), cerca[1] - c1 + q * np.cos(w)
    for i in range(0, n_fuentes, 100):
        U = P.unitarios(M[i:i + 100]); r.append((P.d @ U) / np.sqrt(np.einsum("ij,ij->j", U, U)))
    r = np.concatenate(r)
    return "real", dict(par=tipo, covarianza=caso, E0=c0, N0=c1, nA=P.g["A"]["n"], nD=P.g["D"]["n"], chi2_red_rampa=P.chi2_rampa / P.d.size,
                        dchi2_hundimiento=max(r.max(), 0) ** 2, dchi2_levantamiento=max(-r.min(), 0) ** 2,
                        E_hund=c0 + M[r.argmax(), 0], N_hund=c1 + M[r.argmax(), 1], E_lev=c0 + M[r.argmin(), 0], N_lev=c1 + M[r.argmin(), 1])


def tarea_nula(caso, pesos, n_fuentes, n_ruido):
    """Ruido sin fuente con la covarianza de `caso`, ajustado con los pesos de `pesos`: distribución de la mayor mejora de chi2."""
    P = Problema(pesos, True); C = P if pesos == caso else Problema(caso, True); lim = np.array(LIMITES["N115"], float)
    rng = np.random.default_rng(SEMILLA + 77); U = np.empty((n_fuentes, P.d.size), "float32")
    for i in range(n_fuentes):
        u = P.unitario(lim[:, 0] + rng.random(7) * (lim[:, 1] - lim[:, 0])); U[i] = u / np.linalg.norm(u)
    mej = lambda y: np.maximum(U @ y.astype("float32"), 0).max(axis=0) ** 2
    Y = []
    for k in "AD":
        w = rng.standard_normal((P.g[k]["n"], n_ruido))
        Y.append(P.proy(P.g[k], P.blanco(P.g[k], C.g[k]["L"] @ w)))
    Y = np.concatenate(Y); m = mej(Y); tot = (Y ** 2).sum(axis=0); obs = float(mej(P.d[:, None])[0])
    return "nula", dict(ruido=caso, pesos=pesos, n_fuentes=n_fuentes, n_ruido=n_ruido, obs_dchi2=obs, ruido_med=np.median(m), ruido_p95=np.percentile(m, 95),
                        ruido_max=m.max(), p=float((1 + (m >= obs).sum()) / (1 + n_ruido)), obs_mejora_rel=obs / P.chi2_rampa,
                        ruido_mejora_rel_med=float(np.median(m / tot)), ruido_mejora_rel_p95=float(np.percentile(m / tot, 95)), p_rel=float((1 + (m / tot >= obs / P.chi2_rampa).sum()) / (1 + n_ruido)))


def derivadas(esc, X):
    lim = np.array(LIMITES[esc], float); lib = lim[:, 0] < lim[:, 1]; M = np.tile(lim[:, 0], (len(X), 1)); M[:, lib] = X[:, :-1]
    s = np.sin(np.radians(M[:, 4])); D = pd.DataFrame(M, columns=NOMBRES); D["slip_m"] = X[:, -1]
    D["z_centroide"] = M[:, 2] + .5 * M[:, 6] * s; D["zbase"] = M[:, 2] + M[:, 6] * s
    D["Mw"] = 2 / 3 * (np.log10(np.maximum(MU * M[:, 5] * M[:, 6] * 1e6 * X[:, -1], 1)) - 9.1); return D


def prueba():
    """Recuperación de una fuente sintética sin ruido y equivalencia de la agregación."""
    P = Problema("C30", True); v = np.array([-1.2, 1.4, 4.5, 115, 45, 5, 4.0]); d0 = P.d.copy(); P.d = .4 * P.unitario(v)
    p, _ = ajustar("C30", "N115", 10, P); print("sintética:", v, 0.4, "->", p.round(2), round(P.slip(P.unitario(p)), 3)); P.d = d0
    t = time.time()
    for _ in range(50): P.unitario(v)
    print("bloques gruesos", {k: g["n"] for k, g in P.g.items()}, "ms/evaluación", round((time.time() - t) * 20, 1))
    t = time.time(); F = Problema("C30", False); print("preparar fina s", round(time.time() - t, 1)); t = time.time()
    for _ in range(10): F.unitario(v)
    print("ms/evaluación fina", round((time.time() - t) * 100, 1)); print("chi2 rampa / n: gruesa", P.chi2_rampa / P.d.size, "fina", F.chi2_rampa / F.d.size)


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


def norte_y_escala(ax, km, lat, loc_norte="upper right", loc_escala="lower right", tam=8):
    """Flecha del norte y barra de escala de dos tramos (km en total, como la de la Figura 5), en un panel en longitud/latitud con los límites ya fijados."""
    from matplotlib.patches import Rectangle
    flecha_norte(ax, tam + .5, loc_norte)
    ax.apply_aspect(); x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); caja_ax = ax.get_window_extent(); pt = (y1 - y0) / (caja_ax.height * 72 / ax.figure.dpi)   # grados por punto
    lx = km / 2 / (111.32 * math.cos(math.radians(lat))); xe = x0 + 9.3 * (x1 - x0) / (caja_ax.width * 72 / ax.figure.dpi) if "left" in loc_escala else x1 - .075 * (x1 - x0) - 2 * lx
    ye, alto = y0 + 3.2 * pt, .62 * tam * pt   # 9.3 y 3.2 puntos (3.3 y 1.1 mm) a los bordes, como en la Figura 4
    for i, c in enumerate("kw"): ax.add_patch(Rectangle((xe + i * lx, ye), lx, alto, fc=c, ec="k", lw=.1 * tam, zorder=8))
    for i, t in enumerate(("0", f"{km / 2:g}", f"{km:g} km")):
        ax.text(xe + i * lx, ye + alto + .32 * tam * pt, t, ha="center", va="bottom", fontsize=tam, zorder=8, bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=.7))


def figura(caso="C30", ventana=(-71.845, -71.672, -15.845, -15.731)):
    """Figura 8: observado, modelo (con rampa) y residual de los dos escenarios del artículo, (a) N115 y (b) N131, con la traza de cada falla."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Polygon; from matplotlib.lines import Line2D
    ESC = (("N115", "AR-43-d", "#c1121f", "Colihuire–Huatajcucho"), ("N131", "AR-43-h", "#7b2cbf", "Hualca Hualca–Jatun Rumi"))
    T = pd.read_csv(SALIDA / "covarianza_inversion.csv", encoding="utf-8-sig"); T = T[T.caso == caso].set_index("escenario")
    trazas = {e[1]: [] for e in ESC}
    for f in ("falla_AR43d_colihuire_huatajcucho.geojson", "fallas_cercanas_epicentro.geojson"):
        for q in json.loads((FALLAS / f).read_text("utf-8"))["features"]:
            c, h = q["properties"].get("codigo"), q["geometry"]
            if c in trazas: trazas[c] += [np.array(x)[:, :2] for x in (h["coordinates"] if h["type"] == "MultiLineString" else [h["coordinates"]])]
    lon0, lat0 = -71.75, -15.80; kl = 111.32 * math.cos(math.radians(lat0)); geo = lambda E, N: (lon0 + np.asarray(E) / kl, lat0 + np.asarray(N) / 110.54)
    x0, x1, y0, y1 = ventana; lim = 15.0; M = {}
    with plt.rc_context({"font.size": 7.5, "axes.linewidth": .6, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.2, "ytick.major.size": 2.2}):
        W, izq, der, dx, dy = 6.3, .74, .05, .07, .07; ax_w = (W - izq - der - 2 * dx) / 3; ax_h = ax_w * (y1 - y0) * 110.54 / ((x1 - x0) * kl)
        H = 4 * ax_h + 2 * dy + .40 + .78 + .98; fig = plt.figure(figsize=(W, H)); arriba = H - .40
        for b, (e, cod, col, nom) in enumerate(ESC):
            y_b = arriba - b * (2 * ax_h + dy + .78); q = T.loc[e]; p = q[NOMBRES].to_numpy(float)
            s, di = math.radians(p[3]), math.radians(p[4]); us = np.array([math.sin(s), math.cos(s)]); ud = np.array([math.cos(s), -math.sin(s)]); h = p[6] * math.cos(di)
            u, v = p[:2] - .5 * h * ud, p[:2] + .5 * h * ud; esq = np.array([u - .5 * p[5] * us, u + .5 * p[5] * us, v + .5 * p[5] * us, v - .5 * p[5] * us]); esq = np.column_stack(geo(esq[:, 0], esq[:, 1]))
            fig.text(izq / W, (y_b + .22) / H, f"({'ab'[b]}) Falla {nom}: rumbo {p[3]:.0f}°, buzamiento {p[4]:.0f}°", fontsize=8.6, fontweight="bold", va="bottom")
            fig.add_artist(Line2D([izq / W, 1 - der / W], [(y_b + .19) / H] * 2, color=col, lw=1.2))
            for i, (k, geom) in enumerate((("A", "Ascendente"), ("D", "Descendente"))):
                d, E, N, _ = datos(k); R = np.column_stack([np.ones_like(E), E, N]); m = desplazamiento(p, -90.0, E, N, q.slip_m) @ vector_los(k); m = m + R @ np.linalg.lstsq(R, d - m, rcond=None)[0]
                lo, la = geo(E, N); den = (lo > x0) & (lo < x1) & (la > y0) & (la < y1); M[e, k] = m[den]
                for j, (tit, val) in enumerate((("Observado", d), ("Modelo (con rampa)", m), ("Residual", d - m))):
                    ax = fig.add_axes([(izq + j * (ax_w + dx)) / W, (y_b - (i + 1) * ax_h - i * dy) / H, ax_w / W, ax_h / H]); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_facecolor("0.80")   # gris: sin datos (el blanco es el cero)
                    sc = ax.scatter(lo[den], la[den], c=val[den], s=(0.47 / ((x1 - x0) * kl) * ax_w * 72 * 1.04) ** 2, cmap="RdBu", vmin=-lim, vmax=lim, marker="s", linewidths=0, rasterized=True)
                    for t in trazas[cod]: ax.plot(t[:, 0], t[:, 1], color="w", lw=2.4); ax.plot(t[:, 0], t[:, 1], color=col, lw=1.3)
                    if j: ax.add_patch(Polygon(esq, closed=True, fill=False, ec="w", lw=3, zorder=4)); ax.add_patch(Polygon(esq, closed=True, fill=False, ec="k", lw=1.1, zorder=4)); ax.plot(esq[:2, 0], esq[:2, 1], color="k", lw=2.4, zorder=4, solid_capstyle="butt")
                    if j == 2: ax.text(.03, .955, f"RMS {q['rms_' + k]:.1f} mm", transform=ax.transAxes, fontsize=6.8, va="top", bbox=dict(boxstyle="round,pad=0.25", fc="w", ec="0.6", lw=.4))
                    ax.plot(lon0, lat0, marker="*", ms=9, mfc="gold", mec="k", mew=.6, ls="", zorder=5); norte_y_escala(ax, 4, lat0, loc_escala="lower left", tam=5.5)
                    ax.set_xticks([-71.82, -71.78, -71.74, -71.70]); ax.set_yticks([-15.82, -15.78, -15.74]); ax.xaxis.set_major_formatter("{x:.2f}"); ax.yaxis.set_major_formatter("{x:.2f}"); ax.tick_params(labelsize=6.5, pad=1.8, labelbottom=i == 1, labelleft=j == 0)
                    if i == 0: ax.set_title(tit, fontsize=7.6, pad=2.5)
                    if j == 0: ax.set_ylabel(f"{geom}\nLatitud (°)", fontsize=7.3, labelpad=2)
                    if i == 1: ax.set_xlabel("Longitud (°)", fontsize=7.3, labelpad=1.5)
        cb = fig.colorbar(sc, cax=fig.add_axes([.32, .53 / H, .45, .09 / H]), orientation="horizontal", ticks=[-15, -10, -5, 0, 5, 10, 15]); cb.ax.tick_params(labelsize=6.5, pad=1.5); cb.set_label("LOS (mm)", fontsize=7.2, labelpad=1)
        fig.legend(handles=[Line2D([], [], marker="*", ms=8, mfc="gold", mec="k", mew=.6, ls="", label="Epicentro IGP"), Line2D([], [], marker="s", ms=5, mfc="w", mec="k", ls="", label="Plano ajustado"), Patch(fc="0.80", ec="0.5", lw=.4, label="Sin datos")]
                   + [Line2D([], [], color=c, lw=1.4, label=f"Falla {n}") for _, _, c, n in ESC], loc="lower center", ncol=5, handlelength=1.4, fontsize=6.8, frameon=False, bbox_to_anchor=(.52, -.004), handletextpad=.5, columnspacing=.9)
        for x in ("png", "pdf"): fig.savefig(SALIDA / f"okada_covarianza_escenarios.{x}", dpi=350)
        plt.close(fig)
    print(f"escala +-{lim:.1f} mm; diferencia máxima entre los dos modelos en la ventana (mm):", {k: round(float(np.abs(M["N115", k] - M["N131", k]).max()), 2) for k in "AD"}, "| ventana km:", round((x1 - x0) * kl, 1), round((y1 - y0) * 110.54, 1), "| fig cm", round(W * 2.54, 1), round(H * 2.54, 1), "panel", round(ax_w, 2), round(ax_h, 2))


def correr(T, n=4):
    t0 = time.time(); R = {}
    with ProcessPoolExecutor(n) as ex:
        for f in as_completed([ex.submit(*a) for a in T]):
            k, v = f.result(); R.setdefault(k, []).append(v); print(f"[{time.time() - t0:.0f} s] {k} {len(R[k])}", flush=True)
    return R


def guardar(df, nombre, orden):
    df = df.sort_values(orden); df.to_csv(SALIDA / nombre, index=False, float_format="%.5g", encoding="utf-8-sig"); print(df.round(3).T.to_string() if len(df.columns) > 12 else df.round(3).to_string(), flush=True)


def lobulos(M0=1.35e17, rumbo=115., buz=40.):
    """Subsidencia máxima (mm) y diámetro equivalente (km) del área con más de la mitad de ella, según la profundidad y el tamaño del plano."""
    g = np.arange(-20, 20.01, .1); E, N = np.meshgrid(g, g); filas = []
    for z in (3., 5., 7.2, 11.):
        for L, W in ((1.03, 1.37), (L_WC, W_WC)):
            p = (0, 0, z - .5 * W * math.sin(math.radians(buz)), rumbo, buz, L, W); u = -desplazamiento(p, -90., E, N, M0 / (MU * L * W * 1e6))[:, 2]
            filas.append(dict(z_centroide=z, L=L, W=W, subsidencia_mm=u.max(), diametro_km=2 * math.sqrt((u > .5 * u.max()).sum() * .01 / math.pi)))
    guardar(pd.DataFrame(filas), "covarianza_lobulo.csv", ["z_centroide", "L"])


def bic():
    """Criterio de información bayesiano (Schwarz, 1978) de los escenarios de covarianza_inversion.csv: chi2 + k ln(n), con la misma C_d para todos.
    k = parámetros libres del plano + deslizamiento + 6 de las rampas. Supone que C_d describe bien el ruido, y el ruido real se aparta de ella."""
    n = sum(datos(k)[0].size for k in "AD"); T = pd.read_csv(SALIDA / "covarianza_inversion.csv", encoding="utf-8-sig"); filas = []
    for c, q in T[T.caso != "diagonal"].groupby("caso"):
        d = {"rampas": (6, 0.0), **{r.escenario: (7 + sum(a < b for a, b in LIMITES[r.escenario]), r.dchi2) for r in q.itertuples()}}
        B = {e: k * math.log(n) - v for e, (k, v) in d.items()}
        filas += [dict(caso=c, escenario=e, n_datos=n, n_parametros=k, dchi2=v, dBIC_N115=B[e] - B["N115"], dBIC_minimo=B[e] - min(B.values())) for e, (k, v) in d.items()]
    guardar(pd.DataFrame(filas), "covarianza_bic.csv", ["caso", "dBIC_minimo"])


if __name__ == "__main__":
    for r, s in ((COV, "covarianza_ruido.py"), (CONTROL / "bloques_control.npz", "pares_control.py")):
        if not r.exists(): raise SystemExit(f"Falta {r.name}: ejecute antes pares_control/{s}")
    preparar(); que = sys.argv[1:] or ["ajustes", "figura", "reales", "muestreo"]
    if "prueba" in que: prueba()
    if "ajustes" in que:
        R = correr([(tarea_ajuste, c, e, ARRANQUES[e]) for e in ("libre", "N115", "N131", "N165") for c in CASOS] + [(tarea_ajuste, "C30", e, ARRANQUES[e]) for e in ("N295", "N311", "N115_WC", "N131_WC")]
                   + [(tarea_nula, "C30", "C30", 4000, 2000), (tarea_nula, "C30", "diagonal", 4000, 2000), (tarea_nula, "control", "control", 4000, 2000)])
        guardar(pd.DataFrame(R["ajuste"]), "covarianza_inversion.csv", ["escenario", "caso"]); guardar(pd.DataFrame(R["nula"]), "covarianza_nula.csv", ["ruido", "pesos"])
    if "ajustes" in que or "bic" in que: bic(); lobulos()
    if "figura" in que: figura()
    if "reales" in que:
        T = []; ref = ventana("cosísmico", 0, 0)
        for tipo, caso in (("cosísmico", "C30"), ("control", "control")):
            for a in np.arange(-60, 61, 10.):
                for b in np.arange(-60, 91, 10.):
                    if tipo == "cosísmico" and 0 < math.hypot(a, b) <= 30: continue
                    v = ventana(tipo, a, b)
                    if all(v[k][0].size >= .5 * ref[k][0].size for k in "AD"): T.append((tarea_real, tipo, caso, a, b))
        print("ventanas reales:", len(T), flush=True); R = correr(T)
        guardar(pd.DataFrame(R["real"]), "covarianza_nula_real.csv", ["par", "E0", "N0"])
        J = pd.read_csv(SALIDA / "covarianza_inversion.csv", encoding="utf-8-sig"); q = J[(J.caso == "C30") & (J.escenario == "N115")].iloc[0]   # a <3 km de la fuente ajustada
        R = correr([(tarea_real, t_, "control", 0, 0, 3000, (float(q.dE), float(q.dN), 3.0)) for t_ in ("control", "cosísmico")])
        guardar(pd.DataFrame(R["real"]), "covarianza_nula_cerca.csv", ["par"])
    if "muestreo" in que:
        R = correr([(tarea_muestreo, "C30", e, c, 2000) for e in ("libre", "N115", "N131") for c in (1, 2)] + [(tarea_ajuste, "C30", e, 60) for e in ("libre_S", "libre_N")])
        guardar(pd.DataFrame(R["ajuste"]), "covarianza_modos.csv", ["escenario"])
        M = {f"{e}_{c}": x for e, c, x, _ in R["muestras"]}; L = {f"{e}_{c}": v for e, c, _, v in R["muestras"]}
        np.savez_compressed(SALIDA / "covarianza_muestras.npz", **{k: x.astype("float32") for k, x in M.items()}, **{"ll_" + k: x.astype("float32") for k, x in L.items()})
        filas = []
        for e in ("N115", "N131", "libre"):
            for nom, X in (("1", M[f"{e}_1"]), ("2", M[f"{e}_2"]), ("1+2", np.concatenate([M[f"{e}_1"], M[f"{e}_2"]]))):
                D = derivadas(e, X.reshape(-1, X.shape[-1]))
                if e == "libre": print("fracción con buzamiento al norte, corrida", nom, round(float((D.strike > 180).mean()), 3))
                for c in D.columns: filas.append(dict(escenario=e, corrida=nom, parametro=c, **{f"p{q}": np.percentile(D[c], q) for q in (2.5, 16, 50, 84, 97.5)}))
        guardar(pd.DataFrame(filas), "covarianza_muestreo.csv", ["escenario", "parametro", "corrida"])
