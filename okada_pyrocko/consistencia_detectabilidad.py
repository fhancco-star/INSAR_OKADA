# %% [markdown]
# # Prueba de consistencia y análisis de detectabilidad (Secciones 3.7 y 4.5 del artículo)
# 1. Consistencia: se ajusta la fuente con UNA sola geometría (mismos datos, límites y covarianza espacial que el ajuste conjunto
#    de inversion_covarianza.py) y, sin volver a ajustarla, se proyecta a la otra (allí solo se ajusta una rampa). Escenarios: N115 fijo y rumbo libre.
# 2. Detectabilidad: modelos directos de Mw 5.2 (IGP) y 5.4 (USGS) con el centroide a distintas profundidades, dimensiones de Wells y
#    Coppersmith (1994; todas las fallas: log L = -2.44 + 0.59 M, log W = -1.01 + 0.32 M) y deslizamiento uniforme que da el momento.
#    Planos: los dos del USGS y el cartografiado N115 con el buzamiento del ajuste conjunto y rake -90. Se calcula el LOS máximo y el
#    contraste local con las ventanas de prueba_nula.py (media del círculo menos mediana de la corona), que se compara con el contraste
#    más negativo del par de control de cada geometría (control_prueba_nula.csv, máscara de coherencia 0.6).
# Ejecutar tras inversion_covarianza.py (opción `ajustes`) y pares_control/prueba_nula.py. La primera vez lee los rásteres y guarda los bloques.
# Salidas (en la subcarpeta salida/): consistencia_geometrias.csv, detectabilidad.csv, detectabilidad_umbral.csv

# %%
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
import pandas as pd
from pyrocko.modelling import okada_ext, okada

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "salida"                 # se crea sola
SALIDA.mkdir(exist_ok=True)
BLOQUES = SALIDA / "bloques_okada.npz"
CONTROL = BASE.parent / "pares_control" / "salida" / "control_prueba_nula.csv"
MU, NU = 32e9, 0.25
SEMILLA = 20261216
NOMBRES = ["dE", "dN", "ztop", "strike", "dip", "L", "W"]
LIM = {"N115": [(-10, 10), (-10, 10), (0.1, 8), (115, 115), (30, 80), (1, 27), (1, 12)],
       "libre": [(-10, 10), (-10, 10), (0.1, 8), (0, 360), (30, 80), (1, 27), (1, 12)]}
CASO = "C30"                              # covarianza del ajuste conjunto (ver inversion_covarianza.py)
ANG = {"A": (40.22, 347.64), "D": (45.04, 192.93)}


def vector_los(k):
    th, al = np.radians(ANG[k])
    return np.array([-np.sin(th) * np.cos(al), np.sin(th) * np.sin(al), np.cos(th)])


def desplazamiento(p, rake, E, N, slip=1.0):
    """(uE, uN, uU) en mm en superficie; p = dE, dN, ztop, strike, dip, L, W (km, grados); (dE, dN) es el centro del plano."""
    dE, dN, zt, st, di, L, W = p
    s = okada.OkadaSource(north_shift=dN * 1e3, east_shift=dE * 1e3, depth=(zt + .5 * W * math.sin(math.radians(di))) * 1e3, strike=st, dip=di,
                          rake=rake, al1=-L * 5e2, al2=L * 5e2, aw1=-W * 5e2, aw2=W * 5e2, slip=slip, shearmod=MU, poisson=NU)
    r = np.column_stack([N.ravel() * 1e3, E.ravel() * 1e3, np.zeros(E.size)])
    o = okada_ext.okada(np.array([s.source_patch()]), np.array([s.source_disloc()]), r, s.lamb, s.shearmod, 1, 0)
    return np.column_stack([o[:, 1], o[:, 0], -o[:, 2]]) * 1e3


def preparar():
    """Ejecuta la parte de lectura de inversion_okada_pyrocko.py (mismos bloques y pesos) y guarda los datos."""
    if not BLOQUES.exists():
        c = (BASE / "inversion_okada_pyrocko.py").read_text("utf-8-sig").split("# ----------------------- MODELO DIRECTO Y AJUSTE")[0]
        g = {"__file__": str(BASE / "inversion_okada_pyrocko.py")}; exec(compile(c, "lectura", "exec"), g)
        np.savez(BLOQUES, **{f"{k}_{n}": g["DATOS"][k][n] for k in "AD" for n in ("d", "E", "N", "sigma")})


def datos(k):
    z = np.load(BLOQUES); return z[f"{k}_d"], z[f"{k}_E"], z[f"{k}_N"], float(z[f"{k}_sigma"])


def rms_con(k, p=None, slip=0.0):
    """RMS en la geometría k con una fuente fija (o ninguna) y una rampa ajustada."""
    d, E, N, _ = datos(k); y = d - (desplazamiento(p, -90.0, E, N, slip) @ vector_los(k) if p is not None else 0)
    R = np.column_stack([np.ones_like(E), E, N]); return float(np.sqrt(np.mean((y - R @ np.linalg.lstsq(R, y, rcond=None)[0]) ** 2)))


g_ = np.arange(-20, 20.01, 0.25); GE, GN = np.meshgrid(g_, g_)
def minimos(p, rake, slip):
    u = desplazamiento(p, rake, GE + p[0], GN + p[1], slip); out = {}
    for k in "AD":
        v = u @ vector_los(k); i = v.argmin(); out[k] = (v[i], GE.flat[i] + p[0], GN.flat[i] + p[1], v)
    return out


def contraste(v, ri, r1, r2):
    """Contraste más negativo (centros cada 0.5 km, a menos de 8 km del centro de la fuente)."""
    m = np.inf
    for a in np.arange(-8, 8.01, .5):
        for b in np.arange(-8, 8.01, .5):
            q = np.hypot(GE - a, GN - b).ravel(); m = min(m, v[q < ri].mean() - np.median(v[(q > r1) & (q < r2)]))
    return m


VENT = ((1.5, 4, 8), (2.5, 5, 10), (4, 7, 12))
def directo(arg):
    nom, st, di, rk, Mw, z = arg
    L, W = 10 ** (-2.44 + .59 * Mw), 10 ** (-1.01 + .32 * Mw); zt = z - .5 * W * math.sin(math.radians(di))
    if zt < 0.1: return None
    slip = 10 ** (1.5 * Mw + 9.1) / (MU * L * W * 1e6)
    m = minimos((0, 0, zt, st, di, L, W), rk, slip)
    f = dict(plano=nom, Mw=Mw, z_centroide=z, ztop=zt, L=L, W=W, slip_m=slip)
    for k in "AD":
        f[f"max_{k}"] = np.abs(m[k][3]).max(); f[f"min_{k}"] = m[k][0]
        for w in VENT: f[f"c{w[0]}_{k}"] = contraste(m[k][3], *w)
    return f


def cruce(z, c, u):
    """Profundidad mayor a la que |c| alcanza u (interpolación lineal); NaN si nunca."""
    c = np.abs(c); i = np.where(c >= u)[0]
    if i.size == 0: return np.nan
    i = i[-1]; return z[i] if i == z.size - 1 else z[i] + (c[i] - u) / (c[i] - c[i + 1]) * (z[i + 1] - z[i])


if __name__ == "__main__":
    for r, s in ((SALIDA / "covarianza_inversion.csv", "okada_pyrocko/inversion_covarianza.py"), (CONTROL, "pares_control/prueba_nula.py")):
        if not r.exists(): raise SystemExit(f"Falta {r.name}: ejecute antes {s}")
    preparar()
    from inversion_covarianza import tarea_ajuste, ARRANQUES
    J = pd.read_csv(SALIDA / "covarianza_inversion.csv", encoding="utf-8-sig"); J = J[J.caso == CASO].set_index("escenario")
    conj = {e: J.loc[e] for e in ("N115", "libre")}
    planos = (("USGS 98/50/-76", 97.84, 50.37, -75.51), ("USGS 256/42/-107", 255.79, 41.78, -106.81), ("N115", 115., float(conj["N115"].dip), -90.))
    prof = np.r_[np.arange(2.0, 18.01, .5), 17.5]; prof = np.unique(prof)
    with ProcessPoolExecutor(4) as ex:
        fa = [ex.submit(tarea_ajuste, CASO, e, ARRANQUES[e], k) for e in ("libre", "N115") for k in "DA"]
        det = [f for f in ex.map(directo, [(*pl, Mw, z) for pl in planos for Mw in (5.2, 5.4) for z in prof]) if f]
        fa = [f.result()[1] for f in fa]
    filas = []
    fuentes = [(f"solo {f['geometrias']}", f["escenario"], np.array([f[n] for n in NOMBRES]), f["slip_m"], f["en_limite"]) for f in fa]
    fuentes += [("conjunto", e, c[NOMBRES].to_numpy(float), c.slip_m, c.en_limite) for e, c in conj.items()]
    for nom, e, p, s, lm in fuentes:
        m = minimos(p, -90., s); M0 = MU * p[5] * p[6] * 1e6 * s
        filas.append(dict(ajuste=nom, escenario=e, **dict(zip(NOMBRES, p)), slip_m=s, Mw=2 / 3 * (math.log10(M0) - 9.1), en_limite=lm,
                          rampa_A=rms_con("A"), rms_A=rms_con("A", p, s), rampa_D=rms_con("D"), rms_D=rms_con("D", p, s),
                          min_A=m["A"][0], E_A=m["A"][1], N_A=m["A"][2], min_D=m["D"][0], E_D=m["D"][1], N_D=m["D"][2],
                          separacion_km=math.hypot(m["A"][1] - m["D"][1], m["A"][2] - m["D"][2])))
    C = pd.DataFrame(filas); C.to_csv(SALIDA / "consistencia_geometrias.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    print(C.round(2).T.to_string())
    D = pd.DataFrame(det); D.to_csv(SALIDA / "detectabilidad.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    print(D[D.z_centroide.isin([2.5, 3, 4, 5, 6, 8, 11, 17.5])].round(2).to_string())
    K = pd.read_csv(CONTROL, encoding="utf-8-sig"); K = K[(K.coh == .6)]
    U = []
    for (pl, Mw), q in D.groupby(["plano", "Mw"], sort=False):
        for k in "AD":
            for w in VENT:
                r = K[(K.geo == k) & (K.ri == w[0])].iloc[0]; z = q.z_centroide.to_numpy(); c = q[f"c{w[0]}_{k}"].to_numpy()
                U.append(dict(plano=pl, Mw=Mw, geometria=k, ri=w[0], umbral_control=-r.ctrl_min, observado=-r.cos, z_min_modelada=z[0],
                              z_umbral=cruce(z, c, -r.ctrl_min), z_observado=cruce(z, c, -r.cos)))
    U = pd.DataFrame(U); U.to_csv(SALIDA / "detectabilidad_umbral.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    print(U.round(2).to_string())
