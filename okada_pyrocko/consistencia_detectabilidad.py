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
# Salidas (en la subcarpeta salida/): consistencia_geometrias.csv, detectabilidad.csv, detectabilidad_umbral.csv, el mapa
# consistencia_N115.png/pdf y la gráfica detectabilidad_profundidad.png/pdf. Con el argumento `figura` solo se rehacen las dos figuras
# a partir de los CSV (sin repetir los ajustes).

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


VENTANA_FIG = (-71.9, -71.6, -15.95, -15.65)   # misma ventana (lon mín, lon máx, lat mín, lat máx) que la figura del ajuste conjunto


def norte_y_escala(ax, km, lat, loc_norte="upper right", loc_escala="lower right", tam=8):
    """Flecha del norte y barra de escala de dos tramos (km en total, como la de la Figura 5), en un panel en longitud/latitud con los límites ya fijados."""
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
    from matplotlib.patches import FancyArrow, Rectangle
    da = DrawingArea(tam + 2, 1.8 * tam, 0, 0)
    da.add_artist(FancyArrow((tam + 2) / 2, 0, 0, 1.8 * tam, width=0.15 * tam, head_width=0.75 * tam, head_length=0.75 * tam,
                             length_includes_head=True, color="k"))
    caja = VPacker(children=[TextArea("N", textprops=dict(fontsize=tam, fontweight="bold")), da], align="center", pad=0, sep=1)
    ax.add_artist(AnchoredOffsetbox(loc=loc_norte, child=caja, pad=0.3, borderpad=0.5, frameon=True))
    ax.apply_aspect(); x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); caja_ax = ax.get_window_extent(); pt = (y1 - y0) / (caja_ax.height * 72 / ax.figure.dpi)   # grados por punto
    lx = km / 2 / (111.32 * math.cos(math.radians(lat))); xe = x0 + .05 * (x1 - x0) if "left" in loc_escala else x1 - .075 * (x1 - x0) - 2 * lx
    ye, alto = y0 + .035 * (y1 - y0), .62 * tam * pt
    for i, c in enumerate("kw"): ax.add_patch(Rectangle((xe + i * lx, ye), lx, alto, fc=c, ec="k", lw=.1 * tam, zorder=8))
    for i, t in enumerate(("0", f"{km / 2:g}", f"{km:g} km")):
        ax.text(xe + i * lx, ye + alto + .32 * tam * pt, t, ha="center", va="bottom", fontsize=tam, zorder=8, bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=.7))


def figura_consistencia(esc="N115", ventana=VENTANA_FIG):
    """Mapa de la prueba de consistencia: la fuente ajustada con una sola geometría, proyectada sin reajustar a la otra
    (allí solo se ajusta una rampa). Lee consistencia_geometrias.csv. Contornos: predicción con rampa en -12, -8 y -4 mm."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    C = pd.read_csv(SALIDA / "consistencia_geometrias.csv", encoding="utf-8-sig"); C = C[C.escenario == esc].set_index("ajuste")
    lon0, lat0 = -71.75, -15.80; kl = 111.32 * math.cos(math.radians(lat0))
    geo = lambda E, N: (lon0 + np.asarray(E) / kl, lat0 + np.asarray(N) / 110.54)

    def plano(p):
        s, di = math.radians(p[3]), math.radians(p[4]); us = np.array([math.sin(s), math.cos(s)]); ud = np.array([math.cos(s), -math.sin(s)])
        h = p[6] * math.cos(di); arr, aba = p[:2] - .5 * h * ud, p[:2] + .5 * h * ud
        q = np.array([arr - .5 * p[5] * us, arr + .5 * p[5] * us, aba + .5 * p[5] * us, aba - .5 * p[5] * us]); return np.column_stack(geo(q[:, 0], q[:, 1]))

    x0, x1, y0, y1 = ventana; tam = (0.47 * 3.2 * 72 / ((x1 - x0) * kl)) ** 2          # bloque de ~450 m
    gE, gN = np.meshgrid(np.arange((x0 - lon0) * kl, (x1 - lon0) * kl, .25), np.arange((y0 - lat0) * 110.54, (y1 - lat0) * 110.54, .25))
    pc = plano(C.loc["conjunto", NOMBRES].to_numpy(float))
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.6), sharex=True, sharey=True)
    for i, (aj, k, nom, usado) in enumerate((("solo D", "A", "Ascendente", "descendente"), ("solo A", "D", "Descendente", "ascendente"))):
        q = C.loc[aj]; p = q[NOMBRES].to_numpy(float); pp = plano(p); zc = p[2] + .5 * p[6] * math.sin(math.radians(p[4]))
        d, E, N, _ = datos(k); m = desplazamiento(p, -90.0, E, N, q.slip_m) @ vector_los(k); R = np.column_stack([np.ones_like(E), E, N])
        cr = np.linalg.lstsq(R, d - m, rcond=None)[0]; m = m + R @ cr; lim = float(np.percentile(np.abs(d), 98)); lo, la = geo(E, N)
        mg = (desplazamiento(p, -90.0, gE, gN, q.slip_m) @ vector_los(k)).reshape(gE.shape) + cr[0] + cr[1] * gE + cr[2] * gN
        for j, (tit, v) in enumerate((("Observado", d), (f"Predicción de la fuente\najustada con el {usado}", m), ("Residual", d - m))):
            ax = axs[i, j]; sc = ax.scatter(lo, la, c=v, s=tam, cmap="RdBu", vmin=-lim, vmax=lim, marker="s", linewidths=0)
            if j == 0:
                cs = ax.contour(*geo(gE, gN), mg, levels=[-12, -8, -4], colors="k", linewidths=.8, linestyles="solid")
                ax.clabel(cs, fmt="%d", fontsize=7, inline_spacing=2)
            ax.add_patch(Polygon(pc, closed=True, fill=False, ec="0.35", lw=1.0, ls="--"))
            ax.add_patch(Polygon(pp, closed=True, fill=False, ec="k", lw=1.0)); ax.plot(pp[:2, 0], pp[:2, 1], color="k", lw=2.2)
            ax.plot(lon0, lat0, marker="*", ms=12, mfc="gold", mec="k", ls=""); ax.set_title(f"{nom}: {tit}", fontsize=9)
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect(1 / math.cos(math.radians(lat0))); ax.grid(ls=":", lw=.4, alpha=.6)
            if i == 1: ax.set_xlabel("Longitud (°)")
            if j == 0: ax.set_ylabel("Latitud (°)")
            if j == 1:
                ax.text(.03, .97, f"Fuente del {usado}:\n$M_w$ {q.Mw:.2f}, buzamiento {p[4]:.0f}°\ncentroide a {zc:.1f} km", transform=ax.transAxes,
                        fontsize=7.5, va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=.9))
        fig.colorbar(sc, ax=axs[i, :], fraction=.015, pad=.01, label="LOS (mm)")
    for ax in axs.flat:
        norte_y_escala(ax, 10, lat0, loc_escala="lower left")   # flecha del norte y barra de escala en cada panel
    fig.suptitle(f"Prueba de consistencia (rumbo {p[3]:.0f}°): cada fuente se ajustó con una sola geometría y se proyecta, sin reajustar, a la otra", fontsize=10)
    for e in ("png", "pdf"): fig.savefig(SALIDA / f"consistencia_{esc}.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figura_detectabilidad(plano="USGS 98/50/-76", ri=2.5):
    """Señal esperada frente a la profundidad del centroide: contraste local (ventana ri) y LOS máximo para Mw 5.2 y 5.4,
    con el umbral del par de control y el contraste observado de cada geometría.
    Lee detectabilidad.csv, detectabilidad_umbral.csv y covarianza_inversion.csv."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = pd.read_csv(SALIDA / "detectabilidad.csv", encoding="utf-8-sig"); U = pd.read_csv(SALIDA / "detectabilidad_umbral.csv", encoding="utf-8-sig")
    J = pd.read_csv(SALIDA / "covarianza_inversion.csv", encoding="utf-8-sig"); q = J[(J.caso == CASO) & (J.escenario == "N115")].iloc[0]
    zc = q.ztop + .5 * q.W * math.sin(math.radians(q.dip))            # centroide del ajuste conjunto (km)
    COL = {5.2: "#1f6fd1", 5.4: "#e8692a"}
    REF = ((zc, f"centroide de\nla inversión\n({zc:.1f} km)", "left"), (11.0, "IGP\n(11 km)", "left"), (17.5, "centroide\ndel USGS\n(17.5 km)", "right"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (k, nom) in zip(axs, (("D", "Descendente"), ("A", "Ascendente"))):
        for Mw in (5.2, 5.4):
            g = D[D.Mw == Mw]; t = g.pivot_table(index="z_centroide", columns="plano", values=f"c{ri:g}_{k}").abs()
            ax.fill_between(t.index, t.min(axis=1), t.max(axis=1), color=COL[Mw], alpha=.15, lw=0)
            p = g[g.plano == plano].sort_values("z_centroide")
            ax.plot(p.z_centroide, p[f"c{ri:g}_{k}"].abs(), color=COL[Mw], lw=2.2, label=f"$M_w$ {Mw}: contraste local")
            ax.plot(p.z_centroide, p[f"max_{k}"], color=COL[Mw], lw=1.3, ls="--", label=f"$M_w$ {Mw}: LOS máximo")
        u = U[(U.plano == plano) & (U.geometria == k) & (U.ri == ri)].iloc[0]
        ax.axhline(u.umbral_control, color="0.25", lw=1.4, label="umbral del par de control")
        ax.axhline(u.observado, color="0.25", lw=1.4, ls=":", label="contraste observado")
        for z, txt, ha in REF:
            ax.axvline(z, color="0.55", lw=1, ls="--"); ax.text(z + (.15 if ha == "left" else -.15), 85, txt, fontsize=7.5, color="0.35", va="top", ha=ha)
        ax.set_yscale("log"); ax.set_ylim(.5, 100); ax.set_xlim(2, 18.5); ax.grid(which="both", ls=":", lw=.4, alpha=.6)
        ax.set_title(f"{nom}: umbral {u.umbral_control:.1f} mm; contraste observado {u.observado:.1f} mm", fontsize=9.5); ax.set_xlabel("Profundidad del centroide (km)")
    axs[0].set_ylabel("Valor absoluto (mm)")
    h, l = axs[0].get_legend_handles_labels()
    fig.suptitle(f"Señal esperada según la profundidad del centroide (plano {plano.replace('/-', '/−')}; ventana de {ri:g} km)", fontsize=10)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(.5, 0))
    for e in ("png", "pdf"): fig.savefig(SALIDA / f"detectabilidad_profundidad.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["figura"]:                 # solo las figuras, a partir de los CSV (sin repetir los ajustes)
        for n in ("consistencia_geometrias.csv", "detectabilidad.csv", "detectabilidad_umbral.csv", "covarianza_inversion.csv"):
            if not (SALIDA / n).exists(): raise SystemExit(f"Falta salida/{n}: ejecute antes inversion_covarianza.py y este script sin argumentos")
        preparar(); figura_consistencia(); figura_detectabilidad(); raise SystemExit
    for r, s in ((SALIDA / "covarianza_inversion.csv", "okada_pyrocko/inversion_covarianza.py"), (CONTROL, "pares_control/prueba_nula.py")):
        if not r.exists(): raise SystemExit(f"Falta {r.name}: ejecute antes {s}")
    preparar()
    from inversion_covarianza import tarea_ajuste, ARRANQUES
    J = pd.read_csv(SALIDA / "covarianza_inversion.csv", encoding="utf-8-sig"); J = J[J.caso == CASO].set_index("escenario")
    conj = {e: J.loc[e] for e in ("N115", "N131", "libre")}
    planos = (("USGS 98/50/-76", 97.84, 50.37, -75.51), ("USGS 256/42/-107", 255.79, 41.78, -106.81), ("N115", 115., float(conj["N115"].dip), -90.))
    prof = np.r_[np.arange(2.0, 18.01, .5), 17.5]; prof = np.unique(prof)
    with ProcessPoolExecutor(4) as ex:
        fa = [ex.submit(tarea_ajuste, CASO, e, ARRANQUES[e], k) for e in ("libre", "N115", "N131") for k in "DA"]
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
    print(C.round(2).T.to_string()); figura_consistencia()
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
    print(U.round(2).to_string()); figura_detectabilidad()
