# %% [markdown]
# # Prueba de consistencia y análisis de detectabilidad (Secciones 3.7, 4.5 y 4.6 del artículo)
# 1. Consistencia: se ajusta la fuente con UNA sola geometría (mismos datos, límites y covarianza espacial que el ajuste conjunto
#    de inversion_covarianza.py) y, sin volver a ajustarla, se proyecta a la otra (allí solo se ajusta una rampa). Escenarios: N115 fijo y rumbo libre.
# 2. Detectabilidad: modelos directos de Mw 5.2 (escenario de menor magnitud) y 5.4 (USGS) con el centroide a distintas profundidades, dimensiones de Wells y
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
import json
import math
import numpy as np
import pandas as pd
from pyrocko.modelling import okada_ext, okada
import sys as _sys
_sys.path.insert(0, str((Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()).parent))
import idioma_figuras  # noqa: F401  IDIOMA=en: figuras en inglés, con sufijo _en (ver idioma_figuras.py)

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "salida"                 # se crea sola
SALIDA.mkdir(exist_ok=True)
BLOQUES = SALIDA / "bloques_okada.npz"
CONTROL = BASE.parent / "pares_control" / "salida" / "control_prueba_nula.csv"
FALLAS = BASE.parent / "figuras" / "datos"      # trazas digitalizadas de INGEMMET (2015)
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


def figura_consistencia(esc="N115", ventana=(-71.862, -71.629, -15.885, -15.695)):
    """Figura 9: la fuente ajustada con una sola geometría, proyectada sin reajustar a la otra (allí solo se ajusta una rampa).
    Lee consistencia_geometrias.csv. Contornos: predicción con rampa en -12, -8 y -4 mm."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D; from matplotlib.patches import Patch, Polygon; from matplotlib.patheffects import withStroke
    C = pd.read_csv(SALIDA / "consistencia_geometrias.csv", encoding="utf-8-sig"); C = C[C.escenario == esc].set_index("ajuste")
    COL, CONJ = "#c1121f", "#00a03c"; halo = lambda lw: [withStroke(linewidth=lw, foreground="w")]
    trazas = []
    for q in json.loads((FALLAS / "falla_AR43d_colihuire_huatajcucho.geojson").read_text("utf-8"))["features"]:
        h = q["geometry"]; trazas += [np.array(x)[:, :2] for x in (h["coordinates"] if h["type"] == "MultiLineString" else [h["coordinates"]])]
    lon0, lat0 = -71.75, -15.80; kl = 111.32 * math.cos(math.radians(lat0)); geo = lambda E, N: (lon0 + np.asarray(E) / kl, lat0 + np.asarray(N) / 110.54)

    def plano(p):
        s, di = math.radians(p[3]), math.radians(p[4]); us = np.array([math.sin(s), math.cos(s)]); ud = np.array([math.cos(s), -math.sin(s)]); h = p[6] * math.cos(di)
        u, v = p[:2] - .5 * h * ud, p[:2] + .5 * h * ud; q = np.array([u - .5 * p[5] * us, u + .5 * p[5] * us, v + .5 * p[5] * us, v - .5 * p[5] * us]); return np.column_stack(geo(q[:, 0], q[:, 1]))

    x0, x1, y0, y1 = ventana; lim = 15.0; pc = plano(C.loc["conjunto", NOMBRES].to_numpy(float))
    gE, gN = np.meshgrid(np.arange((x0 - lon0) * kl, (x1 - lon0) * kl, .2), np.arange((y0 - lat0) * 110.54, (y1 - lat0) * 110.54, .2))
    with plt.rc_context({"font.size": 7.5, "axes.linewidth": .6, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.2, "ytick.major.size": 2.2}):
        W, izq, der, dx = 6.3, .60, .05, .07; ax_w = (W - izq - der - 2 * dx) / 3; ax_h = ax_w * (y1 - y0) * 110.54 / ((x1 - x0) * kl)
        H = 2 * ax_h + .40 + .78 + 1.12; fig = plt.figure(figsize=(W, H)); arriba = H - .40
        for b, (aj, k, tit_b, corta) in enumerate((("solo D", "A", "Fuente ajustada con la descendente, proyectada a la ascendente", "ascendente"),
                                                   ("solo A", "D", "Fuente ajustada con la ascendente, proyectada a la descendente", "descendente"))):
            y_b = arriba - b * (ax_h + .78); q = C.loc[aj]; p = q[NOMBRES].to_numpy(float); pp = plano(p); zc = p[2] + .5 * p[6] * math.sin(math.radians(p[4]))
            d, E, N, _ = datos(k); G = vector_los(k); R = np.column_stack([np.ones_like(E), E, N]); m = desplazamiento(p, -90.0, E, N, q.slip_m) @ G
            cr = np.linalg.lstsq(R, d - m, rcond=None)[0]; m = m + R @ cr; lo, la = geo(E, N); den = (lo > x0) & (lo < x1) & (la > y0) & (la < y1)
            mg = (desplazamiento(p, -90.0, gE, gN, q.slip_m) @ G).reshape(gE.shape) + cr[0] + cr[1] * gE + cr[2] * gN
            rms = float(np.sqrt(np.mean((d - m) ** 2))); print(f"{aj} -> {k}: RMS {rms:.3f} mm (tabla {q['rms_' + k]:.3f}); Mw {q.Mw:.2f}, buz. {p[4]:.0f}, centroide {zc:.1f} km")
            fig.text(izq / W, (y_b + .22) / H, f"({'ab'[b]}) {tit_b}", fontsize=8.6, fontweight="bold", va="bottom"); fig.add_artist(Line2D([izq / W, 1 - der / W], [(y_b + .19) / H] * 2, color="0.25", lw=1.0))
            for j, (tit, val) in enumerate(((f"Observado ({corta})", d), ("Predicción (con rampa)", m), ("Residual", d - m))):
                ax = fig.add_axes([(izq + j * (ax_w + dx)) / W, (y_b - ax_h) / H, ax_w / W, ax_h / H]); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_facecolor("0.80")   # gris: sin datos (el blanco es el cero)
                sc = ax.scatter(lo[den], la[den], c=val[den], s=(0.47 / ((x1 - x0) * kl) * ax_w * 72 * 1.04) ** 2, cmap="RdBu", vmin=-lim, vmax=lim, marker="s", linewidths=0, rasterized=True)
                for t in trazas: ax.plot(t[:, 0], t[:, 1], color=COL, lw=1.3, path_effects=halo(2.4))
                if j == 0:
                    cs = ax.contour(*geo(gE, gN), mg, levels=[-12, -8, -4], colors="k", linewidths=.8, linestyles="solid", zorder=3); cs.set_path_effects(halo(1.8))
                    for nivel, segs in zip(cs.levels, cs.allsegs):           # número al norte en (a) y al sureste en (b), donde los contornos están más separados
                        s = max(segs, key=len); r = math.radians((80, -35)[b]); i = np.argmax((s[:, 0] - s[:, 0].mean()) * math.cos(r) + (s[:, 1] - s[:, 1].mean()) * math.sin(r)); ax.text(*s[i], f"−{abs(nivel):.0f}", fontsize=5.8, ha="center", va="center", zorder=6, path_effects=halo(2))
                else:
                    ax.add_patch(Polygon(pp, closed=True, fill=False, ec="w", lw=2.8, zorder=4)); ax.add_patch(Polygon(pp, closed=True, fill=False, ec="k", lw=1.1, zorder=4)); ax.plot(pp[:2, 0], pp[:2, 1], color="k", lw=2.4, zorder=4, solid_capstyle="butt")
                    ax.add_patch(Polygon(pc, closed=True, fill=False, ec=CONJ, lw=1.0, ls=(0, (2.2, 1.2)), zorder=4.5))
                caja = dict(transform=ax.transAxes, fontsize=6.3, va="top", linespacing=1.15, zorder=9, bbox=dict(boxstyle="round,pad=0.25", fc="w", ec="0.6", lw=.4))
                if j == 1: ax.text(.03, .965, f"$M_w$ {q.Mw:.2f}, buzamiento {p[4]:.0f}°\ncentroide a {zc:.1f} km", **caja)
                if j == 2: ax.text(.03, .965, f"RMS {rms:.1f} mm", **caja)
                ax.plot(lon0, lat0, marker="*", ms=8, mfc="gold", mec="k", mew=.6, ls="", zorder=5); norte_y_escala(ax, 10, lat0, loc_escala="lower left", tam=5.5)
                ax.set_xticks([-71.83, -71.75, -71.67]); ax.set_yticks([-15.85, -15.80, -15.75, -15.70]); ax.xaxis.set_major_formatter("{x:.2f}"); ax.yaxis.set_major_formatter("{x:.2f}")
                ax.tick_params(labelsize=6.5, pad=1.8, labelleft=j == 0); ax.set_title(tit, fontsize=7.6, pad=2.5); ax.set_xlabel("Longitud (°)", fontsize=7.3, labelpad=1.5)
                if j == 0: ax.set_ylabel("Latitud (°)", fontsize=7.3, labelpad=2)
        cb = fig.colorbar(sc, cax=fig.add_axes([.32, .67 / H, .45, .09 / H]), orientation="horizontal", ticks=[-15, -10, -5, 0, 5, 10, 15]); cb.ax.tick_params(labelsize=6.5, pad=1.5); cb.set_label("LOS (mm)", fontsize=7.2, labelpad=1)
        fig.legend(handles=[Line2D([], [], marker="*", ms=8, mfc="gold", mec="k", mew=.6, ls="", label="Epicentro IGP"), Line2D([], [], color=COL, lw=1.4, label="Falla Colihuire–Huatajcucho"),
                            Line2D([], [], marker="s", ms=5, mfc="w", mec="k", ls="", label="Plano ajustado con una geometría"), Line2D([], [], color="k", lw=.8, label="Contornos de la predicción (mm)"),
                            Line2D([], [], color=CONJ, lw=1.0, ls=(0, (2.2, 1.2)), label="Plano del ajuste conjunto (Figura 8)"), Patch(fc="0.80", ec="0.5", lw=.4, label="Sin datos")],
                   loc="lower center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(.545, -.006), handletextpad=.5, columnspacing=1.4)
        for x in ("png", "pdf"): fig.savefig(SALIDA / f"consistencia_{esc}.{x}", dpi=350)
        plt.close(fig)
    print("escala", round(lim, 2), "| ventana km", round((x1 - x0) * kl, 1), round((y1 - y0) * 110.54, 1), "| fig cm", round(W * 2.54, 1), round(H * 2.54, 1))


def figura_detectabilidad(plano="USGS 98/50/-76", ri=2.5):
    """Figura 10: señal esperada frente a la profundidad del centroide, contraste local (ventana ri) y LOS máximo para Mw 5.2 y 5.4,
    con el umbral del par de control y el contraste observado de cada geometría.
    Lee detectabilidad.csv, detectabilidad_umbral.csv y covarianza_inversion.csv."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D; from matplotlib.ticker import FixedLocator, NullFormatter
    D = pd.read_csv(SALIDA / "detectabilidad.csv", encoding="utf-8-sig"); U = pd.read_csv(SALIDA / "detectabilidad_umbral.csv", encoding="utf-8-sig")
    J = pd.read_csv(SALIDA / "covarianza_inversion.csv", encoding="utf-8-sig"); q = J[(J.caso == CASO) & (J.escenario == "N115")].iloc[0]
    zc = q.ztop + .5 * q.W * math.sin(math.radians(q.dip))            # centroide del ajuste conjunto (km)
    COL = {5.2: "#1f6fd1", 5.4: "#e8692a"}
    REF = ((zc, f"Centroide de\nla inversión\n({zc:.1f} km)", "left"), (11.0, "Foco\ndel IGP\n(11 km)", "left"), (17.5, "Centroide\ndel USGS\n(17.5 km)", "right"))
    with plt.rc_context({"font.size": 7.5, "axes.linewidth": .6, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5}):
        W, H, izq, der, dx, inf, sup = 6.3, 3.3, .48, .05, .12, .80, .25; aw = (W - izq - der - dx) / 2; ah = H - inf - sup; fig = plt.figure(figsize=(W, H))
        for i, (k, nom) in enumerate((("D", "descendente"), ("A", "ascendente"))):
            ax = fig.add_axes([(izq + i * (aw + dx)) / W, inf / H, aw / W, ah / H])
            for Mw in (5.2, 5.4):
                g = D[D.Mw == Mw]; t = g.pivot_table(index="z_centroide", columns="plano", values=f"c{ri:g}_{k}").abs()
                ax.fill_between(t.index, t.min(axis=1), t.max(axis=1), color=COL[Mw], alpha=.18, lw=0)
                p = g[g.plano == plano].sort_values("z_centroide")
                ax.plot(p.z_centroide, p[f"c{ri:g}_{k}"].abs(), color=COL[Mw], lw=1.8); ax.plot(p.z_centroide, p[f"max_{k}"], color=COL[Mw], lw=1.1, ls=(0, (4, 2)))
            u = U[(U.plano == plano) & (U.geometria == k) & (U.ri == ri)].iloc[0]; arriba = u.umbral_control > u.observado
            for v, ls, txt, enc in ((u.umbral_control, "-", "Umbral", True), (u.observado, (0, (1, 1.4)), "Observado", not arriba)):
                ax.axhline(v, color="0.2", lw=1.1, ls=ls)                   # rótulo directo donde no hay curvas: a la derecha encima de la línea, o a la izquierda debajo
                ax.annotate(f"{txt} {v:.1f} mm", (17.2 if enc else 2.15, v), xytext=(0, 2 if enc else -2.5), textcoords="offset points", ha="right" if enc else "left", va="bottom" if enc else "top", fontsize=6.1, color="0.1", zorder=6)
            for z, txt, ha in REF:
                ax.axvline(z, color="0.55", lw=.8, ls=(0, (4, 2)), zorder=1); ax.text(z + (.2 if ha == "left" else -.2), 88, txt, fontsize=6.5, color="0.3", va="top", ha=ha, linespacing=1.15)
            ax.set_yscale("log"); ax.set_ylim(.5, 100); ax.set_xlim(2, 18.5); ax.grid(ls=":", lw=.4, alpha=.7)
            ax.yaxis.set_major_locator(FixedLocator([.5, 1, 2, 5, 10, 20, 50, 100])); ax.yaxis.set_major_formatter("{x:g}"); ax.yaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_locator(FixedLocator([]))
            ax.set_xticks(range(2, 19, 2)); ax.tick_params(labelsize=7, pad=2, labelleft=i == 0); ax.set_xlabel("Profundidad del centroide (km)", labelpad=2)
            ax.set_title(f"({'ab'[i]}) Geometría {nom}", fontsize=8.6, fontweight="bold", loc="left", pad=5)
            if i == 0: ax.set_ylabel("Valor absoluto (mm)", labelpad=1)
        L = lambda c, lw, ls, t: Line2D([], [], color=c, lw=lw, ls=ls, label=t); g_ = (0, (4, 2))
        fig.legend(handles=[L(COL[5.2], 1.8, "-", "$M_w$ 5.2: contraste local"), L(COL[5.2], 1.1, g_, "$M_w$ 5.2: LOS máximo"), L(COL[5.4], 1.8, "-", "$M_w$ 5.4: contraste local"), L(COL[5.4], 1.1, g_, "$M_w$ 5.4: LOS máximo"),
                            L("0.2", 1.1, "-", "Umbral del par de control"), L("0.2", 1.1, (0, (1, 1.4)), "Contraste observado")],
                   loc="lower center", ncol=3, fontsize=7.2, frameon=False, bbox_to_anchor=(.53, -.005), handlelength=2.6, columnspacing=1.8)
        for x in ("png", "pdf"): fig.savefig(SALIDA / f"detectabilidad_profundidad.{x}", dpi=350)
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
