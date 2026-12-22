# %% [markdown]
# # Verificación con LiCSAR: origen de la señal (Secciones 3.8 y 4.7 del artículo; Tabla 16 y Figura 11)
# 1. Posición fija de cada geometría: el mínimo del LOS que predice la fuente del escenario principal (N115, covarianza C30;
#    covarianza_inversion.csv de okada_pyrocko) sobre una malla completa.
# 2. Contraste local en esa posición (media del círculo menos mediana de la corona; ventanas de la Tabla 8), en bloques de 4x4 píxeles
#    (~0.43 x 0.44 km, como los de 0.45 km del artículo), a más de 5 km de los volcanes y sin máscara de coherencia, en los 12 pares
#    de cada geometría. También el contraste más negativo a menos de 8 km del epicentro (barrido de prueba_nula.py, cobertura del 60 %),
#    sin máscara y con coherencia mínima de 0.4 y 0.6, para compararlo con la Tabla 8.
# 3. Serie C(t): contrastes de los pares consecutivos acumulados desde la primera fecha y referidos a la media de las tres fechas
#    anteriores al sismo. Escalón S (Ecuación 13) con n = 3 y n = 5.
# 4. Cierre de los tripletes que cruzan el sismo (12 + 12 - 24 días), en píxeles a menos de 34 km del epicentro.
# 5. Correlación con los mapas propios de SNAP (bloques_control.npz de pares_control), en los pares de las mismas fechas: comprueba la
#    posición y el signo (LOS positivo hacia el satélite).
# Salidas (en la subcarpeta salida/): licsar_contrastes.csv (todos los pares y ventanas), licsar_serie.csv, licsar_tabla16.csv,
#   licsar_comprobaciones.csv y la figura licsar_verificacion.png/pdf (Figura 11 del artículo).
# Ejecutar tras licsar_datos.py (descarga), okada_pyrocko/inversion_covarianza.py y pares_control/pares_control.py.
# Uso: python analisis_licsar.py

# %%
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "salida"                 # se crea sola
SALIDA.mkdir(exist_ok=True)
sys.path.insert(0, str(BASE.parent / "okada_pyrocko"))
from consistencia_detectabilidad import minimos, NOMBRES, VENT, SALIDA as OKADA      # noqa: E402  (importa también idioma_figuras)
import idioma_figuras                                                              # noqa: E402
from licsar_datos import (FECHAS, COS24, EVENTO, PRECURSOR, EPI, VOLC, KL, KN, LAMBDA, pares, nombre, tipo, leer, malla,  # noqa: E402
                          a_bloques, bloques, contraste, fechas_escalon, combinar)

N_BLOQUE = 4                       # píxeles por lado de los bloques del contraste (~0.43 x 0.44 km)
VENT_PRINCIPAL = (2.5, 5, 10)      # la ventana de la Tabla 16 y de la Figura 11
CONTROL = BASE.parent / "pares_control" / "salida" / "bloques_control.npz"


def posicion_fija():
    """(E, N) en km respecto al epicentro del mínimo del LOS que predice el escenario principal en cada geometría."""
    T = pd.read_csv(OKADA / "covarianza_inversion.csv", encoding="utf-8-sig")
    q = T[(T.caso == "C30") & (T.escenario == "N115")].iloc[0]; m = minimos(q[NOMBRES].to_numpy(float), -90.0, float(q.slip_m))
    return {k: (float(m[k][1]), float(m[k][2])) for k in "AD"}


def barrido_min(b, coh, ri, r1, r2, cmin, dv=5.0, rmax=8.0, cob=.6):
    """Contraste más negativo con centros cada 0.5 km a menos de rmax km del epicentro (como prueba_nula.py)."""
    v = b["los"].copy(); v[~(b["dv"] > dv)] = np.nan
    if cmin is not None: v[~(coh > cmin)] = np.nan
    ok = np.isfinite(v); e, n, x = b["E"][ok], b["N"][ok], v[ok]
    area = float(np.nanmedian(np.abs(np.diff(b["E"], axis=1))) * np.nanmedian(np.abs(np.diff(b["N"], axis=0))))
    ni, nj = cob * math.pi * ri ** 2 / area, cob * math.pi * (r2 ** 2 - r1 ** 2) / area; mejor = (np.nan, np.nan, np.nan)
    for c0 in np.arange(-8, 8.01, .5):
        for c1 in np.arange(-8, 8.01, .5):
            if math.hypot(c0, c1) >= rmax: continue
            q = np.hypot(e - c0, n - c1); i, j = q < ri, (q > r1) & (q < r2)
            if i.sum() > ni and j.sum() > nj:
                c = x[i].mean() - np.median(x[j])
                if not c >= mejor[0]: mejor = (c, c0, c1)
    return mejor


def correlacion(k, mapa, t, tipo_snap):
    """Coeficiente de correlación con el mapa SNAP de las mismas fechas (bloques a menos de 30 km, a más de 5 km de los volcanes),
    tras quitar a cada uno un plano ajustado en esos bloques."""
    z = np.load(CONTROL); s = {q.split("_", 2)[2]: z[q].ravel() for q in z.files if q.startswith(f"{k}_{tipo_snap[:4]}")}
    b = bloques(k, mapa, N_BLOQUE, t); ok = np.isfinite(b["los"])
    arbol = cKDTree(np.column_stack([b["E"][ok], b["N"][ok]])); dist, i = arbol.query(np.column_stack([s["E"], s["N"]]), distance_upper_bound=.35)
    lic = np.full(s["E"].size, np.nan); v = dist < np.inf; lic[v] = b["los"][ok][i[v]]
    m = np.isfinite(lic) & np.isfinite(s["los"]) & (s["dv"] > 5) & (np.hypot(s["E"], s["N"]) < 30)
    R = np.column_stack([np.ones(m.sum()), s["E"][m], s["N"][m]]); sin_plano = lambda y: y - R @ np.linalg.lstsq(R, y, rcond=None)[0]
    return float(np.corrcoef(sin_plano(lic[m]), sin_plano(s["los"][m]))[0, 1]), int(m.sum())


def cierre(k, a, b, c):
    """Cierre a + b - c (mm) en píxeles a menos de 34 km del epicentro, tras restar la mediana: RMS, desviación robusta y % de
    píxeles con |cierre| mayor que un cuarto de longitud de onda (salto de desenrollado probable)."""
    x, t = combinar(k, {a: 1.0, b: 1.0, c: -1.0}); _, _, E, N = malla(t, x.shape)
    v = x[np.isfinite(x) & (np.hypot(E, N) < 34)]; v = v - np.median(v)
    return dict(geometria=k, triplete=f"{nombre(a)} + {nombre(b)} - {nombre(c)}", n_pixeles=v.size, rms_mm=float(np.sqrt(np.mean(v ** 2))),
                sd_robusta_mm=float(1.4826 * np.median(np.abs(v))), pct_salto=float(100 * np.mean(np.abs(v) > LAMBDA / 4 * 1e3)))


def escalon(C, fechas, k, n):
    pre, pos = fechas_escalon(k, n); cm, cp = C[[fechas.index(f) for f in pre]], C[[fechas.index(f) for f in pos]]
    return float(cp.mean() - cm.mean()), float(math.sqrt((cp.var(ddof=1) + cm.var(ddof=1)) / n))


# %%
if __name__ == "__main__":
    for r, s in ((OKADA / "covarianza_inversion.csv", "okada_pyrocko/inversion_covarianza.py"), (CONTROL, "pares_control/pares_control.py")):
        if not r.exists(): raise SystemExit(f"Falta {r}: ejecute antes {s}")
    POS = posicion_fija(); print("posición fija (km al este y al norte del epicentro):", {k: tuple(round(x, 2) for x in v) for k, v in POS.items()})
    filas, serie, tabla, comprob, MAPAS = [], [], [], [], {}
    for k in "DA":
        geo = {"D": "Descendente", "A": "Ascendente"}[k]; c0, c1 = POS[k]
        for p in pares(k):
            mapa, t = leer(k, p); coh, _ = leer(k, p, "cc"); b = bloques(k, mapa, N_BLOQUE, t); MAPAS[k, p] = (b, t)
            cb = a_bloques(coh, N_BLOQUE)
            f = dict(geometria=geo, par=nombre(p), dias=(pd.Timestamp(p[1]) - pd.Timestamp(p[0])).days, tipo=tipo(p),
                     consecutivo=p != COS24[k], coh_mediana_10km=float(np.nanmedian(np.where(np.hypot(b["E"] - c0, b["N"] - c1) < 10, cb, np.nan))))
            for ri, r1, r2 in VENT:
                f[f"c{ri}"], f[f"n_circulo{ri}"], f[f"n_corona{ri}"] = contraste(b, c0, c1, ri, r1, r2)
            if p == COS24[k]:
                for cm in (None, .4, .6):
                    m, e, n = barrido_min(b, cb, *VENT_PRINCIPAL, cm); f[f"min8_coh{cm or 0}"], f[f"min8_coh{cm or 0}_E"], f[f"min8_coh{cm or 0}_N"] = m, e, n
            filas.append(f); print(f"{geo} {nombre(p)} ({f['tipo']}): contraste 2.5 km = {f['c2.5']:.1f} mm", flush=True)
        F = pd.DataFrame([f for f in filas if f["geometria"] == geo]).set_index("par")
        consec = [(a, b_) for a, b_ in zip(FECHAS[k][:-1], FECHAS[k][1:])]
        for ri, _, _ in VENT:                                     # serie acumulada, referida a las tres fechas anteriores
            C = np.r_[0, np.cumsum([F.loc[nombre(p), f"c{ri}"] for p in consec])]
            pre, _ = fechas_escalon(k, 3); C = C - C[[FECHAS[k].index(x) for x in pre]].mean()
            serie += [dict(geometria=geo, fecha=x, ri=ri, C=float(c)) for x, c in zip(FECHAS[k], C)]
            if ri == VENT_PRINCIPAL[0]: C25 = C
        cos12 = next(p for p in consec if tipo(p) == "cosísmico"); post = next(p for p in consec if p[0] == COS24[k][1])
        sin = F[(F.tipo == "sin sismo") & F.consecutivo]["c2.5"]
        fila = dict(geometria=geo, E_fijo=c0, N_fijo=c1, n_sin_sismo=int(sin.size), sin_media=sin.mean(), sin_sd=sin.std(ddof=1), sin_min=sin.min(),
                    sin_max=sin.max(), cos12_par=nombre(cos12), cos12=F.loc[nombre(cos12), "c2.5"], cos24_par=nombre(COS24[k]), cos24=F.loc[nombre(COS24[k]), "c2.5"],
                    posterior_par=nombre(post), posterior=F.loc[nombre(post), "c2.5"])
        prec = F[F.tipo == "precursor"]
        if len(prec): fila["precursor_par"], fila["precursor"] = prec.index[0], float(prec["c2.5"].iloc[0])
        for n in (3, 5): fila[f"S{n}"], fila[f"sigma_S{n}"] = escalon(C25, FECHAS[k], k, n)
        tabla.append(fila)
        # comprobaciones: cierre del triplete, correlación con SNAP y vector LOS
        trip = [p for p in consec if COS24[k][0] <= p[0] and p[1] <= COS24[k][1]]
        comprob.append(cierre(k, trip[0], trip[1], COS24[k]))
        mc, tc = leer(k, COS24[k]); r_cos, n_cos = correlacion(k, mc, tc, "cosísmico")
        ctrl = {"D": {("20230430", "20230524"): 1.0}, "A": {("20230424", "20230506"): 1.0, ("20230506", "20230518"): 1.0}}[k]
        mk, tk = combinar(k, ctrl); r_ctl, n_ctl = correlacion(k, mk, tk, "control")
        comprob[-1].update(correlacion_cosismico=r_cos, n_cosismico=n_cos, correlacion_control=r_ctl, n_control=n_ctl,
                           control_licsar=" + ".join(nombre(p) for p in ctrl))
        b0 = MAPAS[k, COS24[k]][0]; i = np.nanargmin(np.hypot(b0["E"], b0["N"]))
        comprob[-1].update(los_E=float(b0["lE"].flat[i]), los_N=float(b0["lN"].flat[i]), los_U=float(b0["lU"].flat[i]))
    P = pd.DataFrame(filas); P.to_csv(SALIDA / "licsar_contrastes.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    S = pd.DataFrame(serie); S.to_csv(SALIDA / "licsar_serie.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    T = pd.DataFrame(tabla); T.to_csv(SALIDA / "licsar_tabla16.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    K = pd.DataFrame(comprob); K.to_csv(SALIDA / "licsar_comprobaciones.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(P.round(2).to_string()); print(T.round(2).T.to_string()); print(K.round(3).T.to_string())

    # %%  Figura 11: pares anterior, cosísmico (12 días) y posterior de cada geometría, y serie acumulada
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    EN = idioma_figuras.IDIOMA == "en"
    MES = (["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"] if EN else ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep"])
    TXT = dict(antes="Before" if EN else "Antes", con="With earthquake" if EN else "Con sismo", despues="After" if EN else "Después",
               este="East (km)" if EN else "Este (km)", norte="North (km)" if EN else "Norte (km)", C="Local contrast (mm)" if EN else "Contraste local (mm)",
               fecha="Acquisition date (2023)" if EN else "Fecha de adquisición (2023)", sismo="Maca earthquake" if EN else "Sismo de Maca",
               cb="LOS (mm); negative: away from satellite" if EN else "LOS (mm); negativo: alejamiento")
    GEO = {"D": ("Descending" if EN else "Descendente", "#1f4e79", "o"), "A": ("Ascending" if EN else "Ascendente", "#c55a11", "s")}

    def fecha_txt(p):
        a, b = pd.Timestamp(p[0]), pd.Timestamp(p[1])
        return f"{a.day}–{b.day} {MES[b.month - 1]}" if a.month == b.month else f"{a.day} {MES[a.month - 1]}–{b.day} {MES[b.month - 1]}"

    def suavizar(m, s=1.0):
        f = np.isfinite(m).astype(float); g = gaussian_filter(f, s)
        return np.where(g >= .5, gaussian_filter(np.where(f > 0, m, 0.0), s) / np.maximum(g, 1e-6), np.nan)

    X0, X1, Y0, Y1, LIM = -16, 14, -13, 15, 20
    with plt.rc_context({"font.size": 8, "axes.linewidth": .6}):
        fig = plt.figure(figsize=(7.2, 7.4)); gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, .055], height_ratios=[1, 1, .95],
                                                                    left=.1, right=.93, bottom=.075, top=.94, wspace=.08, hspace=.42)
        for i, k in enumerate("DA"):
            consec = [(a, b_) for a, b_ in zip(FECHAS[k][:-1], FECHAS[k][1:])]
            cos12 = next(p for p in consec if tipo(p) == "cosísmico")
            antes = [p for p in consec if p[1] <= cos12[0] and tipo(p) == "sin sismo"][-1]     # el último sin sismo (asc.: sin el del precursor)
            post = next(p for p in consec if p[0] == COS24[k][1]); c0, c1 = POS[k]
            for j, (lab, p) in enumerate(((TXT["antes"], antes), (TXT["con"], cos12), (TXT["despues"], post))):
                ax = fig.add_subplot(gs[i, j]); b, _ = MAPAS[k, p]
                ok = np.isfinite(b["los"]) & (b["dv"] > 5); q = np.hypot(b["E"] - c0, b["N"] - c1)
                v = suavizar(b["los"] - np.median(b["los"][ok & (q > 5) & (q < 10)]))
                im = ax.pcolormesh(b["E"], b["N"], v, cmap="RdBu", vmin=-LIM, vmax=LIM, shading="nearest", rasterized=True)
                for r, ls, lw in ((2.5, "-", 1.1), (5, "--", .7), (10, "--", .7)): ax.add_patch(Circle((c0, c1), r, fill=False, ec="k", ls=ls, lw=lw))
                for x, y in VOLC: ax.plot((x - EPI[0]) * KL, (y - EPI[1]) * KN, marker="^", ms=4.5, mfc="0.35", mec="k", mew=.5, ls="")
                ax.plot(0, 0, marker="*", ms=10, mfc="gold", mec="k", mew=.6, ls="")
                ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal"); ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])
                ax.tick_params(labelsize=7, labelleft=j == 0, labelbottom=i == 1, length=2.5)
                ax.set_title(f"{lab}: {fecha_txt(p)}", fontsize=8.5, loc="left", pad=3)
                ax.text(-.02, 1.13, "abcdef"[3 * i + j], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
                if j == 0: ax.set_ylabel(f"{GEO[k][0]}\n{TXT['norte']}", fontsize=8.5)
                if i == 1: ax.set_xlabel(TXT["este"], fontsize=8.5)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[:2, 3]), extend="both"); cb.set_label(TXT["cb"], fontsize=8.5); cb.ax.tick_params(labelsize=7)
        ax = fig.add_subplot(gs[2, :3]); ev = pd.Timestamp("2023-06-03 01:49")
        for k in "DA":
            nom, col, mk = GEO[k]; s = S[(S.geometria == {"D": "Descendente", "A": "Ascendente"}[k]) & (S.ri == VENT_PRINCIPAL[0])]
            x = pd.to_datetime(s.fecha); ax.plot(x, s.C, color=col, marker=mk, ms=5, lw=1.1, label=nom, zorder=3)
            for lado in fechas_escalon(k, 3):
                xs = pd.to_datetime(lado); y = s.set_index("fecha").loc[lado, "C"].mean()
                ax.plot([xs.min() - pd.Timedelta(days=2), xs.max() + pd.Timedelta(days=2)], [y, y], color=col, lw=4, alpha=.35, solid_capstyle="butt", zorder=2)
        ax.axvline(ev, color="k", ls="--", lw=1); ax.text(ev + pd.Timedelta(days=1.5), .93, TXT["sismo"], transform=ax.get_xaxis_transform(), fontsize=8, va="top")
        ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda d, _: f"1 {MES[mdates.num2date(d).month - 1]}"))
        ax.set_ylabel(TXT["C"], fontsize=8.5); ax.set_xlabel(TXT["fecha"], fontsize=8.5); ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False); ax.legend(loc="lower left", frameon=False, fontsize=8)
        ax.text(-.06, 1.04, "g", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        for x in ("png", "pdf"): fig.savefig(SALIDA / f"licsar_verificacion.{x}", dpi=400)
        plt.close(fig)
    print("figura guardada: salida/licsar_verificacion.png/pdf")
