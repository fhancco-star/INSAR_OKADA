# %% [markdown]
# # Figura 7 del artículo: componente Este-Oeste con sismo, sin sismo y según el modelo
# Componente Este-Oeste alrededor del epicentro, con sismo (par cosísmico),
# sin sismo (par de control) y según el modelo de fuente principal del artículo (Tabla 12, N115 fijo).
# La fuente se ajustó a los mismos datos cosísmicos: el tercer mapa no es una comprobación independiente. La componente Norte no se mide.
# Datos: bloques de 16x16 px (~450 m) de `pares_control/salida/bloques_control.npz` (escrito por pares_control.py), LOS sin GACOS tras
# restar el plano ajustado a la zona estable. Ejecutar tras pares_control.py. Salidas (en la subcarpeta salida/):
# `este_oeste_control.png/pdf` y `este_oeste_control.csv` (valores citados en la Sección 4.3).

# %%
import json, math
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, label
import sys as _sys
_sys.path.insert(0, str((Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()).parent))
import idioma_figuras  # noqa: F401  IDIOMA=en: figuras en inglés, con sufijo _en (ver idioma_figuras.py)

BASE = Path(__file__).resolve().parent; SALIDA = BASE / "salida"; SALIDA.mkdir(exist_ok=True)
AREA = BASE.parent / "figuras" / "datos"                                # GeoJSON de las fallas
BLOQUES = BASE.parent / "pares_control" / "salida" / "bloques_control.npz"
if not BLOQUES.exists(): raise SystemExit("Falta pares_control/salida/bloques_control.npz: ejecute antes pares_control/pares_control.py")
CMAP = LinearSegmentedColormap.from_list("fluor", ["#e6007e", "#ff2a2a", "#ff9100", "#fff000", "#ffffff",
                                                   "#7dffef", "#00e5ff", "#0090ff", "#3d00ff"], N=512)   # la de la Figura 5
VENT = (-71.885, -71.625, -15.92, -15.67); LON0, LAT0 = -71.75, -15.80; LIM = 15
KX, KY = 111.32 * math.cos(math.radians(LAT0)), 110.54
NIV = [-12, -8, -4, 4, 8, 12, 16]; SAB = (-71.857, -15.787)
plt.rcParams.update({"font.size": 7, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6})
z = np.load(BLOQUES)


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


def vec(theta, alfa):                    # (este, norte, vertical) del vector de observación; Tabla 4 del artículo
    t, a = math.radians(theta), math.radians(alfa)
    return -math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)


VA, VD = vec(40.22, 347.64), vec(45.04, 192.93)
Mi = np.linalg.inv(np.array([[VA[0], VA[2]], [VD[0], VD[2]]]))


def suavizar(m, s=2):
    f = np.isfinite(m).astype(float); k = gaussian_filter(f, s)
    return np.where(k >= .5, gaussian_filter(np.where(f > 0, m, 0.), s) / np.maximum(k, 1e-6), np.nan)


def par(tipo):
    E, N, a = (z[f"A_{tipo}_{q}"] for q in ("E", "N", "sinr")); e, n, d = (z[f"D_{tipo}_{q}"] for q in ("E", "N", "sinr"))
    ok = np.isfinite(d) & np.isfinite(e)
    d = griddata((e[ok], n[ok]), d[ok], (E, N), method="linear")
    return dict(E=E, N=N, lon=z[f"A_{tipo}_lon"], lat=z[f"A_{tipo}_lat"], uE=suavizar(Mi[0, 0] * a + Mi[0, 1] * d), uU=suavizar(Mi[1, 0] * a + Mi[1, 1] * d))


def okada_punto(E, N, e0, n0, prof, rumbo, buz, M0, mu=32e9):
    """Fuente puntual de falla normal pura (rake -90) en un semiespacio con nu = 0.25 (Okada, 1985, ecs. de la fuente puntual). mm."""
    s, d = math.radians(rumbo), math.radians(buz); sd, cd = math.sin(d), math.cos(d)
    dE, dN = (E - e0) * 1e3, (N - n0) * 1e3; c = prof * 1e3
    x = dE * math.sin(s) + dN * math.cos(s); y = -dE * math.cos(s) + dN * math.sin(s)    # x: rumbo; y: 90° a la izquierda
    R = np.sqrt(x ** 2 + y ** 2 + c ** 2); p = y * cd + c * sd; q = y * sd - c * cd; k = 0.5   # k = mu/(lambda+mu)
    I1 = k * y * (1 / (R * (R + c) ** 2) - x ** 2 * (3 * R + c) / (R ** 3 * (R + c) ** 3))
    I2 = k * x * (1 / (R * (R + c) ** 2) - y ** 2 * (3 * R + c) / (R ** 3 * (R + c) ** 3))
    I3 = k * x / R ** 3 - I2; I5 = k * (1 / (R * (R + c)) - x ** 2 * (2 * R + c) / (R ** 3 * (R + c) ** 2))
    f = -(-M0 / mu) / (2 * math.pi) * 1e3                                                  # signo: deslizamiento normal
    ux = f * (3 * x * p * q / R ** 5 - I3 * sd * cd); uy = f * (3 * y * p * q / R ** 5 - I1 * sd * cd); uz = f * (3 * c * p * q / R ** 5 - I5 * sd * cd)
    return ux * math.sin(s) - uy * math.cos(s), ux * math.cos(s) + uy * math.sin(s), uz


# %% Mapas y valores del texto
con, sin = par("cosí"), par("cont")
g = np.arange(-15, 15.01, .25); GE, GN = np.meshgrid(g, g)
mE, mN, mU = okada_punto(GE, GN, -2.1, 1.7, 7.2, 115, 40, 13.5e16)
mod = dict(E=GE, N=GN, lon=LON0 + GE / KX, lat=LAT0 + GN / KY, uE=mE, uN=mN, uU=mU)
for n, v in (("asc", VA), ("desc", VD)):
    l = v[0] * mE + v[1] * mN + v[2] * mU; print(f"comprobación, LOS {n} del modelo: mínimo {l.min():.1f} mm (el artículo da -16.4 asc. y -16.2 desc.)")
pseudo = Mi[0, 0] * (VA[0] * mE + VA[1] * mN + VA[2] * mU) + Mi[0, 1] * (VD[0] * mE + VD[1] * mN + VD[2] * mU)
print(f"modelo: Este-Oeste {mE.min():+.1f} a {mE.max():+.1f}; Norte {mN.min():+.1f} a {mN.max():+.1f}; vertical mín {mU.min():.1f}; "
      f"E-O recuperado sin la componente Norte {pseudo.min():+.1f} a {pseudo.max():+.1f} mm")
i = np.unravel_index(np.argmin(mU), mU.shape); print(f"vector del modelo en el mínimo vertical: E {mE[i]:+.1f}, N {mN[i]:+.1f}, U {mU[i]:+.1f}")
# --- valores del texto: dentro del contorno de -8 mm de la vertical cosísmica (sin rampa) y junto al Sabancaya
r = np.hypot(con["E"], con["N"]); L, _ = label((con["uU"] <= -8) & (r < 12)); q = np.where((L > 0) & (r < 8), con["uU"], np.nan)
lob = L == L[np.unravel_index(np.nanargmin(q), q.shape)]; cE, cN = con["E"][lob].mean(), con["N"][lob].mean()
print(f"centro del lóbulo: E {cE:+.1f}, N {cN:+.1f} km; E de {con['E'][lob].min():+.1f} a {con['E'][lob].max():+.1f}")
sE, sN = (SAB[0] - LON0) * KX, (SAB[1] - LAT0) * KY; filas = ["caso,mitad_oeste_mm,mitad_este_mm,min_lobulo_mm,max_lobulo_mm,media_5km_sabancaya_mm"]
for nom, p in (("con sismo", con), ("sin sismo", sin), ("modelo", mod)):
    m = griddata((con["E"].ravel(), con["N"].ravel()), lob.ravel().astype(float), (p["E"], p["N"]), method="nearest") > .5; v = p["uE"]
    s = np.nanmean(v[np.hypot(p["E"] - sE, p["N"] - sN) < 5])
    filas.append(f"{nom},{np.nanmean(v[m & (p['E'] < cE)]):.1f},{np.nanmean(v[m & (p['E'] >= cE)]):.1f},{np.nanmin(v[m]):.1f},{np.nanmax(v[m]):.1f},{s:.1f}")
print("\n".join(filas)); (SALIDA / "este_oeste_control.csv").write_text("\n".join(filas) + "\n", encoding="utf-8")

# %% Figura
dentro = lambda c: ((c[:, 0] > VENT[0]) & (c[:, 0] < VENT[1]) & (c[:, 1] > VENT[2]) & (c[:, 1] < VENT[3])).any()
d = [np.array(f["geometry"]["coordinates"]) for f in json.load(open(AREA / "falla_AR43d_colihuire_huatajcucho.geojson", encoding="utf-8"))["features"]]
h = [np.array(f["geometry"]["coordinates"]) for f in json.load(open(AREA / "fallas_cercanas_epicentro.geojson", encoding="utf-8"))["features"]
     if f["properties"]["codigo"] == "AR-43-h"]
halo = lambda lw: [withStroke(linewidth=lw, foreground="w")]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.62), sharex=True, sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=.02, h_pad=.02, wspace=.01)
for a, p, t in zip(ax, (con, sin, mod), ("(a) Con sismo", "(b) Sin sismo (control)", "(c) Modelo de la fuente")):
    im = a.pcolormesh(p["lon"], p["lat"], np.ma.masked_invalid(p["uE"]), cmap=CMAP, vmin=-LIM, vmax=LIM, shading="gouraud", rasterized=True)
    a.contour(p["lon"], p["lat"], np.ma.masked_invalid(p["uE"]), levels=NIV, colors="0.25", linestyles="-", linewidths=0.45, zorder=3)
    for tr, c in [(x, "firebrick") for x in d if dentro(x)] + [(x, "#7b2cbf") for x in h if dentro(x)]:
        a.plot(tr[:, 0], tr[:, 1], color=c, lw=1.1, path_effects=halo(2), zorder=4)
    a.contour(con["lon"], con["lat"], np.where(np.hypot(con["E"] - cE, con["N"] - cN) < 7, con["uU"], 0), levels=[-8], colors="#0b6b2b",
              linestyles=[(0, (3, 1.5))], linewidths=1.5, zorder=5)
    X, Y = np.meshgrid(np.arange(-12.4, 13, 3.1), np.arange(-11, 14, 3.1)); ok = np.isfinite(p["uE"])
    V = griddata((p["E"][ok], p["N"][ok]), p["uE"][ok], (X, Y), method="linear"); V[np.abs(V) < 1] = np.nan
    if a is ax[0]: V[(Y < -10) & (X < 1)] = np.nan          # sin flechas debajo de la barra de escala
    V[(Y > 10) & (X > 10)] = np.nan                          # ni debajo del símbolo del norte
    fl = dict(angles="xy", scale_units="xy", scale=600, width=.008, headwidth=3.4, headlength=4, headaxislength=3.6, minlength=.1, color="0.1", pivot="mid")
    a.quiver(LON0 + X / KX, LAT0 + Y / KY, V, 0 * V, zorder=6, **fl)
    a.plot(LON0, LAT0, marker="*", ms=9, mfc="gold", mec="k", mew=.6, ls="", zorder=8)
    a.plot(*SAB, marker="^", ms=5, mfc="saddlebrown", mec="k", mew=.6, ls="", zorder=7)
    a.annotate("Sabancaya", SAB, xytext=(-8, -14.5), textcoords="offset points", ha="left", fontsize=6, style="italic",
               zorder=7, bbox=dict(boxstyle="round,pad=.1", fc="w", ec="none", alpha=.75))
    a.set_xlim(VENT[0], VENT[1]); a.set_ylim(VENT[2], VENT[3]); a.set_aspect(1 / math.cos(math.radians(15.8)))
    a.set_title(t, fontsize=7.5, pad=3); a.set_xlabel("Longitud (°)", labelpad=1.5); a.set_xticks([-71.85, -71.75, -71.65]); a.tick_params(labelsize=6.5, length=2.5, pad=2)
ax[0].set_ylabel("Latitud (°)", labelpad=1)
for a in ax: flecha_norte(a, 6)
caja = lambda a, x, w: a.add_patch(plt.Rectangle((x, -15.9175), w, .0225, fc="w", ec="0.5", lw=.4, zorder=9))
for i, (c, t) in enumerate((("k", "0"), ("w", "5"), (None, "10 km"))):     # barra de escala de dos tramos, como la de la Figura 5; a 3.3 y 1.1 mm de los bordes, como en la Figura 4
    if c: ax[0].add_patch(plt.Rectangle((-71.865 + i * 5 / KX, -15.9133), 5 / KX, .0055, fc=c, ec="k", lw=.6, zorder=9))
    ax[0].text(-71.865 + i * 5 / KX, -15.9048, t, ha="center", va="bottom", fontsize=6, zorder=10, bbox=dict(boxstyle="round,pad=.05", fc="w", ec="none", alpha=.7))
caja(ax[2], -71.880, .062); ax[2].quiver([-71.849], [-15.9125], [10], [0], zorder=10, **fl)
ax[2].text(-71.849, -15.9095, "10 mm", ha="center", va="bottom", fontsize=6, zorder=10)
cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.012, shrink=.86); cb.set_label("Este-Oeste (mm), positivo hacia el este", labelpad=2); cb.ax.tick_params(labelsize=6.5, length=2.5, pad=2)
H = [Line2D([], [], marker="*", ms=8, mfc="gold", mec="k", mew=.6, ls="", label="Epicentro IGP"),
     Line2D([], [], marker="^", ms=5, mfc="saddlebrown", mec="k", mew=.6, ls="", label="Volcán"),
     Line2D([], [], color="#0b6b2b", lw=1.5, ls=(0, (3, 1.5)), label="Lóbulo de subsidencia (−8 mm)"),
     Line2D([], [], color="0.25", lw=0.6, label="Contornos cada 4 mm, sin el 0"),
     Line2D([], [], color="firebrick", lw=1.3, label="Falla Colihuire–Huatajcucho (AR-43-d)"),
     Line2D([], [], color="#7b2cbf", lw=1.3, label="AR-43-h Hualca Hualca–Jatun Rumi")]
fig.legend(handles=H, loc="outside lower center", ncol=3, fontsize=6.5, handlelength=2, columnspacing=1.4, borderpad=.4)
for ext in ("png", "pdf"): fig.savefig(SALIDA / f"este_oeste_control.{ext}", dpi=400)