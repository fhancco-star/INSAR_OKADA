# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Covarianza espacial del ruido: semivariograma experimental y covarianza exponencial
# Datos: bloques de 16x16 px (~450 m) del LOS sin GACOS, tras restar el plano ajustado a la zona estable (`bloques_control.npz`,
# que escribe pares_control.py). Zona: a más de 15 km del epicentro del IGP y coherencia media del bloque > 0.6 (fuera del área
# epicentral). Semivariograma isótropo: gamma(r) = media[(z(x) - z(x+h))^2] / 2 sobre todos los pares de bloques (exacto, por FFT).
# Ajuste: gamma(r) = s2 * (1 - exp(-r/a)), es decir C(r) = s2 * exp(-r/a) (Lohman y Simons, 2005). Se ajusta hasta R_MAX km; el
# detalle lleva otros límites para ver la sensibilidad. Al restar un plano se quita parte del ruido de gran longitud de onda.
# Ejecutar tras pares_control.py. Salidas (en la subcarpeta salida/): `covarianza_ruido.csv`, `covarianza_ruido_detalle.csv`, `semivariograma.png`.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

try:
    BASE = Path(__file__).resolve().parent
except NameError:                        # se ejecuta como notebook
    BASE = Path.cwd()
SALIDA = BASE / "salida"
BLOQUES = SALIDA / "bloques_control.npz"
if not BLOQUES.exists():
    raise SystemExit(f"Falta {BLOQUES}: ejecute antes pares_control.py")
R_EPI, COH_MIN = 15.0, 0.6
R_MAX, LIMITES = 30.0, (20.0, 30.0, 40.0)
PASO = 0.5

z = np.load(BLOQUES)
B = {}
for k in z.files:
    g, t, n = k.split("_", 2)
    B.setdefault(({"D": "Descendente", "A": "Ascendente"}[g], {"cos": "cosísmico", "con": "control"}[t[:3]]), {})[n] = z[k]

def semivariograma(v, dx, dy, rmax):
    """Semivariograma isótropo exacto de una malla regular con huecos (NaN)."""
    m = np.isfinite(v); f = np.where(m, v - np.nanmean(v), 0.0)
    h, w = v.shape; s = (2 * h, 2 * w)
    F = lambda a: np.fft.rfft2(a, s)
    M, Z, Z2 = F(m.astype(float)), F(f), F(f * f)
    n = np.fft.irfft2(M * np.conj(M), s)
    suma = np.fft.irfft2(Z2 * np.conj(M) + M * np.conj(Z2) - 2 * Z * np.conj(Z), s)
    iy = np.fft.fftfreq(s[0], 1 / s[0]); ix = np.fft.fftfreq(s[1], 1 / s[1])
    r = np.hypot(iy[:, None] * dy, ix[None, :] * dx)
    n = np.round(n)
    ok = (n > 0) & (r > 0) & (r <= rmax)
    c = (r[ok] / PASO).astype(int)
    N = np.bincount(c, n[ok]); S = np.bincount(c, suma[ok]); Rm = np.bincount(c, r[ok] * n[ok])
    q = N > 0
    return Rm[q] / N[q], 0.5 * S[q] / N[q], N[q] / 2

expo = lambda r, s2, a: s2 * (1 - np.exp(-r / a))
filas, detalle, curvas = [], [], {}
for (geo, tipo), b in sorted(B.items(), key=lambda q: (q[0][0] == "Ascendente", q[0][1] == "control")):
    est = np.isfinite(b["sinr"]) & (b["coh"] > COH_MIN) & (np.hypot(b["E"], b["N"]) > R_EPI)
    dx = float(np.nanmedian(np.diff(b["E"], axis=1))); dy = float(abs(np.nanmedian(np.diff(b["N"], axis=0))))
    v = np.where(est, b["sinr"], np.nan)
    r, g, n = semivariograma(v, dx, dy, max(LIMITES))
    curvas[geo, tipo] = (r, g)
    dif5 = float(np.sqrt(2 * np.interp(5.0, r, g)))          # diferencia típica (RMS) entre dos bloques separados 5 km
    gmax = float(np.interp(R_MAX, r, g))
    for lim in LIMITES:
        q = r <= lim
        (s2, a), _ = curve_fit(expo, r[q], g[q], p0=(np.nanvar(v), 8.0), bounds=((0, .1), (np.inf, 500)))
        rms = float(np.sqrt(np.mean((expo(r[q], s2, a) - g[q]) ** 2)))
        d = dict(geometria=geo, par=tipo, r_max_km=lim, sigma_mm=np.sqrt(s2), a_km=a, rms_ajuste_mm2=rms, rms_rel=rms / s2, dif_5km_mm=dif5, semiv_30km_mm2=gmax,
                 sigma_bloques_mm=float(np.nanstd(v, ddof=1)), n_bloques=int(est.sum()), dx_km=dx, dy_km=dy)
        detalle.append(d)
        if lim == R_MAX:
            filas.append(d)
T = pd.DataFrame(filas); T.to_csv(SALIDA / "covarianza_ruido.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
D = pd.DataFrame(detalle); D.to_csv(SALIDA / "covarianza_ruido_detalle.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
print(D.round(2).to_string())

# %%
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
for a_, geo in zip(ax, ("Ascendente", "Descendente")):
    for tipo, c in (("cosísmico", "tab:blue"), ("control", "tab:orange")):
        r, g = curvas[geo, tipo]; f = T[(T.geometria == geo) & (T.par == tipo)].iloc[0]
        a_.plot(r, g, "o", ms=3, color=c, label=f"Par {'cosísmico' if tipo == 'cosísmico' else 'de control'}")
        x = np.linspace(0, R_MAX, 200); a_.plot(x, expo(x, f.sigma_mm ** 2, f.a_km), color=c, lw=1.5)
    a_.set_title(geo, fontsize=10); a_.set_xlabel("Distancia (km)"); a_.set_ylabel("Semivarianza (mm²)"); a_.grid(ls=":", alpha=.6); a_.legend(fontsize=8)
    a_.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(SALIDA / "semivariograma.png", dpi=250)
