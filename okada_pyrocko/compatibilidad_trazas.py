# %% [markdown]
# # Compatibilidad de la fuente con las trazas cartografiadas
# Buzamiento que debería tener un plano recto para unir el centroide del escenario principal (N115, covarianza C30) con la traza de
# cada falla en superficie (Ecuación 12 del artículo): delta = atan(z_c / d), con d la separación horizontal perpendicular al rumbo.
# Separación: media de la distancia perpendicular al rumbo de la falla de los puntos de la traza (densificada cada 50 m) a menos de
# 4 km del centroide. Mejor ajuste: covarianza_inversion.csv; intervalo del 95 % (percentiles 2.5 y 97.5): todas las muestras de las
# dos corridas N115 de covarianza_muestras.npz, cada una con su propio centroide y su propia traza a menos de 4 km, más un error de
# digitalización de la traza de +-1 km (95 %; gaussiano, sigma = 1/1.96 km) en la separación, independiente en cada muestra.
# Trazas digitalizadas de INGEMMET (2015): tramo oriental de la AR-43-d (Colihuire-Huatajcucho, N115), AR-43-h (Hualca Hualca-Jatun
# Rumi, N131) y la traza sin código de rumbo N109.
# Salida (en la subcarpeta salida/): compatibilidad_trazas.csv (Tabla 13 del artículo).
# Ejecutar tras inversion_covarianza.py (ajustes y muestreo).

# %%
import json, math
from pathlib import Path
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
SALIDA = AQUI / "salida"
FALLAS = AQUI.parent / "figuras" / "datos"
EPI = (-71.75, -15.80)                                   # epicentro del IGP (Tabla 1 del informe)
KL, KN = 111.32 * math.cos(math.radians(EPI[1])), 110.54  # km por grado
RADIO, PASO = 4.0, 0.05                                  # km
ERR_DIG = 1.0 / 1.96                                     # km (1 sigma): +-1 km al 95 %
SEMILLA = 20261216
TRAZAS = [  # nombre, archivo, filtro de las propiedades, rumbo de la falla (grados)
    ("Colihuire-Huatajcucho (AR-43-d, or.)", "falla_AR43d_colihuire_huatajcucho.geojson", lambda p: True, 115),
    ("Hualca Hualca-Jatun Rumi (AR-43-h)", "fallas_cercanas_epicentro.geojson", lambda p: p.get("codigo") == "AR-43-h", 131),
    ("Sin código (N109)", "fallas_cercanas_epicentro.geojson", lambda p: p.get("idx_pdf") == 2469, 109),
]


def traza(archivo, filtro):
    """Puntos de la traza cada PASO km, en km al este y al norte del epicentro del IGP."""
    P = []
    for f in json.load(open(FALLAS / archivo, encoding="utf-8"))["features"]:
        if not filtro(f["properties"]): continue
        g = f["geometry"]
        for c in (g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]):
            x = np.array(c)[:, :2]; x = np.column_stack([(x[:, 0] - EPI[0]) * KL, (x[:, 1] - EPI[1]) * KN])
            for a, b in zip(x[:-1], x[1:]):
                n = max(int(np.hypot(*(b - a)) / PASO), 1); P += [a + (b - a) * i / n for i in range(n)]
    return np.array(P)


def separacion(P, rumbo, E, N):
    """Separación media perpendicular al rumbo para cada centroide (E, N); positiva si la traza queda en el lado hacia el que buza un
    plano de ese rumbo (regla de la mano derecha: al SO para N115). NaN si no hay traza a menos de RADIO km."""
    s = math.radians(rumbo); ud = np.array([math.cos(s), -math.sin(s)]); out = np.full(len(E), np.nan)
    for i in range(0, len(E), 2000):
        dE = P[None, :, 0] - E[i:i + 2000, None]; dN = P[None, :, 1] - N[i:i + 2000, None]
        m = np.hypot(dE, dN) < RADIO; o = dE * ud[0] + dN * ud[1]; n = m.sum(axis=1)
        out[i:i + 2000] = np.where(n > 0, (o * m).sum(axis=1) / np.maximum(n, 1), np.nan)
    return out


def angulo(z, d):
    """atan2(z, d) en grados: < 90 si la traza queda al lado del buzamiento (el plano necesario buza en sentido contrario, al NE para
    N115) y > 90 si queda al otro lado; el buzamiento es min(a, 180 - a)."""
    return np.degrees(np.arctan2(z, d))


# %%
if __name__ == "__main__":
    for f in ("covarianza_inversion.csv", "covarianza_muestras.npz"):
        if not (SALIDA / f).exists(): raise SystemExit(f"Falta salida/{f}: ejecutar antes inversion_covarianza.py (ajustes y muestreo).")
    inv = pd.read_csv(SALIDA / "covarianza_inversion.csv")
    b = inv[(inv.caso == "C30") & (inv.escenario == "N115") & (inv.geometrias == "AD")].iloc[0]
    z = np.load(SALIDA / "covarianza_muestras.npz")
    M = np.concatenate([z[k].reshape(-1, z[k].shape[-1]) for k in ("N115_1", "N115_2")])    # dE, dN, ztop, buz., L, W, slip
    zc = M[:, 2] + .5 * M[:, 5] * np.sin(np.radians(M[:, 3]))
    print(f"mejor ajuste: centro ({b.dE:.2f}, {b.dN:.2f}) km, centroide a {b.z_centroide:.2f} km; muestras: {len(M)}")
    filas = []
    for nombre, archivo, filtro, rumbo in TRAZAS:
        P = traza(archivo, filtro)
        d0 = float(separacion(P, rumbo, np.array([b.dE]), np.array([b.dN]))[0]); a0 = float(angulo(b.z_centroide, d0))
        d = separacion(P, rumbo, M[:, 0], M[:, 1]) + np.random.default_rng(SEMILLA).normal(0, ERR_DIG, len(M))
        ok = np.isfinite(d); a = angulo(zc[ok], d[ok])
        lo, hi = np.percentile(a, [2.5, 97.5])
        # Sentido del plano necesario: hacia el lado del centroide visto desde la traza (NE si la traza queda al SO).
        sentido = "NE" if d0 > 0 else "SO"; f_ne = float((d[ok] > 0).mean())
        buz = a0 if a0 <= 90 else 180 - a0
        if d0 > 0: ilo, ihi = lo, min(hi, 90.0)       # intervalo del buzamiento hacia el NE (90 = vertical)
        else: ilo, ihi = 180 - min(hi, 180), min(180 - lo, 90.0)
        filas.append(dict(traza=nombre, rumbo=rumbo, separacion_km=abs(d0), lado_traza="SO" if d0 > 0 else "NE", buzamiento=buz,
                          buz_p2_5=ilo, buz_p97_5=ihi, sentido=sentido, fraccion_sentido=f_ne if sentido == "NE" else 1 - f_ne,
                          separacion_mediana_muestras=float(np.median(np.abs(d[ok]))), n_muestras=int(ok.sum())))
        print(f"  {nombre}: {abs(d0):.2f} km al {filas[-1]['lado_traza']}, buzamiento {buz:.1f} ({ilo:.1f}-{ihi:.1f}) hacia el {sentido}, "
              f"en el {100 * filas[-1]['fraccion_sentido']:.1f} % de las muestras (n = {ok.sum()})")
    pd.DataFrame(filas).round(3).to_csv(SALIDA / "compatibilidad_trazas.csv", index=False)
    print("guardado: salida/compatibilidad_trazas.csv")
