# %% [markdown]
# # Tabla 6 del artículo: LOS dentro y fuera del lóbulo epicentral (pares cosísmicos, sin GACOS)
# Datos: bloques de 16x16 px (~450 m) de `bloques_control.npz` (escrito por pares_control.py), sin restar rampa y referidos a la mediana
# de la zona estable de cada mapa (a más de 15 km del epicentro y con coherencia > 0.6). Mínimo: el del LOS suavizado a menos de 12 km
# del epicentro y a más de 5 km de los volcanes. Dentro: a menos de 4 km del mínimo; fuera: corona de 8-15 km (como la Tabla 6 de la V6).
# Ejecutar tras pares_control.py. Salida (en la subcarpeta salida/): `lobulo_dentro_fuera.csv` (con coherencia > 0.6, la de la tabla, y sin filtro de coherencia).

# %%
from pathlib import Path
import numpy as np
import pandas as pd

SALIDA = Path(__file__).resolve().parent / "salida"
if not (SALIDA / "bloques_control.npz").exists(): raise SystemExit("Falta salida/bloques_control.npz: ejecute antes pares_control/pares_control.py")
z = np.load(SALIDA / "bloques_control.npz"); filas = []
for g, nom in (("A", "Ascendente"), ("D", "Descendente")):
    b = {q.split("_", 2)[2]: z[q] for q in z.files if q.startswith(f"{g}_cos")}
    r = np.hypot(b["E"], b["N"]); v = b["los"] - np.nanmedian(b["los"][np.isfinite(b["los"]) & (b["coh"] > .6) & (r > 15)])
    i = np.nanargmin(np.where((r < 12) & (b["dv"] > 5), b["sm"], np.nan)); e, n = b["E"].flat[i], b["N"].flat[i]; d = np.hypot(b["E"] - e, b["N"] - n)
    for c in (.6, 0.):
        ok = np.isfinite(v) & (b["coh"] > c) & (b["dv"] > 5); a, f = v[ok & (d < 4)], v[ok & (d > 8) & (d < 15)]
        filas.append(dict(geometria=nom, coh_min=c, E_min=e, N_min=n, media_dentro=a.mean(), sigma_dentro=a.std(ddof=1), n_dentro=a.size,
                          media_fuera=f.mean(), sigma_fuera=f.std(ddof=1), n_fuera=f.size, contraste=a.mean() - f.mean()))
T = pd.DataFrame(filas); T.to_csv(SALIDA / "lobulo_dentro_fuera.csv", index=False, float_format="%.3f", encoding="utf-8-sig"); print(T.round(2).to_string())
