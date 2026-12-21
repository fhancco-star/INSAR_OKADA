# %% [markdown]
# # Dispersión del LOS cosísmico según la coherencia, en la zona estable
# Apoya el umbral de coherencia de 0.6 (Tabla 5 del artículo). Datos: bloques de 16x16 px (~450 m) de `bloques_control.npz` (escrito por
# pares_control.py), a más de 15 km del epicentro del IGP y tras restar la rampa. La coherencia es la media de cada bloque.
# Ejecutar tras pares_control.py. Salida (en la subcarpeta salida/): `dispersion_coherencia.csv`.

# %%
from pathlib import Path
import numpy as np
import pandas as pd

SALIDA = Path(__file__).resolve().parent / "salida"
if not (SALIDA / "bloques_control.npz").exists(): raise SystemExit("Falta salida/bloques_control.npz: ejecute antes pares_control/pares_control.py")
z = np.load(SALIDA / "bloques_control.npz"); filas = []
for g, nombre in (("A", "Ascendente"), ("D", "Descendente")):
    b = {q.split("_", 2)[2]: z[q] for q in z.files if q.startswith(f"{g}_cos")}
    estable = np.isfinite(b["sinr"]) & (np.hypot(b["E"], b["N"]) > 15)
    for c0, c1 in ((0, .2), (.2, .4), (.4, .6), (.6, 1)):
        m = estable & (b["coh"] > c0) & (b["coh"] <= c1)
        filas.append(dict(geometria=nombre, coherencia=f"{c0}-{c1}", n_bloques=int(m.sum()), sigma_mm=float(b["sinr"][m].std(ddof=1))))
T = pd.DataFrame(filas); T.to_csv(SALIDA / "dispersion_coherencia.csv", index=False, float_format="%.2f", encoding="utf-8-sig"); print(T.round(2).to_string(index=False))
