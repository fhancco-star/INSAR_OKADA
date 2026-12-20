"""Prueba nula: contraste local = media(r<ri) - mediana(corona r1..r2), en bloques de 16x16 px, LOS sin GACOS.
Mismo barrido (máscara, malla de 0.5 km, cobertura mínima 60 %) en el par cosísmico y en el de control. Ejecutar tras pares_control.py
(lee salida/bloques_control.npz y escribe salida/control_prueba_nula.csv).
Las ventanas se solapan: los centros NO son muestras independientes, los porcentajes no son valores p."""
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

SALIDA = Path(__file__).resolve().parent / "salida"
BLOQUES = SALIDA / "bloques_control.npz"
# (radio interior, corona r1, corona r2, coherencia mínima, distancia mínima a los volcanes); distancias en km
CFG = ((1.5, 4, 8, .6, 5), (2.5, 5, 10, .6, 5), (2.5, 5, 10, .4, 3), (4, 7, 12, .6, 5), (4, 7, 12, .4, 3))
PASO, AREA_BLOQUE = 0.5, 0.45 ** 2

def barrido(arg):
    g, t, (ri, r1, r2, cmin, dv) = arg
    z = np.load(BLOQUES)
    b = {k.split("_")[2]: z[k] for k in z.files if k[0] == g and k.split("_")[1][:3] == t}
    v = np.where((b["coh"] > cmin) & (b["dv"] > dv), b["los"], np.nan); ok = np.isfinite(v)
    e, n, x = b["E"][ok], b["N"][ok], v[ok]; out = []
    ni, nj = .6 * math.pi * ri ** 2 / AREA_BLOQUE, .6 * math.pi * (r2 ** 2 - r1 ** 2) / AREA_BLOQUE
    for c0 in np.arange(-70, 70.01, PASO):
        s = np.abs(e - c0) < r2
        if s.sum() < nj: continue
        es, ns, xs = e[s], n[s], x[s]
        for c1 in np.arange(-45, 90.01, PASO):
            q = np.hypot(es - c0, ns - c1); i = q < ri
            if i.sum() <= ni: continue
            j = (q > r1) & (q < r2)
            if j.sum() > nj: out.append((c0, c1, xs[i].mean() - np.median(xs[j])))
    return np.array(out)

if __name__ == "__main__":
    if not BLOQUES.exists():
        raise SystemExit(f"Falta {BLOQUES}: ejecute antes pares_control.py")
    tareas = [(g, t, c) for g in "DA" for c in CFG for t in ("cos", "con")]
    with ProcessPoolExecutor(4) as ex: R = dict(zip(tareas, ex.map(barrido, tareas)))
    filas = []
    for g in "DA":
        for cfg in CFG:
            C, K = R[g, "cos", cfg], R[g, "con", cfg]
            cer = C[np.hypot(C[:, 0], C[:, 1]) < 8]; m = cer[cer[:, 2].argmin()]
            rk = np.hypot(K[:, 0], K[:, 1]); s = K[np.hypot(K[:, 0] - m[0], K[:, 1] - m[1]).argmin()]
            km, k30 = K[K[:, 2].argmin()], K[rk < 30]
            filas.append(dict(geo=g, ri=cfg[0], r1=cfg[1], r2=cfg[2], coh=cfg[3], dv=cfg[4], cos=m[2], E=m[0], N=m[1], ctrl_sitio=s[2],
                ctrl_min8=K[rk < 8][:, 2].min(), ctrl_min30=k30[:, 2].min(), ctrl_min=km[2], min_E=km[0], min_N=km[1], ctrl_max=K[:, 2].max(),
                ctrl_max30=k30[:, 2].max(), sd=K[:, 2].std(), n=len(K), pct_menor=100 * (K[:, 2] <= m[2]).mean(), pct_abs=100 * (np.abs(K[:, 2]) >= -m[2]).mean()))
    P = pd.DataFrame(filas); P.to_csv(SALIDA / "control_prueba_nula.csv", index=False, float_format="%.3f", encoding="utf-8-sig")
    print(P.round(2).to_string())