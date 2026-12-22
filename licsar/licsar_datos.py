# %% [markdown]
# # Productos LiCSAR (COMET): lista de pares, descarga recortada y lectura en bloques (Sección 3.8 del artículo)
# Tramas: 127D_10619_131313 (descendente) y 047A_10580_131313 (ascendente). Se usan los productos a resolución completa
# (0.001°, ~110 m): fase desenrollada (geo.unw.tif, radianes), coherencia (geo.cc.tif, 0-255) y vector LOS (metadata geo.E/N/U.tif).
# Por geometría: los 11 pares consecutivos de 12 días (el descendente del 30 de abril al 24 de mayo es de 24 días, porque falta el
# 12 de mayo) y el par cosísmico de 24 días de la Tabla 4 (descendente 24 de mayo-17 de junio; ascendente 18 de mayo-11 de junio).
# Descarga: solo una ventana de ~±38 km alrededor del epicentro del IGP, leída por rangos HTTP (/vsicurl/) desde el archivo CEDA,
# en la subcarpeta datos_licsar/ (no se sube al repositorio; la variable de entorno LICSAR_DATOS indica otra carpeta). Si un archivo
# ya existe, no se vuelve a descargar. Necesita conexión a internet.
# Convención: LOS (mm) = -fase * lambda / (4 pi), positivo hacia el satélite (la de LiCSBAS y la del artículo); se comprueba con la
# correlación con los mapas propios en analisis_licsar.py.
# Uso: python licsar_datos.py   (descarga 54 archivos ya recortados, unos 100 MB en total)

# %%
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
DATOS = Path(os.environ.get("LICSAR_DATOS", BASE / "datos_licsar"))     # se crea al descargar
URL = "https://dap.ceda.ac.uk/neodc/comet/data/licsar_products"
TRAMA = {"D": ("127", "127D_10619_131313"), "A": ("47", "047A_10580_131313")}
FECHAS = {"D": ["20230313", "20230325", "20230406", "20230418", "20230430", "20230524", "20230605", "20230617", "20230629",
                "20230711", "20230723", "20230804"],
          "A": ["20230319", "20230331", "20230412", "20230424", "20230506", "20230518", "20230530", "20230611", "20230623",
                "20230705", "20230717", "20230729"]}
COS24 = {"D": ("20230524", "20230617"), "A": ("20230518", "20230611")}     # pares cosísmicos de la Tabla 4
EVENTO, PRECURSOR = "20230603", "20230528"     # evento principal (3 jun 01:49 UTC) y precursor del 28 de mayo (fechas UTC)
VENTANA = (-72.13, -71.37, -16.15, -15.45)     # lon_min, lon_max, lat_min, lat_max
LAMBDA = 0.05546576                            # longitud de onda de Sentinel-1 (m)
EPI = (-71.75, -15.80)
VOLC = [(-71.872, -15.725), (-71.857, -15.787), (-71.878, -15.828)]       # Hualca Hualca, Sabancaya, Ampato
KL, KN = 111.32 * math.cos(math.radians(EPI[1])), 110.54                  # km por grado (este, norte)
ENTORNO = dict(GDAL_HTTP_USERAGENT="Mozilla/5.0", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3")


def pares(k):
    """Pares consecutivos de la geometría k y el cosísmico de 24 días."""
    f = FECHAS[k]; return [(a, b) for a, b in zip(f[:-1], f[1:])] + [COS24[k]]


def nombre(p): return f"{p[0]}_{p[1]}"


def tipo(p):
    """Clase del par: cosísmico (cruza el evento principal), precursor (solo el del 28 de mayo) o sin sismo."""
    if p[0] < EVENTO < p[1]: return "cosísmico"
    if p[0] < PRECURSOR < p[1]: return "precursor"
    return "sin sismo"


def fechas_escalon(k, n):
    """Las n fechas inmediatamente anteriores y posteriores al evento principal (Ecuación 13)."""
    f = FECHAS[k]; return [x for x in f if x < EVENTO][-n:], [x for x in f if x > EVENTO][:n]


def pesos_escalon(k, n):
    """Peso de cada par consecutivo en el escalón S = media(C(t+)) - media(C(t-)), con C(t) acumulado desde la primera fecha:
    un par (a, b) entra en C(t) para t >= b, así que su peso es [#(t+ >= b) - #(t- >= b)] / n. Solo los pares con peso distinto de 0."""
    pre, pos = fechas_escalon(k, n); f = FECHAS[k]; w = {}
    for a, b in zip(f[:-1], f[1:]):
        q = (sum(t >= b for t in pos) - sum(t >= b for t in pre)) / n
        if abs(q) > 1e-12: w[a, b] = q
    return w


def ruta(k, p, prod):
    """Archivo local recortado; prod = unw, cc (par) o E, N, U (metadata, p = None)."""
    t = TRAMA[k][1]
    return DATOS / t / (f"{t}.geo.{prod}.tif" if p is None else f"{nombre(p)}.geo.{prod}.tif")


def remoto(k, p, prod):
    n, t = TRAMA[k]
    return f"{URL}/{n}/{t}/metadata/{t}.geo.{prod}.tif" if p is None else f"{URL}/{n}/{t}/{nombre(p)}/{nombre(p)}.geo.{prod}.tif"


def recortar(url, destino, intentos=3):
    import rasterio
    from rasterio.windows import from_bounds, transform as wtransform
    for i in range(intentos):
        try:
            with rasterio.Env(**ENTORNO), rasterio.open("/vsicurl/" + url) as s:
                w = from_bounds(VENTANA[0], VENTANA[2], VENTANA[1], VENTANA[3], s.transform).round_offsets().round_lengths()
                a = s.read(1, window=w); perfil = s.profile.copy()
                perfil.update(height=a.shape[0], width=a.shape[1], transform=wtransform(w, s.transform), compress="deflate",
                              tiled=False, blockxsize=None, blockysize=None)
            destino.parent.mkdir(parents=True, exist_ok=True); tmp = destino.with_suffix(".parcial.tif")
            with rasterio.open(tmp, "w", **{q: v for q, v in perfil.items() if v is not None}) as d: d.write(a, 1)
            tmp.replace(destino); return True
        except Exception as e:
            print(f"   intento {i + 1}: {e}", flush=True); time.sleep(5)
    return False


def descargar():
    faltan = []
    for k in "DA":
        trabajos = [(None, q) for q in "ENU"] + [(p, q) for p in pares(k) for q in ("unw", "cc")]
        for p, q in trabajos:
            d = ruta(k, p, q)
            if d.exists(): continue
            t = time.time(); ok = recortar(remoto(k, p, q), d)
            print(f"{'ok   ' if ok else 'FALLA'} {d.parent.name}/{d.name} ({time.time() - t:.0f} s)", flush=True)
            if not ok: faltan.append(d.name)
    print("faltan:", faltan if faltan else "ninguno")
    return not faltan


# ----------------------- lectura
def leer(k, p, prod="unw"):
    """Malla del producto (float, NaN sin dato) y transformación. unw -> LOS en mm (positivo hacia el satélite); cc -> 0-1.
    Todos los productos se devuelven en la malla común de la trama (la de la metadata, 0.001°): algunos interferogramas reprocesados
    por LiCSAR tienen un píxel algo distinto (0.0010003°), y se remuestrean con interpolación bilineal."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    for q in (ruta(k, None, "E"), ruta(k, p, prod)):
        if not q.exists():
            raise SystemExit(f"Falta {q}.\nEjecute antes «python licsar_datos.py», que descarga los productos LiCSAR (necesita internet).")
    with rasterio.open(ruta(k, None, "E")) as s:
        t, forma, crs = s.transform, s.shape, s.crs
    with rasterio.open(ruta(k, p, prod)) as s:
        a = s.read(1).astype("float64")
        if s.nodata is not None and not np.isnan(s.nodata): a[a == s.nodata] = np.nan
        if prod == "unw": a[a == 0] = np.nan
        if not s.transform.almost_equals(t, precision=1e-9) or s.shape != forma:
            b = np.full(forma, np.nan)
            reproject(a, b, src_transform=s.transform, src_crs=s.crs, dst_transform=t, dst_crs=crs, src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
            a = b
    if prod == "unw":
        a[(a == 0) | ~np.isfinite(a)] = np.nan; a *= -LAMBDA / (4 * math.pi) * 1e3
    elif prod == "cc":
        a[a == 0] = np.nan; a /= 255.0
    else:
        a[a == 0] = np.nan
    return a, t


def combinar(k, pesos):
    """Suma ponderada de los mapas LOS (mm) de varios pares, píxel a píxel (NaN donde falte alguno). pesos: {par: peso}."""
    s, t0 = None, None
    for p, w in pesos.items():
        a, t = leer(k, p)
        if s is None: s, t0 = w * a, t
        else:
            assert t.almost_equals(t0, precision=1e-9) and a.shape == s.shape, f"malla distinta en {nombre(p)}"
            s = s + w * a
    return s, t0


def malla(t, forma):
    """Longitud, latitud, este y norte (km respecto al epicentro) de los centros de píxel."""
    h, w = forma; lon, lat = np.meshgrid(t.c + t.a * (np.arange(w) + .5), t.f + t.e * (np.arange(h) + .5))
    return lon, lat, (lon - EPI[0]) * KL, (lat - EPI[1]) * KN


def a_bloques(a, n, minimo=0.5):
    """Media de bloques de n x n píxeles (NaN si hay menos de `minimo` de píxeles con dato)."""
    h, w = a.shape; hh, ww = h // n * n, w // n * n; q = a[:hh, :ww].reshape(hh // n, n, ww // n, n)
    c = np.isfinite(q).sum((1, 3)); s = np.nansum(q, (1, 3))
    return np.where(c >= minimo * n * n, s / np.maximum(c, 1), np.nan)


def bloques(k, mapa, n, t):
    """Diccionario de bloques de n x n píxeles de un mapa LOS (mm) de la geometría k: E, N, lon, lat, dv (km al volcán más cercano),
    los y vector LOS de LiCSAR (lE, lN, lU)."""
    lon, lat, E, N = malla(t, mapa.shape)
    b = dict(E=a_bloques(E, n, 0), N=a_bloques(N, n, 0), lon=a_bloques(lon, n, 0), lat=a_bloques(lat, n, 0), los=a_bloques(mapa, n))
    b["dv"] = np.min([np.hypot((b["lon"] - x) * KL, (b["lat"] - y) * KN) for x, y in VOLC], axis=0)
    for q in "ENU": b["l" + q] = a_bloques(leer(k, None, q)[0], n, 0)
    return b


def contraste(b, c0, c1, ri, r1, r2, dv=5.0):
    """Contraste local en (c0, c1): media de los bloques a menos de ri menos mediana de la corona r1-r2, a más de dv km de los
    volcanes y sin máscara de coherencia. Devuelve (contraste, bloques en el círculo, bloques en la corona)."""
    ok = np.isfinite(b["los"]) & (b["dv"] > dv); q = np.hypot(b["E"] - c0, b["N"] - c1)
    i, j = ok & (q < ri), ok & (q > r1) & (q < r2)
    if i.sum() == 0 or j.sum() == 0: return np.nan, int(i.sum()), int(j.sum())
    return float(b["los"][i].mean() - np.median(b["los"][j])), int(i.sum()), int(j.sum())


if __name__ == "__main__":
    print("carpeta de datos:", DATOS)
    sys.exit(0 if descargar() else 1)
