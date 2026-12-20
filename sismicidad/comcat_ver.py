# %% [markdown]
# # Sismicidad del USGS (ComCat) durante los pares InSAR (Secciones 2.1, 2.4, 5.4 y 5.5 del artículo)
# Consulta el servicio FDSN de eventos de ComCat (USGS) y comprueba:
# 1. Los eventos a menos de 100 km del epicentro del IGP (Tabla 1 de su informe: -15.80, -71.75) entre el 20 de abril y el
#    20 de junio de 2023 (M >= 2), con su distancia a ese epicentro y en qué pares InSAR caen (control y cosísmico de cada geometría).
# 2. El evento principal (us7000k5zj) y la réplica de Mww 5.1 (us7000k603): estaciones, distancia mínima, tensor de momento.
# 3. Las distancias entre los epicentros del IGP y del USGS citadas en la Sección 5.5, y la suma de los momentos de los dos tensores.
# Solo usa la biblioteca estándar de Python y necesita conexión a internet. Los resultados del catálogo pueden cambiar si el
# USGS revisa los eventos (consulta del artículo: 20 de diciembre de 2026).
# Salidas (en la subcarpeta salida/): comcat_eventos.csv y comcat_resumen.txt.

# %%
import csv, json, math, urllib.request
from datetime import datetime, timezone
from pathlib import Path

SALIDA = Path(__file__).resolve().parent / "salida"            # se crea sola
SALIDA.mkdir(exist_ok=True)
UA = {"User-Agent": "python-urllib"}                      # cliente genérico, sin datos personales
FDSN = "https://earthquake.usgs.gov/fdsnws/event/1/query"
IGP_T1 = (-15.80, -71.75)                                 # epicentro de la Tabla 1 del informe del IGP
IGP_TX = (-15.78, -71.72)                                 # epicentro del texto del mismo informe
EVENTOS = ("us7000k5zj", "us7000k603")                    # evento principal y réplica de Mww 5.1
# Pares InSAR: inicio y fin (UTC) = hora de adquisición de la maestra y de la esclava (Tabla 4 del artículo)
PARES = {"control_asc": ("2023-04-24T23:17:00", "2023-05-18T23:17:01"), "control_desc": ("2023-04-30T10:15:58", "2023-05-24T10:15:59"),
         "cosismico_asc": ("2023-05-18T23:17:01", "2023-06-11T23:17:02"), "cosismico_desc": ("2023-05-24T10:15:59", "2023-06-17T10:16:01")}


def consulta(**param):
    url = FDSN + "?" + "&".join(f"{k}={v}" for k, v in {"format": "geojson", **param}.items())
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def distancia(a, b):
    """Distancia de círculo máximo (km) entre dos puntos (lat, lon) en grados."""
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def mw(m0):
    return 2 / 3 * (math.log10(m0) - 9.1)


# %% Eventos a menos de 100 km
if __name__ == "__main__":
    lin = []
    r = consulta(starttime="2023-04-20", endtime="2023-06-20", latitude=IGP_T1[0], longitude=IGP_T1[1], maxradiuskm=100,
                 minmagnitude=2, orderby="time-asc")
    filas = []
    for f in r["features"]:
        p, (lon, lat, z) = f["properties"], f["geometry"]["coordinates"]
        t = datetime.fromtimestamp(p["time"] / 1000, tz=timezone.utc)
        pares = [n for n, (a, b) in PARES.items() if utc(a) <= t < utc(b)]
        filas.append(dict(id=f["id"], fecha_utc=t.strftime("%Y-%m-%d %H:%M:%S"), mag=p["mag"], tipo_mag=p["magType"], lat=lat, lon=lon,
                          prof_km=z, dist_igp_km=round(distancia((lat, lon), IGP_T1), 1), pares=" ".join(pares), estado=p["status"], lugar=p["place"]))
    with open(SALIDA / "comcat_eventos.csv", "w", newline="", encoding="utf-8-sig") as fo:
        w = csv.DictWriter(fo, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    lin.append(f"Eventos a menos de 100 km del epicentro del IGP, M >= 2, 20 abr - 20 jun 2023: {len(filas)}")
    for e in filas:
        lin.append(f"  {e['id']}  {e['fecha_utc']}  {e['tipo_mag']} {e['mag']}  {e['prof_km']:.0f} km de prof.  a {e['dist_igp_km']} km  [{e['pares'] or 'fuera de los pares'}]")
    for n in ("control_asc", "control_desc"):
        c = [e for e in filas if n in e["pares"].split()]
        lin.append(f"{n}: {len(c)} eventos; mayor magnitud {max((e['mag'] for e in c), default='-')}; M >= 4.5: {sum(e['mag'] >= 4.5 for e in c)}")

    # %% Evento principal y réplica
    m0 = {}
    for ev in EVENTOS:
        p = consulta(eventid=ev)["properties"]; o = p["products"]["origin"][0]["properties"]
        mt = [m["properties"] for m in p["products"].get("moment-tensor", []) if m.get("source") == "us"]
        lin.append(f"{ev}: {p['title']} ({p['magType']} {p['mag']}); estaciones {o.get('num-stations-used')}, distancia mínima "
                   f"{o.get('minimum-distance')} grados ({float(o.get('minimum-distance')) * 111.195:.0f} km), gap {o.get('azimuthal-gap')} grados, {o.get('review-status')}")
        if mt:
            q = mt[0]; m0[ev] = float(q["scalar-moment"]); cen = (float(q["derived-latitude"]), float(q["derived-longitude"]))
            lin.append(f"  tensor us: M0 {m0[ev]:.3g} N m; centroide {cen[0]}, {cen[1]}, {q['derived-depth']} km (a {distancia(cen, IGP_T1):.1f} km del IGP, Tabla 1); "
                       f"plano {q['nodal-plane-1-strike']}/{q['nodal-plane-1-dip']}/{q['nodal-plane-1-rake']}")
    if len(m0) == 2:
        s = sum(m0.values())
        lin.append(f"Réplica / principal: {m0['us7000k603'] / m0['us7000k5zj']:.0%}; suma de los dos tensores: {s:.3g} N m (Mw {mw(s):.2f}); "
                   f"momento ajustado del artículo 1.35e17 N m = {1.35e17 / s:.0%} de la suma")

    # %% Distancias de la Sección 5.5
    e = consulta(eventid="us7000k5zj"); lon, lat, _ = e["geometry"]["coordinates"]
    q = [m["properties"] for m in e["properties"]["products"]["moment-tensor"] if m.get("source") == "us"][0]
    cen = (float(q["derived-latitude"]), float(q["derived-longitude"]))
    for nom, a, b in (("origen USGS - IGP Tabla 1", (lat, lon), IGP_T1), ("origen USGS - IGP texto", (lat, lon), IGP_TX),
                      ("IGP Tabla 1 - IGP texto", IGP_T1, IGP_TX), ("centroide USGS - IGP Tabla 1", cen, IGP_T1), ("centroide USGS - IGP texto", cen, IGP_TX)):
        lin.append(f"{nom}: {distancia(a, b):.1f} km")

    texto = "\n".join(lin); print(texto)
    (SALIDA / "comcat_resumen.txt").write_text(texto + "\n", encoding="utf-8")
