# %% [markdown]
# # Sismicidad durante los pares InSAR: IGP, USGS (ComCat) e ISC/GCMT (Secciones 2.1, 2.3, 4.4 y 5.2 del artículo)
# Comprueba, con tres fuentes públicas:
# 1. USGS (servicio FDSN de ComCat): eventos a menos de 100 km del epicentro del IGP (Tabla 1 de su informe: -15.80, -71.75)
#    entre el 20 de abril y el 20 de junio de 2023 (M >= 2), con su distancia y el par InSAR en que caen; detalle del evento
#    principal (us7000k5zj) y de la réplica de Mww 5.1 (us7000k603); distancias entre epicentros de la Sección 2.1.
# 2. IGP (catálogo público de sismos reportados, servicio de ultimosismo.igp.gob.pe): los mismos criterios. El catálogo da la
#    hora local (UTC-5); se convierte a UTC.
# 3. ISC (boletín en línea, servicio FDSN): tensores de momento de la secuencia (GCMT, NEIC, GFZ) y suma de momentos por agencia.
# Solo usa la biblioteca estándar de Python y necesita conexión a internet. Los catálogos pueden cambiar si las agencias revisan
# los eventos (consulta del artículo: 20 de diciembre de 2026).
# Salidas (en la subcarpeta salida/): comcat_eventos.csv, igp_eventos.csv, isc_tensores.csv y sismicidad_resumen.txt.

# %%
import csv, json, math, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

SALIDA = Path(__file__).resolve().parent / "salida"            # se crea sola
SALIDA.mkdir(exist_ok=True)
UA = {"User-Agent": "python-urllib"}                      # cliente genérico, sin datos personales
FDSN = "https://earthquake.usgs.gov/fdsnws/event/1/query"
IGP_API = "https://ultimosismo.igp.gob.pe/api/ultimo-sismo/ajaxb/2023"
ISC_FDSN = "https://www.isc.ac.uk/fdsnws/event/1/query"
IGP_T1 = (-15.80, -71.75)                                 # epicentro de la Tabla 1 del informe del IGP
IGP_TX = (-15.78, -71.72)                                 # epicentro del texto del mismo informe
EVENTOS = ("us7000k5zj", "us7000k603")                    # evento principal y réplica de Mww 5.1
M0_AJUSTE = 1.35e17                                       # momento de la inversión conjunta (escenario N115, covarianza completa)
FIN_TABLA_IGP = datetime(2023, 6, 4, 1, 25, 16, tzinfo=timezone.utc)   # último evento de la Tabla 1 del informe (fila 13)
# Pares InSAR: inicio y fin (UTC) = hora de adquisición de la maestra y de la esclava (Tabla 4 del artículo)
PARES = {"control_asc": ("2023-04-24T23:17:00", "2023-05-18T23:17:01"), "control_desc": ("2023-04-30T10:15:58", "2023-05-24T10:15:59"),
         "cosismico_asc": ("2023-05-18T23:17:01", "2023-06-11T23:17:02"), "cosismico_desc": ("2023-05-24T10:15:59", "2023-06-17T10:16:01")}
INICIO, FIN = datetime(2023, 4, 20, tzinfo=timezone.utc), datetime(2023, 6, 20, tzinfo=timezone.utc)


def leer(url, timeout=120):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def consulta(**param):
    return json.loads(leer(FDSN + "?" + "&".join(f"{k}={v}" for k, v in {"format": "geojson", **param}.items())))


def distancia(a, b):
    """Distancia de círculo máximo (km) entre dos puntos (lat, lon) en grados."""
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def pares_de(t):
    return " ".join(n for n, (a, b) in PARES.items() if utc(a) <= t < utc(b))


def mw(m0):
    return 2 / 3 * (math.log10(m0) - 9.1)


def guardar(nombre, filas):
    with open(SALIDA / nombre, "w", newline="", encoding="utf-8-sig") as fo:
        w = csv.DictWriter(fo, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)


def resumen_controles(filas, lin, prof_max=None):
    for n in ("control_asc", "control_desc"):
        c = [e for e in filas if n in e["pares"].split()]
        s = [e for e in c if prof_max is None or e["prof_km"] <= prof_max]
        cerca = min(s, key=lambda e: e["dist_igp_km"]) if s else None
        lin.append(f"  {n}: {len(c)} eventos; magnitudes {sorted(e['mag'] for e in c)}; M >= 4.5: {sum(e['mag'] >= 4.5 for e in c)}"
                   + (f"; el somero más cercano: M {cerca['mag']} el {cerca['fecha_utc'][:10]} a {cerca['dist_igp_km']} km y {cerca['prof_km']:.0f} km de prof." if cerca else ""))


if __name__ == "__main__":
    lin = []

    # %% 1. USGS: eventos a menos de 100 km
    r = consulta(starttime="2023-04-20", endtime="2023-06-20", latitude=IGP_T1[0], longitude=IGP_T1[1], maxradiuskm=100,
                 minmagnitude=2, orderby="time-asc")
    usgs = []
    for f in r["features"]:
        p, (lon, lat, z) = f["properties"], f["geometry"]["coordinates"]
        t = datetime.fromtimestamp(p["time"] / 1000, tz=timezone.utc)
        usgs.append(dict(id=f["id"], fecha_utc=t.strftime("%Y-%m-%d %H:%M:%S"), mag=p["mag"], tipo_mag=p["magType"], lat=lat, lon=lon,
                         prof_km=z, dist_igp_km=round(distancia((lat, lon), IGP_T1), 1), pares=pares_de(t), estado=p["status"], lugar=p["place"]))
    guardar("comcat_eventos.csv", usgs)
    lin.append(f"USGS (ComCat): eventos a menos de 100 km del epicentro del IGP, M >= 2, 20 abr - 20 jun 2023: {len(usgs)}")
    for e in usgs:
        lin.append(f"  {e['id']}  {e['fecha_utc']}  {e['tipo_mag']} {e['mag']}  {e['prof_km']:.0f} km de prof.  a {e['dist_igp_km']} km  [{e['pares'] or 'fuera de los pares'}]")
    resumen_controles(usgs, lin, prof_max=70)

    # %% USGS: evento principal y réplica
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
        lin.append(f"Réplica / principal: {m0['us7000k603'] / m0['us7000k5zj']:.0%}; suma de los dos tensores del USGS: {s:.3g} N m (Mw {mw(s):.2f}); "
                   f"momento ajustado {M0_AJUSTE:.3g} N m = {M0_AJUSTE / s:.0%} de la suma")

    # %% USGS: distancias de la Sección 2.1
    e = consulta(eventid="us7000k5zj"); lon, lat, _ = e["geometry"]["coordinates"]
    q = [m["properties"] for m in e["properties"]["products"]["moment-tensor"] if m.get("source") == "us"][0]
    cen = (float(q["derived-latitude"]), float(q["derived-longitude"]))
    for nom, a, b in (("origen USGS - IGP Tabla 1", (lat, lon), IGP_T1), ("origen USGS - IGP texto", (lat, lon), IGP_TX),
                      ("IGP Tabla 1 - IGP texto", IGP_T1, IGP_TX), ("centroide USGS - IGP Tabla 1", cen, IGP_T1), ("centroide USGS - IGP texto", cen, IGP_TX)):
        lin.append(f"{nom}: {distancia(a, b):.1f} km")

    # %% 2. IGP: catálogo público de sismos reportados
    igp = []
    for e in json.loads(leer(IGP_API)):
        try:
            la, lo, mg = float(e["latitud"]), float(e["longitud"]), float(e["magnitud"])
        except (TypeError, ValueError, KeyError):
            continue
        if e.get("fecha_utc") and e.get("hora_utc"):
            t = utc(f"{e['fecha_utc'][:10]}T{e['hora_utc'][11:19]}")
        else:                                              # hora local de Perú (UTC-5)
            t = utc(f"{e['fecha_local'][:10]}T{e['hora_local'][11:19]}") + timedelta(hours=5)
        d = distancia((la, lo), IGP_T1)
        if d <= 100 and INICIO <= t <= FIN:
            igp.append(dict(codigo=e.get("codigo"), fecha_utc=t.strftime("%Y-%m-%d %H:%M:%S"), mag=mg, lat=la, lon=lo, prof_km=float(e.get("profundidad") or "nan"),
                            dist_igp_km=round(d, 1), pares=pares_de(t), referencia=e.get("referencia")))
    igp.sort(key=lambda x: x["fecha_utc"])
    guardar("igp_eventos.csv", igp)
    lin.append(f"\nIGP (catálogo público): eventos a menos de 100 km del epicentro de la Tabla 1, 20 abr - 20 jun 2023: {len(igp)} (M {min(e['mag'] for e in igp)}-{max(e['mag'] for e in igp)})")
    for e in igp:
        lin.append(f"  {e['codigo']}  {e['fecha_utc']}  M {e['mag']}  {e['prof_km']:.0f} km de prof.  a {e['dist_igp_km']} km  [{e['pares'] or 'fuera de los pares'}]  {e['referencia']}")
    resumen_controles(igp, lin, prof_max=70)
    post = [e for e in igp if utc(e["fecha_utc"].replace(" ", "T")) > FIN_TABLA_IGP and e["pares"]]
    for n in ("cosismico_asc", "cosismico_desc"):
        c = [e for e in post if n in e["pares"].split()]
        if c:
            lin.append(f"  {n}, después de la Tabla 1 del informe (4 jun 01:25 UTC): {len(c)} eventos, M {min(e['mag'] for e in c)}-{max(e['mag'] for e in c)}, "
                       f"último {c[-1]['fecha_utc'][:10]}; a <= 5 km: {sum(e['dist_igp_km'] <= 5 for e in c)}; a <= 15 km: {sum(e['dist_igp_km'] <= 15 for e in c)}; "
                       f"distancia máxima {max(e['dist_igp_km'] for e in c)} km")

    # %% 3. ISC: tensores de momento de la secuencia
    B = "{http://quakeml.org/xmlns/bed/1.2}"
    url = (f"{ISC_FDSN}?starttime=2023-05-20T00:00:00&endtime=2023-06-20T00:00:00&latitude={IGP_T1[0]}&longitude={IGP_T1[1]}"
           "&maxradius=0.9&includeallorigins=true&includeallmagnitudes=true")
    root = ET.fromstring(leer(url, timeout=300))
    tens, suma = [], {}
    for ev in root.iter(B + "event"):
        t = next((o.findtext(f"{B}time/{B}value") for o in ev.findall(B + "origin")), "")
        for fm in ev.findall(B + "focalMechanism"):
            ag = fm.findtext(f"{B}creationInfo/{B}author") or fm.findtext(f"{B}creationInfo/{B}agencyID")
            np1 = fm.find(f"{B}nodalPlanes/{B}nodalPlane1")
            pl = "/".join(np1.findtext(f"{B}{k}/{B}value") for k in ("strike", "dip", "rake")) if np1 is not None else ""
            for mt in fm.findall(B + "momentTensor"):
                v = mt.findtext(f"{B}scalarMoment/{B}value")
                if v:
                    tens.append(dict(fecha_utc=t[:19].replace("T", " "), agencia=ag, m0_Nm=float(v), mw=round(mw(float(v)), 2), plano=pl))
                    suma[ag] = suma.get(ag, 0) + float(v)
    guardar("isc_tensores.csv", tens)
    lin.append("\nISC (boletín en línea): tensores de momento a menos de 0.9 grados, 20 may - 20 jun 2023")
    for e in tens:
        lin.append(f"  {e['fecha_utc']}  {e['agencia']:5s}  M0 {e['m0_Nm']:.3g} N m  Mw {e['mw']:.2f}  plano {e['plano']}")
    for ag, s in suma.items():
        n = sum(e["agencia"] == ag for e in tens)
        lin.append(f"  suma {ag} ({n} tensores): {s:.3g} N m (Mw {mw(s):.2f}); momento ajustado = {M0_AJUSTE / s:.0%}")

    texto = "\n".join(lin); print(texto)
    (SALIDA / "sismicidad_resumen.txt").write_text(texto + "\n", encoding="utf-8")
