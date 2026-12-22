# Idioma de las figuras del artículo.
#
# Uso: los scripts de figuras importan este módulo justo después de matplotlib. Con la variable de entorno
# IDIOMA=en, cada figura se traduce al inglés en el momento de guardarla y el archivo se escribe con el sufijo
# _en (por ejemplo, mapa_area_estudio_en.png). Sin la variable, o con IDIOMA=es, no hace nada: las figuras en
# español no cambian. Los cálculos y las tablas (CSV, TEX) no dependen del idioma.
#
# La traducción se aplica a todos los textos de la figura (títulos, ejes, barras de color, leyendas, recuadros y
# anotaciones): primero las frases completas, después las reglas con expresiones regulares (fechas, nombres de
# fallas) y por último las palabras y fragmentos, de los más largos a los más cortos.
import os
import re
from pathlib import Path

import matplotlib.figure
import matplotlib.text

IDIOMA = os.environ.get("IDIOMA", "es").strip().lower()
SUFIJO = "_en" if IDIOMA == "en" else ""

# Textos completos (coincidencia exacta)
COMPLETOS = {
    "AR-43-h Hualca Hualca–Jatun Rumi": "Hualca Hualca–Jatun Rumi fault (AR-43-h)",
    "AR-43-g Pungo–Hornillo": "Pungo–Hornillo fault (AR-43-g)",
    "Traza sin código en el mapa INGEMMET": "Uncoded trace on the INGEMMET map",
    "Traza sin código (INGEMMET)": "Uncoded trace (INGEMMET)",
    "Mecanismo USGS\n(centroide, 17.5 km)": "USGS mechanism\n(centroid, 17.5 km)",
    "Centroide\ndel USGS\n(17.5 km)": "USGS\ncentroid\n(17.5 km)",
    "Foco\ndel IGP\n(11 km)": "IGP\nhypocenter\n(11 km)",
    "Vuelo": "Flight",
    "PERÚ": "PERU",
    "Volcán": "Volcano",
    "Poblado": "Town",
    "Observado": "Observed",
    "Umbral": "Threshold",
    "Cobertura del interferograma ascendente": "Ascending interferogram coverage",
    "Cobertura del interferograma descendente": "Descending interferogram coverage",
    "Píxeles": "Pixels",
}

MESES = {"enero": "January", "febrero": "February", "marzo": "March", "abril": "April", "mayo": "May",
         "junio": "June", "julio": "July", "agosto": "August", "septiembre": "September", "octubre": "October",
         "noviembre": "November", "diciembre": "December"}

REGLAS = [
    # Fechas: «18 de mayo de 2023» -> «18 May 2023»; «18 de mayo–11 de junio» -> «18 May–11 June»
    (re.compile(r"(\d{1,2}) de (" + "|".join(MESES) + r")\b"), lambda m: f"{m.group(1)} {MESES[m.group(2)]}"),
    (re.compile(r"\b(" + "|".join(MESES.values()) + r") de (\d{4})"), r"\1 \2"),
    (re.compile(r"perpendicular a la falla (AR-43-[a-z])"), r"perpendicular to fault \1"),
    # Nombres de fallas: «Falla Colihuire–Huatajcucho» -> «Colihuire–Huatajcucho fault»
    (re.compile(r"[Ff]alla (Colihuire–Huatajcucho|Hualca Hualca–Jatun Rumi|Pungo–Hornillo)"), r"\1 fault"),
    (re.compile(r"[Ff]alla (AR-43-[a-z])"), r"fault \1"),
    (re.compile(r"[Gg]eometría ascendente"), "Ascending geometry"),
    (re.compile(r"[Gg]eometría descendente"), "Descending geometry"),
    (re.compile(r"\bsolo ([AD])\b"), r"\1 only"),
    (re.compile(r"(Ascendente|Descendente) cosísmico"), lambda m: ("Ascending" if m.group(1) == "Ascendente" else "Descending") + " coseismic"),
    (re.compile(r"(Ascendente|Descendente) control"), lambda m: ("Ascending" if m.group(1) == "Ascendente" else "Descending") + " control"),
]

# Fragmentos (se aplican de los más largos a los más cortos)
FRAGMENTOS = {
    "Desplazamiento LOS relativo a la zona estable, sin rampa (mm)": "LOS displacement relative to the stable area, ramp removed (mm)",
    "Desplazamiento vertical (mm), positivo hacia arriba": "Vertical displacement (mm), positive upward",
    "Desplazamiento Este-Oeste (mm), positivo hacia el este": "East–west displacement (mm), positive eastward",
    "Este-Oeste (mm), positivo hacia el este": "East–west (mm), positive eastward",
    "Fuente ajustada con la descendente, proyectada a la ascendente": "Source fitted to the descending data, projected onto the ascending geometry",
    "Fuente ajustada con la ascendente, proyectada a la descendente": "Source fitted to the ascending data, projected onto the descending geometry",
    "Perfiles A–A′ y B–B′, perpendiculares a las fallas (20 km)": "Profiles A–A′ and B–B′, perpendicular to the faults (20 km)",
    "Plano del ajuste conjunto (Figura 8)": "Plane of the joint fit (Figure 8)",
    "Plano ajustado con una geometría": "Plane fitted with a single geometry",
    "Sin GACOS; referido a la zona estable": "Without GACOS; referenced to the stable area",
    "Distancia al epicentro del IGP (km)": "Distance from the IGP epicenter (km)",
    "Contornos de la predicción (mm)": "Prediction contours (mm)",
    "Contornos cada 4 mm, sin el 0": "Contours every 4 mm, excluding 0",
    "Lóbulo de subsidencia": "Subsidence lobe",
    "Umbral del par de control": "Control-pair threshold",
    "Profundidad del centroide (km)": "Centroid depth (km)",
    "Centroide de\nla inversión\n(": "Inversion\ncentroid\n(",
    ", relativo a la zona estable": ", relative to the stable area",
    "Cobertura del interferograma": "Interferogram coverage",
    "Elevación (m s. n. m.)": "Elevation (m a.s.l.)",
    "Predicción (con rampa)": "Prediction (with ramp)",
    "Modelo (con rampa)": "Model (with ramp)",
    "Desplazamiento LOS (mm)": "LOS displacement (mm)",
    "Sin corrección GACOS": "No GACOS correction",
    "Descomposición 2.5D": "2.5D decomposition",
    "Contraste observado": "Observed contrast",
    "Valor absoluto (mm)": "Absolute value (mm)",
    "Perfiles (20 km)": "Profiles (20 km)",
    "perpendicular a la falla": "perpendicular to fault",
    "Sin sismo (control)": "Without earthquake (control)",
    "Con sismo": "With earthquake",
    "Modelo de la fuente": "Source model",
    "Epicentro IGP": "IGP epicenter",
    "Epicentro USGS": "USGS epicenter",
    "Centroide USGS": "USGS centroid",
    "Plano ajustado": "Fitted plane",
    "Este-Oeste (mm)": "East–west (mm)",
    "Este-Oeste": "East–west",
    "LOS máximo": "maximum LOS",
    "contraste local": "local contrast",
    " (esquemática)": " (schematic)",
    "Latitud (°)": "Latitude (°)",
    "Longitud (°)": "Longitude (°)",
    "centroide a ": "centroid at ",
    ", centroide ": ", centroid ",
    "°, buzamiento ": "°, dip ",
    ", buzamiento ": ", dip ",
    ", buz. ": ", dip ",
    ": rumbo ": ": strike ",
    "(tabla ": "(table ",
    "(azimut ": "(azimuth ",
    "azimut ": "azimuth ",
    "Sin datos": "No data",
    "Maestra:": "Reference:",
    "Esclava:": "Secondary:",
    "Ascendente": "Ascending",
    "Descendente": "Descending",
    "ascendente": "ascending",
    "descendente": "descending",
    "cosísmico": "coseismic",
    "Perfil ": "Profile ",
    "Observado": "Observed",
    "Umbral ": "Threshold ",
    "Residual": "Residual",
    "mediana = ": "median = ",
}
_FRAG = sorted(FRAGMENTOS.items(), key=lambda kv: -len(kv[0]))

# Para revisar la traducción: si existe IDIOMA_LOG, se anota allí cada texto traducido y los que conservan
# palabras en español (marcados con «PENDIENTE»).
_LOG = os.environ.get("IDIOMA_LOG")
_RESTO_ES = re.compile(r"[áéíóúñÁÉÍÓÚÑ]|\b(de|del|la|las|el|los|con|sin|y|en|al|por|para|según)\b")


def traducir(texto):
    """Traduce al inglés un texto de figura (o lo devuelve igual si no hay nada que traducir)."""
    if texto in COMPLETOS:
        return COMPLETOS[texto]
    t = texto
    for patron, reemplazo in REGLAS:
        t = patron.sub(reemplazo, t)
    for es, en in _FRAG:
        t = t.replace(es, en)
    return t


def traducir_figura(fig, destino=""):
    """Traduce en el sitio todos los textos de la figura."""
    for obj in fig.findobj(matplotlib.text.Text):
        original = obj.get_text()
        if not original or not re.search(r"[A-Za-zÁÉÍÓÚáéíóúñ]", original):
            continue
        nuevo = traducir(original)
        if nuevo != original:
            obj.set_text(nuevo)
        if _LOG:
            marca = "PENDIENTE " if _RESTO_ES.search(nuevo.replace("PERU", "")) else ""
            with open(_LOG, "a", encoding="utf-8") as f:
                f.write(f"{marca}[{Path(str(destino)).name}] {original!r} -> {nuevo!r}\n")


def _con_sufijo(fname):
    if isinstance(fname, (str, os.PathLike)):
        p = Path(fname)
        return p.with_name(p.stem + SUFIJO + p.suffix)
    return fname                      # objeto de archivo: se deja como está


if IDIOMA == "en":
    _savefig_original = matplotlib.figure.Figure.savefig

    def _savefig_en(self, fname, *args, **kwargs):
        traducir_figura(self, fname)
        return _savefig_original(self, _con_sufijo(fname), *args, **kwargs)

    matplotlib.figure.Figure.savefig = _savefig_en
