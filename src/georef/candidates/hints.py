"""Weak country hints for a label whose places name no country: heading, language, collection.

A label like "Alveo del Piave." or "Varena, in silva abiegna." names one place and no
country, and GeoNames has namesakes of both on other continents. A careful reader still
knows where to look: the series title ("Flora of N.-W. India"), the language the label is
written in, and the herbarium that holds the sheet.

Two strengths. STRONG hints (a title that names a country, a language detected with
confidence 0.7 or more) vote like one of the label's places, so an Italian label is not
moved to Cameroon by the one "Gréa" GeoNames holds. WEAK hints (a borderline language,
the collection prior) only break ties between readings found the same way: they put the
Varena in Trentino before the one in Lithuania, but never a two-edit Italian lookalike
before an exact match abroad.

  heading     every word of the series title or institution heading (four letters or
              more) looked up exactly among countries, first-level units and regions
              ("India" -> India), and, for words of seven letters or more, within its
              edit budget among countries and first-level units ("Hungarica" -> Hungary,
              "Tripolitanae" -> Tripolitania).
  language    the label's language (lingua; three words or more, confidence 0.55 or
              more) -> the countries where it is a national language. Latin and English
              give no hint: they were written everywhere.
  collection  the share of each country among the labels of the same collection that
              name a country, region or province outright (`tools/collection_prior.py`),
              computed from `verbatimLocality` alone, never from a geographic column.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from georef.candidates import features, index, search

#: Default geographic focus (Italy) when the user does not specify `--focus` / `GEOREF_FOCUS`.
DEFAULT_FOCUS: frozenset[str] = frozenset({"IT"})
_WORLD_TOKENS = frozenset({"world", "all", "global", "*", "none", "any"})
_COUNTRY_ONLY_CODES = frozenset({"PCLI", "PCLD", "PCLF", "PCLS", "PCLIX", "PCL", "PCLH", "TERR"})
_ISO2_RE = re.compile(r"^[A-Z]{2}$")


def parse_focus(spec: str | Iterable[str] | None) -> frozenset[str] | None:
    """Parse a user-specified dataset geographic focus into ISO-2 codes or `None` (world).

    Accepts:
      - `None`, `'world'`, `'all'`, `'global'`, `'*'` -> `None` (entire world; no home country)
      - `'IT'` or `'IT,CH,AT'` or `['DE', 'AT', 'CH']` -> `frozenset({'IT'})` / `frozenset({'DE', 'AT', 'CH'})`
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw or raw.lower() in _WORLD_TOKENS:
            return None
        parts = [p.strip().upper() for p in re.split(r"[,;\s]+", raw) if p.strip()]
    else:
        parts = [str(p).strip().upper() for p in spec if str(p).strip()]
    if not parts or any(p.lower() in _WORLD_TOKENS for p in parts):
        return None
    bad = [p for p in parts if not _ISO2_RE.match(p)]
    if bad:
        raise ValueError(
            f"Invalid focus country code(s): {', '.join(bad)} "
            "(expected ISO-2 codes like 'IT' or 'IT,CH,AT', or 'world')"
        )
    return frozenset(parts)


def default_focus_from_env() -> frozenset[str] | None:
    """Resolve default focus from `GEOREF_FOCUS` env var, falling back to `DEFAULT_FOCUS` ('IT')."""
    env = os.environ.get("GEOREF_FOCUS")
    if env is None or not env.strip():
        return DEFAULT_FOCUS
    return parse_focus(env)

#: National languages, for the language hint. World facts, not a herbarium vocabulary.
LANGUAGE_COUNTRIES = {
    "ITALIAN": ("IT", "SM", "VA", "CH"), "FRENCH": ("FR", "BE", "CH", "LU", "MC"),
    "GERMAN": ("DE", "AT", "CH", "LI", "LU"), "SPANISH": ("ES",), "PORTUGUESE": ("PT", "BR"),
    "DUTCH": ("NL", "BE"), "SWEDISH": ("SE", "FI"), "DANISH": ("DK",), "BOKMAL": ("NO",),
    "FINNISH": ("FI",), "POLISH": ("PL",), "CZECH": ("CZ",), "SLOVAK": ("SK",),
    "HUNGARIAN": ("HU",), "ROMANIAN": ("RO", "MD"), "CROATIAN": ("HR",), "SLOVENE": ("SI",),
    "GREEK": ("GR", "CY"), "TURKISH": ("TR",), "CATALAN": ("ES", "AD"),
}
#: A title naming a country and a confidently detected language are STRONG: they vote with
#: the label's places. A borderline language and the collection prior are WEAK: they only
#: break ties between readings found the same way (`retrieve.Candidate.rank_key`).
WEIGHT = {"heading": 1.5, "language": 1.0, "collection": 0.5}
MIN_WORDS, MIN_CONFIDENCE, STRONG_CONFIDENCE = 3, 0.55, 0.7
HEADING_CODES = ("PCLI", "PCLD", "PCLF", "PCLS", "PCLIX", "PCL", "PCLH", "TERR",
                 "ADM1", "ADM1H", "RGN", "RGNH")
UNIT_CODES = ("PCLI", "PCLD", "PCLF", "PCLS", "PCLIX", "PCL", "PCLH", "TERR", "ADM1", "ADM1H")
FUZZY_LETTERS = 7
PRIOR = index.ROOT / "data" / "collection_prior.json"


#: Standard ISO-2 continent country sets (fixed world geography) for curatorial folder
#: hints such as `EUR`, `ASI`, `AFR`, `AME-N`, `AME-S`, `OCE`.
CONTINENT_COUNTRIES: dict[str, tuple[str, ...]] = {
    "Europe": (
        "AD", "AL", "AT", "AX", "BA", "BE", "BG", "BY", "CH", "CY", "CZ", "DE", "DK", "EE",
        "ES", "FI", "FO", "FR", "GB", "GG", "GI", "GR", "HR", "HU", "IE", "IM", "IS", "IT",
        "JE", "LI", "LT", "LU", "LV", "MC", "MD", "ME", "MK", "MT", "NL", "NO", "PL", "PT",
        "RO", "RS", "RU", "SE", "SI", "SJ", "SK", "SM", "TR", "UA", "VA", "XK",
    ),
    "EUR_NON_IT": (
        "AD", "AL", "AT", "AX", "BA", "BE", "BG", "BY", "CH", "CY", "CZ", "DE", "DK", "EE",
        "ES", "FI", "FO", "FR", "GB", "GG", "GI", "GR", "HR", "HU", "IE", "IM", "IS", "JE",
        "LI", "LT", "LU", "LV", "MC", "MD", "ME", "MK", "MT", "NL", "NO", "PL", "PT", "RO",
        "RS", "RU", "SE", "SI", "SJ", "SK", "SM", "TR", "UA", "VA", "XK",
    ),
    "Asia": (
        "AE", "AF", "AM", "AZ", "BD", "BH", "BN", "BT", "CN", "CY", "GE", "HK", "ID", "IL",
        "IN", "IQ", "IR", "JO", "JP", "KG", "KH", "KP", "KR", "KW", "KZ", "LA", "LB", "LK",
        "MM", "MN", "MO", "MV", "MY", "NP", "OM", "PH", "PK", "PS", "QA", "RU", "SA", "SG",
        "SY", "TH", "TJ", "TL", "TM", "TR", "TW", "UZ", "VN", "YE",
    ),
    "Africa": (
        "AO", "BF", "BI", "BJ", "BW", "CD", "CF", "CG", "CI", "CM", "CV", "DJ", "DZ", "EG",
        "EH", "ER", "ET", "GA", "GH", "GM", "GN", "GQ", "GW", "KE", "KM", "LR", "LS", "LY",
        "MA", "MG", "ML", "MR", "MU", "MW", "MZ", "NA", "NE", "NG", "RE", "RW", "SC", "SD",
        "SH", "SL", "SN", "SO", "SS", "ST", "SZ", "TD", "TG", "TN", "TZ", "UG", "YT", "ZA",
        "ZM", "ZW",
    ),
    "North America": (
        "AG", "AI", "AW", "BB", "BL", "BM", "BQ", "BS", "BZ", "CA", "CR", "CU", "CW", "DM",
        "DO", "GD", "GL", "GP", "GT", "HN", "HT", "JM", "KN", "KY", "LC", "MF", "MQ", "MS",
        "MX", "NI", "PA", "PM", "PR", "SV", "SX", "TC", "TT", "US", "VC", "VG", "VI",
    ),
    "South America": (
        "AR", "BO", "BR", "CL", "CO", "EC", "FK", "GF", "GY", "PE", "PY", "SR", "UY", "VE",
    ),
    "Oceania": (
        "AS", "AU", "CK", "FJ", "FM", "GU", "KI", "MH", "MP", "NC", "NF", "NR", "NU", "NZ",
        "PF", "PG", "PN", "PW", "SB", "TK", "TO", "TV", "VU", "WF", "WS",
    ),
    "Caucasus": ("AM", "AZ", "GE", "RU", "TR"),
    "Balkans": ("AL", "BA", "BG", "GR", "HR", "ME", "MK", "RO", "RS", "SI", "TR", "XK"),
    "Iberian": ("ES", "PT", "AD", "GI"),
}


@dataclass(frozen=True)
class CoverHint:
    """Curator-supplied herbarium folder geography (country, state/province, or continent).

    Always optional and dataset-agnostic: when populated from reliable curatorial folder
    metadata (e.g. `add_loc_cover_countryCode`, `add_loc_cover_stateProvince`, Italian
    `Blue` folders, or continent folders `EUR`/`ASI`/`AFR`), it anchors country and ADM1
    context without hardcoding place names. Neutral/unclassified covers (`White`) pass None.
    """
    country_codes: tuple[str, ...] = ()
    state_province: str = ""
    continent: str = ""
    label: str = ""

    def active(self) -> bool:
        return bool(self.country_codes or self.state_province or self.continent)


_ADMIN_SUFFIX_RE = re.compile(
    r"\b(?:canton|cantone|region|regione|province|provincia|state|department|departement|county)\b",
    re.I,
)


@lru_cache(maxsize=512)
def resolve_cover_admin1(
    country_codes: tuple[str, ...], state_province: str,
) -> tuple[tuple[str, str], ...]:
    """Resolve a curator-supplied `state_province` name to GeoNames `(cc, admin1)` codes."""
    sp = (state_province or "").strip()
    if not sp:
        return ()
    full, core = index.query_keys([sp])[0]
    stripped = index.query_keys([_ADMIN_SUFFIX_RE.sub(" ", sp)])[0][0]
    keys = list(dict.fromkeys(k for k in (full, core, stripped) if k))
    if not keys:
        return ()
    con = index.shared()
    for key in keys:
        where = ["p.fcode in ('ADM1', 'ADM1H')", "k.key = ?"]
        args: list = [key]
        if country_codes:
            placeholders = ",".join("?" for _ in country_codes)
            where.append(f"p.cc in ({placeholders})")
            args.extend(country_codes)
        rows = con.execute(
            "select distinct p.cc, p.admin1 "
            "from places p join names n using (geonameid) join keys k using (key_id) "
            f"where {' and '.join(where)} and p.admin1 is not null",
            args,
        ).fetchall()
        if rows:
            return tuple(sorted((cc, a1) for cc, a1 in rows if cc and a1))
    return ()


def cover_from_fields(
    *,
    country_code: str = "",
    state_province: str = "",
    higher_geography: str = "",
    continent: str = "",
    subdivision: str = "",
) -> CoverHint | None:
    """Build a `CoverHint` from curator folder columns; returns None for neutral/empty covers.

    Note: unlabeled `White` folders hold a mix (~81% foreign, ~19% Italian) and stay None.
    """
    cc = (country_code or "").strip().upper()
    sp = (state_province or "").strip()
    hg = (higher_geography or "").strip()
    cont = (continent or "").strip()
    sub = (subdivision or "").strip()

    if sub.lower() == "white" and not cc and not sp and not hg:
        return None

    ccs: list[str] = []
    if len(cc) == 2 and cc.isalpha():
        ccs = [cc]
    elif sub.lower() == "blue" or hg == "Italian macroarea":
        ccs = ["IT"]
    elif "Sicily and Malta" in hg or sub.lower() == "sicilia e malta":
        ccs = ["IT", "MT"]
    elif "Istria" in hg or sub.lower() == "istria":
        ccs = ["IT", "HR", "SI"]
    elif "Lybic" in hg or sub.upper() == "AFR-LI":
        ccs = ["LY"]
    elif "French macroarea" in hg:
        ccs = ["FR"]

    eff_cont = ""
    if not ccs:
        sub_up = sub.upper()
        if sub_up == "EUR":
            eff_cont = "EUR_NON_IT"
        elif sub_up == "ASI-CA" or "Caucasic" in hg:
            eff_cont = "Caucasus"
        elif "Balkan" in hg:
            eff_cont = "Balkans"
        elif "Iberian" in hg:
            eff_cont = "Iberian"
        elif sub_up in ("ASI",) or cont == "Asia":
            eff_cont = "Asia"
        elif sub_up in ("AFR",) or cont == "Africa":
            eff_cont = "Africa"
        elif sub_up in ("AME-N",) or cont == "North America":
            eff_cont = "North America"
        elif sub_up in ("AME-S",) or cont == "South America":
            eff_cont = "South America"
        elif sub_up in ("OCE",) or cont == "Oceania":
            eff_cont = "Oceania"
        elif cont == "Europe":
            eff_cont = "Europe"

    if not ccs and not sp and not eff_cont:
        return None

    parts = []
    if sp:
        parts.append(sp)
    if ccs:
        parts.append("/".join(ccs))
    elif eff_cont:
        parts.append("Europe (non-IT)" if eff_cont == "EUR_NON_IT" else eff_cont)
    elif sub:
        parts.append(sub)
    if sub and sub.lower() == "blue" and "Blue" not in " ".join(parts):
        parts.append("Italian macroarea / Blue folder")
    return CoverHint(
        country_codes=tuple(ccs),
        state_province=sp,
        continent=eff_cont,
        label=", ".join(parts),
    )


@dataclass
class Hints:
    heading: list[str] = field(default_factory=list)
    label: str = ""
    collection: str | None = None
    cover: CoverHint | None = None
    #: Soft empirical regional prior learned purely from high-confidence records of the
    #: current dataset (or collector/series group) in Stage 3; never overrides explicit
    #: regions/countries on the label and is clearly distinguished from curator folders.
    empirical_regions: tuple[tuple[str, str], ...] = ()
    empirical_label: str = ""
    #: Dataset geographic focus: ISO-2 country set (default `{'IT'}`), or `None` for worldwide.
    focus: frozenset[str] | None = DEFAULT_FOCUS

    @property
    def locality(self) -> str:
        """The label without its headings: a Latin series title says nothing of the
        language the locality is written in."""
        text = self.label
        for h in self.heading:
            text = text.replace(h, " ")
        return text

    def _allow_language_hint(self, countries: tuple[str, ...]) -> bool:
        """Language-to-country hints assume a regional/European scope. On worldwide datasets
        (focus=None) or non-European focus states whose focus does not overlap the detected
        language's countries (e.g. Spanish labels in Colombia/Mexico, French in Burundi/DRC),
        colonial/international collector prose must not vote for Europe."""
        if not countries:
            return False
        if self.focus is None:
            return False
        if self.focus & set(countries):
            return True
        return bool(self.focus & set(CONTINENT_COUNTRIES["Europe"]))

    def strong(self) -> dict[str, float]:
        """Votes that count like a place's: curator folder geography, country title, sure language."""
        out = dict.fromkeys(heading_countries(tuple(self.heading)), WEIGHT["heading"])
        if self.cover is not None and self.cover.active():
            # When a curator-verified folder specifies the geographic scope (country, border
            # macroarea, or continent), let it supersede prose-language guesses so labels written
            # in a collector's home language (e.g. Italian labels for Libya, Istria, or France)
            # do not bias against the folder's countries. Explicit series headings still vote.
            if self.cover.country_codes:
                for cc in self.cover.country_codes:
                    out[cc] = out.get(cc, 0.0) + 3.0
            elif self.cover.continent:
                for cc in CONTINENT_COUNTRIES.get(self.cover.continent, ()):
                    out[cc] = out.get(cc, 0.0) + 1.5
            return out
        countries, confidence = language_countries(self.locality)
        if confidence >= STRONG_CONFIDENCE and self._allow_language_hint(countries):
            for cc in countries:
                out[cc] = out.get(cc, 0.0) + WEIGHT["language"]
        return out

    def cover_admin1(self) -> set[tuple[str, str]]:
        """GeoNames `(cc, admin1)` regions resolved from curator `cover.state_province`."""
        if self.cover is None or not self.cover.state_province:
            return set()
        return set(resolve_cover_admin1(self.cover.country_codes, self.cover.state_province))

    def cover_countries_allowed(self) -> set[str]:
        """Set of ISO-2 countries endorsed by the curator folder, or empty if neutral."""
        if self.cover is None:
            return set()
        if self.cover.country_codes:
            return set(self.cover.country_codes)
        if self.cover.continent:
            return set(CONTINENT_COUNTRIES.get(self.cover.continent, ()))
        return set()

    def weak(self) -> dict[str, float]:
        """Votes that only break ties: a borderline language, dataset focus, collection prior."""
        out: dict[str, float] = {}
        countries, confidence = language_countries(self.locality)
        if MIN_CONFIDENCE <= confidence < STRONG_CONFIDENCE and self._allow_language_hint(countries):
            for cc in countries:
                out[cc] = 0.5
        if self.focus is not None:
            if self.focus != DEFAULT_FOCUS:
                for cc in self.focus:
                    out[cc] = out.get(cc, 0.0) + WEIGHT["collection"]
            for cc, share in collection_prior(self.collection).items():
                out[cc] = out.get(cc, 0.0) + WEIGHT["collection"] * share
        return out


#: A single heading word matching more than this many countries is a generic compass or
#: administrative word ('Centrale' -> 'Central' in 19 countries), never a country hint.
MAX_HEADING_WORD_COUNTRIES = 3
#: Coarse geographic feature codes eligible to be extracted as spatial context from a
#: botanical series heading ('Flora dei Monti Sibillini e Regioni Limitrofe' -> Monti Sibillini).
SERIES_FCODES = frozenset({
    "ADM1", "ADM2", "ADM1H", "ADM2H", "RGN", "RGNH", "AREA",
    "MTS", "VAL", "VALS", "ISL", "ISLS", "PRK", "RESN", "MT", "PEN",
})
#: For a single-word series term ('Itinera Sarda', 'Plantae Sardoa', 'Flora di Corsica'),
#: restrict matches to top-level sub-national regional/range units so obscure single-word
#: foreign islands or municipalities ('Ishulli i Shurdhahit' AL, 'Sardoá' BR) cannot hijack
#: the heading, and country-level titles ('Herbarium Italica', 'Flora Italica') stay soft
#: country hints via `heading_countries()` rather than overriding border regions like Corsica.
SINGLE_WORD_SERIES_FCODES = frozenset({
    "ADM1", "ADM1H", "RGN", "RGNH", "MTS",
})
_SERIES_PREFIX = re.compile(
    r"(?:^|\b)(?:florae?|flore|plantae|plants|plantas|plantes|exsiccat\w*|itinera?|iter|"
    r"erbario|viaggio|escursion\w*)\s+"
    r"(?:(?:di|del|dello|della|dei|degli|delle|dell['’]|in|nel|nella|nei|negli|nelle|"
    r"per|of|de|du|des|der|von)\s+)?",
    re.I,
)
#: Institutional repository headers (universities, museums, botanical gardens, missions,
#: `Ex herbario ...`) that identify the holding institution rather than the collecting country.
_REPOSITORY_HEAD_RE = re.compile(
    r"\b(?:universitat\w*|university|horti|hortus|musei|museum|museo|institut\w*|"
    r"mission\w*|societ\w*|academ\w*|colleg\w*)\b|^\s*ex\s+herbari\w*\b",
    re.I,
)
#: OCR-damaged series title opener when already classified by the parser as `heading`
#: (e.g. '!ra Dei Monti Sibillini e Regioni Limitrofe', '!lora delle Alpi Apuane').
_GARBLED_SERIES_PREFIX = re.compile(
    r"^\s*[^\s,;:]*[!*][^\s,;:]*\s+"
    r"(?:di|del|dello|della|dei|degli|delle|dell['’]|in|nel|nella|nei|negli|nelle|"
    r"per|of|de|du|des|der|von)\s+",
    re.I,
)
_INSTITUTION_HEAD_RE = re.compile(
    r"\b(?:herbarium|universitat\w*|horti|hortus|musei|museum|institut\w*|centrale|"
    r"generale|regi(?:o|a|i|ae|us|um)|national\w*|botanic\w*)\b",
    re.I,
)
#: Regional herbarium titles ('Herbarium Sardoum', 'Herbarium Siculum'), excluding
#: institutional repository headings ('Herbarium Universitatis Florentinae',
#: 'Herbarium Horti Botanici ...', 'Herbarium Centrale Italicum').
_HERBARIUM_SERIES = re.compile(
    r"^\s*herbarium\s+(?!(?:universitat|horti|hortus|musei|museum|institut|centrale|"
    r"generale|regi|national|botanic)\w*\b)(.+)$",
    re.I,
)
_SERIES_SUFFIX = re.compile(
    r"\s+(?:[e&!,]\s+reg+ion\w*\s+lim\w*|ed?\s+adiacenz\w*|e\s+dintorn\w*|et\s+vicin\w*)\b.*$",
    re.I,
)
#: Standard Latin/Romance adjectival & toponymic endings for morphological demonym matching
#: against GeoNames ADM1/PCLI names (e.g. 'Sarda'/'Sardoa'/'Sardoum' -> 'Sardegna',
#: 'Corsica'/'Corsa' -> 'Corse', 'Ligurica' -> 'Liguria', 'Hungarica' -> 'Hungary').
_LATIN_ADJ_SUFFIXES = (
    "ensis", "enses", "ense", "icum", "icus", "ica", "icae", "ici", "ico",
    "ium", "oum", "oa", "anae", "ana", "ano", "anus", "anum", "ca",
    "um", "us", "ae", "is", "ia", "a", "o", "i", "e",
)
_GEO_UNIT_SUFFIXES = (
    "inia", "egna", "igna", "ilia", "enia", "ania", "onia", "aria",
    "uria", "etia", "atia", "ia", "a", "o", "e", "y",
)


def _strip_suffix(word: str, suffixes: tuple[str, ...]) -> str:
    for suf in suffixes:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[:-len(suf)]
    return word


def _all_stems(word: str, suffixes: tuple[str, ...]) -> tuple[str, ...]:
    """Return every distinct suffix-stripped stem (>= 4 chars) so e.g. 'hispania' yields
    both 'hispan' (matching 'hispanicum') and 'hisp'."""
    out: list[str] = []
    for suf in suffixes:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            st = word[:-len(suf)]
            if st not in out:
                out.append(st)
    return tuple(out)


@lru_cache(maxsize=1)
def _demonym_unit_index() -> dict[str, tuple[tuple[str, str, str | None, str], ...]]:
    """Build a GeoNames-derived stem -> (name, cc, admin1, fcode) lookup over single-word
    ADM1/ADM1H regional names (main names + Latin/European language aliases). Country-level
    PCLI titles ('Flora Italica') are intentionally excluded so they stay soft hints in
    `heading_countries()` rather than synthetic places that could contradict border regions."""
    rows = index.shared().execute(
        """
        select distinct p.name, k.key, p.cc, p.admin1, p.fcode
        from places p join names n using (geonameid) join keys k using (key_id)
        where p.fcode in ('ADM1', 'ADM1H')
          and not coalesce(n.historic, false)
          and (n.source = 'name' or n.lang in ('la', 'it', 'en', 'fr', 'de'))
          and not contains(k.key, ' ')
          and length(k.key) >= 4
        """
    ).fetchall()
    by_stem: dict[str, set[tuple[str, str, str | None, str]]] = {}
    for name, key, cc, a1, fc in rows:
        if not cc:
            continue
        for st in (_strip_suffix(key, _GEO_UNIT_SUFFIXES),
                   _strip_suffix(key, _LATIN_ADJ_SUFFIXES)):
            if len(st) >= 4:
                by_stem.setdefault(st, set()).add((name, cc, a1, fc))
    return {k: tuple(v) for k, v in by_stem.items()}


def _resolve_demonym_unit(word: str) -> str | None:
    """Resolve an unambiguous single-word Latin/Romance regional demonym ('sarda', 'sardoa',
    'sardoum', 'ligurica', 'calabra') to its GeoNames ADM1 name."""
    if " " in word or len(word) < 5:
        return None
    stem = _strip_suffix(word, _LATIN_ADJ_SUFFIXES)
    if stem == word or len(stem) < 4:
        return None
    hits = _demonym_unit_index().get(stem)
    if not hits:
        return None
    clusters = {(cc, a1) for _, cc, a1, _ in hits}
    if len(clusters) != 1:
        return None
    ranked = sorted(hits, key=lambda x: (x[3] != "ADM1", x[0]))
    return ranked[0][0]


def _km(la1: float, lo1: float, la2: float, lo2: float) -> float:
    import math

    r1, o1, r2, o2 = map(math.radians, (la1, lo1, la2, lo2))
    h = (math.sin((r2 - r1) / 2) ** 2
         + math.cos(r1) * math.cos(r2) * math.sin((o2 - o1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, h)))


@lru_cache(maxsize=4096)
def heading_places(heading: tuple[str, ...]) -> tuple[str, ...]:
    """Extract unambiguous coarse geographic features named by a botanical series heading
    (e.g. 'Flora dei Monti Sibillini e Regioni Limitrofe' -> ('Monti Sibillini',),
    'Flora delle Alpi Apuane' -> ('Alpi Apuane',), 'Itinera Sarda' -> ('Sardegna',)).
    Institutional headings ('Herbarium Universitatis Florentinae') and ambiguous generic
    nouns ('Monti') return ()."""
    out: list[str] = []
    for raw in heading:
        if not raw:
            continue
        m_series = _SERIES_PREFIX.search(raw)
        if m_series is not None:
            cleaned = raw[m_series.end():].strip(" ,.;:!?*")
        else:
            m_herb = _HERBARIUM_SERIES.match(raw)
            if m_herb is not None:
                cleaned = m_herb.group(1).strip(" ,.;:!?*")
            elif not _INSTITUTION_HEAD_RE.search(raw):
                m_garb = _GARBLED_SERIES_PREFIX.match(raw)
                if m_garb is None:
                    continue
                cleaned = raw[m_garb.end():].strip(" ,.;:!?*")
            else:
                continue
        cleaned = _SERIES_SUFFIX.sub("", cleaned).strip(" ,.;:!?*")
        if len(cleaned) < 5:
            continue
        has_bang = "!" in cleaned
        cleaned_no_bang = cleaned.replace("!", "") if has_bang else cleaned
        key = index.query_keys([cleaned_no_bang])[0][0]
        if not key or len(key) < 5:
            continue
        if key in _HEADING_STOPWORDS or all(
            w in _HEADING_STOPWORDS or len(w) < 3 for w in key.split()
        ):
            continue
        single_word = " " not in key
        allowed_fcodes = SINGLE_WORD_SERIES_FCODES if single_word else SERIES_FCODES
        # Try exact -> core~ -> 1-word extend ('Sibillini' -> 'Monti Sibillini') ->
        # 1-edit fuzzy (or 2-edit wildcard-verified fuzzy when '!' marks missing letters
        # inside a multi-word heading like 'Flora dei Monti Sib!lini').
        vocab = features.vocabulary()
        exact_hits = search.exact([key]).get(key, [])
        if exact_hits:
            all_exact = search.places_for([h.key_id for h in exact_hits])
            # Country-level series titles ('Flora Argentina', 'Flora of South Africa',
            # 'Flora of Tanzania') stay in `heading_countries()`, never as synthetic
            # `heading_places()` (which could otherwise core-match e.g. 'Argentina Range' AQ).
            if any(r.fcode in _COUNTRY_ONLY_CODES for rs in all_exact.values() for r in rs):
                continue
            if single_word:
                exact_ccs = {r.cc for rs in all_exact.values() for r in rs if r.cc}
                if len(exact_ccs) > MAX_HEADING_WORD_COUNTRIES:
                    exact_hits = []
        # For single-word `extend` ('Sibillini' -> 'Monti Sibillini'), only keep extensions
        # whose single added word is a learned GeoNames feature head word ('monti', 'alpi',
        # 'valle'), never an unrelated proper noun ('Mediterranea' -> 'Dacia Mediterranea').
        ext_hits = []
        if len(key) >= 7:
            key_toks = set(key.split())
            for h in search.extend(key, vocab.connectives):
                if h.edits != 1:
                    continue
                if single_word:
                    added = [w for w in h.key.split()
                             if w not in key_toks and w not in vocab.connectives]
                    if not (len(added) == 1 and (added[0] in vocab.first
                                                 or added[0] in vocab.last)):
                        continue
                ext_hits.append(h)
        fuzzy_heading_hits: list = []
        if not single_word and len(key) >= 7:
            bang_re = None
            if has_bang:
                parts = [index.query_keys([p])[0][0] for p in re.split(r"!+", cleaned) if p.strip()]
                parts = [p for p in parts if p]
                if parts:
                    bang_re = re.compile(".*".join(re.escape(p) for p in parts))
            for h in search.fuzzy(key):
                if h.edits <= 1 and h.ocr_cost <= 1.0:
                    fuzzy_heading_hits.append(h)
                elif has_bang and h.edits <= 2 and (bang_re is None or bang_re.search(h.key)):
                    fuzzy_heading_hits.append(h)
        hits_by_tier = [
            exact_hits,
            search.cores([key]).get(key, []) if (not single_word or len(key) >= 8) else [],
            ext_hits,
            fuzzy_heading_hits,
        ]
        chosen_name: str | None = None
        for tier_hits in hits_by_tier:
            if not tier_hits:
                continue
            rows = search.places_for([h.key_id for h in tier_hits])
            cands = [
                r for rs in rows.values() for r in rs
                if r.fcode in allowed_fcodes and not r.historic
            ]
            if not cands:
                continue
            # Require spatial unambiguity: all matching coarse features lie within 80 km
            # (rejects generic nouns like 'Monti' or 'Valle' matching across the globe).
            ref = cands[0]
            if all(_km(ref.lat, ref.lon, c.lat, c.lon) <= 80.0 for c in cands[1:]):
                # Prefer regional/range codes (MTS/RGN/ADM1/ADM2/ISL) over small peaks.
                cands.sort(key=lambda r: (
                    r.fcode not in ("MTS", "RGN", "RGNH", "ADM1", "ADM2", "ISL", "VAL"),
                    r.geonameid,
                ))
                chosen_name = cands[0].name
                break
        if chosen_name is None and single_word:
            chosen_name = _resolve_demonym_unit(key)
        if chosen_name and chosen_name not in out:
            out.append(chosen_name)
    return tuple(out)


#: Bibliographic, institutional, and directional words in series titles that must never
#: trigger country hints (e.g. 'National' fuzzy-matching Dominican Republic's 'Nacional').
_HEADING_STOPWORDS = frozenset({
    "national", "nacional", "nationale", "nazionale", "herbarium", "herbario", "erbario",
    "universitatis", "universitat", "university", "botanic", "botanical", "botanici",
    "botanico", "exsiccata", "exsiccatae", "exsiccatum", "plantae", "plantes", "plants",
    "piante", "flora", "florae", "flore", "museum", "musei", "museo", "institut",
    "instituto", "istituto", "centrale", "central", "generale", "general", "regio",
    "regia", "royal", "imperial", "imperiale", "horti", "hortus", "garden", "gardens",
    "iter", "itinera", "voyage", "reise", "viaggio", "escursione", "escursioni",
    "society", "societe", "societa", "reipublicae", "province", "provincia", "region",
    "regione", "regioni", "district", "county", "state", "states", "north", "south",
    "east", "west", "orientalis", "occidentalis", "septentrionalis", "meridionalis",
    "australis", "borealis", "orientale", "occidentale", "settentrionale", "meridionale",
    "mediterraneum", "mediterranean", "mediterraneen", "europa", "europe", "europaeum",
    "european", "world", "normale", "normalis", "selecta", "selectae", "rariores",
    "critica", "criticae", "cryptogamae", "lichenes", "musci", "fungi", "algae",
    "alpes", "alpi", "alps", "bassin", "limitrofe", "collectio", "collection",
    "african", "africain", "africaine", "africanum", "africana",
    "american", "americana", "americanum", "asian", "asiatica",
    "native", "tropical", "tropica", "tropicalis",
})
#: Multi-word administrative/regional codes eligible for exact n-gram matching in headings.
_HEADING_PHRASE_CODES = frozenset((*HEADING_CODES, "ADM2", "ADM2H"))


@lru_cache(maxsize=1)
def _demonym_country_index() -> dict[str, frozenset[str]]:
    """Build a GeoNames-derived stem -> country-set lookup over single-word countries and
    first-level units for adjectival heading words ('Hispanicum' -> ES, 'Bosniaca' -> BA,
    'Hungarica' -> HU, 'Tripolitanae' -> LY, 'Suecanae' -> SE). Historic country names
    (e.g. Ceylon -> LK, Zaire -> CD, Rhodesia -> ZW) are included for country codes only."""
    rows = index.shared().execute(
        """
        select distinct k.key, p.cc
        from places p join names n using (geonameid) join keys k using (key_id)
        where (
            p.fcode in ('PCLI', 'PCLD', 'PCLF', 'PCLS', 'PCLIX', 'PCL', 'PCLH', 'TERR')
            or (p.fcode in ('ADM1', 'ADM1H', 'RGN', 'RGNH') and not coalesce(n.historic, false))
          )
          and not coalesce(n.colloquial, false)
          and not coalesce(n.short, false)
          and not contains(k.key, ' ')
          and length(k.key) >= 4
        """
    ).fetchall()
    by_stem: dict[str, set[str]] = {}
    for key, cc in rows:
        if not cc:
            continue
        stems = {key, *_all_stems(key, _GEO_UNIT_SUFFIXES), *_all_stems(key, _LATIN_ADJ_SUFFIXES)}
        for st in stems:
            if len(st) >= 4:
                by_stem.setdefault(st, set()).add(cc)
    return {k: frozenset(v) for k, v in by_stem.items()}


def _is_series_heading(raw: str) -> bool:
    if not raw or _REPOSITORY_HEAD_RE.search(raw):
        return False
    return bool(_SERIES_PREFIX.search(raw) or _HERBARIUM_SERIES.match(raw))


def _extract_heading_countries(items: tuple[str, ...]) -> frozenset[str]:
    # 1. Check multi-word exact phrases (3-grams, 2-grams) first so composite units like
    # 'New South Wales' (-> AU) or 'South Africa' (-> ZA) consume their words and prevent
    # single-word fragments ('Wales' -> GB, 'Pyrenees' -> AU) from firing false countries.
    phrases_by_h: list[list[str]] = [index.query_keys([h])[0][0].split() for h in items if h]
    if not phrases_by_h:
        return frozenset()
    ngrams: set[str] = set()
    for toks in phrases_by_h:
        for n in (3, 2):
            for i in range(len(toks) - n + 1):
                span = toks[i:i + n]
                if not all(t in _HEADING_STOPWORDS or len(t) < 3 for t in span):
                    ngrams.add(" ".join(span))
    ngram_exact = search.exact(sorted(ngrams)) if ngrams else {}
    ngram_ids = list({h.key_id for hs in ngram_exact.values() for h in hs})
    ngram_rows = search.places_for(ngram_ids) if ngram_ids else {}

    out: set[str] = set()
    remaining_words: set[str] = set()
    for toks in phrases_by_h:
        consumed = [False] * len(toks)
        for n in (3, 2):
            for i in range(len(toks) - n + 1):
                if any(consumed[i:i + n]):
                    continue
                key = " ".join(toks[i:i + n])
                phrase_ccs: set[str] = set()
                for h in ngram_exact.get(key, ()):
                    for r in ngram_rows.get(h.key_id, ()):
                        if (r.cc and r.fcode in _HEADING_PHRASE_CODES
                                and (not r.historic or r.fcode in _COUNTRY_ONLY_CODES)):
                            phrase_ccs.add(r.cc)
                if 1 <= len(phrase_ccs) <= MAX_HEADING_WORD_COUNTRIES:
                    out |= phrase_ccs
                    for j in range(i, i + n):
                        consumed[j] = True
        for i, w in enumerate(toks):
            if not consumed[i] and len(w) >= 4 and w not in _HEADING_STOPWORDS:
                remaining_words.add(w)

    words = sorted(remaining_words)
    if not words:
        return frozenset(out)
    exact_map = search.exact(words)
    # Tight fuzzy (edits <= 1) for long words + morphological Latin/Romance demonym stem lookup
    # ("Bosniaca" -> BA, "Hungarica" -> HU, "Tripolitanae" -> LY), avoiding arbitrary 2-edit
    # collisions ("Melitenses" -> "Melitene" in Turkey).
    fuzzy_map = {
        w: [h for h in search.fuzzy(w) if h.edits <= 1]
        for w in words if len(w) >= FUZZY_LETTERS
    }
    exact_ids = {h.key_id for hs in exact_map.values() for h in hs}
    all_ids = list(exact_ids | {h.key_id for hs in fuzzy_map.values() for h in hs})
    rows = search.places_for(all_ids) if all_ids else {}
    dem_idx = _demonym_country_index()
    for w in words:
        exact_country_ccs: set[str] = set()
        exact_unit_ccs: set[str] = set()
        for h in exact_map.get(w, ()):
            for r in rows.get(h.key_id, ()):
                if not r.cc:
                    continue
                if r.fcode in _COUNTRY_ONLY_CODES:
                    exact_country_ccs.add(r.cc)
                elif r.fcode in HEADING_CODES:
                    exact_unit_ccs.add(r.cc)
        if exact_country_ccs:
            word_ccs = exact_country_ccs
        elif exact_unit_ccs:
            word_ccs = exact_unit_ccs
        else:
            word_ccs = set()
            for h in fuzzy_map.get(w, ()):
                for r in rows.get(h.key_id, ()):
                    if r.cc and r.fcode in UNIT_CODES:
                        word_ccs.add(r.cc)
            if not word_ccs and len(w) >= FUZZY_LETTERS:
                for stem in _all_stems(w, _LATIN_ADJ_SUFFIXES):
                    if stem != w and len(stem) >= 4:
                        hits = dem_idx.get(stem)
                        if hits and len(hits) <= MAX_HEADING_WORD_COUNTRIES:
                            word_ccs |= set(hits)
                            break
        if 1 <= len(word_ccs) <= MAX_HEADING_WORD_COUNTRIES:
            out |= word_ccs
    return frozenset(out)


@lru_cache(maxsize=4096)
def series_heading_countries(heading: tuple[str, ...]) -> frozenset[str]:
    """Countries named explicitly by non-institutional botanical series headings
    (e.g. 'Flora of Tanzania' -> {'TZ'}, 'Flore du Zaire' -> {'CD'}, 'Flora of South Africa' -> {'ZA'})."""
    series_items = tuple(h for h in heading if _is_series_heading(h))
    if not series_items:
        return frozenset()
    return _extract_heading_countries(series_items)


@lru_cache(maxsize=4096)
def heading_countries(heading: tuple[str, ...]) -> frozenset[str]:
    """Countries named by series headings (preferred over repository headers so an institution
    like 'Herbarium Universitatis Leodiensis (Liège, Belgique)' or 'East African Herbarium,
    Nairobi' never overrides 'Flore du Zaire' or 'Flora of Tanzania')."""
    series_ccs = series_heading_countries(heading)
    if series_ccs:
        return series_ccs
    non_repo = tuple(h for h in heading if h and not _REPOSITORY_HEAD_RE.search(h))
    if non_repo:
        non_repo_ccs = _extract_heading_countries(non_repo)
        if non_repo_ccs:
            return non_repo_ccs
    # Only fall back to repository headings when no non-repository heading exists and it
    # has no explicit `Ex herbario` / `Universitatis` / `Musei` repository marker.
    return frozenset()


@lru_cache(maxsize=1)
def _detector():
    from lingua import Language, LanguageDetectorBuilder

    langs = [getattr(Language, n) for n in (*LANGUAGE_COUNTRIES, "LATIN", "ENGLISH")
             if hasattr(Language, n)]
    return LanguageDetectorBuilder.from_languages(*langs).with_preloaded_language_models().build()


def language_countries(label: str) -> tuple[tuple[str, ...], float]:
    """(countries of the label's language, confidence); ((), 0) when it says nothing."""
    words = re.findall(r"[^\W\d_]{2,}", label)
    if len(words) < MIN_WORDS:
        return (), 0.0
    best = _detector().compute_language_confidence_values(" ".join(words))[0]
    countries = LANGUAGE_COUNTRIES.get(best.language.name, ())
    return (countries, best.value) if countries and best.value >= MIN_CONFIDENCE else ((), 0.0)


@lru_cache(maxsize=1)
def _priors() -> dict[str, dict[str, float]]:
    return json.loads(PRIOR.read_text()) if Path(PRIOR).exists() else {}


def collection_prior(collection: str | None) -> dict[str, float]:
    return _priors().get(collection or "", {}) if collection else {}
