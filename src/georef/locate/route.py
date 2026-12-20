"""Accepted, review or abstained, and every reason written down.

A coordinate is withheld only when nothing of the label was found (abstained). Anything
else keeps its point and its honest radius; what decides is whether a person must look
first.

This project focuses on Italy (`HOME_COUNTRY = "IT"`): foreign countries stay on GeoNames
only and are flagged explicitly (`geo.foreign`, `geo.country`, and a remark). Review when:

- the judge settled a close call;
- the place the point stands on was reached by a spelling match (fuzzy / parser-corrected),
  even when corroborated: a 1-edit neighbouring village is indistinguishable from an OCR
  garble without checking;
- it was reached by a partial match (`trim` / `extend`) that nothing on the label confirms;
- the site place carries a low-confidence transcription mark (`*`);
- it is a weak match outside the country the label points to with no other place beside it;
- it is the label's only place and GeoNames holds the same name exactly in another
  country too;
- the point is country-level only, or fell back to an administrative unit while finer
  places on the label went unmatched;
- the runner-up site scored nearly as high (`margin < CLOSE_MARGIN`, or
  `margin < LONE_REVIEW_MARGIN` when only one place was found);
- the transcription is likely wrong (`transcription_risk` high).
"""

from __future__ import annotations

from collections.abc import Iterable

from georef.candidates import features, index, search
from georef.candidates.hints import DEFAULT_FOCUS, heading_countries
from georef.candidates.retrieve import COUNTRY_CODES, Candidate, _expand_abbrevs
from georef.locate.choose import CLOSE_MARGIN
from georef.locate.extent import (
    contains,
    gap_km,
    is_unit,
    km_between,
    polygon_radius_km,
    size_km,
)
from georef.locate.geometry import CONTAINER_CODES, WEAK
from georef.parsing.ground import fold

HOME_COUNTRY = "IT"
SPELLING = ("fuzzy", "fuzzy-core", "fuzzy-wide")
CORROBORATE_KM = 25.0
HEADING_SPLIT_KM = 60.0
QUICK_CONFIRM_KM = 15.0
LONE_REVIEW_MARGIN = 0.15
#: Benign Italian/Sardinian administrative or geographic prefix words that may be safely
#: dropped by a `trim` match without risking an unrelated homonym.
_BENIGN_TRIM_WORDS = frozenset({
    "regione", "reg", "localita", "loc", "bosco", "foresta", "bivio",
    "strada", "via", "cantoniera", "ponte",
})
#: Low-rank micro-structures (farms, houses, mines, stations, buildings) that an enclosing
#: country/ADM1 alone is too broad to validate without a nearby partner (`<= CORROBORATE_KM`).
_RISKY_MICRO_FCODES = frozenset({
    "FRM", "HSE", "MN", "RSTN", "HTL", "SCH", "BLDG", "SQR",
})


def _is_deterministic_abbrev(text: str, query: str) -> bool:
    """True when `query` is purely a deterministic Italian abbreviation expansion of `text`
    (e.g. 'Capo S. Elia' -> 'Capo Sant'Elia', 'M.te S. Vittoria' -> 'Monte Santa Vittoria')."""
    if not text or not query:
        return False
    ft = index.query_keys([text.replace("*", "")])[0][0]
    fq = index.query_keys([query.replace("*", "")])[0][0]
    if not ft or not fq or ft == fq:
        return False
    # Expand once or twice (e.g. 'M.te S. Vittoria' -> 'monte s vittoria'
    # -> 'monte santa vittoria').
    seen = set(_expand_abbrevs(ft))
    if fq in seen:
        return True
    for mid in list(seen):
        if fq in _expand_abbrevs(mid):
            return True
    return False


def spelling(c: Candidate, reading: str | None, text: str = "", query: str = "") -> bool:
    """Reached by an edit-distance lookup or a non-abbreviation parser spelling correction."""
    if c.method in SPELLING:
        return True
    if reading == "corrected":
        if c.method == "exact" and _is_deterministic_abbrev(text, query):
            return False
        return True
    return False


def weak(c: Candidate, reading: str | None, text: str = "", query: str = "") -> bool:
    return c.method in WEAK or spelling(c, reading, text, query)


def site_country(point) -> str | None:
    """ISO country code of the resolved site ('IT', 'CH', or 'CH/IT' across a border)."""
    if point is None:
        return None
    ccs = list(dict.fromkeys(c.cc for c in point.on if c.cc))
    if not ccs:
        return None
    return ccs[0] if len(ccs) == 1 else "/".join(ccs)


def is_foreign(point, home: str | Iterable[str] | None = HOME_COUNTRY) -> bool:
    """True when the resolved site lies outside `home`.

    `home` may be a single ISO-2 code (`'IT'`), a collection of focus countries
    (`{'IT', 'CH', 'AT'}`), or `None` for a worldwide dataset (nothing is foreign).
    """
    if point is None or home is None:
        return False
    if isinstance(home, str):
        home_set = {home.upper()}
    else:
        home_set = {c.upper() for c in home if c}
    if not home_set:
        return False
    return any(c.cc and c.cc not in home_set for c in point.on)


def corroborated(c: Candidate, others: list[Candidate], exact_only: bool = False,
                 ignore_containers: bool = False) -> bool:
    """A named province (ADM2) holds it, or an exact/core fine place lies within reach."""
    if c.context == 0 and not exact_only:
        return True
    return any(km_between(c.lat, c.lon, o.lat, o.lon) <= CORROBORATE_KM
               for o in others if not is_unit(o) and o.method not in WEAK
               and not (ignore_containers and o.fcode in CONTAINER_CODES)
               and not (exact_only and o.fclass == "S" and o.fit == 1))


FCODE_KIND = {
    "PCLI": "country", "PCLD": "territory", "PCLF": "country", "PCLS": "country",
    "TERR": "territory",
    "ADM1": "region", "ADM1H": "historic region", "ADM2": "province", "ADM2H": "historic province",
    "ADM3": "municipality", "ADM3H": "historic municipality", "ADM4": "sub-municipality",
    "PPL": "settlement", "PPLL": "locality", "PPLX": "quarter", "PPLA": "regional capital",
    "PPLA2": "provincial capital", "PPLA3": "town", "PPLA4": "village", "PPLC": "capital",
    "MT": "mountain", "PK": "peak", "MTS": "mountain range", "HLL": "hill", "PASS": "pass",
    "VAL": "valley", "VALS": "valleys", "RDGE": "ridge", "ISL": "island", "ISLET": "islet",
    "CAPE": "cape", "PT": "point/cape", "BCH": "beach", "CLF": "cliff", "CAVE": "cave",
    "LK": "lake", "STM": "stream", "CNL": "canal", "BAY": "bay", "COVE": "cove",
    "GULF": "gulf", "HBR": "harbour", "PRT": "port", "SPNG": "spring", "LGN": "lagoon",
    "LCTY": "locality", "RGN": "region", "RGNH": "historic region", "AREA": "area",
    "PRK": "park", "RESN": "nature reserve", "FRST": "forest",
    "HUT": "alpine hut", "FRM": "farm", "GDN": "garden", "CSTL": "castle",
    "CH": "church", "RUIN": "ruins", "MSTY": "monastery", "RSTN": "station",
}
FCLASS_KIND = {
    "P": "settlement", "A": "admin unit", "T": "landform", "H": "water feature",
    "L": "area", "V": "vegetation", "S": "landmark", "R": "road", "U": "undersea",
}


def feature_label(c: Candidate) -> str:
    """Human-readable feature kind for a gazetteer candidate."""
    return FCODE_KIND.get(c.fcode or "", FCLASS_KIND.get(c.fclass or "", "place"))


def _cand_radius_km(c: Candidate) -> float:
    poly_r = polygon_radius_km(c)
    return poly_r if poly_r is not None else size_km(c) / 2.0


def _place_tag(c: Candidate) -> str:
    loc = f"{c.cc}/{c.admin2}" if c.admin2 else (c.cc or "?")
    rad = _cand_radius_km(c)
    return f"{c.name} ({feature_label(c)}, {loc}, {c.lat:.5f}, {c.lon:.5f}, ±{rad:.1f} km)"


def _point_inside(pt, other: Candidate) -> bool:
    """True when the resolved point lies inside `other` (admin containment or polygon bbox)."""
    if any(contains(other, site) is True for site in pt.on):
        return True
    if other.cc == "IT" and other.bbox is not None:
        ymin, xmin, ymax, xmax = other.bbox
        if ymin <= pt.lat <= ymax and xmin <= pt.lon <= xmax:
            return True
    if is_unit(other):
        return km_between(pt.lat, pt.lon, other.lat, other.lon) <= size_km(other) / 2
    return False


def format_remarks(geo) -> str:
    """Clean, human-readable explanation of the georeference for `georeferenceRemarks`.

    Style:
      Point between A (settlement, IT/SP) and B (nature reserve, IT/SP); falls inside ...;
      close to the area of ...; toponym C was not found. Requires review because ...
      Pipeline path: standard.
    """
    if geo.point is None:
        unmatched = [t for t, c in geo.places if c is None]
        parts: list[str] = []
        if unmatched:
            parts.append(
                f"toponym {unmatched[0]} was not found"
                if len(unmatched) == 1
                else "toponyms " + ", ".join(unmatched) + " were not found"
            )
        elif geo.reasons:
            parts.extend(geo.reasons)
        body = ("Unable to georeference: " + "; ".join(parts) + "."
                if parts else "Unable to georeference.")
        return f"{body} Pipeline path: {geo.path}."

    pt = geo.point
    tags = [_place_tag(c) for c in pt.on]
    if pt.how == "place":
        head = f"Point refers to {tags[0]}"
    elif pt.how in ("between", "from_to") and len(tags) >= 2:
        head = f"Point between {tags[0]} and {tags[1]}"
    elif pt.how == "along" and len(tags) >= 2:
        head = f"Point along {tags[0]} and {tags[1]}"
    elif pt.how == "offset":
        head = f"Point offset from {tags[0]}"
    else:
        head = f"Point {pt.how} {tags[0]}"
    head += f" [output: {pt.lat:.5f}, {pt.lon:.5f}, ±{pt.radius_km:.1f} km]"

    clauses = [head]
    on_ids = {id(c) for c in pt.on}
    others = [c for _, c in geo.places if c is not None and id(c) not in on_ids]
    inside = [o for o in others if _point_inside(pt, o)]
    close = [o for o in others if o not in inside]
    if inside:
        clauses.append("falls inside " + ", ".join(_place_tag(o) for o in inside))
    if close:
        clauses.append("close to the area of " + ", ".join(_place_tag(o) for o in close))

    unmatched = [t for t, c in geo.places if c is None]
    if unmatched:
        if len(unmatched) == 1:
            clauses.append(f"toponym {unmatched[0]} was not found")
        else:
            clauses.append("toponyms " + ", ".join(unmatched) + " were not found")
    if geo.foreign:
        clauses.append(f"outside Italy ({geo.country}, GeoNames only)")

    sentences = ["; ".join(clauses) + "."]
    if geo.judged is not None and geo.judged.asked and geo.judged.choice is not None:
        via = f" (after searching {geo.judged.looked_in})" if geo.judged.looked_in else ""
        reason = geo.judged.reason.rstrip(".")
        sentences.append(f"Judge selected this locality{via}: {reason}." if reason else
                         f"Judge selected this locality{via}.")
    if getattr(geo, "modernizations", None):
        mods = "; ".join(
            f"'{orig}' -> '{modern}' ({kind})"
            for orig, (modern, kind) in geo.modernizations.items()
        )
        sentences.append(f"Modernized Latin/historical name(s): {mods}.")
    if geo.status == "review" and geo.reasons:
        sentences.append("Requires review because " + "; ".join(geo.reasons) + ".")
    sentences.append(f"Pipeline path: {geo.path}.")
    return " ".join(sentences)


def _trim_dropped_proper(text: str, c: Candidate) -> bool:
    """True when a `trim` match dropped a distinguishing non-head, non-connective word
    (e.g. 'Sedda Eremu' -> 'Sedda' dropped 'Eremu', risking an unrelated homonym)."""
    if c.method != "trim":
        return False
    vocab = features.vocabulary()
    m_toks = set(index.query_keys([(c.matched or c.name).replace("*", "")])[0][0].split())
    q_toks = index.query_keys([text.replace("*", "")])[0][0].split()
    dropped = [t for t in q_toks if t not in m_toks]
    return any(len(t) >= 4 and t not in vocab.first and t not in vocab.connectives
               and t not in features.ELIDED_CONNECTIVES and t not in _BENIGN_TRIM_WORDS
               for t in dropped)


def _is_minor_spelling(text: str, c: Candidate, others: list[Candidate]) -> bool:
    """True for a minor 1-edit/spacing spelling variant corroborated within 15 km of an exact
    place on the label (e.g. 'Fontanamela' -> 'Funtana Mela', 'M.te Corassi' -> 'Monte Corrasi'),
    eligible for `quick_confirm` rather than `high` priority review."""
    close_exact = any(
        not is_unit(o) and o.method == "exact" and not o.alias
        and km_between(c.lat, c.lon, o.lat, o.lon) <= QUICK_CONFIRM_KM
        for o in others
    )
    if not close_exact:
        return False
    a = fold(text).replace(" ", "")
    b = fold(c.matched or c.name).replace(" ", "")
    if not a or not b:
        return False
    edits = search.damerau_levenshtein(a, b)
    return edits <= 1 or (edits <= 2 and c.ocr_cost <= 0.7 and min(len(a), len(b)) >= 8)


def _distinct_country_exact(pool: list[Candidate], cc: str) -> list[Candidate]:
    """Return one representative per distinct (> 10 km apart) exact non-alias cluster in `cc`."""
    clusters: list[Candidate] = []
    for x in pool:
        if x.method != "exact" or x.alias or x.cc != cc:
            continue
        if x.fcode in COUNTRY_CODES:
            continue
        if all(km_between(x.lat, x.lon, c.lat, c.lon) > 10.0 for c in clusters):
            clusters.append(x)
    return clusters


def _has_geographic_damage(parse) -> bool:
    """True when `*` or `!` touches geographic text (places, relations, unresolved, or any
    unparsed fragment outside habitat, elevations, and series headings). Ignores damage
    strictly inside habitat ('degrad!tae'), elevations ('Alt?'), or headings ('!lora ...')."""
    if (any("*" in p.text or "!" in p.text or p.doubtful for p in parse.places)
            or any("*" in r.text or "!" in r.text for r in parse.relations)
            or any("*" in u or "!" in u for u in parse.unresolved)):
        return True
    rem = parse.label
    for chunk in (*(parse.habitat or ()), *(e.text for e in (parse.elevations or ())),
                  *(parse.heading or ())):
        if chunk:
            rem = rem.replace(chunk, "")
    return "*" in rem or "!" in rem


def _norm_keep_bang(text: str) -> str:
    """Fold accents/case like `fold()` while preserving `!` as a literal mismatched char."""
    import unicodedata

    raw = unicodedata.normalize("NFKD", text.replace("*", ""))
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch)).lower()
    cleaned = "".join(ch if (ch.isalnum() or ch == "!" or ch.isspace()) else " " for ch in raw)
    return " ".join(cleaned.split())


def _matched_similarity(raw_text: str, c: Candidate) -> tuple[float, int]:
    """Return `(similarity_ratio, matched_len)` comparing `raw_text` (keeping `!` as an edit,
    stripping trailing `*`) against the matched gazetteer name."""
    a = _norm_keep_bang(raw_text)
    if not a:
        return 0.0, 0
    best_sim, best_len = 0.0, 0
    for target in (c.matched or c.name, c.name):
        b = _norm_keep_bang(target)
        if not b:
            continue
        m = max(len(a), len(b))
        sim = 1.0 - search.damerau_levenshtein(a, b) / m
        if sim > best_sim:
            best_sim, best_len = sim, len(b)
    return best_sim, best_len


def _damaged_places_well_matched(geo, parse) -> bool:
    """True when every `*`/`!` geographic fragment belongs to a matched place (>= 5 chars)
    with >= 80% character similarity, local corroboration, and no close competing tie."""
    # Any `!`/`*` in unresolved or unparsed leftover text (outside places/habitat/elev/heading)
    # cannot be verified by similarity.
    if any("*" in u or "!" in u for u in parse.unresolved):
        return False
    rem = parse.label
    for chunk in (*(p.text for p in parse.places), *(parse.habitat or ()),
                  *(e.text for e in (parse.elevations or ())), *(parse.heading or ())):
        if chunk:
            rem = rem.replace(chunk, "")
    if "*" in rem or "!" in rem:
        return False
    if geo.margin is not None and geo.margin < CLOSE_MARGIN:
        return False
    found_map = {t: c for t, c in geo.places if c is not None}
    damaged_places = [p for p in parse.places if "*" in p.text or "!" in p.text or p.doubtful]
    if not damaged_places:
        return True
    for p in damaged_places:
        c = found_map.get(p.text)
        if c is None:
            return False
        sim, mlen = _matched_similarity(p.text, c)
        if mlen < 5 or sim < 0.80:
            return False
        others = [x for t, x in found_map.items() if t != p.text]
        local_ok = (
            corroborated(c, others)
            or any(gap_km(c, h) <= HEADING_SPLIT_KM for h in geo.heading_anchors)
        )
        if not local_ok:
            return False
    return True


def _compute_confidence(
    geo,
    parse,
    unmatched: list[str],
    low_reasons: list[str],
    very_low_reasons: list[str],
    judge_far_tie: bool,
    geo_high_risk_low: bool = False,
    outside_cover_admin1: bool = False,
) -> tuple[str, str]:
    """Assign epistemic `(confidence, confidence_reason)` from pipeline signals.

    - `none`: abstained (no coordinates emitted).
    - `very_low`: country-level or > 50 km coarse fallback with unmatched places, unanchored
      risky site (no enclosing country/ADM1/ADM2 or nearby exact partner), unanchored
      same-country homonym with unmatched places, uncorroborated `fuzzy-wide`/`extend`/
      destructive `trim`/unrequested micro-structure (`FRM`/`HSE`/`MN`/`RSTN`), or
      `damaged_recovery`.
    - `low`: moderate fallback (ADM1/ADM2 <= 50 km or series heading with unmatched places),
      spatial contradiction (> 25 km fine split, > 60 km series-heading split, discarded
      outlier, dropped exact unambiguous place), unverified geographic transcription damage
      (< 80% similarity or uncorroborated `*`/`!`), unconfirmed foreign match, or tightly
      verified Stage 4 `damaged_recovery` inside a resolved enclosing `ADM1`/`ADM2`.
    - `medium`: fine toponym(s) not found while enclosing place matched, two plausible competing
      sites (narrow margin, multi-country lone name, or judge breaking a > 10 km tie), moderate
      non-exact match, outside curator cover region, or corroborated 80–99% garbled toponym.
    - `high`: all toponyms matched with no conflicts (`accepted` or `review/quick_confirm` on a
      minor corroborated spelling/kind variant or 100%-exact corroborated `*` place).
    """
    if geo.status == "abstained" or geo.point is None:
        why = "; ".join(geo.reasons) if geo.reasons else "unable to georeference"
        return "none", why
    very_low_list = list(dict.fromkeys(very_low_reasons))
    if geo.path == "damaged_recovery":
        very_low_list.append("recovered via damaged-text path (* / !)")
    if geo.point.radius_km > 50.0 and unmatched:
        very_low_list.append(
            f"coarse radius (±{geo.point.radius_km:.0f} km) with unmatched: {', '.join(unmatched)}"
        )
    if very_low_list:
        return "very_low", "; ".join(dict.fromkeys(very_low_list))
    low_list = list(dict.fromkeys(low_reasons))
    if geo_high_risk_low:
        low_list.append("high geographic transcription risk (* / !)")
    if low_list:
        return "low", "; ".join(dict.fromkeys(low_list))
    med_list: list[str] = []
    if unmatched:
        med_list.append("unmatched fine toponym(s): " + ", ".join(unmatched))
    if judge_far_tie:
        med_list.append("close call between competing sites (settled by judge)")
    if outside_cover_admin1:
        med_list.append("outside curator cover region")
    if geo.status == "review" and geo.review_priority != "quick_confirm":
        for r in geo.reasons:
            if r not in med_list:
                med_list.append(r)
    if med_list:
        return "medium", "; ".join(dict.fromkeys(med_list))
    if geo.status == "accepted":
        return "high", "all toponyms matched cleanly"
    # review/quick_confirm with 0 unmatched and no >10 km judge tie
    why = "; ".join(geo.reasons) if geo.reasons else "minor variant corroborated locally"
    return "high", f"all toponyms matched ({why})"


def _uninformative_damaged_stub(geo, parse, found: list[tuple[str, Candidate]],
                                place_by_text: dict) -> str | None:
    """Return an abstention reason when every matched non-unit place is an uncorroborated
    `!`-truncated fragment carrying too little orthographic information to identify a site
    (e.g. 'Val!, Bos!.', 'Mon! Pra!.', 'Efre!, Pas!.', '! pascoli ! Tetto*')."""
    if geo.point is None or not geo.point.on or not found:
        return None
    non_unit = [(t, c) for t, c in found if not is_unit(c) and t not in geo.heading_places]
    if not non_unit:
        return None
    # If any non-heading matched place is clean (no '!'/'*' and not doubtful), or a heading
    # anchor corroborates the chosen site, do not abstain.
    for t, _c in non_unit:
        pl = place_by_text.get(t)
        if not ("!" in t or "*" in t or (pl is not None and pl.doubtful)):
            return None
    if any(gap_km(s, h) <= HEADING_SPLIT_KM for s in geo.point.on for h in geo.heading_anchors):
        return None

    def _is_short_bang_stub(text: str) -> bool:
        if "!" not in text:
            return False
        legible_total = sum(ch.isalpha() for ch in text)
        if legible_total < 5:
            return True
        bang_toks = [tok for tok in text.split() if "!" in tok]
        # e.g. 'Mon! Pra!': every word with '!' has < 4 surviving letters and no clean word >= 4.
        clean_long = [tok for tok in text.split()
                      if "!" not in tok and sum(ch.isalpha() for ch in tok) >= 4]
        return bool(bang_toks) and not clean_long and all(
            sum(ch.isalpha() for ch in tok) < 4 for tok in bang_toks
        )

    site_pairs = [
        (next((t for t, x in found if x is c), c.name), c)
        for c in geo.point.on
    ]
    if all(_is_short_bang_stub(t) for t, _ in site_pairs):
        return "heavily truncated illegible label fragment(s) (!): too few letters to locate"
    # Lone damaged match carrying '!' with poor similarity (< 80%) or narrow competing tie.
    if len(non_unit) == 1:
        t0, c0 = non_unit[0]
        if "!" in t0:
            sim, mlen = _matched_similarity(t0, c0)
            narrow = geo.margin is not None and geo.margin < CLOSE_MARGIN
            if sim < 0.80 or (narrow and ("*" in t0 or mlen <= 6)):
                return (
                    f"uncorroborated illegible fragment '{t0}' (!): insufficient match "
                    f"confidence ({c0.name})"
                )
    return None


def decide(
    geo,
    parse,
    ch,
    best,
    cands: dict[str, list[Candidate]],
    cover_admin1: set[tuple[str, str]] | None = None,
    external_anchor: bool = False,
    focus: frozenset[str] | None = DEFAULT_FOCUS,
) -> None:
    reasons: list[str] = []
    low_reasons: list[str] = []
    very_low_reasons: list[str] = []
    high_risk = False
    judge_far_tie = False
    geo.country = site_country(geo.point)
    geo.foreign = is_foreign(geo.point, home=focus)
    if geo.discarded_conflicts:
        reasons.extend(geo.discarded_conflicts)
        low_reasons.extend(geo.discarded_conflicts)
        high_risk = True
    if geo.path == "damaged_recovery":
        high_risk = True
    judged = geo.judged is not None and geo.judged.asked and geo.judged.choice is not None
    if geo.judged is not None and geo.judged.asked:
        if geo.refinement_only:
            # _judge_refinement only fires when margin is wide and there is no spatial split.
            # Declining back to the exact municipality or confirming a clean non-fuzzy site
            # inside it is not a close call; any spelling/fit/trim guards still apply below.
            pass
        elif geo.judged.choice is not None:
            reasons.append("close call settled by the judge")
            # If the judge broke a close tie between 2 distinct competing sites (> 10 km
            # apart, e.g. Capriglia in Pievetorina vs Fermo), cap confidence at `medium`.
            if geo.margin is not None and geo.margin < CLOSE_MARGIN:
                judge_far_tie = True
        else:
            reasons.append("judge declined a finer site candidate and fell back to the "
                           "municipality")
    found = [(t, c) for t, c in geo.places if c is not None]
    unmatched = [t for t, c in geo.places if c is None]
    place_by_text = {p.text: p for p in parse.places}

    # Abstain honestly on heavily truncated / illegible `!` stubs with no clean anchor.
    stub_why = _uninformative_damaged_stub(geo, parse, found, place_by_text)
    if stub_why is not None:
        geo.status = "abstained"
        geo.lat = None
        geo.lon = None
        geo.radius_m = None
        geo.point = None
        geo.country = None
        geo.foreign = False
        geo.review_priority = None
        geo.reasons = [stub_why]
        geo.confidence = "none"
        geo.confidence_reason = stub_why
        geo.remarks.append(f"abstained: {stub_why}")
        return

    _enclosing_codes = ("PPLC", "PPLA", "PPLA2", "PPLA3", "ADM3", "ADM2", "ADM1", "MTS", "ISL")
    for c in geo.point.on:
        text = next((t for t, x in found if x is c), c.name)
        place = place_by_text.get(text)
        reading = place.reading if place is not None else None
        query = place.query if place is not None else ""
        others = [x for _, x in found if x is not c]
        explicit_country = any(o.fcode in COUNTRY_CODES and o.cc == c.cc for o in others)
        explicit_adm = any(
            is_unit(o) and o.fcode not in COUNTRY_CODES and contains(o, c) is True
            for o in others
        )
        exact_partner = any(
            not is_unit(o) and o.method == "exact" and not o.alias
            and gap_km(c, o) <= CORROBORATE_KM
            for o in others
        )
        any_close_partner = any(
            not is_unit(o) and gap_km(c, o) <= CORROBORATE_KM
            for o in others
        )
        heading_confirm = any(gap_km(c, h) <= HEADING_SPLIT_KM for h in geo.heading_anchors)
        local_confirm = corroborated(c, others) or heading_confirm
        exact_all_cc = {x.cc for x in cands.get(text, []) if x.method == "exact" and x.cc}
        same_cc_clusters = (
            _distinct_country_exact(cands.get(text, []), c.cc) if c.cc else []
        )
        if spelling(c, reading, text, query):
            reasons.append(f"'{text}' read as {c.name} by a spelling match")
            if not _is_minor_spelling(text, c, others):
                high_risk = True
        elif c.fit == 2 and c.method != "exact":
            msg = (f"'{text}' matched {c.name} ({feature_label(c)}, different feature "
                   "kind) by a non-exact match")
            reasons.append(msg)
            # A head-stripped (`core`) landform/water/locality match corroborated locally or
            # inside the series heading (e.g. 'Val Fiastrone' -> 'Torrente Fiastrone',
            # 'Passo Galluccio' -> 'Colle Galluccio', 'Monte Banditella' -> 'Banditella') is
            # usually at the right spot: keep in review as `quick_confirm` rather than `high`.
            if not (c.method == "core" and c.fclass in ("T", "H", "L", "P") and local_confirm):
                high_risk = True
                if not local_confirm and c.fclass in ("P", "L"):
                    low_reasons.append(msg)
        elif _trim_dropped_proper(text, c):
            msg = f"'{text}' trimmed to {c.name} (dropped part of the place name)"
            reasons.append(msg)
            high_risk = True
            if not local_confirm:
                low_reasons.append(msg)
        elif weak(c, reading, text, query) and (geo.foreign or not corroborated(c, others)):
            reasons.append(f"'{text}' read as {c.name} by a partial match "
                           "nothing on the label confirms")
            high_risk = True
        elif (c.method == "core" and c.fclass == "H" and c.fit == 1
              and not any(not is_unit(o) and o.method not in WEAK
                          and km_between(c.lat, c.lon, o.lat, o.lon) <= 10.0 for o in others)):
            reasons.append(f"'{text}' matched water feature {c.name} via head-stripping "
                           "without a water word or close confirmation")
            high_risk = True
        elif (c.method == "core" and (geo.foreign or c.fit == 2 or unmatched)
              and not corroborated(c, others, exact_only=True, ignore_containers=True)):
            why = ("different feature kind" if c.fit == 2
                   else "head-stripped match with unmatched place(s)")
            reasons.append(f"'{text}' matched {c.name} ({why}) with no local confirmation")
            high_risk = True
        elif (c.alias and unmatched and not is_unit(c)
              and not corroborated(c, others, exact_only=True, ignore_containers=True)):
            reasons.append(f"'{text}' matched {c.name} via an alternate/article form "
                           "with unmatched place(s) and no local confirmation")
            high_risk = True
        elif (c.fclass == "S" and c.fit == 1 and unmatched
              and not corroborated(c, others, exact_only=True, ignore_containers=True)):
            reasons.append(f"'{text}' matched unrequested {feature_label(c)} {c.name} "
                           "with unmatched place(s) and no local confirmation")
            high_risk = True
        # Lone uncorroborated non-enclosing site with unmatched place(s) (e.g. 'Valdica' ->
        # spaceless 'Val di Cà' while 'Monte Fingo' went unmatched) cannot claim medium
        # confidence: there is no enclosing town/region guaranteeing containment.
        if (unmatched and not local_confirm and len(found) == 1
                and (c.fcode not in _enclosing_codes or c.alias or c.method != "exact")):
            msg = (f"unmatched place(s) ({', '.join(unmatched)}) with lone uncorroborated "
                   f"site {c.name}")
            reasons.append(msg)
            low_reasons.append(msg)
            high_risk = True
        if place is not None and place.doubtful:
            reasons.append(f"'{text}' is marked doubtful (*) — difficult to read, "
                           "may contain a transcription error")
            sim, mlen = _matched_similarity(text, c)
            local_ok = (
                corroborated(c, others)
                or any(gap_km(c, h) <= HEADING_SPLIT_KM for h in geo.heading_anchors)
            )
            unambig = geo.margin is None or geo.margin >= CLOSE_MARGIN
            # A 100%-exact letter match with only a trailing `*` mark (no `!`) on a >= 5-char
            # locally corroborated unambiguous place (e.g. 'Possagno* (Treviso)', 'Poggio di
            # Croce*') stays in review as `quick_confirm` (confidence = high).
            if not (sim == 1.0 and "!" not in text and mlen >= 5 and local_ok and unambig):
                high_risk = True
        if geo.foreign and (unmatched or "*" in parse.label) and not corroborated(
            c, others, exact_only=True
        ):
            msg = (f"unconfirmed foreign match ({c.cc}) on a label with unmatched "
                   "or hard-to-read parts")
            reasons.append(msg)
            low_reasons.append(msg)
            high_risk = True
        if c.context == 4 and c.method in WEAK and not corroborated(c, others):
            msg = f"{c.name} lies outside the country the label points to"
            reasons.append(msg)
            low_reasons.append(msg)
            high_risk = True
        namesakes = {x.cc for x in cands.get(text, []) if x.method == "exact" and x.cc}
        strong_others = [
            x for t2, x in found if x is not c and x.geonameid != c.geonameid
            and not weak(
                x,
                place_by_text[t2].reading if t2 in place_by_text else None,
                t2,
                place_by_text[t2].query if t2 in place_by_text else "",
            )
        ]
        if not strong_others and len(namesakes) > 1 and (
            (not is_unit(c) and c.context >= 3)
            or (is_unit(c) and geo.foreign and c.fcode not in COUNTRY_CODES
                and c.context >= 2 and c.cc not in heading_countries(tuple(parse.heading)))
        ):
            reasons.append(f"'{text}' names places in {len(namesakes)} countries and nothing "
                           "else on the label says which")
            high_risk = True
        # Very-low epistemic risk rules (general anchoring, homonym, and risky match mechanics):
        # 1. Unanchored site (no enclosing country/ADM1/ADM2, no heading anchor, no exact nearby
        #    partner) combined with non-exact/alias match, multi-country ambiguity, or a lone
        #    non-enclosing match alongside unmatched places.
        if (not external_anchor and not explicit_country and not explicit_adm
                and not exact_partner and not heading_confirm):
            if c.method != "exact" or c.alias:
                msg = (
                    f"unanchored non-exact/alias site {c.name} ({c.cc or '?'}) with no "
                    "enclosing region or nearby partner"
                )
                reasons.append(msg)
                very_low_reasons.append(msg)
                high_risk = True
            elif len(exact_all_cc) >= 2:
                msg = (
                    f"unanchored multi-country namesake '{text}' ({c.name}, {c.cc or '?'}) "
                    "with no enclosing country/region or nearby partner"
                )
                reasons.append(msg)
                very_low_reasons.append(msg)
                high_risk = True
            elif len(found) == 1 and unmatched and c.fcode not in _enclosing_codes:
                msg = (
                    f"unmatched place(s) ({', '.join(unmatched)}) with lone unanchored "
                    f"site {c.name}"
                )
                reasons.append(msg)
                very_low_reasons.append(msg)
                high_risk = True
        # 2. Same-country multi-cluster homonym with no enclosing ADM1/ADM2, no heading anchor,
        #    no exact nearby partner, and unmatched places on the label.
        if (not external_anchor and not explicit_adm and not exact_partner
                and not heading_confirm and unmatched and len(same_cc_clusters) >= 2):
            msg = (
                f"ambiguous namesake '{text}' ({len(same_cc_clusters)} distinct sites in "
                f"{c.cc}) with no enclosing region or nearby partner"
            )
            reasons.append(msg)
            very_low_reasons.append(msg)
            high_risk = True
        # 3. Uncorroborated high-risk match mechanics (fuzzy-wide, extend, destructive trim, or
        #    low-rank micro-structure/unrequested landmark) with no partner within 25 km: an
        #    enclosing country/ADM1 alone is too broad to validate these matches.
        if not any_close_partner and not heading_confirm:
            if c.method in ("fuzzy-wide", "extend"):
                msg = f"'{text}' matched {c.name} via {c.method} with no nearby partner"
                reasons.append(msg)
                very_low_reasons.append(msg)
                high_risk = True
            elif _trim_dropped_proper(text, c):
                msg = f"'{text}' trimmed to {c.name} (dropped part of the place name)"
                reasons.append(msg)
                very_low_reasons.append(msg)
                high_risk = True
            elif c.fcode in _RISKY_MICRO_FCODES or (c.fclass == "S" and c.fit >= 1):
                msg = (
                    f"'{text}' matched uncorroborated {feature_label(c)} {c.name} "
                    "with no nearby partner"
                )
                reasons.append(msg)
                very_low_reasons.append(msg)
                high_risk = True
        if c.fcode in COUNTRY_CODES:
            msg = f"point is country-level only ({c.name})"
            reasons.append(msg)
            very_low_reasons.append(msg)
            high_risk = True
        elif text in geo.heading_places and (unmatched or geo.no_label_places):
            if unmatched:
                msg = (f"fell back to series heading {c.name} ({c.fcode}) with unmatched "
                       "place(s): " + ", ".join(unmatched))
            else:
                msg = (f"fell back to series heading {c.name} ({c.fcode}) "
                       "(no finer place parsed)")
            reasons.append(msg)
            if geo.point.radius_km > 50.0 and unmatched:
                very_low_reasons.append(msg)
            else:
                low_reasons.append(msg)
            high_risk = True
        elif (is_unit(c) or geo.point.radius_km > 50.0) and unmatched:
            msg = (f"fell back to {c.name} ({c.fcode}) with unmatched place(s): "
                   + ", ".join(unmatched))
            reasons.append(msg)
            if geo.point.radius_km > 50.0:
                very_low_reasons.append(msg)
            else:
                low_reasons.append(msg)
            high_risk = True
        two_end = geo.point.how in ("between", "from_to", "along") and len(geo.point.on) >= 2
        if not is_unit(c) and not two_end:
            for t_o, o in found:
                if o is c or is_unit(o):
                    continue
                limit = HEADING_SPLIT_KM if t_o in geo.heading_places else CORROBORATE_KM
                if gap_km(c, o) > limit:
                    d = km_between(c.lat, c.lon, o.lat, o.lon)
                    msg = f"{c.name} lies {d:.0f} km from {o.name}"
                    reasons.append(msg)
                    low_reasons.append(msg)
                    high_risk = True
            # Also flag when a series-heading anchor was dropped because the chosen site lies
            # > HEADING_SPLIT_KM away (e.g. a misfiled 'Circeo di Terracina' on a Sibillini
            # sheet, or an uncorroborated distant homonym).
            for h_anc in geo.heading_anchors:
                if h_anc is c or any(o is h_anc for _, o in found):
                    continue
                if gap_km(c, h_anc) > HEADING_SPLIT_KM:
                    d = km_between(c.lat, c.lon, h_anc.lat, h_anc.lon)
                    msg = f"{c.name} lies {d:.0f} km from series heading {h_anc.name}"
                    reasons.append(msg)
                    low_reasons.append(msg)
                    high_risk = True
            # General spatial-contradiction guard: if `choose()` dropped a place to None even
            # though it has exact matches in the site's country (1..3 clusters, or a unique
            # municipality) and EVERY one of them lies > CORROBORATE_KM away (e.g. 'Monte Maolo'
            # & 'Elba' 238 km from 'Camerino', or 'Porto Torres' 550 km from 'Torre (SA)'),
            # never auto-accept — flag as review/high + confidence=low.
            if c.cc and unmatched:
                _muni_codes = ("PPLC", "PPLA", "PPLA2", "PPLA3", "ADM3")
                for u_text in unmatched:
                    clusters = _distinct_country_exact(cands.get(u_text, []), c.cc)
                    if not clusters:
                        continue
                    if len(clusters) == 1:
                        x = clusters[0]
                        if not is_unit(x) and gap_km(c, x) > CORROBORATE_KM:
                            d = km_between(c.lat, c.lon, x.lat, x.lon)
                            msg = (
                                f"dropped exact place '{u_text}' ({x.name}, {d:.0f} km from "
                                f"{c.name})"
                            )
                            reasons.append(msg)
                            low_reasons.append(msg)
                            high_risk = True
                        elif (x.fcode in ("ADM1", "ADM1H") and contains(x, c) is False):
                            msg = (
                                f"dropped exact region '{u_text}' ({x.name}) contradicting "
                                f"{c.name}"
                            )
                            reasons.append(msg)
                            low_reasons.append(msg)
                            high_risk = True
                    elif len(clusters) <= 3 and all(
                        not is_unit(x) and gap_km(c, x) > CORROBORATE_KM for x in clusters
                    ):
                        muni_hits = [x for x in clusters if x.fcode in _muni_codes]
                        ref_x = muni_hits[0] if len(muni_hits) == 1 else min(
                            clusters, key=lambda x: km_between(c.lat, c.lon, x.lat, x.lon)
                        )
                        d = km_between(c.lat, c.lon, ref_x.lat, ref_x.lon)
                        msg = (
                            f"dropped exact place '{u_text}' ({ref_x.name}, {d:.0f} km from "
                            f"{c.name})"
                        )
                        reasons.append(msg)
                        low_reasons.append(msg)
                        high_risk = True
    # Check non-site matched places too: if a corroborating partner was reached only by a
    # fuzzy spelling rewrite ('Terracina' -> 'Terracin', 'Forche Canapine' -> 'Forche Caudine',
    # 'Cariceto' -> 'Cariseto'), never report "all toponyms matched cleanly".
    site_ids = {id(x) for x in geo.point.on}
    site_ambig = any(
        s.method != "exact" or s.alias
        or (s.cc and len(_distinct_country_exact(
            cands.get(next((t for t, x in found if x is s), s.name), []), s.cc
        )) > 1)
        for s in geo.point.on
    )
    for t_o, o in found:
        if id(o) in site_ids or t_o in geo.heading_places or is_unit(o):
            continue
        p_o = place_by_text.get(t_o)
        rd_o = p_o.reading if p_o is not None else None
        q_o = p_o.query if p_o is not None else ""
        if spelling(o, rd_o, t_o, q_o):
            others_o = [x for _, x in found if x is not o]
            sim_o, _ = _matched_similarity(t_o, o)
            minor_o = _is_minor_spelling(t_o, o, others_o) or (
                not site_ambig and sim_o >= 0.85 and corroborated(o, others_o)
            )
            bypassed = False
            if o.cc:
                ex_clusters = _distinct_country_exact(cands.get(t_o, []), o.cc)
                if (1 <= len(ex_clusters) <= 3
                        and all(gap_km(o, x) > CORROBORATE_KM for x in ex_clusters)):
                    ref_x = min(ex_clusters, key=lambda x: km_between(o.lat, o.lon, x.lat, x.lon))
                    d = km_between(o.lat, o.lon, ref_x.lat, ref_x.lon)
                    msg = (f"spelling rewrite '{t_o}' -> {o.name} bypassed exact '{ref_x.name}' "
                           f"({d:.0f} km away)")
                    reasons.append(msg)
                    low_reasons.append(msg)
                    high_risk = True
                    bypassed = True
            if site_ambig or not minor_o or bypassed:
                reasons.append(f"'{t_o}' read as {o.name} by a spelling match")
                high_risk = True
        elif _trim_dropped_proper(t_o, o):
            reasons.append(f"'{t_o}' trimmed to {o.name} (dropped part of the place name)")
            high_risk = True
    margin = geo.margin
    if not judged and margin is not None:
        limit = LONE_REVIEW_MARGIN if len(found) == 1 else CLOSE_MARGIN
        if margin < limit:
            reasons.append(f"narrow margin over the next site ({margin:.2f})")
            high_risk = True
    geo_high_risk_low = False
    if parse.transcription_risk == "high" and _has_geographic_damage(parse):
        high_risk = True
        if not _damaged_places_well_matched(geo, parse):
            geo_high_risk_low = True
        if "!" in parse.label:
            reasons.append("the label contains illegible characters (!)")
        else:
            reasons.append("the label has hard-to-read parts (*) that may contain "
                           "transcription errors")
    geo.reasons = list(dict.fromkeys(reasons))
    geo.status = "review" if geo.reasons else "accepted"
    geo.review_priority = (
        ("high" if high_risk else "quick_confirm") if geo.status == "review" else None
    )
    outside_cover = False
    if cover_admin1 and geo.point is not None and geo.point.on:
        site0 = geo.point.on[0]
        if site0.cc:
            cov_ccs = {cc for cc, _ in cover_admin1}
            if site0.cc not in cov_ccs:
                outside_cover = True
            else:
                a1 = site0.admin1
                if a1 is None:
                    from georef.candidates.judge import candidate_admin

                    a1 = candidate_admin(site0)[0]
                if a1 not in (None, "", "00") and (site0.cc, a1) not in cover_admin1:
                    outside_cover = True
    geo.confidence, geo.confidence_reason = _compute_confidence(
        geo, parse, unmatched, low_reasons, very_low_reasons, judge_far_tie, geo_high_risk_low,
        outside_cover_admin1=outside_cover,
    )
    if geo.foreign:
        geo.remarks.append(f"foreign country ({geo.country}): GeoNames only")
    for t, c in geo.places:
        geo.remarks.append(f"{t} -> " + ("not in gazetteer" if c is None else
                                         f"{c.name} [{c.fcode}, {c.cc}/{c.admin1}/{c.admin2}, "
                                         f"{c.method}]"))
    pt = geo.point
    geo.remarks.append(f"point: {pt.how} on " + " + ".join(c.name for c in pt.on))
    geo.remarks.append("radius km: " + ", ".join(f"{k} {v:.1f}" for k, v in pt.parts.items()))
    geo.remarks += pt.notes
    if margin is not None:
        geo.remarks.append(f"margin over the next site {margin:.2f}")
