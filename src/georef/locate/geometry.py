"""Where the collecting site is, and how far from that point it may lie.

The point always comes from the chosen GeoNames rows; the model never writes one. The
radius is the Chapman & Wieczorek point-radius sum: half the size of the place the point
stands on, plus what the relation adds (half the distance between two ends, a preposition's
reach, an offset's imprecision), plus `MICROTOPONYM_KM` when a fine name of the label
matched nothing, plus coordinate precision.

  no relation       the finest chosen place
  between, from_to  the midpoint of the two ends; one end found, that end widened
  along             like between with two ends; with one, its anchor widened
  near, foot,       the anchor, widened by the term's reach (`REACH_KM`)
  above, below
  within            the anchor itself, unless a finer place was found ("in Piemonte")
  offset            the anchor moved by the distance and direction; the distance is taken
                    to be as precise as its last digit, a compass direction to ±22.5°

A relation with a subject ("M. X fra A e B") locates the subject: when the subject itself
was found, the point stands on it and the relation only describes it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from georef.candidates.retrieve import Candidate
from georef.locate.extent import (
    gap_km,
    has_polygon,
    is_unit,
    km_between,
    size_km,
    typical_size_km,
)
from georef.parsing.ground import fold
from georef.parsing.schema import Elevation, Relation

REACH_KM = {"near": 2.0, "foot": 2.0, "above": 2.0, "below": 2.0, "along": 3.0,
            "within": 0.0, "between": 0.0, "from_to": 0.0, "offset": 0.0}
ONE_END_KM = 3.0
MICROTOPONYM_KM = 3.0
PRECISION_KM = 0.1          # GeoNames points; rounding and datum together
UNITS_KM = {"km": 1.0, "m": 0.001, "mi": 1.609, "miles": 1.609, "mile": 1.609,
            "miglia": 1.852, "leghe": 5.556, "lieues": 4.0, "werst": 1.067}
FEET = {"ft", "feet", "piedi", "pieds", "fuss", "'"}
BEARING = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}


@dataclass
class Point:
    lat: float
    lon: float
    radius_km: float
    on: list[Candidate]                  # the rows the point was computed from
    how: str                             # "place", "between", "near", "offset", ...
    parts: dict[str, float] = field(default_factory=dict)   # radius components, km
    notes: list[str] = field(default_factory=list)
    replacements: dict[str, Candidate] = field(default_factory=dict)  # span -> upgraded row
    alt_point: Point | None = None       # finer weak site inside an exact town, for the judge
    steps: list[str] = field(default_factory=list)          # geometry rewrite stages activated
    discarded_spans: list[str] = field(default_factory=list)  # ambiguous microtoponyms dropped


def span_pairs(place_texts: list[str], relations: list[Relation]) -> set[tuple[int, int]]:
    """Index pairs `(min(i,j), max(i,j))` of places connected by an explicit two-endpoint
    relation (`between`, `from_to`, `along`), exempted from fine spatial-conflict scoring."""
    pairs: set[tuple[int, int]] = set()
    folded = [fold(t) for t in place_texts]
    for rel in relations:
        if rel.kind not in ("between", "from_to", "along") or len(rel.anchors) < 2:
            continue
        idxs: list[int] = []
        for a in rel.anchors:
            fa = fold(a)
            hit = next((i for i, fp in enumerate(folded)
                        if fp == fa or (len(fa) >= 4 and (fa in fp or fp in fa))), None)
            if hit is not None:
                idxs.append(hit)
        for x in range(len(idxs)):
            for y in range(x + 1, len(idxs)):
                if idxs[x] != idxs[y]:
                    pairs.add((min(idxs[x], idxs[y]), max(idxs[x], idxs[y])))
    return pairs


def destination(lat: float, lon: float, km: float, bearing_deg: float) -> tuple[float, float]:
    """The point `km` from (lat, lon) on the given bearing (great circle)."""
    d, b = km / 6371.0, math.radians(bearing_deg)
    la1, lo1 = math.radians(lat), math.radians(lon)
    la2 = math.asin(math.sin(la1) * math.cos(d) + math.cos(la1) * math.sin(d) * math.cos(b))
    lo2 = lo1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(la1),
                           math.cos(d) - math.sin(la1) * math.sin(la2))
    return math.degrees(la2), (math.degrees(lo2) + 540) % 360 - 180


def midpoint(a: Candidate, b: Candidate) -> tuple[float, float]:
    la1, lo1, la2, lo2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    bx = math.cos(la2) * math.cos(lo2 - lo1)
    by = math.cos(la2) * math.sin(lo2 - lo1)
    lat = math.atan2(math.sin(la1) + math.sin(la2), math.hypot(math.cos(la1) + bx, by))
    lon = lo1 + math.atan2(by, math.cos(la1) + bx)
    return math.degrees(lat), (math.degrees(lon) + 540) % 360 - 180


def offset_km(distance: float | None, unit: str) -> float | None:
    if distance is None:
        return None
    factor = UNITS_KM.get(unit.strip(". ").lower())
    return None if factor is None else distance * factor


def precision_km(distance: float, unit: str) -> float:
    """Half the step of the stated distance's last digit ("3 km": ±0.5 km; "2.5": ±0.05)."""
    text = f"{distance:g}"
    step = 10 ** -len(text.split(".")[1]) if "." in text else 1.0
    return step / 2 * (offset_km(1.0, unit) or 1.0)


#: Italian topographic elevation markers that inherently denote metres a.s.l. even when
#: the explicit 'm' suffix is omitted ('q. 920', 'q 500-550', 'quota 1200', 's.l.m.').
_ITALIAN_METRIC_MARKER = re.compile(
    r"(?:^|\b)(?:a\.?\s*q\.?|q\.?|quota)(?=\s*\d|\.)|s\.?\s*l\.?\s*m\.?", re.I
)


def elevation_info(
    elevations: list[Elevation], assume_metric: bool = False,
) -> tuple[float | None, float | None, bool | None]:
    """Return `(min_m, max_m, unit_missing)` of the first convertible elevation.

    - Written metric units (`m`, `metri`, `msm`, `m slm`) -> `unit_missing = False`.
    - Written feet (`ft`, `feet`, `piedi`, ...) -> converted to metres, `unit_missing = False`.
    - Explicit Italian quota markers (`q. 920`, `q 500-550`, `quota`, `s.l.m.`) without a
      written unit -> treated as metres with `unit_missing = True`.
    - Bare/other unitless elevations (`Alt. 800`, `1300-1500`): converted as metres with
      `unit_missing = True` only when `assume_metric=True` (e.g. Italian labels); otherwise
      stays unknown so foreign labels in feet are never misread as metres.
    """
    for e in elevations:
        unit = e.unit.strip(". ").lower()
        unit_missing = False
        if unit in ("m", "metri", "mètres", "meters", "metres", "msm", "m s m", "m slm"):
            factor: float | None = 1.0
        elif unit in FEET:
            factor = 0.3048
        elif not unit and (_ITALIAN_METRIC_MARKER.search(e.text or "") or assume_metric):
            factor = 1.0
            unit_missing = True
        else:
            factor = None
        if factor is None:
            continue
        lo = e.min if e.min is not None else e.max
        hi = e.max if e.max is not None else e.min
        if lo is None:
            continue
        return round(lo * factor), round(hi * factor), unit_missing
    return None, None, None


def elevation_m(elevations: list[Elevation]) -> tuple[float | None, float | None]:
    """(min, max) in metres of the first elevation whose unit is known (or Italian quota
    marker `q.`/`quota`); feet converted. A bare unitless number stays unknown."""
    lo, hi, _ = elevation_info(elevations, assume_metric=False)
    return lo, hi


#: Maximum vertical span (m) and altitude (m) accepted for elevation-based candidate scoring.
#: Larger spans (e.g. an extra-zero transcription typo like `5500-600` for `550-600`) are
#: physically implausible for a single gathering and must not distort candidate scoring.
MAX_SCORING_ELEV_SPAN_M = 2000.0
MAX_SCORING_ELEV_M = 6500.0


def scoring_elevation(lo: float | None, hi: float | None) -> float | None:
    """Midpoint elevation (m) safe for candidate scoring, or None if missing/implausible."""
    if lo is None:
        return None
    hi_v = lo if hi is None else hi
    if lo < 0 or hi_v < lo or hi_v > MAX_SCORING_ELEV_M or (hi_v - lo) > MAX_SCORING_ELEV_SPAN_M:
        return None
    return (lo + hi_v) / 2.0


from georef.locate.choose import WEAK  # noqa: E402


def _is_coarse_container(c: Candidate) -> bool:
    """True for administrative sub-units (ADM3/ADM4), broad historic/geographic areas
    (AREA/RGN/RGNH whose GeoNames TYPICAL_KM is 10 km despite spanning whole sub-regions),
    and large enclosing natural features (>= 12 km across, e.g. Sardegna ISL, Riu Flumineddu
    STM, P.N. d'Abruzzo PRK). Smaller bounded features (< 12 km, e.g. Foresta Montarbu,
    Riu Anus, Isola Molara, Campeda) compete as specific sites."""
    if c.fcode not in CONTAINER_CODES:
        return False
    if c.fcode in ("ADM3", "ADM3H", "ADM4", "ADM4H", "ADMD", "AREA", "RGN", "RGNH"):
        return True
    return size_km(c) >= 12.0


def finest(cands: list[Candidate]) -> Candidate:
    """The place a point stands on: not a unit, not a coarse container, exact/core before
    weak, then smallest."""
    return min(cands, key=lambda c: (is_unit(c), _is_coarse_container(c),
                                     c.method in WEAK, size_km(c)))


def _point_on(c: Candidate, how: str = "place") -> Point:
    half = size_km(c) / 2
    label = "polygon extent" if has_polygon(c) else "extent"
    return Point(c.lat, c.lon, half, [c], how, {label: half})


def _add_component(pt: Point, key: str, add_km: float, quadrature: bool = False) -> None:
    """Add an uncertainty component linearly (point anchors) or in quadrature (extended
    polygons/corridors where the additional uncertainty is partially nested in the anchor)."""
    if add_km <= 0:
        return
    extra = (math.hypot(pt.radius_km, add_km) - pt.radius_km) if quadrature else add_km
    pt.radius_km += extra
    pt.parts[key] = extra


#: Coarse enclosing landforms/areas/parks/rivers/municipalities that provide context
#: ("Valle di Vara" beside "fra Pignone e Casale"; "P. N. d'Abruzzo [PRK]" beside
#: "Forca d'Acero"; "Cabras [ADM3]" beside "Capo San Marco") rather than overriding a
#: tighter relation or specific site.
CONTAINER_CODES = frozenset({
    "ADM3", "ADM3H", "ADM4", "ADM4H", "ADMD",
    "VAL", "VALS", "MTS", "RGN", "RGNH", "AREA", "PLN", "PLAT", "UPLD",
    "ISL", "ISLS", "PEN", "GULF", "SEA", "DSRT", "CST",
    "PRK", "RESN", "RESF", "FRST",
    "STM", "STMI", "STMS",
})
LOCAL_SUB_KM = 6.0
HOMONYM_CLUSTER_KM = 10.0


def regional_homonyms(c: Candidate, pool: list[Candidate],
                      by_province: bool = False) -> int:
    """Count distinct exact sites (> 10 km apart) sharing this name in `c`'s region."""
    clusters: list[tuple[float, float]] = []
    for x in pool:
        if x.method != "exact" or x.cc != c.cc:
            continue
        if by_province and c.admin2:
            if (x.admin1, x.admin2) != (c.admin1, c.admin2):
                continue
        elif c.admin1:
            if x.admin1 and x.admin1 != c.admin1:
                continue
            if not x.admin1 and km_between(c.lat, c.lon, x.lat, x.lon) > 150.0:
                continue
        elif km_between(c.lat, c.lon, x.lat, x.lon) > 150.0:
            continue
        if all(km_between(x.lat, x.lon, la, lo) > HOMONYM_CLUSTER_KM for la, lo in clusters):
            clusters.append((x.lat, x.lon))
    return max(1, len(clusters))


def _prefer_anchor(point: Point, found: dict[str, Candidate],
                   cands: dict[str, list[Candidate]] | None,
                   excluded_ids: set[int]) -> Point:
    """Prefer a locally unambiguous anchor over a generic / locally ambiguous microtoponym.

    1. Nearby unambiguous anchor (<= 6 km, e.g. Monte Morello beside Monte Rotondo): stand
       on the unambiguous anchor and widen its radius to cover the subordinate site.
    2. Distant ambiguous microtoponym (> 6 km from a named settlement, e.g. a 'La Cerreta'
       peak 12 km off Paganico): stand on the settlement and add microtoponym uncertainty.
    """
    if (not cands or len(point.on) != 1
            or point.how in ("between", "from_to", "offset")
            or point.how.endswith((" of", " from"))):
        return point
    site = point.on[0]
    site_text = next((k for k, v in found.items() if v is site), None)
    if site_text is None:
        return point
    h_site = regional_homonyms(site, cands.get(site_text, []))
    if h_site < 2:
        return point

    # Only exact/core matches qualify as unambiguous anchors: a weak match (trim/fuzzy/extend,
    # e.g. 'Golfo di Brandinchi' -> 'Porto Brandinghi' via trim) must never override an exact
    # match ('Isola Rossa').
    anchors = [(k, v) for k, v in found.items()
               if v is not site and id(v) not in excluded_ids
               and v.method in ("exact", "core")
               and not is_unit(v) and not _is_coarse_container(v)]
    if not anchors:
        return point

    def _unique_in_town(anchor: Candidate) -> bool:
        if not (anchor.fclass == "P" and size_km(anchor) >= 10.0 and _inside_town(site, anchor)):
            return False
        in_town = [x for x in cands.get(site_text, [])
                   if x.method == "exact" and x.cc == site.cc and _inside_town(x, anchor)]
        return regional_homonyms(site, in_town) == 1

    # Rule A: unambiguous local anchor within LOCAL_SUB_KM (Monte Morello / Monte Rotondo).
    # Keep `site` when the nearby anchor is a large municipality (>= 10 km across) and ONLY
    # one namesake cluster of `site` lies inside that municipality (e.g. Portixeddu inside
    # Buggerru, Punta S'Iscala inside Urzulei).
    nearby = [(k, v, km_between(v.lat, v.lon, site.lat, site.lon)) for k, v in anchors
              if regional_homonyms(v, cands.get(k, [])) == 1
              and km_between(v.lat, v.lon, site.lat, site.lon) <= LOCAL_SUB_KM]
    if nearby:
        _, anchor, dist = min(nearby, key=lambda x: (size_km(x[1]), x[2]))
        if _unique_in_town(anchor):
            return point
        pt = _point_on(anchor)
        pt.steps = list(point.steps) + ["prefer_anchor:nearby"]
        if dist > pt.radius_km:
            extra = dist - pt.radius_km
            pt.radius_km += extra
            pt.parts["to subordinate site"] = extra
        pt.notes.append(f"anchored on unambiguous {anchor.name} ('{site_text}' has {h_site} "
                        "namesakes in the region)")
        return pt

    # Rule B: an unambiguous fine anchor (settlement or mountain) beats a distant
    # ambiguous microtoponym (e.g. Paganico vs 'La Cerreta' 12 km off; Monte Morello
    # vs a second 'Monte Rotondo' 14 km east), UNLESS `site` is the only namesake inside a
    # large enclosing municipality (e.g. Monte Ferru inside Cuglieri, Montes inside Orgosolo).
    if site.fclass != "P":
        distant = [
            (k, v, km_between(v.lat, v.lon, site.lat, site.lon)) for k, v in anchors
            if regional_homonyms(v, cands.get(k, []), by_province=(v.context == 0)) == 1
            and km_between(v.lat, v.lon, site.lat, site.lon) > LOCAL_SUB_KM
        ]
        if distant:
            _, anchor, dist = min(distant, key=lambda x: (x[1].fclass != "P", size_km(x[1]), x[2]))
            if _unique_in_town(anchor):
                return point
            pt = _point_on(anchor)
            pt.steps = list(point.steps) + ["prefer_anchor:distant"]
            pt.discarded_spans = [site_text]
            pt.radius_km += MICROTOPONYM_KM
            pt.parts["unconfirmed microtoponym"] = MICROTOPONYM_KM
            pt.notes.append(f"'{site_text}' ({site.name}, {dist:.1f} km off) has {h_site} "
                            f"namesakes in the region; anchored on {anchor.name}")
            return pt

    return point


#: Unit codes whose namesake capital settlement should replace them as the endpoint of a
#: spatial relation ("fra Torre Grande e Oristano" -> city of Oristano, not the province).
ANCHOR_UNIT_CODES = frozenset({"ADM2", "ADM2H", "ADM3", "ADM3H"})


def _as_settlement(c: Candidate, key: str,
                   cands: dict[str, list[Candidate]] | None) -> Candidate:
    """When a non-`within` relation anchors on a province/municipality (ADM2/ADM3), prefer
    the exact namesake settlement (P) inside that same unit if the pool holds one."""
    if not cands or c.fcode not in ANCHOR_UNIT_CODES:
        return c
    for x in cands.get(key, ()):
        if (x.fclass == "P" and x.method == "exact" and x.cc == c.cc
                and (not c.admin1 or x.admin1 == c.admin1)
                and (not c.admin2 or x.admin2 == c.admin2)):
            return x
    return c


def _relation_point(rel: Relation, anchor) -> tuple[Point, set[int]] | None:
    replaced: dict[str, Candidate] = {}
    anchor_ids: set[int] = set()

    def resolve(text: str, as_point: bool) -> Candidate | None:
        res = anchor(text, as_point)
        if res is None:
            return None
        key, orig, used = res
        anchor_ids.add(id(orig))
        anchor_ids.add(id(used))
        if used is not orig:
            replaced[key] = used
        return used

    if rel.subject:
        subj = resolve(rel.subject, True)
        if subj is not None:
            anchor_strong = any(
                (r := anchor(x, True)) is not None and r[2].method not in WEAK
                for x in rel.anchors
            )
            if not (subj.method in WEAK and anchor_strong):
                pt = _point_on(subj)
                pt.replacements.update(replaced)
                pt.notes.append(f"on the relation's subject '{rel.subject}'")
                return pt, anchor_ids
    as_point = rel.kind != "within"
    ends = [a for a in (resolve(x, as_point) for x in rel.anchors) if a is not None]
    if not ends:
        return None
    if as_point and all(
        a.fcode in ("PCLI", "PCLD", "PCLF", "PCLS", "PCLIX", "PCL", "PCLH", "TERR")
        for a in ends
    ):
        return None
    kind = rel.kind
    if kind in ("between", "from_to", "along") and len(ends) >= 2:
        a, b = ends[0], ends[1]
        lat, lon = midpoint(a, b)
        half = km_between(a.lat, a.lon, b.lat, b.lon) / 2

        def _end_r(c: Candidate) -> float:
            r = size_km(c) / 2
            if c.fclass == "P":
                return min(r, typical_size_km(c) / 2)
            return min(r, half) if half > 0 else r

        ext = max(_end_r(a), _end_r(b))
        pt = Point(lat, lon, half + ext + REACH_KM[kind], [a, b], kind,
                   {"half the distance between the ends": half, "extent": ext,
                    "reach": REACH_KM[kind]}, replacements=replaced)
        return pt, anchor_ids
    if kind in ("between", "from_to", "along"):
        pt = _point_on(ends[0], kind)
        pt.replacements.update(replaced)
        _add_component(
            pt, "one end not found", ONE_END_KM,
            quadrature=has_polygon(ends[0]) and ends[0].fclass == "P",
        )
        pt.notes.append("only one end of the relation was found")
        return pt, anchor_ids
    if kind == "offset":
        dist = offset_km(rel.distance, rel.unit)
        a = ends[0]
        if dist is not None and rel.direction in BEARING:
            how_label = f"{rel.distance:g} {rel.unit.strip()} {rel.direction} of".strip()
        elif rel.direction in BEARING:
            how_label = f"{rel.direction} of"
        elif dist is not None:
            how_label = f"{rel.distance:g} {rel.unit.strip()} from".strip()
        else:
            how_label = "offset"
        if dist is not None and rel.direction in BEARING and a.fclass == "P" and has_polygon(a):
            # Explicit distance+bearing offsets from a town are measured from its urban core,
            # not from the farthest rural corner of its administrative municipality.
            half = min(size_km(a), typical_size_km(a)) / 2
            pt = Point(a.lat, a.lon, half, [a], how_label, {"extent": half})
        else:
            pt = _point_on(a, how_label)
        pt.replacements.update(replaced)
        if dist is None:
            pt.notes.append("offset distance or unit unreadable: on the anchor")
            _add_component(
                pt, "unread offset", ONE_END_KM,
                quadrature=has_polygon(a) and a.fclass == "P",
            )
        elif rel.direction in BEARING:
            pt.lat, pt.lon = destination(a.lat, a.lon, dist, BEARING[rel.direction])
            sideways = dist * math.sin(math.radians(22.5))
            prec = precision_km(rel.distance, rel.unit)
            pt.radius_km += sideways + prec
            pt.parts.update({"direction ±22.5°": sideways, "distance precision": prec})
        else:                        # a distance with no direction: a circle round it
            pt.radius_km += dist
            pt.parts["offset, no direction"] = dist
        return pt, anchor_ids
    if kind == "within":
        return _point_on(ends[0], "within"), anchor_ids
    pt = _point_on(ends[0], kind)
    pt.replacements.update(replaced)
    reach = REACH_KM.get(kind, 2.0)
    _add_component(
        pt, "reach of the relation", reach,
        quadrature=has_polygon(ends[0]) and ends[0].fclass == "P",
    )
    return pt, anchor_ids


def _overridden_by_finer(rel_pt: Point, rel: Relation, anchor_ids: set[int],
                         found: dict[str, Candidate],
                         dests: set[str] | None = None) -> Candidate | None:
    """When a label names both a coarse relation ('Strada statale Grosseto-Siena') and a
    more specific non-anchor place ('La Cerreta', 'Paganico'), return that finer place.
    A weak match (trim/extend/fuzzy) never overrides an exact/core relation; conversely,
    an exact/core fine place overrides a relation whose anchor is weak."""
    dests = dests or set()
    on_dest = all(k in dests for k, v in found.items() if v in rel_pt.on)
    if rel_pt.how == "place" and not on_dest:        # relation already stood on its found subject
        return None
    rel_weak = all(a.method in WEAK for a in rel_pt.on)
    if rel.kind == "within":
        others = [c for k, c in found.items() if id(c) not in anchor_ids and k not in dests
                  and (rel_weak or c.method not in WEAK)
                  and size_km(c) / 2 < rel_pt.radius_km]
        return finest(others) if others else None
    others = [c for k, c in found.items() if id(c) not in anchor_ids and k not in dests
              and not is_unit(c) and not _is_coarse_container(c)]
    if not others:
        return None
    if rel_weak:
        strong = [c for c in others if c.method not in WEAK]
        if strong:
            return finest(strong)
    else:
        others = [c for c in others if c.method not in WEAK]
        if not others:
            return None
    best = finest(others)
    r = size_km(best) / 2
    if rel.kind in ("between", "from_to", "along") and len(rel_pt.on) >= 2:
        half = rel_pt.parts.get("half the distance between the ends", rel_pt.radius_km)
        return best if r < half else None
    if rel.kind == "offset":
        return best if r < rel_pt.radius_km / 2 else None
    return best if size_km(best) < size_km(rel_pt.on[0]) else None


def _inside_town(c: Candidate, town: Candidate) -> bool:
    """True when `c` lies inside (or within 5 km of) `town`'s real bbox, or within 10 km
    when `town` has no bbox."""
    if town.cc == "IT" and town.bbox is not None:
        return gap_km(c, town) <= 5.0
    return km_between(c.lat, c.lon, town.lat, town.lon) <= HOMONYM_CLUSTER_KM


def _finalize(pt: Point, unmatched_fine: list[str]) -> Point:
    if unmatched_fine:
        pt.notes.append("not found in gazetteer: " + ", ".join(unmatched_fine))
        # An unmatched microtoponym inside an already-resolved enclosing unit (country/ADM1/ADM2)
        # lies within that unit; on an extended polygon/corridor (> MICROTOPONYM_KM) combine in
        # quadrature rather than adding a 3 km halo outside its border.
        if not all(is_unit(c) for c in pt.on):
            _add_component(
                pt, "unmatched name", MICROTOPONYM_KM,
                quadrature=pt.radius_km > MICROTOPONYM_KM,
            )
    pt.radius_km += PRECISION_KM
    pt.parts["coordinate precision"] = PRECISION_KM
    return pt


_DIR_PREFIX = (r"\b(?:per|verso|bivio\s+(?:di|per)|"
               r"strada\s+(?:di|per|verso|che\s+porta\s+a))\s+"
               r"(?:il\s+|la\s+|lo\s+|l'|i\s+|gli\s+|le\s+)?")


def _directional_destinations(found: dict[str, Candidate], label: str) -> set[str]:
    """Spans introduced as a heading/destination ('strada per Bosa', 'bivio di Bolotana',
    'strada per Masua') when an earlier exact/core non-unit place anchors the label."""
    if not label:
        return set()
    low = label.lower()
    dirs: set[str] = set()
    for k, v in found.items():
        if is_unit(v) or _is_coarse_container(v):
            continue
        pat = _DIR_PREFIX + re.escape(k.lower()) + r"(?:\b|$)"
        m = re.search(pat, low)
        if m:
            pos = m.start()
            # Only treat as a destination when another strong non-unit place appears earlier.
            if any(ok != k and not is_unit(ov) and not _is_coarse_container(ov)
                   and ov.method not in WEAK
                   and 0 <= low.find(ok.lower()) < pos
                   for ok, ov in found.items()):
                dirs.add(k)
    return dirs


def _implicit_from_to(found: dict[str, Candidate], label: str) -> Relation | None:
    """Synthesize a `from_to` relation when the label writes 'da A a B' and the parser did not
    emit one (e.g. 'Da Alghero a Ittiri, poco dopo la Cantoniera Rudas')."""
    if not label:
        return None
    low = label.lower()
    fine = [(k, v) for k, v in found.items()
            if not is_unit(v) and not _is_coarse_container(v) and v.method not in WEAK]
    for ka, _ in fine:
        for kb, _ in fine:
            if ka == kb:
                continue
            pat = (r"\bda(?:l|lla|llo|ll')?\s+" + re.escape(ka.lower())
                   + r"\s+a(?:l|lla|llo|ll')?\s+" + re.escape(kb.lower()) + r"(?:\b|$)")
            m = re.search(pat, low)
            if m:
                return Relation(m.group(0), "from_to", "", [ka, kb], None, "", "")
    return None


def locate(chosen: dict[str, Candidate | None], relations: list[Relation],
           unmatched_fine: list[str],
           cands: dict[str, list[Candidate]] | None = None,
           label: str = "") -> Point | None:
    """`chosen` maps each place's label text to its reading (or None)."""
    found = {k: v for k, v in chosen.items() if v is not None}
    if not found:
        return None

    def anchor(text: str, as_point: bool = False) -> tuple[str, Candidate, Candidate] | None:
        t = fold(text)
        if not t:
            return None
        for k, v in found.items():
            if fold(k) == t:
                used = _as_settlement(v, k, cands) if as_point else v
                return k, v, used
        if len(t) < 4:
            return None
        for k, v in found.items():
            fk = fold(k)
            if len(fk) >= 4 and (t in fk or fk in t):
                used = _as_settlement(v, k, cands) if as_point else v
                return k, v, used
        return None

    rel_candidates: list[tuple[Point, set[int], Relation, bool]] = []
    for rel in relations:
        res = _relation_point(rel, anchor)
        if res is not None:
            rel_candidates.append((res[0], res[1], rel, False))
    if not rel_candidates and label:
        imp = _implicit_from_to(found, label)
        if imp is not None:
            res = _relation_point(imp, anchor)
            if res is not None:
                rel_candidates.append((res[0], res[1], imp, True))

    point: Point | None = None
    alt_point: Point | None = None
    overridden_anchors: set[int] = set()
    dests = _directional_destinations(found, label)
    if rel_candidates:
        rel_pt, anchor_ids, rel, is_implicit = min(
            rel_candidates,
            key=lambda x: (all(a.method in WEAK for a in x[0].on), x[0].radius_km))
        finer = _overridden_by_finer(rel_pt, rel, anchor_ids, found, dests=dests)
        if finer is not None:
            point = _point_on(finer)
            point.steps.append("finer_override")
            overridden_anchors = anchor_ids
            if rel.kind != "within":
                point.notes.append(f"more specific than '{rel.text}' ({rel_pt.radius_km:.1f} km)")
            # If an exact town overrode a smaller weak relation inside its own polygon,
            # offer the finer relation to the judge alongside the town.
            if (finer.fclass == "P" and finer.method not in WEAK
                    and any(a.method in WEAK for a in rel_pt.on)
                    and rel_pt.radius_km < point.radius_km
                    and all(_inside_town(a, finer) for a in rel_pt.on)):
                alt_point = rel_pt
        else:
            point = rel_pt
            point.steps.append("implicit_from_to" if is_implicit else f"relation:{rel.kind}")
    if point is None:
        pool = [v for k, v in found.items() if k not in dests] or list(found.values())
        point = _point_on(finest(pool))
    point = _prefer_anchor(point, found, cands, overridden_anchors)
    if (alt_point is None and len(point.on) == 1 and point.how == "place"
            and point.on[0].fclass == "P" and point.on[0].method not in WEAK):
        town = point.on[0]
        weak_inside = [c for c in found.values() if c is not town
                       and c.method in WEAK and not is_unit(c)
                       and c.fcode not in CONTAINER_CODES
                       and size_km(c) < size_km(town) and _inside_town(c, town)]
        if weak_inside:
            alt_point = _point_on(min(weak_inside, key=size_km))
    _finalize(point, unmatched_fine)
    if alt_point is not None:
        point.alt_point = _finalize(alt_point, unmatched_fine)
    return point
