"""Block 3: from a parsed label and its GeoNames candidates to one point and its radius.

    from georef.parsing import Parser
    from georef.locate import Locator
    parse = Parser().parse("Calcari lungo la strada fra Pignone e Casale, ...")
    geo = Locator().locate(parse)
    geo.lat, geo.lon, geo.radius_m, geo.status       # 44.18, 9.72, ~5000, 'accepted'
    geo.to_dwc()                                     # Darwin Core georeference fields

1. Candidates (block 2) for every place, with the label's hints.
2. Choose (`choose`): one reading or none per place, scored together.
3. Close call: when the best choice and the runner-up put the site in different places
   and score nearly alike, the judge (block 2's Gemma judge) is asked about the place
   they disagree on, and may send the search to another country once.
   A judge that chooses none leaves the place unmatched.
4. A spelling nothing corroborates is set aside while the label has other places.
5. Point (`geometry`): relation geometry and the point-radius sum.
6. Route (`route`): accepted, review (with every reason), or abstained.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from georef.candidates import index, italy, search
from georef.candidates.hints import (
    DEFAULT_FOCUS,
    SERIES_FCODES,
    CoverHint,
    Hints,
    collection_prior,
    default_focus_from_env,
    heading_places,
    parse_focus,
    series_heading_countries,
)
from georef.candidates.judge import (
    MAX_LOCALITIES,
    Judge,
    LocalityOption,
    LocalityVerdict,
    candidate_admin,
)
from georef.candidates.retrieve import Candidate, _expand_abbrevs, retrieve
from georef.locate import corpus, damaged, geometry, historical, route
from georef.locate.choose import CLOSE_MARGIN, ELSEWHERE_KM, Choice, Combination, choose
from georef.locate.extent import contains, gap_km, is_unit, km_between
from georef.parsing.ground import fold
from georef.parsing.schema import Parse, Place

PROTOCOL = ("georef block 3 v2: GeoNames + Italy OSM/Overture/Wikidata scored jointly "
            "with 'none' per place; relation geometry; polygon/point-radius "
            "(Chapman & Wieczorek)")


_MAJOR_UNIQUE_FCODES = frozenset({
    "ADM1", "ADM1H", "ADM2", "ADM2H", "PPLC", "PPLA", "PPLA2", "ISL", "ISLS", "MTS", "RGN", "RGNH",
}) | frozenset(route.COUNTRY_CODES)


def _is_unanchored_vague(
    parse: Parse,
    options: list[LocalityOption],
    heading_texts: frozenset[str],
    hints: Hints | None = None,
) -> bool:
    """True when a label names only a single unanchored generic/homonym place whose
    close-scoring candidate localities scatter across 3+ distant regions (>100 km apart).

    A label with no enclosing town, province, region, series title, curator folder region,
    or corroborating place cannot reliably distinguish among many distant namesakes (e.g.
    an unqualified facility or widespread hamlet name): abstaining is safer than guessing.
    """
    if len(parse.places) != 1 or parse.heading or heading_texts or len(options) < 3:
        return False
    anchor_a1 = (
        (hints.cover_admin1() | set(hints.empirical_regions)) if hints is not None else set()
    )
    if anchor_a1:
        top_pt = options[0].payload[1]
        if top_pt.on:
            a1, _, _ = candidate_admin(top_pt.on[0])
            if (top_pt.on[0].cc, a1) in anchor_a1:
                return False
    top_score = options[0].payload[0].score
    close_opts = [
        o for o in options
        if o.payload[0].score >= top_score - CLOSE_MARGIN
    ]
    if len(close_opts) < 3:
        return False
    regions: set[tuple[str | None, str | None]] = set()
    pts: list[tuple[float, float]] = []
    for o in close_opts:
        pt = o.payload[1]
        if not pt.on:
            continue
        site = pt.on[0]
        if site.fcode in _MAJOR_UNIQUE_FCODES:
            return False
        a1, _, _ = candidate_admin(site)
        if a1:
            regions.add((site.cc, a1))
        pts.append((o.lat, o.lon))
    if len(regions) < 3:
        return False
    max_km = max(
        (km_between(a[0], a[1], b[0], b[1]) for i, a in enumerate(pts) for b in pts[i + 1:]),
        default=0.0,
    )
    return max_km > 100.0


def _format_sources(found: list[Candidate]) -> str | None:
    if not found:
        return None
    parts: list[str] = []
    gn = [c for c in found if c.source == "geonames"]
    if gn:
        parts.append(f"GeoNames {geonames_release()} ("
                     + ", ".join(f"geonameid {c.geonameid}" for c in gn) + ")")
    for src, label in (("osm", "OSM Italy"), ("overture", "Overture Italy"),
                       ("wikidata", "Wikidata Italy")):
        items = [c for c in found if c.source == src]
        if items:
            parts.append(f"{label} (" + ", ".join(c.source_id for c in items) + ")")
    poly_extras = [c.extent_source for c in gn if c.extent_source]
    if poly_extras:
        label = ("Italy polygon extent" if all(c.cc == "IT" for c in gn if c.extent_source)
                 else "Overture polygon extent")
        parts.append(f"{label} (" + ", ".join(dict.fromkeys(poly_extras)) + ")")
    return "; ".join(parts)


#: Non-capital settlement/municipality codes safe to fall back to when a fine micro-toponym
#: lies > 25 km away. Provincial/regional capitals (PPLA/PPLA2) are excluded because labels
#: often write the province name ('Sardegna - Cagliari, Nuxis') for a distant town.
FALLBACK_ANCHOR_CODES = frozenset({"PPLA3", "PPLA4", "PPL", "ADM3"})
_SAME_PLACE_HEADS = frozenset({
    "provincia", "comune", "fiume", "torrente", "rio", "riu", "lago", "stagno",
    "monte", "monti", "punta", "capo", "isola", "di", "del", "della", "dello", "dei", "degli",
})


def _core_base(name: str) -> str:
    toks = [t for t in fold(name).split() if t not in _SAME_PLACE_HEADS]
    return " ".join(toks) if toks else fold(name)


def _same_named_option(pt: geometry.Point, o_pt: geometry.Point) -> bool:
    """True when two options name the same underlying feature (e.g. 'Oristano' vs
    'Provincia di Oristano', 'Flumendosa' vs 'Fiume Flumendosa', or twin 'Arborea' points)
    within the same region/province, so they are not treated as competing close calls."""
    if pt.how != o_pt.how or len(pt.on) != len(o_pt.on):
        return False
    for a, b in zip(pt.on, o_pt.on, strict=True):
        if km_between(a.lat, a.lon, b.lat, b.lon) <= ELSEWHERE_KM:
            continue
        if a.cc != b.cc or _core_base(a.name) != _core_base(b.name):
            return False
        if a.admin2 and b.admin2 and a.admin2 != b.admin2:
            return False
        if km_between(a.lat, a.lon, b.lat, b.lon) > 80.0:
            return False
    return True


def _span_pairs(parse: Parse) -> set[tuple[int, int]]:
    """Index pairs `(min(i,j), max(i,j))` of places connected by an explicit two-endpoint
    relation (`between`, `from_to`, `along`), exempted from fine spatial-conflict scoring."""
    return geometry.span_pairs([p.text for p in parse.places], parse.relations)


def _has_spatial_split(pt: geometry.Point | None,
                       chosen_pairs: list[tuple[str, Candidate | None]],
                       heading_texts: frozenset[str] = frozenset()) -> bool:
    """True when a single-site point lies > CORROBORATE_KM outside another chosen fine place
    (or > HEADING_SPLIT_KM outside a coarse series-heading anchor like 'Monti Sibillini')."""
    if pt is None or (pt.how in ("between", "from_to", "along") and len(pt.on) >= 2):
        return False
    found = [(t, c) for t, c in chosen_pairs if c is not None and not is_unit(c)]
    for site in pt.on:
        if is_unit(site):
            continue
        for t, o in found:
            if o is site:
                continue
            limit = route.HEADING_SPLIT_KM if t in heading_texts else route.CORROBORATE_KM
            if gap_km(site, o) > limit:
                return True
    return False


def _exact_gazetteer_hit(keys: list[str]) -> bool:
    """True when any folded key matches an exact GeoNames or Italy OSM/Wikidata row."""
    clean = list(dict.fromkeys(k for k in keys if k))
    if not clean:
        return False
    if any(search.exact(clean).values()):
        return True
    ital_con = italy.shared()
    if ital_con is not None and any(search.exact(clean, con=ital_con).values()):
        return True
    return False


def _merge_adjacent_compounds(parse: Parse) -> Parse:
    """Deterministically re-join consecutive parsed spans that the LLM split across a single
    compound place name (e.g. 'S. Vero' + 'Milis' -> 'S. Vero Milis', 'Monte Novo*' +
    'San Giovanni' -> 'Monte Novo* San Giovanni') when they are whitespace-adjacent in the
    label (no comma/semicolon/dash between them) and their combined name hits an exact
    gazetteer entry."""
    if len(parse.places) < 2 or not parse.label:
        return parse
    merged_places: list[Place] = []
    anchor_map: dict[str, str] = {}
    i = 0
    changed = False
    while i < len(parse.places):
        p1 = parse.places[i]
        if i + 1 < len(parse.places):
            p2 = parse.places[i + 1]
            pat = re.compile(re.escape(p1.text) + r"[\s*]+" + re.escape(p2.text))
            m = pat.search(parse.label)
            if m is not None:
                combined_text = m.group(0)
                combined_q = f"{p1.query} {p2.query}"
                cand_keys = [
                    k for pair in index.query_keys([
                        combined_q.replace("*", ""), combined_text.replace("*", ""),
                    ]) for k in pair if k
                ]
                exp_keys = list(cand_keys)
                for k in cand_keys:
                    for e in _expand_abbrevs(k):
                        exp_keys.append(e)
                        exp_keys.extend(_expand_abbrevs(e))
                if _exact_gazetteer_hit(exp_keys):
                    reading = (
                        "corrected"
                        if (p1.reading == "corrected" or p2.reading == "corrected")
                        else "as_written"
                    )
                    merged = Place(
                        text=combined_text,
                        query=combined_q,
                        reading=reading,
                        doubtful=p1.doubtful or p2.doubtful,
                    )
                    merged_places.append(merged)
                    anchor_map[p1.text] = combined_text
                    anchor_map[p2.text] = combined_text
                    changed = True
                    i += 2
                    continue
        merged_places.append(p1)
        i += 1
    if not changed:
        return parse
    new_rels = [
        replace(r, anchors=[anchor_map.get(a, a) for a in r.anchors])
        for r in parse.relations
    ]
    return replace(parse, places=merged_places, relations=new_rels)


def _format_locality(point: geometry.Point | None) -> str | None:
    if point is None or not point.on:
        return None
    names = [c.name for c in point.on]
    if point.how == "place":
        return names[0]
    if len(names) >= 2:
        return f"{point.how} {names[0]} and {names[1]}"
    return f"{point.how} {names[0]}"


def _broader_sort_key(c: Candidate) -> tuple[int, float, str]:
    """Order broader enclosing places from finer to coarser: fine features -> municipalities
    -> mountain ranges/sub-regions/islands -> provinces -> regions -> countries."""
    fc = c.fcode or ""
    if fc in route.COUNTRY_CODES:
        tier = 5
    elif fc in ("ADM1", "ADM1H"):
        tier = 4
    elif fc in ("ADM2", "ADM2H"):
        tier = 3
    elif fc in ("MTS", "RGN", "RGNH", "AREA", "ISL", "ISLS", "VAL", "VALS", "PRK", "RESN", "PEN"):
        tier = 2
    elif fc in ("ADM3", "ADM3H", "ADM4", "ADM4H", "ADMD", "PPLA3", "PPLA4"):
        tier = 1
    else:
        tier = 0
    return (tier, geometry.size_km(c), c.name.lower())


def _format_locality_full(
    point: geometry.Point | None,
    places: list[tuple[str, Candidate | None]],
) -> str | None:
    """Precise locality (with eventual relation) followed by broader matched places from
    finer to coarser, separated by commas (e.g. 'between Pignone and Casale, Valle di Vara,
    Liguria' or 'offset Funtana Su Sciusciu, Monti del Gennargentu, Sardegna')."""
    head = _format_locality(point)
    if head is None or point is None:
        return None
    on_ids = {id(c) for c in point.on}
    seen_names = {c.name.strip().lower() for c in point.on}
    seen_names.add(head.strip().lower())
    broader = [c for _, c in places if c is not None and id(c) not in on_ids]
    broader.sort(key=_broader_sort_key)
    parts = [head]
    for c in broader:
        key = c.name.strip().lower()
        if key not in seen_names:
            seen_names.add(key)
            parts.append(c.name)
    return ", ".join(parts)


def _format_parsed_toponyms(parse: Parse) -> str | None:
    """Format parsed toponyms (and any parsed spatial relations) separated by ' | '."""
    if not parse.places and not parse.relations:
        return None
    items: list[str] = []
    used_folded: set[str] = set()
    # Emit relations cleanly first in anchor form (e.g. 'between Pignone and Casale',
    # 'near Aggius', 'offset (3 km N) Pignone') and mark their anchors as already shown.
    rel_by_first_anchor: dict[str, list[str]] = {}
    for rel in parse.relations:
        anchors = [a.strip() for a in rel.anchors if a and a.strip()]
        if not anchors:
            continue
        kind = rel.kind.strip() or "rel"
        if kind == "offset":
            qual_parts = []
            if rel.distance is not None:
                qual_parts.append(f"{rel.distance:g} {rel.unit}".strip())
            if rel.direction:
                qual_parts.append(rel.direction.strip())
            qual = f" ({' '.join(qual_parts)})" if qual_parts else ""
            label = f"offset{qual} {anchors[0]}"
        elif len(anchors) >= 2:
            label = f"{kind} {anchors[0]} and {anchors[1]}"
        else:
            label = f"{kind} {anchors[0]}"
        if rel.subject and rel.subject.strip() and fold(rel.subject) != fold(anchors[0]):
            label = f"{rel.subject.strip()} ({label})"
        rel_by_first_anchor.setdefault(fold(anchors[0]), []).append(label)
        for a in anchors:
            used_folded.add(fold(a))
        if rel.subject and rel.subject.strip():
            used_folded.add(fold(rel.subject))

    emitted_rels: set[str] = set()
    for p in parse.places:
        fp = fold(p.text)
        matched_rels = rel_by_first_anchor.get(fp)
        if matched_rels:
            for r_lbl in matched_rels:
                if r_lbl not in emitted_rels:
                    items.append(r_lbl)
                    emitted_rels.add(r_lbl)
        elif fp not in used_folded:
            items.append(p.text)
    for r_list in rel_by_first_anchor.values():
        for r_lbl in r_list:
            if r_lbl not in emitted_rels:
                items.append(r_lbl)
                emitted_rels.add(r_lbl)
    return " | ".join(items) if items else None


def _abstain_unanchored_garbled(geo: Georeference, parse: Parse, hints: Hints | None) -> None:
    """Abstain (omit coordinates) when a lone non-unit site has zero regional anchor
    (no resolved unit, no second corroborating place, no heading anchor, and no matching
    curator cover ADM1) and rests only on a weak match (`fuzzy`/`trim`/`extend`) of a
    doubtful (`*`/`!`) span or on an ultra-short (`<= 3` letters) fragment of a garbled
    label with other unmatched toponyms."""
    if geo.status == "abstained" or geo.point is None or not geo.point.on:
        return
    if geo.path in ("corpus_recovery", "historical_recovery"):
        return
    found = [(t, c) for t, c in geo.places if c is not None]
    unmatched = [t for t, c in geo.places if c is None]
    non_unit = [(t, c) for t, c in found if not is_unit(c) and t not in geo.heading_places]
    if len(found) != 1 or len(non_unit) != 1:
        return
    if any(
        gap_km(s, h) <= route.HEADING_SPLIT_KM for s in geo.point.on for h in geo.heading_anchors
    ):
        return
    t0, c0 = non_unit[0]
    cov_a1 = hints.cover_admin1() if hints else None
    if cov_a1 and c0.cc:
        a1 = c0.admin1
        if a1 is None:
            from georef.candidates.judge import candidate_admin

            a1 = candidate_admin(c0)[0]
        if a1 not in (None, "", "00") and (c0.cc, a1) in cov_a1:
            return
    place_by_text = {p.text: p for p in parse.places}
    pl0 = place_by_text.get(t0)
    is_doubtful = "*" in t0 or "!" in t0 or (pl0 is not None and pl0.doubtful)
    label_garbled = (
        parse.transcription_risk == "high" or "*" in parse.label or "!" in parse.label
    )
    why: str | None = None
    if is_doubtful and c0.method in route.WEAK:
        why = (
            f"abstained: uncorroborated weak match '{t0}' -> {c0.name} ({c0.method}) "
            f"on doubtful/garbled label without regional anchor"
        )
    elif unmatched and label_garbled and sum(ch.isalpha() for ch in t0) <= 3:
        why = (
            f"abstained: uncorroborated short fragment '{t0}' ({c0.name}) "
            f"on garbled label with unmatched toponyms and no regional anchor"
        )
    if why is None:
        return
    geo.status = "abstained"
    geo.lat = None
    geo.lon = None
    geo.radius_m = None
    geo.point = None
    geo.country = None
    geo.foreign = False
    geo.review_priority = None
    geo.confidence = "none"
    geo.confidence_reason = why
    geo.reasons = [why]
    geo.remarks.append(why)
    geo.pathway.append("abstain_unanchored_garbled")


#: Sentinel distinguishing omitted `focus` (read `GEOREF_FOCUS` / default IT) from `focus=None` (world).
_UNSET = object()
#: Countries whose historical herbarium elevation numbers without units may be in feet.
_IMPERIAL_ELEVATION_COUNTRIES = frozenset({"US", "GB", "LR", "MM"})


@lru_cache(maxsize=256)
def _country_candidate_for_cc(cc: str) -> Candidate | None:
    """Look up the canonical GeoNames country/territory feature for ISO-2 `cc`."""
    row = index.shared().execute(
        "select geonameid, name, lat, lon, fclass, fcode, cc, admin1, admin2, elevation "
        "from places where cc = ? and fcode in ('PCLI','PCLD','PCLF','PCLS','TERR','PCLIX') "
        "order by case fcode when 'PCLI' then 0 else 1 end, geonameid limit 1",
        [cc],
    ).fetchone()
    if not row:
        return None
    gid, name, lat, lon, fclass, fcode, rcc, a1, a2, elev = row
    c = Candidate(
        gid, name, name, "exact", 0, lat, lon, fclass, fcode, rcc, a1, a2, elev, False,
    )
    from georef.candidates import extents

    if extents.available():
        g_ext = extents.geonames_extents([gid])
        if gid in g_ext:
            c.extent_km, c.bbox, _, c.extent_source = g_ext[gid]
    return c


def _abstain_unconfirmed_foreign(
    geo: Georeference, parse: Parse, hints: Hints,
    focus: frozenset[str] | None = DEFAULT_FOCUS,
) -> None:
    """Abstain rather than emitting an uncorroborated foreign hallucination on a weak or
    damaged label.

    A foreign match (`cc not in focus`) is kept when ANY of the following holds:
      - `hints.strong()` (a foreign series heading or sure language) votes for its country;
      - an exact non-alias Country/ADM1/ADM2 unit on the label lies in its country;
      - it is corroborated within 25 km by another exact place in the same country;
      - it is a clean exact/core match on a non-damaged label (or not doubtful with 0 unmatched).

    On worldwide datasets (`focus=None`), `geo.foreign` is always False so this guard is a no-op
    (general anchoring, fuzzy-wide, and damaged-stub guards in `route.py` still apply).
    """
    if geo.status == "abstained" or geo.point is None or not geo.foreign or focus is None:
        return
    if geo.path in ("historical_recovery", "damaged_recovery"):
        return
    site_ccs = {c.cc for c in geo.point.on if c.cc and c.cc not in focus}
    if not site_ccs:
        return
    strong_ccs = set(hints.strong().keys())
    if site_ccs & strong_ccs:
        return
    found = [(t, c) for t, c in geo.places if c is not None]
    unmatched = [t for t, c in geo.places if c is None]
    # An explicit exact administrative unit or country in the foreign country confirms it
    # (excluding ambiguous 2-3 letter province codes like 'SS' or 'SA' that collide across
    # countries such as Italy and Spain).
    if any(
        c.cc in site_ccs and c.method == "exact" and not c.alias
        and (is_unit(c) or c.fcode in route.COUNTRY_CODES)
        and len(t.strip("()*. ")) > 3
        for t, c in found
    ):
        return
    # Local exact corroboration in the same foreign country confirms it.
    for site in geo.point.on:
        others = [c for _, c in found if c is not site]
        if route.corroborated(site, others, exact_only=True):
            return
    # Multiple distinct resolved places in the same foreign country (with at least one exact
    # match, e.g. a two-town span 'A to B' 50 km apart) confirm the country unless a strong
    # hint explicitly contradicts it.
    same_cc_places = [c for _, c in found if c.cc in site_ccs]
    if (len(same_cc_places) >= 2
            and any(c.method == "exact" for c in same_cc_places)
            and not strong_ccs):
        return
    place_by_text = {p.text: p for p in parse.places}
    has_damage = route._has_geographic_damage(parse)
    site_doubtful = any(
        t in place_by_text and (place_by_text[t].doubtful or "*" in t or "!" in t)
        for site in geo.point.on
        for t in [next((tx for tx, x in found if x is site), "")]
    )
    # Abstain only on genuinely unrecoverable foreign signals (never clean exact/core hits
    # or clean 1-edit single-place foreign labels, so international collections keep recall):
    #  - fuzzy-wide or destructive trim dropping a proper noun;
    #  - fuzzy/extend match combined with unmatched spans, geographic damage, or contradicted
    #    strong/collection hints;
    #  - geographic damage (* / !) with unmatched or doubtful site spans;
    #  - multi-country homonym with unmatched places.
    weak_risky = False
    prior_contradicts = bool(strong_ccs) or (
        bool(hints.collection)
        and any(cc not in site_ccs and share >= 0.85
                for cc, share in collection_prior(hints.collection).items())
    )
    # An explicit judge confirmation in a non-contradicted foreign country keeps the review
    # result unless the site itself is a wide fuzzy guess or destructive trim.
    judge_confirmed = (
        geo.judged is not None and geo.judged.asked and geo.judged.choice is not None
        and not prior_contradicts
    )
    for site in geo.point.on:
        t = next((tx for tx, x in found if x is site), "")
        if site.method == "fuzzy-wide":
            weak_risky = True
        elif site.method == "trim" and route._trim_dropped_proper(t, site):
            weak_risky = True
        elif site.method in ("fuzzy", "fuzzy-core", "extend") and not judge_confirmed and (
            bool(unmatched) or has_damage or site_doubtful or prior_contradicts
        ):
            weak_risky = True
    damaged_unmatched = has_damage and not judge_confirmed and (bool(unmatched) or site_doubtful)
    ambig_unmatched = (
        bool(unmatched) and not judge_confirmed
        and any("names places in" in r for r in geo.reasons)
    )
    if not (weak_risky or damaged_unmatched or ambig_unmatched):
        return
    bad_desc = ", ".join(f"{c.name} ({c.cc})" for c in geo.point.on)
    geo.status = "abstained"
    geo.point = None
    geo.lat = None
    geo.lon = None
    geo.radius_m = None
    geo.country = None
    geo.foreign = False
    geo.review_priority = None
    geo.confidence = "none"
    msg = f"abstained: unconfirmed foreign match {bad_desc} on weak/damaged label"
    geo.reasons = [msg]
    geo.confidence_reason = msg
    geo.remarks.append(msg)
    geo.pathway.append("abstain_unconfirmed_foreign")


#: Bibliographic/series/institution title words expected in a genuine `parse.heading` entry.
#: A heading string carrying NONE of these (e.g. a bare department/region name mistakenly
#: placed in `heading`) is promoted back into `parse.places` so it is never dropped.
_TITLE_WORD_RE = re.compile(
    r"\b(?:flora\w*|flore|plant\w*|pl\.|herb\w*|erbar\w*|exsicc\w*|iter|itinera?|"
    r"voyage|reise\w*|viaggi\w*|escursion\w*|expedition|mission|muse\w*|hort\w*|"
    r"institut\w*|istitut\w*|universit\w*|societ\w*|garden\w*|lichen\w*|musci|"
    r"fungi|algae|cryptogam\w*|collecti\w*|reliqui\w*|centuria|fascicul\w*|"
    r"specimen\w*|additament\w*|schedae|optima|bassin)\b",
    re.I,
)


def _promote_bare_headings(parse: Parse) -> Parse:
    """Promote bare geographic names that the parser misclassified into `parse.heading`
    (no bibliographic/institution title word) back into `parse.places`."""
    if not parse.heading:
        return parse
    kept_headings: list[str] = []
    extra_places = list(parse.places)
    existing = {fold(p.text) for p in parse.places} | {fold(p.query) for p in parse.places}
    promoted = False
    for h in parse.heading:
        if _TITLE_WORD_RE.search(h) or "!" in h or "*" in h:
            kept_headings.append(h)
            continue
        fh = fold(h)
        if len(fh) >= 3 and fh not in existing:
            extra_places.append(Place(h, h, "as_written", False))
            existing.add(fh)
            promoted = True
        else:
            kept_headings.append(h)
    if not promoted:
        return parse
    return replace(parse, heading=kept_headings, places=extra_places)


@dataclass
class Georeference:
    label: str
    status: str                                   # accepted | review | abstained
    lat: float | None = None
    lon: float | None = None
    radius_m: int | None = None
    country: str | None = None                    # site ISO code ('IT', 'CH', 'CH/IT', ...)
    foreign: bool = False                         # True outside Italy (GeoNames only)
    places: list[tuple[str, Candidate | None]] = field(default_factory=list)
    point: geometry.Point | None = None
    reasons: list[str] = field(default_factory=list)      # why review / abstained
    remarks: list[str] = field(default_factory=list)
    elevation: tuple[float | None, float | None] = (None, None)
    elevation_unit_missing: bool | None = None    # True when assumed metres (no written unit)
    habitat: list[str] = field(default_factory=list)
    margin: float | None = None
    judged: LocalityVerdict | None = None
    path: str = "standard"                        # standard | corpus_recovery | damaged_recovery | historical_recovery
    modernizations: dict[str, tuple[str, str]] = field(default_factory=dict)  # span -> (modern, kind)
    review_priority: str | None = None            # high | quick_confirm (when status == 'review')
    confidence: str = "none"                      # high | medium | low | very_low | none
    confidence_reason: str | None = None          # concise explanation of confidence level
    refinement_only: bool = False                 # True when only _judge_refinement ran
    discarded_conflicts: list[str] = field(default_factory=list)
    heading_places: frozenset[str] = field(default_factory=frozenset)
    heading_anchors: list[Candidate] = field(default_factory=list)
    no_label_places: bool = False
    parsed_toponyms: str | None = None
    pathway: list[str] = field(default_factory=list)  # ordered sequence of activated stages

    def to_dwc(self) -> dict:
        found = [c for _, c in self.places if c is not None]
        unmatched = [t for t, c in self.places if c is None]
        return {
            "countryCode": self.country,
            "confidence": self.confidence,
            "confidenceReason": (
                self.confidence_reason
                or ("; ".join(self.reasons) if self.reasons else None)
            ),
            "parsedToponyms": self.parsed_toponyms,
            "locality": _format_locality(self.point),
            "localityFull": _format_locality_full(self.point, self.places),
            "habitat": "; ".join(self.habitat) if self.habitat else None,
            "unmatchedToponyms": "; ".join(unmatched) if unmatched else None,
            "decimalLatitude": None if self.lat is None else round(self.lat, 5),
            "decimalLongitude": None if self.lon is None else round(self.lon, 5),
            "geodeticDatum": "WGS84" if self.lat is not None else None,
            "coordinateUncertaintyInMeters": self.radius_m,
            "minimumElevationInMeters": self.elevation[0],
            "maximumElevationInMeters": self.elevation[1],
            "elevationUnitMissing": self.elevation_unit_missing,
            "georeferenceProtocol": PROTOCOL,
            "georeferencePath": self.path,
            "georeferencePathway": " -> ".join(self.pathway) if self.pathway else None,
            "georeferenceSources": _format_sources(found),
            "georeferenceVerificationStatus": {
                "accepted": "auto-accepted", "review": "requires verification",
                "abstained": "unable to georeference"}[self.status],
            "reviewPriority": self.review_priority,
            "reviewReasons": (
                "; ".join(self.reasons) if self.status == "review" and self.reasons else None
            ),
            "georeferenceRemarks": route.format_remarks(self),
        }


@lru_cache(maxsize=1)
def geonames_release() -> str:
    try:
        manifest = json.loads(index.shared().execute("select * from manifest").fetchone()[0])
        return "dump of " + manifest["geonames_release"]["built"][:10]
    except Exception:  # noqa: BLE001 - provenance text only
        return "(release unknown)"


class Locator:
    def __init__(self, model=None, cache: Path | str | None = None, use_judge: bool = True,
                 use_historical: bool = False,
                 focus: str | Iterable[str] | None | object = _UNSET):
        self.judge = Judge(model, cache=cache) if use_judge else None
        self.use_historical = use_historical
        self.focus: frozenset[str] | None = (
            default_focus_from_env() if focus is _UNSET else parse_focus(focus)  # type: ignore[arg-type]
        )

    def _locate_standard(
        self, parse: Parse, collection: str | None = None, collector: str = "", date: str = "",
        cover: CoverHint | None = None, hints_override: Hints | None = None,
        require_regions: set[tuple[str, str]] | None = None,
        external_anchor: bool = False,
    ) -> tuple[Georeference, Parse, Hints, dict[str, list[Candidate]]]:
        """Stage 2 (Path 1): standard retrieval, joint scoring, `judge-locality-v1`, and routing."""
        geo = Georeference(parse.label, "abstained")
        el_lo, el_hi, el_missing = geometry.elevation_info(parse.elevations, assume_metric=False)
        geo.elevation = (el_lo, el_hi)
        geo.elevation_unit_missing = el_missing
        geo.habitat = list(parse.habitat)
        hints = (
            hints_override if hints_override is not None
            else Hints(heading=parse.heading, label=parse.label, collection=collection,
                       cover=cover, focus=self.focus)
        )
        if cover is not None and cover.label:
            geo.remarks.append(f"curator folder: {cover.label}")
        if not parse.ok:
            geo.reasons.append(f"parse failed: {parse.error}")
            geo.pathway.append("parse_failed")
            return geo, parse, hints, {}
        merged_parse = _merge_adjacent_compounds(parse)
        if merged_parse is not parse:
            parse = merged_parse
            geo.pathway.append("merge_compounds")
        promoted_parse = _promote_bare_headings(parse)
        if promoted_parse is not parse:
            parse = promoted_parse
            hints = Hints(parse.heading, parse.label, collection, cover=cover, focus=self.focus)
            geo.pathway.append("promote_bare_heading")
        geo.parsed_toponyms = _format_parsed_toponyms(parse)
        geo.no_label_places = not parse.places
        heading_texts: set[str] = set()
        if parse.heading:
            existing = {fold(p.text) for p in parse.places} | {fold(p.query) for p in parse.places}
            extra_places = list(parse.places)
            for hp in heading_places(tuple(parse.heading)):
                fhp = fold(hp)
                if not any(fhp == e or fhp in e or e in fhp for e in existing if len(e) >= 4):
                    extra_places.append(Place(hp, hp, "as_written", False))
                    heading_texts.add(hp)
            if heading_texts:
                parse = replace(parse, places=extra_places)
                geo.pathway.append("heading_places")
        geo.heading_places = frozenset(heading_texts)
        if not parse.places:
            geo.reasons.append("no place on the label")
            geo.pathway.append("no_places")
            return geo, parse, hints, {}
        places = [(p.query, p.text) for p in parse.places]
        ranked = retrieve(places, hints=hints)
        geo.pathway.append("retrieve")
        cands = [ranked.get(p.query, []) for p in parse.places]
        # Synthetic series-heading places ('Monti Sibillini') must stay pinned to exact
        # coarse geographic features — never a distant `core` namesake ('Val Sibillini' in
        # Vicenza) that could pull ambiguous sites 370 km north.
        for idx, p in enumerate(parse.places):
            if p.text in heading_texts:
                exact_h = [c for c in cands[idx]
                           if c.method == "exact"
                           and (c.fcode in SERIES_FCODES or c.fcode in route.COUNTRY_CODES)]
                if exact_h:
                    cands[idx] = exact_h
        cands_by_text = {p.text: cs for p, cs in zip(parse.places, cands, strict=True)}
        geo.heading_anchors = [
            cands_by_text[hp][0] for hp in heading_texts if cands_by_text.get(hp)
        ]
        if require_regions:
            req_ccs = {cc for cc, _ in require_regions}

            def _cand_in_req(c: Candidate) -> bool:
                if c.cc not in req_ccs:
                    return False
                a1 = c.admin1
                if a1 is None:
                    from georef.candidates.judge import candidate_admin

                    a1 = candidate_admin(c)[0]
                return a1 is not None and (c.cc, a1) in require_regions

            if not any(_cand_in_req(c) for cs in cands for c in cs):
                return geo, parse, hints, cands_by_text
        lo, hi = geo.elevation
        mid = geometry.scoring_elevation(lo, hi)
        spans = _span_pairs(parse)
        cov_a1 = hints.cover_admin1() if hints else None
        reg_a1 = cov_a1 or require_regions or None
        ch = choose(cands, mid, span_pairs=spans, cover_admin1=reg_a1)
        geo.pathway.append("choose")
        options = self._rank_localities(parse, ch, cands_by_text, geo.heading_places)
        # When a non-institutional botanical series heading names a single unambiguous country
        # (e.g. 'Flora of South Africa', 'Flora of Rhodesia', 'Flora Argentina', 'Flora of
        # Tanzania'), and the label places themselves do NOT explicitly name an exact country
        # or ADM1 in a different country (preserving border regions like Corsica on 'Flora
        # Italica'), re-search inside that country if global retrieval missed it or jumped
        # abroad on an unanchored homonym (e.g. 'Mountain Hut' -> NZ, 'George' -> VC).
        series_ccs = series_heading_countries(tuple(parse.heading)) if parse.heading else frozenset()
        series_hc = next(iter(series_ccs)) if len(series_ccs) == 1 else None
        has_other_explicit_unit = bool(series_hc) and any(
            c.cc and c.cc != series_hc and c.method == "exact" and not c.alias
            and (c.fcode in route.COUNTRY_CODES or c.fcode in ("ADM1", "ADM1H"))
            for t, cs in cands_by_text.items() if t not in heading_texts
            for c in cs
        )
        if series_hc and not has_other_explicit_unit and not require_regions:
            top_cc = options[0].country if options else None
            top_in_hc = top_cc == series_hc or (top_cc is not None and series_hc in top_cc.split("/"))
            if options and not top_in_hc:
                r_hc = retrieve(places, hints=hints, country=series_hc)
                cs_hc = [[c for c in r_hc.get(p.query, []) if c.cc == series_hc]
                         for p in parse.places]
                if any(cs_hc):
                    by_t_hc = {p.text: cs for p, cs in zip(parse.places, cs_hc, strict=True)}
                    ch_hc = choose(cs_hc, mid, span_pairs=spans, cover_admin1=reg_a1)
                    opts_hc = self._rank_localities(parse, ch_hc, by_t_hc, geo.heading_places)
                    if opts_hc:
                        ch = ch_hc
                        options = opts_hc
                        cands_by_text = by_t_hc
                        geo.pathway.append(f"series_country_search({series_hc})")
                if not options or (options[0].country != series_hc
                                   and series_hc not in (options[0].country or "").split("/")):
                    # Nothing matched inside the unambiguous series country: refuse a bogus
                    # cross-continent homonym (e.g. 'Mountain Hut' -> NZ on 'Flora of Rhodesia')
                    # and abstain honestly rather than emitting a wrong country.
                    options = []
                    geo.pathway.append(f"series_country_mismatch_abstain({series_hc})")
        if require_regions and not any(
            opt.payload[1] is not None and opt.payload[1].on
            and any(_cand_in_req(s) for s in opt.payload[1].on)
            for opt in options
        ):
            return geo, parse, hints, cands_by_text
        best: Combination | None = None
        point: geometry.Point | None = None
        if options:
            best, point = options[0].payload
            if len(options) >= 2:
                runner_combo, _ = options[1].payload
                geo.margin = best.score - runner_combo.score

        fixed: dict[int, Candidate | None] = {}
        close_call = geo.margin is not None and geo.margin < CLOSE_MARGIN
        spatial_split = bool(options) and _has_spatial_split(
            point, options[0].places, geo.heading_places)
        vague_unanchored = _is_unanchored_vague(parse, options, geo.heading_places, hints)
        # If the top option leaves an exact named ADM1/ADM2/PPLC anchor unmatched while
        # another shortlisted option resolves it (e.g. a tiny micro-territory matching one
        # span while dropping an explicit capital/province), consult the judge.
        dropped_anchor = False
        if len(options) >= 2:
            top_map = dict(options[0].places)
            for t, c in options[0].places:
                if c is not None or t in geo.heading_places:
                    continue
                if any(
                    (x := dict(o.places).get(t)) is not None
                    and x.method == "exact" and (is_unit(x) or x.fcode == "PPLC")
                    and top_map.get(t) is None
                    for o in options[1:]
                ):
                    dropped_anchor = True
                    break
        if vague_unanchored and self.judge is None:
            best, point = None, None
            geo.remarks.append(
                "abstained: single unanchored place matches 3+ distant regions with no anchor"
            )
            geo.pathway.append("vague_unanchored:abstained")
        elif ((close_call or spatial_split or vague_unanchored or dropped_anchor)
              and len(options) >= 2 and self.judge is not None):
            best, point, cands_by_text = self._judge_localities(
                parse, options, places, hints, mid, spans, cands_by_text, geo,
                collection, collector, date)
            if (vague_unanchored and best is not None and geo.judged is not None
                    and geo.judged.confidence == "low"):
                best, point = None, None
                geo.remarks.append(
                    "abstained: judge had only low confidence on an unanchored multi-region tie"
                )
                geo.pathway.append("vague_unanchored:low_conf_abstained")
        elif (best is not None and point is not None and point.alt_point is not None
              and self.judge is not None):
            best, point, cands_by_text = self._judge_refinement(
                parse, best, point, cands_by_text, geo, collection, collector, date,
                cover_label=hints.cover.label if hints.cover else "",
                empirical_label=hints.empirical_label if hints else "")
        # Never let `_drop_lone_spellings` silently overrule an explicit LLM judge selection,
        # and always sync `active_cands` from `cands_by_text` (never stale pre-judge `cands`).
        judge_chose = (
            geo.judged is not None and geo.judged.asked and geo.judged.choice is not None
        )
        if best is not None and not judge_chose:
            active_cands = [cands_by_text.get(p.text, []) for p in parse.places]
            best, point, cands_by_text = self._drop_lone_spellings(
                parse, best, point, active_cands, cands_by_text, places, hints, mid, spans,
                fixed, geo, collection, collector, date)
        if best is not None and point is not None:
            best, point = self._resolve_spatial_split_fallback(
                parse, best, point, cands_by_text, geo)
        if best is None or point is None or all(c is None for c in best.chosen):
            geo.places = [(p.text, None) for p in parse.places if p.text not in geo.heading_places]
            geo.reasons.append("no place of the label was found in gazetteers")
            geo.pathway.append("route:abstained")
            return geo, parse, hints, cands_by_text
        discarded_set = set(point.discarded_spans)
        geo.places = [
            (p.text, None if p.text in discarded_set else c)
            for p, c in zip(parse.places, best.chosen, strict=True)
            if (c is not None and p.text not in discarded_set) or p.text not in geo.heading_places
        ]
        for step in point.steps:
            geo.pathway.append(f"geometry:{step}")
        geo.point = point
        geo.lat, geo.lon = point.lat, point.lon
        geo.radius_m = int(round(point.radius_km * 1000, -1))
        route.decide(
            geo, parse, ch, best, cands_by_text, cover_admin1=cov_a1,
            external_anchor=external_anchor,
            focus=self.focus,
        )
        geo.pathway.append(f"route:{geo.status}")
        # On Italian labels (or explicit non-imperial focus labels) where the elevation had no
        # written unit ('Alt. 800', '1300-1500'), treat as metres and flag `elevationUnitMissing`.
        # On worldwide focus, only assume metres for IT so US/UK feet labels are never misread.
        metric_ok = (
            geo.country == "IT"
            or (
                self.focus is not None
                and not geo.foreign
                and not (self.focus & _IMPERIAL_ELEVATION_COUNTRIES)
            )
        )
        if geo.elevation == (None, None) and metric_ok and parse.elevations:
            el_lo, el_hi, el_missing = geometry.elevation_info(
                parse.elevations, assume_metric=True)
            geo.elevation = (el_lo, el_hi)
            geo.elevation_unit_missing = el_missing
        return geo, parse, hints, cands_by_text

    def _apply_damaged(
        self, geo: Georeference, parse: Parse, hints: Hints,
        collection: str | None, collector: str, date: str,
        cands_by_text: dict[str, list[Candidate]],
    ) -> None:
        """Stage 4: damaged-text recovery (`damaged-v1`) + unconfirmed-foreign guard."""
        if not parse.ok:
            return
        if damaged.should_recover(parse, geo):
            damaged.recover(parse, geo, self.judge, hints, collection, collector, date,
                            cands_by_text)
        _abstain_unconfirmed_foreign(geo, parse, hints, focus=self.focus)
        _abstain_unanchored_garbled(geo, parse, hints)

    def _apply_historical(
        self, geo: Georeference, parse: Parse, hints: Hints,
        collection: str | None, collector: str, date: str,
        cands_by_text: dict[str, list[Candidate]],
    ) -> None:
        """Stage 5 (opt-in): Latin & historical toponym modernization (`historical-v1`)."""
        if not self.use_historical or not parse.ok:
            return
        if historical.should_recover(parse, geo, hints, date):
            ok = historical.recover(parse, geo, self.judge, hints, collection, collector, date,
                                    cands_by_text)
            geo.pathway.append(
                "historical_recovery:recovered" if ok else "historical_recovery:declined"
            )

    def locate(self, parse: Parse, collection: str | None = None, collector: str = "",
               date: str = "", cover: CoverHint | None = None) -> Georeference:
        geo, parse, hints, cands_by_text = self._locate_standard(
            parse, collection=collection, collector=collector, date=date, cover=cover)
        self._apply_damaged(geo, parse, hints, collection, collector, date, cands_by_text)
        if self.use_historical:
            self._apply_historical(geo, parse, hints, collection, collector, date, cands_by_text)
        return geo

    def locate_batch(
        self,
        items: list[tuple],
        workers: int = 2,
        use_corpus: bool = True,
        corpus_index: corpus.CorpusIndex | None = None,
    ) -> list[Georeference]:
        """Run a batch in prompt-grouped stages with `workers` threads so local LLM servers
        keep their prompt KV-cache hot across every stage:

          Stage 2: standard + `judge-locality-v1`
          Stage 3: corpus self-consistency & empirical regional prior (`corpus_recovery`)
          Stage 4: `damaged-v1` + unconfirmed-foreign guard
          Stage 5: `historical-v1` (ONLY when `self.use_historical=True`)

        Each item is `(parse, collection, collector, date)` or
        `(parse, collection, collector, date, cover)`.
        """
        from concurrent.futures import ThreadPoolExecutor

        n = len(items)
        if n == 0:
            return []
        states: list[tuple[Georeference, Parse, Hints, dict[str, list[Candidate]]] | None] = (
            [None] * n
        )

        def _unpack(it: tuple):
            if len(it) == 5:
                return it
            p, coll, collector, date = it
            return p, coll, collector, date, None

        def _s2(idx: int):
            p, coll, collector, date, cov = _unpack(items[idx])
            return idx, self._locate_standard(
                p, collection=coll, collector=collector, date=date, cover=cov)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for idx, st in ex.map(_s2, range(n)):
                states[idx] = st

        # Stage 3: Dataset self-consistency (high-confidence lexicon + empirical regional prior).
        if use_corpus:
            cidx = corpus_index
            if cidx is None:
                collectors = [_unpack(it)[2] for it in items]
                dates = [_unpack(it)[3] for it in items]
                cidx = corpus.CorpusIndex.from_states(
                    states, collectors=collectors, dates=dates,
                )
            corp_idxs = [
                i for i, st in enumerate(states)
                if st is not None and corpus.should_rerun(
                    st[1], st[0], corpus=cidx, hints=st[2],
                    collector=_unpack(items[i])[2], date=_unpack(items[i])[3],
                )
            ]
            if corp_idxs and (
                cidx.entries or cidx.active_prior() is not None or cidx.collector_date_regions
            ):
                def _s3(idx: int):
                    geo, p, hints, cands = states[idx]
                    _, coll, collector, date, _ = _unpack(items[idx])
                    corpus.recover(self, p, geo, hints, cands, cidx,
                                   collection=coll, collector=collector, date=date)

                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(_s3, corp_idxs))

        # Stage 4: Damaged-text recovery (last resort for * / ! garbles still unresolved).
        dmg_idxs = [
            i for i, st in enumerate(states)
            if st is not None and st[1].ok and damaged.should_recover(st[1], st[0])
        ]
        if dmg_idxs:
            def _s4(idx: int):
                geo, p, hints, cands = states[idx]
                _, coll, collector, date, _ = _unpack(items[idx])
                damaged.recover(p, geo, self.judge, hints, coll, collector, date, cands)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_s4, dmg_idxs))

        for st in states:
            if st is not None and st[1].ok:
                _abstain_unconfirmed_foreign(st[0], st[1], st[2], focus=self.focus)

        # Stage 5: Latin / historical modernization (opt-in only via `use_historical=True`).
        if self.use_historical:
            hist_idxs = [
                i for i, st in enumerate(states)
                if st is not None and st[1].ok
                and historical.should_recover(st[1], st[0], st[2], items[i][3])
            ]
            if hist_idxs:
                def _s5(idx: int):
                    geo, p, hints, cands = states[idx]
                    _, coll, collector, date, _ = _unpack(items[idx])
                    ok = historical.recover(p, geo, self.judge, hints, coll, collector, date,
                                            cands)
                    geo.pathway.append(
                        "historical_recovery:recovered" if ok else "historical_recovery:declined"
                    )

                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(_s5, hist_idxs))

        return [st[0] for st in states]

    def _rank_localities(self, parse: Parse, ch: Choice,
                         cands_by_text: dict[str, list[Candidate]],
                         heading_texts: frozenset[str] = frozenset()) -> list[LocalityOption]:
        """Deduplicate top combinations by their actual final `geometry.locate()` point."""
        combos = ch.top_combos or ch.ranked
        all_opts: list[LocalityOption] = []
        for combo in combos:
            if all(c is None for c in combo.chosen):
                continue
            chosen_pairs = [(p.text, c) for p, c in zip(parse.places, combo.chosen, strict=True)]
            unmatched = [t for t, c in chosen_pairs if c is None and t not in heading_texts]
            pt = geometry.locate(dict(chosen_pairs), parse.relations, unmatched,
                                 cands=cands_by_text, label=parse.label)
            if pt is None:
                continue
            if pt.replacements:
                chosen_pairs = [(t, pt.replacements.get(t, c)) for t, c in chosen_pairs]
                combo = Combination([c for _, c in chosen_pairs], combo.score, list(combo.parts))
            split = _has_spatial_split(pt, chosen_pairs, heading_texts)
            # Never let a spatially-split option block a clean non-split fallback at the same
            # town (e.g. 'San Teodoro' alone when 'M.te Pedrosu' matched 80 km away). Also
            # collapse twin/same-named options ('Arborea' vs 'Arborea', 'Oristano' vs
            # 'Provincia di Oristano', 'Flumendosa' vs 'Fiume Flumendosa') so they do not
            # create false close calls.
            if any(_has_spatial_split(o.payload[1], o.places, heading_texts) == split
                   and (km_between(pt.lat, pt.lon, o.lat, o.lon) <= ELSEWHERE_KM
                        or _same_named_option(pt, o.payload[1]))
                   for o in all_opts):
                continue
            all_opts.append(LocalityOption(
                summary=_format_locality(pt) or "?",
                places=chosen_pairs,
                country=route.site_country(pt),
                lat=pt.lat, lon=pt.lon, radius_km=pt.radius_km,
                payload=(combo, pt),
            ))
        out = all_opts[:MAX_LOCALITIES]
        # When the top option has a spatial contradiction (e.g. a peak 48 km away from a
        # named mountain range), make sure the best spatially coherent options from
        # `all_opts` aren't crowded out of the judge shortlist.
        if out and _has_spatial_split(out[0].payload[1], out[0].places, heading_texts):
            coherent = [o for o in all_opts[MAX_LOCALITIES:]
                        if not _has_spatial_split(o.payload[1], o.places, heading_texts)][:2]
            if coherent:
                out = out[:MAX_LOCALITIES - len(coherent)] + coherent
        # When `out[0]` leaves an exact named ADM1/ADM2/PPLC anchor unmatched (e.g. wrong-
        # province fine homonyms crowding out the named province), keep the highest-scoring
        # coherent option that resolves that anchor so the judge can select it over null.
        if out:
            dropped_exact_units = [
                t for t, c in out[0].places
                if c is None and t not in heading_texts
                and any(x.method == "exact" and (is_unit(x) or x.fcode == "PPLC")
                        for x in cands_by_text.get(t, ()))
            ]
            if dropped_exact_units:
                already = {id(o) for o in out}
                for u_text in dropped_exact_units:
                    if any(dict(o.places).get(u_text) is not None for o in out):
                        continue
                    anchor_opt = next(
                        (o for o in all_opts
                         if id(o) not in already
                         and dict(o.places).get(u_text) is not None
                         and not _has_spatial_split(o.payload[1], o.places, heading_texts)),
                        None,
                    )
                    if anchor_opt is not None:
                        if len(out) >= MAX_LOCALITIES:
                            out = out[:MAX_LOCALITIES - 1] + [anchor_opt]
                        else:
                            out.append(anchor_opt)
                        already.add(id(anchor_opt))
        return out

    def _judge_localities(self, parse, options, places, hints, mid, spans, cands_by_text, geo,
                          collection, collector, date):
        research_cands: dict[str, dict[str, list[Candidate]]] = {}

        def research(cc: str) -> list[LocalityOption]:
            r2 = retrieve(places, hints=hints, country=cc)
            cs2 = [[c for c in r2.get(p.query, []) if c.cc == cc] for p in parse.places]
            by_t2 = {p.text: cs for p, cs in zip(parse.places, cs2, strict=True)}
            research_cands[cc] = by_t2
            cov_a1 = hints.cover_admin1() if hints else None
            return self._rank_localities(
                parse, choose(cs2, mid, span_pairs=spans, cover_admin1=cov_a1),
                by_t2, geo.heading_places)

        verdict = self.judge.ask_locality(
            parse.label, options, collector=collector, date=date,
            collection=collection, research=research,
            cover_label=hints.cover.label if hints and hints.cover else "",
            empirical_label=hints.empirical_label if hints else "",
            focus=self.focus)
        geo.judged = verdict
        if verdict.choice is None:
            # When the judge declines only because a minor micro-toponym is missing, keep a
            # clean spatially-coherent option whose site is an exact settlement/landform inside
            # an exact region on the label (always routed to review), rather than abstaining.
            for opt in options:
                c_opt, pt_opt = opt.payload
                if (_has_spatial_split(pt_opt, opt.places)
                        or not pt_opt.on or is_unit(pt_opt.on[0])):
                    continue
                site = pt_opt.on[0]
                has_exact_region = any(
                    o is not None and is_unit(o) and o.method == "exact"
                    and o.cc == site.cc and (o.admin1 is None or o.admin1 == site.admin1)
                    for _, o in opt.places
                )
                if site.method == "exact" and not site.alias and has_exact_region:
                    geo.remarks.append(
                        f"judge chose none ({verdict.reason}); kept exact local fallback "
                        f"'{site.name}'")
                    geo.pathway.append("judge_locality:declined_kept_fallback")
                    return c_opt, pt_opt, cands_by_text
            # Similarly, if the label explicitly names an exact ADM1 province confirmed by an
            # exact country on the label (e.g. 'Shen-Si' + 'Cina') and the judge declined only
            # because the fine micro-toponym was missing from that province, fall back to the
            # enclosing ADM1 province (always routed to review/low) rather than abstaining.
            for opt in options:
                c_opt, pt_opt = opt.payload
                if (_has_spatial_split(pt_opt, opt.places, geo.heading_places)
                        or not pt_opt.on):
                    continue
                site = pt_opt.on[0]
                if site.method != "exact" or site.fcode not in ("ADM1", "ADM1H"):
                    continue
                has_exact_cc = any(
                    o is not None and o is not site and o.method == "exact"
                    and o.fcode in route.COUNTRY_CODES and o.cc == site.cc
                    for _, o in opt.places
                )
                if has_exact_cc:
                    geo.remarks.append(
                        f"judge chose none ({verdict.reason}); kept exact province fallback "
                        f"'{site.name}'")
                    geo.pathway.append("judge_locality:declined_kept_province")
                    return c_opt, pt_opt, cands_by_text
            geo.remarks.append(f"judge chose none: {verdict.reason}")
            geo.pathway.append("judge_locality:declined")
            return None, None, cands_by_text
        combo, pt = verdict.choice.payload
        active_cands = research_cands.get(verdict.looked_in or "", cands_by_text)
        geo.remarks.append(
            f"judge chose '{verdict.choice.summary}' ({verdict.choice.country})"
            + (f" after searching {verdict.looked_in}" if verdict.looked_in else "")
            + f": {verdict.reason}"
        )
        geo.pathway.append(
            f"judge_locality:look_in({verdict.looked_in})" if verdict.looked_in
            else "judge_locality"
        )
        return combo, pt, active_cands

    def _judge_refinement(self, parse, best, point, cands_by_text, geo,
                          collection, collector, date, cover_label: str = "",
                          empirical_label: str = ""):
        """Ask the judge between a finer weak site inside an exact town and the town itself."""
        alt = point.alt_point
        assert alt is not None
        chosen_pairs = [(p.text, c) for p, c in zip(parse.places, best.chosen, strict=True)]
        alt_pairs = [(t, alt.replacements.get(t, c)) for t, c in chosen_pairs]
        alt_combo = Combination([c for _, c in alt_pairs], best.score, list(best.parts))
        pair_opts = [
            LocalityOption(
                summary=_format_locality(alt) or "?",
                places=alt_pairs, country=route.site_country(alt),
                lat=alt.lat, lon=alt.lon, radius_km=alt.radius_km,
                payload=(alt_combo, alt),
            ),
            LocalityOption(
                summary=_format_locality(point) or "?",
                places=chosen_pairs, country=route.site_country(point),
                lat=point.lat, lon=point.lon, radius_km=point.radius_km,
                payload=(best, point),
            ),
        ]
        verdict = self.judge.ask_locality(
            parse.label, pair_opts, collector=collector, date=date, collection=collection,
            cover_label=cover_label, empirical_label=empirical_label, focus=self.focus)
        geo.judged = verdict
        geo.refinement_only = True
        if verdict.choice is None:
            geo.remarks.append(f"judge declined finer site; kept town ({verdict.reason})")
            geo.pathway.append("judge_refinement:declined")
            return best, point, cands_by_text
        combo, pt = verdict.choice.payload
        geo.remarks.append(
            f"judge chose '{verdict.choice.summary}' ({verdict.choice.country}): {verdict.reason}")
        geo.pathway.append("judge_refinement")
        return combo, pt, cands_by_text

    def _drop_lone_spellings(self, parse, best, point, cands, cands_by_text, places, hints, mid,
                             spans, fixed, geo, collection, collector, date):
        """A spelling nothing corroborates never carries the point unchecked. While the
        label has other places it is set aside and the label rests on the rest; when it is
        all the label has, the full-locality judge is asked once."""
        work_cands = [list(cs) for cs in cands]
        work_by_text = dict(cands_by_text)
        for _ in range(2 * len(parse.places)):
            if best is None or point is None:
                return best, point, work_by_text
            found = [(i, c) for i, c in enumerate(best.chosen) if c is not None]
            if not found:
                return best, point, work_by_text
            site = point.on[0]
            i = next((j for j, c in found if c is site), None)
            if i is None:
                return best, point, work_by_text
            others = [c for j, c in found if j != i]
            p_i = parse.places[i]
            if (not route.weak(site, p_i.reading, p_i.text, p_i.query)
                    or route.corroborated(site, others)):
                return best, point, work_by_text
            # Two independent 1-edit spelling variants (`method == "fuzzy"`, `edits == 1`) lying
            # within QUICK_CONFIRM_KM (15 km) of each other inside a chosen exact ADM1 region
            # mutually corroborate each other (e.g. 'Monte Bruttu' + 'Arcu Correboi' inside
            # 'Sardegna') and remain routed to `review`. Never applies to `extend`, `fuzzy-wide`,
            # or multi-edit guesses (so distant/noisy matches like 'Sos Eremos' or 'Bruncu Antoi
            # Dorgali' are still dropped cleanly).
            has_exact_region = any(
                is_unit(o) and o.method == "exact" and not o.alias and contains(o, site) is True
                for o in others
            )
            if (has_exact_region
                    and site.method == "fuzzy" and site.edits == 1
                    and any(
                        not is_unit(o) and o.method == "fuzzy" and o.edits == 1
                        and geometry.size_km(o) <= 50.0
                        and gap_km(site, o) <= route.QUICK_CONFIRM_KM
                        for o in others
                    )):
                geo.pathway.append("drop_lone_spelling:kept_mutual")
                return best, point, work_by_text
            text = p_i.text
            # Keep a clean head-word-only `trim` (e.g. "Monti d'Oliena" -> Oliena) or a
            # low-cost 1-edit double-letter/OCR `fuzzy` match on a long name (e.g. "Nughedu
            # di S. Niccolò" -> "Nughedu San Nicolò") onto an unambiguous municipality inside
            # the label's exact ADM1 region rather than dropping it and collapsing to the
            # region/island centroid (still routed to review by route.decide).
            clean_muni = (
                site.fcode in FALLBACK_ANCHOR_CODES
                and site.context <= 1
                and others and all(
                    is_unit(o) or o.fcode == "ISL" or o.method in geometry.WEAK
                    for o in others
                )
                and geometry.regional_homonyms(site, work_by_text.get(text, [])) == 1
                and (
                    (site.method == "trim" and not route._trim_dropped_proper(text, site))
                    or (site.method == "fuzzy" and site.edits == 1
                        and site.ocr_cost <= 0.5 and len(site.name) >= 10)
                )
            )
            if clean_muni:
                geo.pathway.append("drop_lone_spelling:kept_clean_muni")
                return best, point, work_by_text
            if others:
                geo.remarks.append(f"set aside {site.name} for '{text}': a spelling nothing "
                                   "on the label confirms")
                geo.pathway.append("drop_lone_spelling:set_aside")
                # Lock already-chosen exact enclosing units (ADM1/ADM2/PCLI) and restrict
                # remaining candidates to ones compatible with them, so dropping a weak
                # spelling can ONLY fall back onto reliable in-region anchors (e.g. 'Dorgali'
                # under 'Bruncu Antoi Dorgali', or 'Sardegna') — never unlock an out-of-region
                # homonym ('Monte Brutto' in Piemonte) that erases the declared region.
                locked_units: list[Candidate] = []
                for j, c in found:
                    if j != i and is_unit(c) and c.method == "exact" and not c.alias:
                        fixed[j] = c
                        locked_units.append(c)
                remaining = [
                    c for c in work_cands[i]
                    if c.geonameid != site.geonameid
                    and all(contains(u, c) is not False for u in locked_units)
                ]
                work_cands[i] = remaining
                work_by_text[text] = remaining
                if not remaining:
                    fixed[i] = None
                cov_a1 = hints.cover_admin1() if hints else None
                ch2 = choose(
                    work_cands, mid, fixed=dict(fixed), span_pairs=spans, cover_admin1=cov_a1,
                )
                opts2 = self._rank_localities(parse, ch2, work_by_text, geo.heading_places)
                if not opts2:
                    return None, None, work_by_text
                best, point = opts2[0].payload
            elif self.judge is not None and geo.judged is None:
                geo.pathway.append("drop_lone_spelling:judge")
                cov_a1 = hints.cover_admin1() if hints else None
                ch2 = choose(
                    work_cands, mid, fixed=dict(fixed), span_pairs=spans, cover_admin1=cov_a1,
                )
                opts2 = self._rank_localities(parse, ch2, work_by_text, geo.heading_places)
                return self._judge_localities(
                    parse, opts2, places, hints, mid, spans, work_by_text, geo,
                    collection, collector, date)
            else:
                return best, point, work_by_text
        return best, point, work_by_text

    def _resolve_spatial_split_fallback(
        self, parse: Parse, best: Combination, point: geometry.Point,
        cands_by_text: dict[str, list[Candidate]], geo: Georeference,
    ) -> tuple[Combination, geometry.Point]:
        """When a single-site point still lies > 25 km outside an unambiguous exact non-capital
        municipality on the same label (e.g. 'Pranu' 116 km from 'Aggius', 'San Pietro' 43 km
        from 'Baunei'), drop the distant outlier and stand on the municipality (still routed to
        review as `high`) rather than emitting the outlier's wrong coordinates."""
        if (not point.on or len(point.on) != 1
                or point.how in ("between", "from_to", "along")):
            return best, point
        site = point.on[0]
        if is_unit(site):
            return best, point
        chosen_pairs = [(p.text, c) for p, c in zip(parse.places, best.chosen, strict=True)]

        def _split_limit(anc: Candidate) -> float:
            # For an Italy municipality with a real polygon bbox, gap_km is measured from the
            # municipal border itself, so > 12 km outside the border is already a clear outlier.
            return 12.0 if (anc.cc == "IT" and anc.bbox is not None) else route.CORROBORATE_KM

        chosen_exact_units = [
            c for _, c in chosen_pairs
            if c is not None and is_unit(c) and c.method == "exact" and not c.alias
        ]
        site_corroborated = any(
            c is not None and c is not site and not is_unit(c)
            and c.method in ("exact", "core")
            and gap_km(site, c) <= route.CORROBORATE_KM
            for _, c in chosen_pairs
        ) or any(
            h is not site and gap_km(site, h) <= route.HEADING_SPLIT_KM
            for h in geo.heading_anchors
        )
        muni_restore_codes = frozenset({"PPLA2", "PPLA3", "PPLA4", "ADM3"})
        anchors: list[tuple[int, str, Candidate, bool]] = []
        for idx, (t, c) in enumerate(chosen_pairs):
            if (c is not None and c is not site
                    and c.fcode in FALLBACK_ANCHOR_CODES
                    and c.method == "exact" and not c.alias
                    and gap_km(site, c) > _split_limit(c)
                    and geometry.regional_homonyms(c, cands_by_text.get(t, [])) == 1):
                anchors.append((idx, t, c, False))
            elif (c is None and not site_corroborated
                    and site.fcode not in FALLBACK_ANCHOR_CODES):
                # If `choose()` dropped an unambiguous exact municipality (e.g. 'Orgosolo') to
                # None in order to keep a distant uncorroborated micro-toponym, restore the
                # municipality (never a tiny hamlet `PPL` and never contradicting a series
                # heading) and discard the distant outlier.
                pool = cands_by_text.get(t, [])
                nat_unique = bool(site.cc) and len(
                    route._distinct_country_exact(pool, site.cc)
                ) == 1
                muni = next(
                    (x for x in pool
                     if x.fcode in muni_restore_codes and x.method == "exact"
                     and not x.alias and x.context <= 2
                     and (not site.cc or x.cc == site.cc)
                     and all(contains(u, x) is not False for u in chosen_exact_units)
                     and all(gap_km(x, h) <= route.HEADING_SPLIT_KM
                             for h in geo.heading_anchors)
                     and (nat_unique or (x.context <= 1
                                         and (not site.admin1 or not x.admin1
                                              or x.admin1 == site.admin1)))
                     and gap_km(site, x) > _split_limit(x)
                     and geometry.regional_homonyms(x, pool) == 1),
                    None,
                )
                if muni is not None:
                    anchors.append((idx, t, muni, True))
        if not anchors:
            # Never overwrite an explicit LLM judge selection with a series-heading fallback
            # (`route.decide` still flags the heading distance under review/high).
            judge_chose = (
                geo.judged is not None and geo.judged.asked and geo.judged.choice is not None
            )
            if judge_chose:
                return best, point
            # Also guard against a series-heading anchor ('Monti Sibillini') being silently
            # dropped so an uncorroborated or multi-homonym pair 120–400 km away overrides it.
            # Distant sites only override a series heading when locally corroborated AND at
            # least one of them is nationally unambiguous in its country (genuine reused slip).
            for h_anc in geo.heading_anchors:
                if h_anc is site or gap_km(site, h_anc) <= route.HEADING_SPLIT_KM:
                    continue
                local_peers = [
                    (t, c) for t, c in chosen_pairs
                    if c is not None and c is not h_anc
                    and not is_unit(c) and c.method in ("exact", "core")
                    and gap_km(site, c) <= route.CORROBORATE_KM
                ]
                has_peer = any(c is not site for _, c in local_peers)
                has_unambiguous_peer = has_peer and any(
                    bool(c.cc) and len(
                        route._distinct_country_exact(cands_by_text.get(t, []), c.cc)
                    ) == 1
                    for t, c in local_peers
                )
                if has_unambiguous_peer:
                    continue
                h_idx = next((idx for idx, (t, _) in enumerate(chosen_pairs)
                              if t in geo.heading_places and cands_by_text.get(t)
                              and cands_by_text[t][0] is h_anc), None)
                if h_idx is None:
                    continue
                new_chosen_h: list[Candidate | None] = []
                discarded_h: list[tuple[str, Candidate, float]] = []
                for idx, (t, c) in enumerate(chosen_pairs):
                    if idx == h_idx:
                        new_chosen_h.append(h_anc)
                    elif (c is not None and not is_unit(c) and c is not h_anc
                            and gap_km(c, h_anc) > route.HEADING_SPLIT_KM):
                        d = km_between(c.lat, c.lon, h_anc.lat, h_anc.lon)
                        discarded_h.append((t, c, d))
                        new_chosen_h.append(None)
                    else:
                        new_chosen_h.append(c)
                if not discarded_h:
                    continue
                new_pairs_h = [(p.text, c) for p, c in zip(parse.places, new_chosen_h, strict=True)]
                unmatched_h = [t for t, c in new_pairs_h
                               if c is None and t not in geo.heading_places]
                new_pt_h = geometry.locate(dict(new_pairs_h), parse.relations, unmatched_h,
                                           cands=cands_by_text, label=parse.label)
                if new_pt_h is not None:
                    for t, c, d in discarded_h:
                        geo.discarded_conflicts.append(
                            f"discarded candidate '{c.name}' for '{t}' lying {d:.0f} km from "
                            f"series heading {h_anc.name}")
                    geo.pathway.append("spatial_split_fallback:heading")
                    return Combination(new_chosen_h, best.score, list(best.parts)), new_pt_h
            return best, point
        # Compare spatial-cluster support before replacing `site` with a distant municipality:
        # if `site` is ALREADY part of a corroborated cluster (>= 2 exact/core non-unit places,
        # or backed by an exact municipality nearby) while the distant `anchor` is a lone
        # uncorroborated municipality (e.g. misparsed habitat noun 'Pianoro' 445 km away from
        # 'Siniscola' + 'Capo Comino' + 'Isola Ruia'), discard the lone distant outlier instead
        # of throwing away the corroborated cluster.
        def _cluster_support(ref: Candidate) -> tuple[int, bool]:
            peers = [
                c for t, c in chosen_pairs
                if c is not None and not is_unit(c) and t not in geo.heading_places
                and (c is ref or gap_km(ref, c) <= route.CORROBORATE_KM)
            ]
            strong = sum(1 for c in peers if c.method in ("exact", "core"))
            has_muni = any(
                c.fcode in FALLBACK_ANCHOR_CODES and c.method == "exact" and not c.alias
                for c in peers
            )
            return strong, has_muni

        site_strong, site_has_muni = _cluster_support(site)
        if site_strong >= 2 or site_has_muni:
            # Keep only anchors with strictly greater cluster support than `site`.
            stronger_anchors = [
                item for item in anchors
                if _cluster_support(item[2])[0] > site_strong
            ]
            if not stronger_anchors:
                # Discard the lone distant outlier(s) instead of jumping to them.
                outlier_idxs = {idx for idx, _, _, restored in anchors if not restored}
                if outlier_idxs:
                    new_chosen_o: list[Candidate | None] = []
                    discarded_o: list[tuple[str, Candidate, float]] = []
                    for idx, (t, c) in enumerate(chosen_pairs):
                        if idx in outlier_idxs and c is not None:
                            d = km_between(site.lat, site.lon, c.lat, c.lon)
                            discarded_o.append((t, c, d))
                            new_chosen_o.append(None)
                        else:
                            new_chosen_o.append(c)
                    new_pairs_o = [
                        (p.text, c) for p, c in zip(parse.places, new_chosen_o, strict=True)
                    ]
                    unmatched_o = [
                        t for t, c in new_pairs_o
                        if c is None and t not in geo.heading_places
                    ]
                    new_pt_o = geometry.locate(
                        dict(new_pairs_o), parse.relations, unmatched_o,
                        cands=cands_by_text, label=parse.label,
                    )
                    if new_pt_o is not None:
                        for t, c, d in discarded_o:
                            geo.discarded_conflicts.append(
                                f"discarded lone outlier '{c.name}' for '{t}' lying {d:.0f} km "
                                f"from corroborated site {site.name}"
                            )
                        geo.pathway.append("spatial_split_fallback:discard_outlier")
                        return Combination(new_chosen_o, best.score, list(best.parts)), new_pt_o
                return best, point
            anchors = stronger_anchors

        # Prefer an already-chosen unambiguous municipality, then smallest.
        anc_idx, _, anchor, restored = min(
            anchors, key=lambda x: (x[3], geometry.size_km(x[2])))
        limit = _split_limit(anchor)
        new_chosen: list[Candidate | None] = []
        discarded: list[tuple[str, Candidate, float]] = []
        for idx, (t, c) in enumerate(chosen_pairs):
            if idx == anc_idx and restored:
                new_chosen.append(anchor)
            elif (c is not None and not is_unit(c) and c is not anchor
                    and gap_km(c, anchor) > limit):
                d = km_between(c.lat, c.lon, anchor.lat, anchor.lon)
                discarded.append((t, c, d))
                new_chosen.append(None)
            else:
                new_chosen.append(c)
        if not discarded:
            return best, point
        new_pairs = [(p.text, c) for p, c in zip(parse.places, new_chosen, strict=True)]
        unmatched = [t for t, c in new_pairs if c is None]
        new_pt = geometry.locate(dict(new_pairs), parse.relations, unmatched,
                                 cands=cands_by_text, label=parse.label)
        if new_pt is None:
            return best, point
        for t, c, d in discarded:
            geo.discarded_conflicts.append(
                f"discarded candidate '{c.name}' for '{t}' lying {d:.0f} km from {anchor.name}")
        geo.pathway.append("spatial_split_fallback:municipality")
        return Combination(new_chosen, best.score, list(best.parts)), new_pt
