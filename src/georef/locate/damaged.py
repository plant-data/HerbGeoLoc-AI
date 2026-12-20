"""Dedicated Stage 4 recovery path for damaged, coarse, or abstained transcriptions.

Default entry gate (`should_recover`):
  1. Never enters on heavily truncated `!`-stubs (`_too_fragmented_to_recover`) or
     already-accepted / fine clean `review` records.
  2. Fires when:
       - the standard/corpus path abstained and the label has parsed places or unresolved spans, OR
       - the standard/corpus path fell back to a coarse `review` (`low` / `very_low`,
         `radius_km > 50`) with unmatched places, OR
       - the label carries damaged-transcription signals (`*`, `!`, `doubtful` place, or
         `parse.transcription_risk == "high"`) and landed on an unconfirmed foreign `review` hit.

Recovery steps (grounded — the LLM never invents names or coordinates):
  1. Wildcard SQL `LIKE` lookup for `!` / `?` spans inside the label's region/country.
  2. Wide OCR-weighted neighbor lookup (`jaro_winkler_similarity >= 0.65`, re-ranked by
     `ocr_distance`) inside the label's region/country (GeoNames + Italy OSM/Overture/WD).
  3. Grounded LLM picker selects real gazetteer rows (or `null`) across the unmatched
     spans jointly.
  4. Standard Block 3 scoring + geometry runs on the recovered rows, declining bare
     country-centroid or same/coarser no-op recoveries. Every recovered record ALWAYS
     routes to `review` with `geo.path = "damaged_recovery"`: `confidence = "low"` only
     for fine (`<= 25 km`) tight OCR matches (`ocr_cost <= 1.0`, `ocr_ratio <= 0.15`, no
     `*`/`!`) strictly contained inside a resolved sub-national `ADM1`/`ADM2` unit, and
     `confidence = "very_low"` otherwise.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from importlib import resources

from georef.candidates import index, italy, search
from georef.candidates.hints import Hints, collection_prior
from georef.candidates.judge import Judge, _admin1_names, candidate_admin
from georef.candidates.retrieve import COUNTRY_CODES, Candidate, _haversine, retrieve
from georef.locate import geometry, route
from georef.locate.choose import choose
from georef.locate.extent import contains, gap_km, is_unit, size_km
from georef.parsing import client as _client
from georef.parsing.ground import fold
from georef.parsing.schema import Parse

VERSION = "damaged-v1"
MAX_NEIGHBORS = 10
MIN_JW = 0.65
MAX_OCR_RATIO = 0.58
#: Tightly-verified Stage 4 `low`-confidence thresholds (always remains in `review`).
LOW_MAX_RADIUS_KM = 25.0
LOW_MAX_OCR_COST = 1.0
LOW_MAX_OCR_RATIO = 0.15
_COARSE_ADMIN_FCODES = frozenset({"ADM1", "ADM1H", "ADM2", "ADM2H"})
#: Modern commercial/camp spot codes that add noise to 19th/20th-century herbarium OCR lookup.
SKIP_FCODES = frozenset({"HTL", "REST", "MALL", "STDM", "AIRP", "CMPRF", "CARN", "PRKG"})


def is_damaged(parse: Parse) -> bool:
    """True when the label carries transcription-damage signals (`*`, `!`, or high risk)."""
    if "*" in parse.label or "!" in parse.label:
        return True
    if parse.transcription_risk == "high":
        return True
    return any(p.doubtful for p in parse.places)


def _confirmed_foreign(geo) -> bool:
    """True when a foreign site was explicitly confirmed by the judge or an exact unit match."""
    if not geo.foreign or geo.point is None:
        return False
    if any(c.fcode in SKIP_FCODES or c.method == "fuzzy-wide" for c in geo.point.on):
        return False
    if geo.judged is not None and geo.judged.choice is not None:
        return True
    return any(c.method == "exact" and (is_unit(c) or c.fcode in COUNTRY_CODES)
               for c in geo.point.on)


def _too_fragmented_to_recover(parse: Parse) -> bool:
    """True when the label has no clean place, no non-empty heading, and every damaged
    place/unresolved fragment is a short `!`-truncated stub (< 5 legible letters, or
    every `!`-word < 4 letters, e.g. 'Val!, Bos!.', 'Mon! Pra!.', 'Efre!, Pas!.')."""
    if parse.heading:
        return False
    spans = [p.text for p in parse.places] + list(parse.unresolved)
    if not spans:
        return sum(ch.isalpha() for ch in parse.label) < 5
    for s in spans:
        if "!" not in s:
            if sum(ch.isalpha() for ch in s) >= 5:
                return False
            continue
        if sum(ch.isalpha() for ch in s) >= 5:
            bang_toks = [tok for tok in s.split() if "!" in tok]
            clean_long = [tok for tok in s.split()
                          if "!" not in tok and sum(ch.isalpha() for ch in tok) >= 4]
            if clean_long or any(sum(ch.isalpha() for ch in tok) >= 4 for tok in bang_toks):
                return False
    return True


def should_recover(parse: Parse, geo) -> bool:
    """Default Stage 4 gate: abstained with places, coarse low/very_low with unmatched spans,
    or damaged labels (`*`/`!`/high risk) that landed on an unconfirmed foreign `review` hit."""
    if _too_fragmented_to_recover(parse):
        return False
    if "vague_unanchored:abstained" in geo.pathway:
        return False
    if geo.status == "abstained" or geo.point is None:
        return bool(parse.places or parse.unresolved)
    if geo.status != "review":
        return False
    unmatched = [t for t, c in geo.places if c is None] or list(parse.unresolved)
    if geo.point.radius_km > 50.0 and unmatched and (
        is_damaged(parse) or geo.confidence in ("low", "very_low", None, "")
    ):
        return True
    if is_damaged(parse) and geo.foreign and (unmatched or not _confirmed_foreign(geo)):
        return True
    return False


def _qualifies_for_low(
    parse: Parse,
    geo,
    chosen_pairs: list[tuple[str, Candidate | None]],
    pt,
) -> bool:
    """True when a Stage 4 recovery is tightly verified enough for `low` (still `review`):
      1. Fine site (`radius_km <= 25`), not a coarse country/ADM1/ADM2 unit or risky micro-code.
      2. Strictly contained inside a resolved sub-national administrative unit (`ADM1`/`ADM2`)
         on the label (never country-only, never unanchored).
      3. Tight orthographic/OCR match (`ocr_cost <= 1.0` and `ocr_ratio <= 0.15`) on every
         site span, with no `*`/`!` or `doubtful` marker on that span and no discarded conflicts.
    """
    if pt is None or not pt.on or pt.radius_km > LOW_MAX_RADIUS_KM or geo.discarded_conflicts:
        return False
    found = [(t, c) for t, c in chosen_pairs if c is not None]
    sites = pt.on
    if any(
        c.fcode in COUNTRY_CODES
        or c.fcode in _COARSE_ADMIN_FCODES
        or c.fcode in route._RISKY_MICRO_FCODES
        or (c.fclass == "S" and c.fit >= 1)
        for c in sites
    ):
        return False
    has_enclosing_unit = any(
        is_unit(o) and o.fcode not in COUNTRY_CODES
        and all(contains(o, s) is True for s in sites)
        for _, o in found if o not in sites
    )
    if not has_enclosing_unit:
        return False
    place_by_text = {p.text: p for p in parse.places}
    for s in sites:
        span = next((t for t, x in found if x is s), "")
        if not span or "*" in span or "!" in span:
            return False
        pl = place_by_text.get(span)
        if pl is not None and pl.doubtful:
            return False
        f_span = fold(span)
        if not f_span:
            return False
        if s.method == "exact" and fold(s.name) == f_span:
            cost = 0.0
        else:
            cost = s.ocr_cost if s.ocr_cost > 0.0 else search.ocr_distance(f_span, fold(s.name))
        if cost > LOW_MAX_OCR_COST or (cost / len(f_span)) > LOW_MAX_OCR_RATIO:
            return False
    return True


@lru_cache(maxsize=1)
def _prompt() -> tuple[str, str]:
    folder = resources.files("georef.candidates").joinpath("prompts", VERSION)
    return (folder.joinpath("system.md").read_text(encoding="utf-8").strip(),
            folder.joinpath("user.md").read_text(encoding="utf-8").strip())


@lru_cache(maxsize=1)
def _it_regions() -> list[tuple[str, str]]:
    """(folded stem, admin1 code) for Italian regions to recognize headings like 'Itinera Sarda'."""
    rows = index.shared().execute(
        "select distinct admin1, name from places where cc = 'IT' and fcode = 'ADM1' "
        "and admin1 is not null").fetchall()
    out: list[tuple[str, str]] = []
    for a1, name in rows:
        f = fold(name)
        if len(f) >= 5:
            out.append((f[:5], a1))
    # Common Latin/Italian demonym stems in exsiccata headings.
    out.extend([("sard", "14"), ("sicul", "15"), ("tosc", "16"), ("etrur", "16"),
                ("ligur", "08"), ("piemont", "12"), ("lombard", "09"), ("venet", "20"),
                ("calabr", "03"), ("abruzz", "01"), ("campan", "04"), ("pugl", "13"),
                ("trentin", "17"), ("tirol", "17"), ("friul", "06")])
    return out


def _infer_scope(parse: Parse, geo, hints: Hints | None,
                 collection: str | None) -> tuple[str | None, str | None]:
    """Infer (country_code, admin1) from curator cover, resolved units, headings, or collection."""
    cover_ccs = hints.cover_countries_allowed() if hints else set()
    cover_a1 = sorted(hints.cover_admin1()) if hints else []
    # 0. Curator-verified folder state/province (e.g. Toscana -> IT/16, Corsica -> FR/94)
    # anchors the search immediately unless an exact resolved unit inside the allowed countries
    # already names a region.
    confirmed = not geo.foreign or _confirmed_foreign(geo)
    for _, c in geo.places:
        if c is not None and (confirmed or c.method == "exact"):
            if c.fcode in ("ADM1", "ADM1H", "ADM2", "ADM2H") and c.cc and c.admin1:
                if not cover_ccs or c.cc in cover_ccs:
                    return c.cc, c.admin1
    if len(cover_a1) == 1:
        return cover_a1[0]
    for _, c in geo.places:
        if c is not None and (confirmed or c.method == "exact"):
            if c.fcode in COUNTRY_CODES and c.cc:
                if not cover_ccs or c.cc in cover_ccs:
                    return c.cc, None
    # Exact or judge-confirmed foreign major settlement anchor (e.g. 'Vienna', 'Sarajevo')
    # scopes damaged lookup directly to that country on the first attempt.
    for _, c in geo.places:
        if c is not None and c.cc and c.cc != "IT" and (confirmed or c.method == "exact"):
            if c.fcode in ("PPLC", "PPLA", "PPLA2") and (not cover_ccs or c.cc in cover_ccs):
                return c.cc, c.admin1
    if hints and hints.cover and len(hints.cover.country_codes) == 1:
        return hints.cover.country_codes[0], None
    # 2. If strong hints (e.g. series heading 'Flora Croatiae' / 'Flora Austriae' or sure
    # foreign language) point unambiguously outside Italy, search that country on the first
    # attempt instead of wasting an Italy call + `look_in` retry.
    strong = hints.strong() if hints else {}
    if strong:
        top_cc = max(strong, key=strong.get)
        if top_cc != "IT" and "IT" not in strong:
            return top_cc, None
    # 3. Check non-institutional headings & locality text for Italian region stems
    # (e.g. 'Itinera Sarda' -> IT/14).
    series_headings = [
        h for h in parse.heading
        if not re.search(r"\b(?:herbarium|herbario|herb\.\s*univ|istituto\s+botanico)\b", h, re.I)
    ]
    blob = fold(" ".join(series_headings) + " " + (hints.locality if hints else parse.label))
    for stem, a1 in _it_regions():
        if re.search(rf"\b{re.escape(stem)}", blob):
            return "IT", a1
    # 4. Remaining strong hints, empirical dataset regional prior, or collection prior.
    if strong:
        return max(strong, key=strong.get), None
    if hints and hints.empirical_regions and len(hints.empirical_regions) == 1:
        return hints.empirical_regions[0]
    if collection:
        prior = collection_prior(collection)
        if prior:
            top_cc, share = max(prior.items(), key=lambda kv: kv[1])
            if share >= 0.5:
                return top_cc, None
    return "IT", None


def _wildcard_candidates(raw: str, cc: str | None, admin1: str | None) -> list[Candidate]:
    """SQL `LIKE` lookup when a span contains `!` or `?` (1–2 illegible letters)."""
    if "!" not in raw and "?" not in raw:
        return []
    cleaned = raw.replace("*", "").strip()
    parts = re.split(r"[!?]+", cleaned)
    folded_parts = [fold(p) for p in parts]
    pattern = "%".join(folded_parts)
    if not pattern or pattern == "%" or len(pattern.replace("%", "")) < 3:
        return []
    base_len = len("".join(folded_parts))
    lo, hi = max(3, base_len), base_len + 4

    out: list[Candidate] = []
    gn = index.shared()
    where_gn = "k.key like ? and k.len between ? and ?"
    args_gn: list = [pattern, lo, hi]
    if cc:
        where_gn += " and p.cc = ?"
        args_gn.append(cc)
    if admin1:
        where_gn += " and p.admin1 = ?"
        args_gn.append(admin1)
    for r in gn.execute(f"""
        select distinct p.geonameid, p.name, n.name, k.key, p.lat, p.lon, p.fclass, p.fcode,
               p.cc, p.admin1, p.admin2, p.elevation, n.historic
        from places p join names n using (geonameid) join keys k using (key_id)
        where {where_gn} order by p.geonameid limit 30
    """, args_gn).fetchall():
        gid, name, matched, key, lat, lon, fc, fcode, rcc, a1, a2, elev, hist = r
        ocr = search.ocr_distance(pattern.replace("%", ""), key)
        out.append(Candidate(gid, name, matched, "fuzzy-wide", 1, lat, lon, fc, fcode,
                             rcc, a1, a2, elev, bool(hist), ocr_cost=ocr))

    it = italy.shared()
    if it is not None and (cc is None or cc == "IT"):
        where_it = "k.key like ? and k.len between ? and ?"
        args_it: list = [pattern, lo, hi]
        if admin1:
            where_it += " and p.admin1 = ?"
            args_it.append(admin1)
        for r in it.execute(f"""
            select distinct -p.place_num, p.name, n.name, k.key, p.lat, p.lon, p.fclass, p.fcode,
                   p.cc, p.admin1, p.admin2, p.elevation, n.historic, p.source, p.source_id,
                   p.extent_km, p.bbox_ymin, p.bbox_xmin, p.bbox_ymax, p.bbox_xmax
            from places p join names n using (place_num) join keys k using (key_id)
            where {where_it} order by p.place_num limit 30
        """, args_it).fetchall():
            (pid, name, matched, key, lat, lon, fc, fcode, rcc, a1, a2, elev, hist,
             src, src_id, ext_km, y0, x0, y1, x1) = r
            bbox = (y0, x0, y1, x1) if y0 is not None else None
            ocr = search.ocr_distance(pattern.replace("%", ""), key)
            out.append(Candidate(pid, name, matched, "fuzzy-wide", 1, lat, lon, fc, fcode,
                                 rcc, a1, a2, elev, bool(hist), source=src, source_id=src_id,
                                 extent_km=ext_km, bbox=bbox,
                                 extent_source=src_id if ext_km is not None else "",
                                 ocr_cost=ocr))
    return out


def _wide_ocr_candidates(raw: str, cc: str | None, admin1: str | None,
                         limit: int = MAX_NEIGHBORS) -> list[Candidate]:
    """Wide OCR-weighted neighbor lookup in GeoNames + Italy index inside (cc, admin1)."""
    q_full = fold(re.sub(r"[*!?]+", "", raw))
    queries = [q_full] if len(q_full) >= 3 else []
    # Also try right-hand noun after Italian/French connectives ('Tormeni di Seni' -> 'seni').
    m = re.search(r"\b(?:di|del|della|dello|dei|degli|delle|de|du|des)\s+(.+)$", q_full)
    if m and len(m.group(1)) >= 4 and m.group(1) not in queries:
        queries.append(m.group(1))
    if not queries:
        return []

    gn = index.shared()
    it = italy.shared()
    pool: list[tuple[float, float, Candidate]] = []

    for c in _wildcard_candidates(raw, cc, admin1):
        pool.append((0.0, -1.0, c))

    for q in queries:
        lo, hi = max(3, len(q) - 4), len(q) + 4
        where_gn = "k.len between ? and ? and jaro_winkler_similarity(k.key, ?) >= ?"
        args_gn: list = [lo, hi, q, MIN_JW]
        if cc:
            where_gn += " and p.cc = ?"
            args_gn.append(cc)
        if admin1:
            where_gn += " and p.admin1 = ?"
            args_gn.append(admin1)
        for r in gn.execute(f"""
            select distinct p.geonameid, p.name, n.name, k.key, p.lat, p.lon, p.fclass, p.fcode,
                   p.cc, p.admin1, p.admin2, p.elevation, n.historic,
                   jaro_winkler_similarity(k.key, ?) as jw
            from places p join names n using (geonameid) join keys k using (key_id)
            where {where_gn} order by jw desc, p.geonameid limit 60
        """, [q, *args_gn]).fetchall():
            gid, name, matched, key, lat, lon, fc, fcode, rcc, a1, a2, elev, hist, jw = r
            if fcode in SKIP_FCODES:
                continue
            ocr = search.ocr_distance(q, key)
            ratio = ocr / max(1, min(len(q), len(key)))
            if ratio > MAX_OCR_RATIO:
                continue
            cand = Candidate(gid, name, matched, "fuzzy-wide", max(1, round(ocr)), lat, lon,
                             fc, fcode, rcc, a1, a2, elev, bool(hist),
                             context=1 if admin1 else 2, ocr_cost=ocr)
            pool.append((ratio, -jw, cand))

        if it is not None and (cc is None or cc == "IT"):
            where_it = "k.len between ? and ? and jaro_winkler_similarity(k.key, ?) >= ?"
            args_it: list = [lo, hi, q, MIN_JW]
            if admin1:
                where_it += " and p.admin1 = ?"
                args_it.append(admin1)
            for r in it.execute(f"""
                select distinct -p.place_num, p.name, n.name, k.key, p.lat, p.lon, p.fclass,
                       p.fcode, p.cc, p.admin1, p.admin2, p.elevation, n.historic, p.source,
                       p.source_id, p.extent_km, p.bbox_ymin, p.bbox_xmin, p.bbox_ymax,
                       p.bbox_xmax, jaro_winkler_similarity(k.key, ?) as jw
                from places p join names n using (place_num) join keys k using (key_id)
                where {where_it} order by jw desc, p.place_num limit 60
            """, [q, *args_it]).fetchall():
                (pid, name, matched, key, lat, lon, fc, fcode, rcc, a1, a2, elev, hist,
                 src, src_id, ext_km, y0, x0, y1, x1, jw) = r
                ocr = search.ocr_distance(q, key)
                ratio = ocr / max(1, min(len(q), len(key)))
                if ratio > MAX_OCR_RATIO:
                    continue
                bbox = (y0, x0, y1, x1) if y0 is not None else None
                cand = Candidate(pid, name, matched, "fuzzy-wide", max(1, round(ocr)), lat, lon,
                                 fc, fcode, rcc, a1, a2, elev, bool(hist),
                                 context=1 if admin1 else 2, source=src, source_id=src_id,
                                 extent_km=ext_km, bbox=bbox,
                                 extent_source=src_id if ext_km is not None else "",
                                 ocr_cost=ocr)
                pool.append((ratio, -jw, cand))

    pool.sort(key=lambda x: (x[0], x[1], x[2].fclass == "S", x[2].name, x[2].geonameid))
    out: list[Candidate] = []
    for _, _, c in pool:
        if any(o.name.lower() == c.name.lower() and _haversine(o, c) <= 5.0 for o in out):
            continue
        out.append(c)
        if len(out) >= limit:
            break
    return out


def _render_spans(neighbors: dict[str, list[Candidate]]) -> str:
    reg_names = _admin1_names()
    blocks: list[str] = []
    for span, cands in neighbors.items():
        lines = [f"Span: '{span}'"]
        if not cands:
            lines.append("  (none in current country)")
        for i, c in enumerate(cands, 1):
            a1, a2, _ = candidate_admin(c)
            parts = [c.cc or "?"]
            reg = reg_names.get((c.cc or "", a1 or ""))
            if reg:
                parts.append(reg)
            if a2:
                parts.append(a2)
            loc = "/".join(parts)
            lines.append(
                f"  [{i}] {c.name} ({c.fcode or c.fclass or '?'}, {loc}, "
                f"{c.lat:.2f},{c.lon:.2f}, ocr={c.ocr_cost:.1f})")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def _ask_damaged(
    judge: Judge, label: str, resolved: str, neighbors: dict[str, list[Candidate]],
    collector: str, date: str, collection: str | None,
) -> tuple[dict[str, Candidate], str | None, str]:
    system, user = _prompt()
    message = user.format(
        label=label, collector=collector or "unknown", date=date or "unknown",
        collection=collection or "unknown", resolved=resolved or "none",
        spans=_render_spans(neighbors),
    )
    key = hashlib.sha256(
        f"{VERSION}\x00{judge.endpoint.model}\x00{system}\x00{message}".encode()
    ).hexdigest()[:20]
    content = judge.cache.get(key)
    if content is None:
        import time

        for attempt in range(3):
            reply = judge.get_client().chat.completions.create(
                model=judge.endpoint.model, temperature=0, max_tokens=200,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": message}],
                extra_body=judge.endpoint.extra_body or None)
            if getattr(reply, "choices", None):
                content = reply.choices[0].message.content or ""
                break
            time.sleep(2.0 * (attempt + 1))
        else:
            content = ""
        if content:
            judge.cache.put(key, content, label=label, kind=VERSION)
    try:
        data = _client.parse_reply(content)
    except (ValueError, TypeError):
        return {}, None, "unreadable damaged-recovery reply"
    raw_picks = data.get("picks") if isinstance(data.get("picks"), dict) else {}
    look_in = data.get("look_in")
    look_in = look_in.upper() if isinstance(look_in, str) and len(look_in) == 2 else None
    reason = str(data.get("reason", ""))[:200]
    picked: dict[str, Candidate] = {}
    for span, cands in neighbors.items():
        idx = raw_picks.get(span)
        if isinstance(idx, int) and 1 <= idx <= len(cands):
            picked[span] = cands[idx - 1]
    return picked, look_in, reason


def recover(parse: Parse, geo, judge: Judge | None, hints: Hints | None,
            collection: str | None, collector: str, date: str,
            cands_by_text: dict[str, list[Candidate]]) -> bool:
    """Attempt grounded recovery for a damaged label, mutating `geo` in place on success.

    Sets `geo.path = "damaged_recovery"` only when a grounded recovery is committed.
    Never auto-accepts: every recovered coordinate stays in `review` with explicit provenance.
    """
    cc, admin1 = _infer_scope(parse, geo, hints, collection)

    # Identify garbled/unmatched spans to look up via wide OCR neighbors.
    # Keep exact or judge-confirmed foreign anchors (e.g. 'Carinthia' -> Kärnten AT/02).
    keep_foreign = _confirmed_foreign(geo)
    targets: list[str] = []
    for t, c in geo.places:
        if c is None or (geo.foreign and not keep_foreign and c.method != "exact"):
            if t not in targets:
                targets.append(t)
    for u in parse.unresolved:
        if len(fold(u)) >= 4 and u not in targets:
            targets.append(u)
    if not targets:
        geo.pathway.append("damaged_recovery:declined")
        return False

    neighbors: dict[str, list[Candidate]] = {}
    for span in targets:
        cs = _wide_ocr_candidates(span, cc, admin1)
        if cs:
            neighbors[span] = cs
    if not neighbors and judge is None:
        geo.remarks.append(f"damaged-text path searched {cc}/{admin1 or '*'}: no close neighbors")
        geo.pathway.append("damaged_recovery:declined")
        return False

    # Ask Gemma 4 (when available) to select real gazetteer rows; if it tells us the label
    # belongs to a different country (`look_in`), re-search once inside that country using both
    # standard retrieval (exact/trim/core/fuzzy) and wide OCR neighbors.
    switched_cc = False
    cover_desc = (
        f"{collection or 'unknown'} | Herbarium folder (curator-verified): {hints.cover.label}"
        if (hints and hints.cover and hints.cover.label)
        else (
            f"{collection or 'unknown'} | Dataset high-confidence distribution: "
            f"{hints.empirical_label}"
            if (hints and hints.empirical_label)
            else collection
        )
    )
    if judge is not None:
        resolved_str = ", ".join(
            f"'{t}' -> {c.name} ({c.cc}/{c.fcode})" for t, c in geo.places
            if c is not None and (not geo.foreign or keep_foreign or c.method == "exact"))
        shown = neighbors or {t: [] for t in targets}
        picked, look_in, reason = _ask_damaged(judge, parse.label, resolved_str, shown,
                                               collector, date, cover_desc)
        if not picked and look_in and look_in != cc:
            all_spans = list(dict.fromkeys([t for t, _ in geo.places] + targets))
            cleaned = [(t, re.sub(r"[*!?]+", "", t).strip() or t) for t in all_spans]
            std = retrieve(cleaned, hints=hints, country=look_in)
            neighbors2: dict[str, list[Candidate]] = {}
            for t, q in cleaned:
                merged: list[Candidate] = []
                for c in std.get(q, []):
                    if c.cc == look_in and c.fcode not in SKIP_FCODES:
                        if not any(o.name.lower() == c.name.lower()
                                   and _haversine(o, c) <= 5.0 for o in merged):
                            merged.append(c)
                for c in _wide_ocr_candidates(t, look_in, None):
                    if not any(o.name.lower() == c.name.lower()
                               and _haversine(o, c) <= 5.0 for o in merged):
                        merged.append(c)
                if merged:
                    neighbors2[t] = merged[:MAX_NEIGHBORS]
            if neighbors2:
                cc, admin1, switched_cc = look_in, None, True
                picked, _, reason = _ask_damaged(judge, parse.label, "none", neighbors2,
                                                 collector, date, cover_desc)
            else:
                geo.remarks.append(
                    f"damaged-text path retried in {look_in}: no close neighbors")
                geo.pathway.append("damaged_recovery:declined")
                return False
        elif not neighbors and not picked:
            geo.remarks.append(
                f"damaged-text path searched {cc}/{admin1 or '*'}: no close neighbors")
            geo.pathway.append("damaged_recovery:declined")
            return False
    else:
        picked = {span: cs[0] for span, cs in neighbors.items()
                  if cs[0].ocr_cost / max(1, len(fold(span))) <= 0.15}
        reason = "tight OCR neighbor (no judge)"

    if not picked:
        geo.remarks.append(f"damaged-text path declined all neighbors: {reason}")
        geo.pathway.append("damaged_recovery:declined")
        return False

    # Rebuild the place list with recovered real gazetteer rows and run Block 3 geometry.
    merged_places: list[tuple[str, list[Candidate]]] = []
    merged_by_text: dict[str, list[Candidate]] = {}
    kept_texts: set[str] = set()
    locked_adm1: list[Candidate] = []
    fixed_units: dict[int, Candidate] = {}
    for t, c in geo.places:
        kept_texts.add(t)
        if t in picked:
            cs = [picked[t]]
        elif c is not None and not switched_cc and (
            not geo.foreign or keep_foreign or c.method == "exact"
        ):
            cs = [c]
            # Lock resolved exact administrative units (excluding ambiguous 2-3 letter
            # province codes like 'SS' or 'SA' that collide across countries).
            if (is_unit(c) and c.method == "exact" and not c.alias
                    and len(t.strip("()*. ")) > 3 and (cc is None or c.cc == cc)):
                fixed_units[len(merged_places)] = c
                locked_adm1.append(c)
        else:
            cs = []
        merged_places.append((t, cs))
        merged_by_text[t] = cs
    for span, cand in picked.items():
        if span not in kept_texts:
            merged_places.append((span, [cand]))
            merged_by_text[span] = [cand]

    lo, hi = geo.elevation
    mid = geometry.scoring_elevation(lo, hi)
    spans = geometry.span_pairs([t for t, _ in merged_places], parse.relations)
    cov_a1 = hints.cover_admin1() if hints else None
    ch = choose(
        [cs for _, cs in merged_places], mid,
        fixed=fixed_units or None, span_pairs=spans, cover_admin1=cov_a1,
    )
    if ch.best is None or all(c is None for c in ch.best.chosen):
        geo.remarks.append("damaged-text path found no coherent combination")
        geo.pathway.append("damaged_recovery:declined")
        return False
    chosen_pairs = [(t, c) for (t, _), c in zip(merged_places, ch.best.chosen, strict=True)]
    # Only accept recovery if it actually improved over a coarse/foreign/abstained result
    # and respects any already-resolved exact enclosing region.
    unmatched = [t for t, c in chosen_pairs if c is None]
    pt = geometry.locate(dict(chosen_pairs), parse.relations, unmatched, cands=merged_by_text,
                         label=parse.label)
    if pt is None:
        geo.pathway.append("damaged_recovery:declined")
        return False
    if pt.replacements:
        chosen_pairs = [(t, pt.replacements.get(t, c)) for t, c in chosen_pairs]
    def _violates_unit(u: Candidate, s: Candidate) -> bool:
        if s is u:
            return False
        if contains(u, s) is False:
            return True
        # Historic/sub-national units (ADM1H, ADM2, ADM2H) may share a broader parent admin1
        # code (e.g. a historic English county sharing admin1='ENG' with all of England);
        # enforce spatial proximity to the unit's extent as well.
        if u.fcode in ("ADM1H", "ADM2", "ADM2H") and not is_unit(s):
            if gap_km(u, s) > max(40.0, size_km(u)):
                return True
        return False

    if locked_adm1 and any(_violates_unit(u, s) for u in locked_adm1 for s in pt.on):
        geo.remarks.append("damaged-text recovery contradicted resolved region; declined")
        geo.pathway.append("damaged_recovery:declined")
        return False
    # Never recover an abstained/coarse record onto a bare country centroid when finer
    # places on the label remain unmatched (e.g. country centroid ±500–900 km).
    if unmatched and all(c.fcode in COUNTRY_CODES for c in pt.on):
        geo.remarks.append("damaged-text recovery resolved only to a country centroid; declined")
        geo.pathway.append("damaged_recovery:declined")
        return False
    if geo.point is not None and not switched_cc and pt.radius_km >= geo.point.radius_km:
        geo.pathway.append("damaged_recovery:declined")
        return False

    geo.path = "damaged_recovery"
    geo.places = chosen_pairs
    geo.point = pt
    geo.lat, geo.lon = pt.lat, pt.lon
    geo.radius_m = int(round(pt.radius_km * 1000, -1))
    geo.margin = ch.margin
    geo.reasons = []
    geo.remarks.append(f"damaged-text path ({cc}/{admin1 or '*'}): {reason}")
    geo.pathway.append("damaged_recovery:recovered")
    route.decide(
        geo, parse, ch, ch.best, merged_by_text, cover_admin1=cov_a1,
        focus=hints.focus if hints is not None else route.DEFAULT_FOCUS,
    )
    if geo.status == "abstained" or geo.point is None:
        geo.pathway[-1] = "damaged_recovery:abstained"
        return False
    geo.status = "review"
    if _qualifies_for_low(parse, geo, chosen_pairs, pt):
        tag = "recovered via Stage 4 OCR/fallback recovery (tight match inside enclosing region)"
        if tag not in geo.reasons:
            geo.reasons.insert(0, tag)
        geo.review_priority = "normal"
        geo.confidence = "low"
        geo.confidence_reason = (
            f"{tag}; unmatched: {', '.join(unmatched)}" if unmatched else tag
        )
    else:
        tag = (
            "recovered via damaged-text path (* / !)"
            if is_damaged(parse)
            else "recovered via Stage 4 OCR/fallback recovery"
        )
        if tag not in geo.reasons:
            geo.reasons.insert(0, tag)
        geo.review_priority = "high"
        geo.confidence = "very_low"
        if not geo.confidence_reason or tag not in geo.confidence_reason:
            geo.confidence_reason = (
                f"{tag}; {geo.confidence_reason}" if geo.confidence_reason else tag
            )
    return True
