"""Dedicated recovery path for Latin and historical toponyms (`path = 'historical_recovery'`).

Strictly gated downstream of Block 1 parsing and Block 2–3 standard location:
  - Clean, already-accepted labels NEVER enter this module (zero extra latency, zero risk
    of silent corruption).
  - Fires only when standard location abstained or landed in `review` with an unresolved,
    coarse, or questionable Latin / historical toponym (and `damaged_recovery` did not
    already produce a clean fine match).

Recovery steps (strictly grounded — the LLM never emits coordinates):
  1. Detect Latin / historical signals from the whole locality (`lingua` Latin detector,
     Latin geographic/habitat vocabulary, Latin toponym morphology, historical `eventDate`
     year, and historical/old-romanization patterns).
  2. Specialist Gemma prompt (`historical-v1`) converts ONLY the unresolved/suspicious
     spans into modern canonical gazetteer lookup names + optional ISO-2 country hint.
  3. Standard Block 2 `retrieve()` resolves those modern names against real GeoNames +
     Italy OSM/Overture/Wikidata rows.
  4. Standard Block 3 `choose()` + `geometry.locate()` score the full label jointly
     (preserving original spatial relations), and every recovered coordinate ALWAYS routes
     to `review` with explicit modernization provenance in `georeferenceRemarks`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources

from georef.candidates import hints as _hints
from georef.candidates.hints import Hints
from georef.candidates.judge import Judge, candidate_admin
from georef.candidates.retrieve import COUNTRY_CODES, Candidate, retrieve
from georef.locate import geometry, route
from georef.locate.choose import CLOSE_MARGIN, choose
from georef.locate.extent import contains, gap_km, is_unit
from georef.parsing import client as _client
from georef.parsing.ground import fold
from georef.parsing.schema import Parse, Place

VERSION = "historical-v1"
HISTORICAL_YEAR_CUTOFF = 1945
MIN_LATIN_CONF = 0.45
SECONDARY_LATIN_CONF = 0.25
#: Commercial/camp spot codes excluded during recovery (keep GDN for botanical gardens!).
SKIP_FCODES = frozenset({"HTL", "REST", "MALL", "STDM", "AIRP", "CMPRF", "CARN", "PRKG"})

#: Unambiguous botanical/geographic Latin words in specimen locality prose.
_LATIN_PROSE_RE = re.compile(
    r"\b("
    r"prope|supra|infra|juxta|iuxta|circa|apud|secus|inter|"
    r"montis|montium|fluminis|fluvii|lacus|horto|horti|hortus|"
    r"urbem|urbe|urbis|oppidum|oppido|pagum|pago|vicum|castellum|monasterium|"
    r"comitatus|ditione|ditionis|territorio|regione|"
    r"pascuis|silva|sylva|rupibus|arenosis|pratis|collibus|saxa|humidis|humosis|"
    r"cultus|culta|exsiccat\w*|copiose|frequens|quercet\w*|quercot\w*|abiegna|"
    r"australis|borealis|orientalis|occidentalis|centralis|meridionalis|septentrionalis|"
    r"ad\s+viam|in\s+rup\.|in\s+locis|in\s+pascuis|in\s+pratis|in\s+silva|in\s+solo"
    r")\b",
    re.I,
)
#: Latin botanical series/exsiccata heading words (general botanical Latin only;
#: institutional ownership headers like 'Herbarium Universitatis ...' are excluded separately).
_LATIN_HEADING_RE = re.compile(
    r"\b("
    r"flora|plantae|pl\.\s*exs|exsiccat\w*|iter|itinera|bryotheca|"
    r"lichenes|fungi|musci|hort\.\s*bot\.|europae\w*|europæ\w*"
    r")\b",
    re.I,
)
#: General Latin toponymic endings and geographic head words on unresolved/suspicious spans.
#: Deliberately excludes broad `-ia` (which matches modern Italian/Romance place names).
_LATIN_MORPH_RE = re.compile(
    r"(?:"
    r"(?:ensis|ensi|iense|iensis|ense|orum|arum|burgi|utio|utii|avium|inii|tiae)\b"
    r"|\b(?:montis|fluminis|lacus|horto|horti|oppidum|pagum|urbem|castellum|comitatus|monasterium)\b"
    r")",
    re.I,
)
#: Pre-modern hyphenated romanizations and archaic Germanic spellings (general patterns only).
_HISTORICAL_SHAPE_RE = re.compile(
    r"(?:"
    r"\b[a-z]{2,5}-[a-z]{2,5}(?:-[a-z]{2,5})?\b"   # Wade-Giles / postal hyphenated romanization
    r"|\b(?:ueber\w+|\w+thal)\b"                  # archaic German ue-/thal spellings
    r")",
    re.I,
)
#: Institutional ownership headers — name where a sheet is stored, NOT where it was collected.
_INSTITUTION_HEADING_RE = re.compile(
    r"\b(?:herbarium|herbario|ex\s+herb\.?|herb\.\s*hort\.?)\b",
    re.I,
)
#: Latin administrative-unit lead words — modernizations should match a unit/region, not a village.
_LATIN_UNIT_HEAD_RE = re.compile(
    r"\b(?:pagi|pagus|pago|comitatus|provincia|prov\.?|dit\.?|ditio|ditione|regio|regione)\b",
    re.I,
)
_YEAR_RE = re.compile(r"\b(1[6-9]\d{2}|20[0-2]\d)\b")
_VALID_KINDS = frozenset({
    "latin_inflection", "latin_exonym", "latin_name",
    "historical_exonym", "old_romanization",
})


@dataclass(frozen=True)
class HistoricalSignals:
    lingua_latin: bool = False
    lingua_conf: float = 0.0
    latin_heading: bool = False
    latin_prose: tuple[str, ...] = ()
    latin_morph: tuple[str, ...] = ()
    historical_shape: tuple[str, ...] = ()
    year: int | None = None

    @property
    def historical_year(self) -> bool:
        return self.year is not None and self.year <= HISTORICAL_YEAR_CUTOFF

    @property
    def has_latin(self) -> bool:
        return bool(self.lingua_latin or self.latin_prose or self.latin_morph)

    @property
    def has_historical_shape(self) -> bool:
        return bool(self.historical_shape or self.latin_heading)

    @property
    def any(self) -> bool:
        return self.has_latin or self.historical_year or self.has_historical_shape

    def summary(self) -> str:
        parts: list[str] = []
        if self.lingua_latin:
            parts.append(f"lingua=LATIN ({self.lingua_conf:.2f})")
        if self.latin_prose:
            parts.append("latin_prose=" + ",".join(self.latin_prose[:5]))
        if self.latin_morph:
            parts.append("latin_morph=" + ",".join(self.latin_morph[:4]))
        if self.latin_heading:
            parts.append("latin_heading=yes")
        if self.historical_shape:
            parts.append("historical_shape=" + ",".join(self.historical_shape[:4]))
        if self.year is not None:
            parts.append(f"year={self.year}" + (" (historical)" if self.historical_year else ""))
        return "; ".join(parts) if parts else "none"


def parse_year(date: str) -> int | None:
    """Extract the first plausible 4-digit collection year from `eventDate`."""
    if not date:
        return None
    m = _YEAR_RE.search(date)
    return int(m.group(1)) if m else None


def detect_latin_language(text: str) -> tuple[bool, float]:
    """Run `lingua` on the non-heading locality text to detect Latin."""
    words = re.findall(r"[^\W\d_]{2,}", text or "")
    if len(words) < _hints.MIN_WORDS:
        return False, 0.0
    ranked = _hints._detector().compute_language_confidence_values(" ".join(words))
    if not ranked:
        return False, 0.0
    top = ranked[0]
    if top.language.name == "LATIN" and top.value >= MIN_LATIN_CONF:
        return True, float(top.value)
    # Mixed macaronic labels (Latin + modern proper nouns) often put LATIN #2.
    if len(ranked) >= 2 and ranked[1].language.name == "LATIN" and ranked[1].value >= SECONDARY_LATIN_CONF:
        if _LATIN_PROSE_RE.search(text):
            return True, float(ranked[1].value)
    return False, 0.0


def detect_signals(parse: Parse, hints: Hints | None = None,
                   date: str = "") -> HistoricalSignals:
    """Detect Latin language/morphology and historical/exonym signals on a label."""
    locality_text = hints.locality if hints is not None else parse.label
    lingua_latin, lingua_conf = detect_latin_language(locality_text)
    non_inst_headings = [
        h for h in parse.heading if h and not _INSTITUTION_HEADING_RE.search(h)
    ]
    latin_heading = bool(
        non_inst_headings and _LATIN_HEADING_RE.search(" ".join(non_inst_headings))
    )
    prose_hits = tuple(dict.fromkeys(
        m.group(0).lower() for m in _LATIN_PROSE_RE.finditer(locality_text)
    ))
    morph_hits: list[str] = []
    shape_hits: list[str] = []
    for p in parse.places:
        clean = p.text.replace("*", "").strip()
        if _LATIN_MORPH_RE.search(clean):
            morph_hits.append(clean)
        if _HISTORICAL_SHAPE_RE.search(clean):
            shape_hits.append(clean)
    if not parse.places and _HISTORICAL_SHAPE_RE.search(locality_text):
        shape_hits.extend(
            m.group(0) for m in _HISTORICAL_SHAPE_RE.finditer(locality_text)
        )
    return HistoricalSignals(
        lingua_latin=lingua_latin,
        lingua_conf=lingua_conf,
        latin_heading=latin_heading,
        latin_prose=prose_hits,
        latin_morph=tuple(dict.fromkeys(morph_hits)),
        historical_shape=tuple(dict.fromkeys(shape_hits)),
        year=parse_year(date),
    )


def _is_institution_span(span: str, headings: list[str]) -> bool:
    """True when `span` comes exclusively from an institutional ownership header
    (`Herbarium ...`, `Ex herbario ...`), never a collecting locality."""
    if not headings or not span:
        return False
    fs = fold(span.replace("*", ""))
    if not fs:
        return False
    for h in headings:
        if _INSTITUTION_HEADING_RE.search(h) and fs in fold(h):
            return True
    return False


def _target_spans(parse: Parse, geo) -> list[str]:
    """Place spans that should be sent to the Latin/historical modernizer."""
    place_by_text = {p.text: p for p in parse.places}
    targets: list[str] = []
    for t, c in geo.places:
        if t in geo.heading_places or _is_institution_span(t, parse.heading):
            continue
        if c is None:
            if t not in targets:
                targets.append(t)
            continue
        # Also target suspicious resolved spans: weak/unconfirmed-foreign/lone-alias matches
        # on a Latin/historical name (e.g. 'Salisburgi' -> Latvian alias 'Salisburg').
        clean = t.replace("*", "").strip()
        suspicious = (
            c.method in geometry.WEAK
            or (geo.foreign and geo.status == "review" and (
                (c.alias and len(geo.places) == 1)
                or (geo.margin is not None and geo.margin < CLOSE_MARGIN)
                or any("unconfirmed foreign" in r or "outside the country" in r
                       or "names places in" in r for r in geo.reasons)
            ))
        )
        if suspicious and (_LATIN_MORPH_RE.search(clean) or _HISTORICAL_SHAPE_RE.search(clean)
                           or (geo.foreign and len(geo.places) == 1 and c.alias)):
            if t not in targets:
                targets.append(t)
    # Include any unresolved tokens that look Latin/historical.
    for u in parse.unresolved:
        if len(fold(u)) >= 4 and u not in targets and u not in place_by_text:
            if not _is_institution_span(u, parse.heading):
                if _LATIN_MORPH_RE.search(u) or _HISTORICAL_SHAPE_RE.search(u):
                    targets.append(u)
    return targets


def should_recover(parse: Parse, geo, hints: Hints | None = None, date: str = "") -> bool:
    """Strict gate: only abstained, coarse-fallback, conflicted, or unconfirmed-foreign
    labels carrying Latin or historical signals. Never overrides an already-resolved fine site."""
    if not parse.ok:
        return False
    # Never touch already-accepted labels.
    if geo.status == "accepted":
        return False
    # If damaged_recovery already rescued the label cleanly onto a fine non-foreign site, stop.
    if (geo.path == "damaged_recovery" and geo.point is not None
            and geo.point.radius_km <= 50.0 and not geo.foreign
            and not any(c is None for t, c in geo.places if t not in geo.heading_places)):
        return False

    signals = detect_signals(parse, hints, date)
    if not signals.any:
        return False

    # Require genuine linguistic/historical evidence in the locality body when the label has
    # `*`/`!` OCR damage or is written in a modern language: never hijack modern OCR typos
    # ('Pixindomara*', 'Sixiamdome*', 'Calagianus', 'Isolotto di S. Simone') solely because of
    # `year <= 1945` or a Latin series title ('Itinera Sarda').
    body = hints.locality if hints is not None else parse.label
    has_body_cue = bool(signals.has_latin or signals.historical_shape)
    if not has_body_cue:
        if route._has_geographic_damage(parse):
            return False
        modern_ccs, modern_conf = _hints.language_countries(body)
        if modern_ccs and modern_conf >= _hints.MIN_CONFIDENCE:
            return False
        # Without Latin/historical body cues, a bare series title alone ('Itinera Sarda')
        # does not turn modern Italian OCR typos into Latin exonyms.
        if not signals.historical_year:
            return False

    # Case 1: Abstained (nothing located at all).
    if geo.status == "abstained" or geo.point is None:
        if not parse.places:
            # Dense Latin prose where Block 1 missed every place — require Latin signal in the
            # locality body itself (never trigger solely on an institutional `Herbarium ...` header).
            body = hints.locality if hints is not None else parse.label
            if not body.strip() or not signals.has_latin:
                return False
            return bool(signals.lingua_latin or signals.latin_prose)
        return True

    # Case 2: In review — fire ONLY when Path 1 genuinely failed to land on a clean fine site.
    if geo.status != "review":
        return False
    targets = _target_spans(parse, geo)
    if not targets:
        return False

    unmatched = [t for t, c in geo.places if c is None and t not in geo.heading_places]
    # 2a. Coarse fallback (country / ADM1 / ADM2 / series heading / > 50 km) with unmatched places.
    if unmatched and (
        all(is_unit(c) for c in geo.point.on)
        or geo.point.radius_km > 50.0
        or any(t in geo.heading_places for t, c in geo.places if c in geo.point.on)
    ):
        return True
    # 2b. Spatial contradiction / discarded conflict.
    if geo.discarded_conflicts or any(
        "lies " in r or "dropped exact place" in r for r in geo.reasons
    ):
        return True
    # 2c. Suspicious / unconfirmed foreign or weak site on a target span (e.g. 'Salisburgi' -> LV,
    #     'Caracorum' -> MN, 'Svanetia ... kala' -> LR). Never override an already-resolved fine
    #     exact site simply because a secondary Latin region name went unmatched.
    if any(t in targets and c is not None for t, c in geo.places):
        return True
    if geo.foreign and (
        any(c.method in geometry.WEAK for c in geo.point.on)
        or any("unconfirmed foreign" in r or "outside the country" in r
               or "names places in" in r or "narrow margin" in r for r in geo.reasons)
    ):
        return True
    return False


@lru_cache(maxsize=1)
def _prompt() -> tuple[str, str]:
    folder = resources.files("georef.candidates").joinpath("prompts", VERSION)
    return (folder.joinpath("system.md").read_text(encoding="utf-8").strip(),
            folder.joinpath("user.md").read_text(encoding="utf-8").strip())


@dataclass
class Modernization:
    span: str
    modern: list[str]
    country: str | None = None
    kind: str = "latin_name"


def _ask_historical(
    judge: Judge,
    label: str,
    heading: list[str],
    targets: list[str],
    resolved: str,
    cues: str,
    collector: str,
    date: str,
    collection: str | None,
) -> tuple[list[Modernization], str | None, str]:
    system, user = _prompt()
    target_str = (
        ", ".join(f"'{t}'" for t in targets)
        if targets
        else "(none parsed — extract and modernize any Latin/historical places in the label)"
    )
    message = user.format(
        label=label,
        heading=", ".join(heading) if heading else "none",
        collector=collector or "unknown",
        date=date or "unknown",
        collection=collection or "unknown",
        cues=cues,
        resolved=resolved or "none",
        targets=target_str,
    )
    key = hashlib.sha256(
        f"{VERSION}\x00{judge.endpoint.model}\x00{system}\x00{message}".encode()
    ).hexdigest()[:20]
    content = judge.cache.get(key)
    if content is None:
        reply = judge.get_client().chat.completions.create(
            model=judge.endpoint.model,
            temperature=0,
            max_tokens=300,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": message}],
            extra_body=judge.endpoint.extra_body or None,
        )
        content = reply.choices[0].message.content or ""
        judge.cache.put(key, content, label=label, kind=VERSION)
    try:
        data = _client.parse_reply(content)
    except (ValueError, TypeError):
        return [], None, "unreadable historical-recovery reply"

    raw_hint = data.get("country_hint")
    country_hint = (
        raw_hint.strip().upper()
        if isinstance(raw_hint, str) and len(raw_hint.strip()) == 2 and raw_hint.strip().isalpha()
        else None
    )
    reason = str(data.get("reason", ""))[:220]
    raw_mods = data.get("modernizations")
    if not isinstance(raw_mods, list):
        return [], country_hint, reason

    out: list[Modernization] = []
    for item in raw_mods:
        if not isinstance(item, dict):
            continue
        span = str(item.get("span", "")).strip()
        if not span:
            continue
        raw_names = item.get("modern")
        if isinstance(raw_names, str):
            raw_names = [raw_names]
        if not isinstance(raw_names, list):
            continue
        names = [str(n).strip() for n in raw_names if isinstance(n, str) and str(n).strip()]
        if not names:
            continue
        cc_raw = item.get("country")
        cc = (
            cc_raw.strip().upper()
            if isinstance(cc_raw, str) and len(cc_raw.strip()) == 2 and cc_raw.strip().isalpha()
            else country_hint
        )
        kind = str(item.get("kind", "latin_name")).strip().lower()
        if kind not in _VALID_KINDS:
            kind = "latin_name"
        out.append(Modernization(span=span, modern=names[:3], country=cc, kind=kind))
    return out, country_hint, reason


def _match_target_span(span: str, targets: list[str]) -> str:
    """Map the LLM's returned span back to the exact target span string when possible."""
    if span in targets:
        return span
    fs = fold(span.replace("*", ""))
    for t in targets:
        if fold(t.replace("*", "")) == fs:
            return t
    return span


def _retrieve_modernized(
    mod: Modernization,
    context_places: list[tuple[str, str]],
    hints: Hints | None,
    allowed_ccs: frozenset[str] = frozenset(),
) -> tuple[list[Candidate], dict[int, str]]:
    """Run Block 2 `retrieve()` on each proposed modern name; return (candidates, gid->query).

    Strict grounding guards (prevent double-hop hallucinations):
      1. Accept ONLY `exact` or `core` gazetteer matches on LLM-modernized names — never
         `fuzzy`, `trim`, or `extend` on top of an LLM rewrite.
      2. Require country grounding: when the LLM provides `mod.country`, keep only hits in
         that country (never fall back to a random other country); when `mod.country` is
         omitted, keep only hits inside countries already supported by the label (`allowed_ccs`).
    """
    found: list[Candidate] = []
    query_by_gid: dict[int, str] = {}
    seen_gids: set[int] = set()

    target_ccs = frozenset({mod.country}) if mod.country else allowed_ccs
    if not target_ccs:
        return [], {}

    for modern_name in mod.modern:
        if fold(modern_name) == fold(mod.span.replace("*", "")):
            continue
        # Pass the modernized name alongside any already-resolved context places so Block 2's
        # spatial ranking sees the full label context.
        query_list = [(modern_name, modern_name), *context_places]
        ranked = retrieve(query_list, hints=hints, country=mod.country)
        cands = [
            c for c in ranked.get(modern_name, [])
            if c.cc in target_ccs
            and c.fcode not in SKIP_FCODES
            and c.method in ("exact", "core")
        ]
        # When the original Latin span explicitly names an administrative unit ('pagi Vaudensis',
        # 'Comitatus Alba', 'Prov. ...'), prefer unit/region rows over a namesake hamlet/village.
        is_unit_span = bool(_LATIN_UNIT_HEAD_RE.search(mod.span))
        if is_unit_span:
            unit_cands = [c for c in cands if is_unit(c) or c.fcode in ("RGN", "RGNH", "AREA")]
            if unit_cands:
                cands = unit_cands
        else:
            # Never collapse a damaged or multi-word fine toponym onto a whole country centroid
            # ('Sixiamdome*' -> 'Kingdom of Thailand', 'Mafradonia' -> 'North Macedonia'), and
            # never rewrite a specific town/feature span onto a broad informal region ('Gallura')
            # unless the modernization is an explicit ADM1/historic-region exonym (e.g. 'Aprutio').
            clean_sp = mod.span.replace("*", "").strip()
            damaged_sp = "*" in mod.span or "!" in mod.span
            if damaged_sp or " " in clean_sp or mod.kind != "historical_exonym":
                cands = [c for c in cands if c.fcode not in COUNTRY_CODES]
            if " " in clean_sp or damaged_sp:
                cands = [c for c in cands if c.fcode not in ("RGN", "RGNH", "AREA")]
        for c in cands[:10]:
            if c.geonameid not in seen_gids:
                seen_gids.add(c.geonameid)
                found.append(c)
                query_by_gid[c.geonameid] = modern_name
    return found, query_by_gid


def _improved(old_geo, new_places: list[tuple[str, Candidate | None]],
              new_pt: geometry.Point, replaced_targets: set[str]) -> bool:
    """True only when the modernized recovery genuinely improved over the previous result."""
    if old_geo.point is None or old_geo.status == "abstained":
        return True
    old_pt = old_geo.point
    old_site = old_pt.on[0]
    new_site = new_pt.on[0]
    # Never degrade a fine non-unit site into a coarser administrative unit in the same country.
    if (not is_unit(old_site) and is_unit(new_site)
            and old_site.cc == new_site.cc and new_pt.radius_km >= old_pt.radius_km):
        return False
    # Never keep a recovery that didn't change the site AND didn't escape a coarse fallback.
    if new_site.geonameid == old_site.geonameid and old_pt.radius_km <= 50.0:
        return False
    old_matched = sum(1 for t, c in old_geo.places if c is not None and t not in old_geo.heading_places)
    new_matched = sum(1 for t, c in new_places if c is not None and t not in old_geo.heading_places)
    # 1. Replaced a coarse unit / > 50 km point with a genuinely finer point.
    if (all(is_unit(c) for c in old_pt.on) or old_pt.radius_km > 50.0) and (
        not all(is_unit(c) for c in new_pt.on) or new_pt.radius_km < old_pt.radius_km * 0.8
    ):
        return True
    # 2. Replaced a suspicious/alias/wrong-country target with a clean exact match elsewhere.
    if replaced_targets and new_site.geonameid != old_site.geonameid:
        if new_site.method == "exact" and (old_site.alias or old_site.method in geometry.WEAK
                                           or old_site.cc != new_site.cc):
            return True
    # 3. Matched more places AND tightened the resolved point itself.
    if new_matched > old_matched and new_pt.radius_km < old_pt.radius_km * 0.8:
        return True
    return False


def recover(
    parse: Parse,
    geo,
    judge: Judge | None,
    hints: Hints | None,
    collection: str | None,
    collector: str,
    date: str,
    cands_by_text: dict[str, list[Candidate]],
) -> bool:
    """Attempt grounded Latin/historical modernization, mutating `geo` in place on success.

    Returns True when `geo` was updated (`geo.path = "historical_recovery"`), False otherwise.
    Never auto-accepts: every recovered coordinate stays in `review` with explicit provenance.
    """
    if judge is None:
        return False

    signals = detect_signals(parse, hints, date)
    targets = _target_spans(parse, geo)
    if not targets and parse.places:
        return False

    target_set = set(targets)
    resolved_pairs = [
        (t, c) for t, c in geo.places
        if c is not None and t not in target_set and t not in geo.heading_places
    ]
    resolved_str = ", ".join(
        f"'{t}' -> {c.name} ({c.cc}/{c.fcode})" for t, c in resolved_pairs
    )

    cover_desc = (
        f"{collection or 'unknown'} | Herbarium folder (curator-verified): {hints.cover.label}"
        if (hints and hints.cover and hints.cover.label)
        else collection
    )
    mods, country_hint, reason = _ask_historical(
        judge=judge,
        label=parse.label,
        heading=parse.heading,
        targets=targets,
        resolved=resolved_str,
        cues=signals.summary(),
        collector=collector,
        date=date,
        collection=cover_desc,
    )
    if not mods:
        if reason:
            geo.remarks.append(f"historical-recovery path proposed no modernizations: {reason}")
        return False

    # Respect non-institutional series-heading countries/anchors (e.g. 'Itinera Sarda' ->
    # Sardegna blocks 'Genova' 491 km away), resolved exact ADM1 units, curator-verified
    # cover regions, and dataset empirical regional priors unless contradicted explicitly.
    series_headings = tuple(h for h in parse.heading if not _INSTITUTION_HEADING_RE.search(h))
    heading_ccs = _hints.heading_countries(series_headings) if series_headings else frozenset()
    cover_ccs = frozenset(hints.cover_countries_allowed()) if hints else frozenset()
    cover_a1 = hints.cover_admin1() if hints else set()
    emp_a1 = set(hints.empirical_regions) if (hints and hints.empirical_regions) else set()
    emp_ccs = {cc for cc, _ in emp_a1}
    resolved_exact_ccs = frozenset(
        c.cc for _, c in resolved_pairs if c.cc and c.method == "exact" and not c.alias
    )
    locked_adm1 = [
        c for _, c in resolved_pairs
        if c.method == "exact" and c.fcode in ("ADM1", "ADM1H")
    ]
    # Also lock any unambiguous exact ADM1/ADM1H named directly on the label (including
    # historical/compact aliases like 'Shen-si' -> Shaanxi) even if Stage 2 dropped it
    # in favor of an uncorroborated distant homonym.
    if not locked_adm1:
        resolved_texts = {t for t, _ in resolved_pairs}
        known_ccs = (
            {c.cc for _, c in resolved_pairs if c.cc}
            | heading_ccs
            | cover_ccs
            | (set(hints.strong().keys()) if hints else set())
        )
        for p in parse.places:
            if (p.text in geo.heading_places or p.text in resolved_texts
                    or len(p.text.strip("()*. ")) <= 3):
                continue
            exact_a1s = [
                c for c in cands_by_text.get(p.text, ())
                if c.method == "exact" and c.fcode in ("ADM1", "ADM1H")
                and (not known_ccs or c.cc in known_ccs)
            ]
            uniq_a1s = {(c.cc, c.admin1) for c in exact_a1s if c.cc and c.admin1}
            if len(uniq_a1s) == 1:
                locked_adm1.append(exact_a1s[0])
    enforce_heading_ccs = (
        heading_ccs if (heading_ccs and not (resolved_exact_ccs - heading_ccs)) else frozenset()
    )
    enforce_cover_ccs = (
        cover_ccs if (cover_ccs and not (resolved_exact_ccs - cover_ccs)) else frozenset()
    )
    enforce_emp_ccs = (
        frozenset(emp_ccs)
        if (emp_ccs and not heading_ccs and not cover_ccs and not (resolved_exact_ccs - emp_ccs))
        else frozenset()
    )

    context_places = [(c.name, t) for t, c in resolved_pairs]
    # Filter out any modernization pointing at an institutional `Herbarium ...` header or
    # contradicting an unambiguous series-heading, curator-cover, or empirical country scope.
    clean_mods: list[Modernization] = []
    for m in mods:
        if _is_institution_span(m.span, parse.heading):
            continue
        eff_cc = m.country or country_hint
        if not eff_cc and hints and hints.cover and len(hints.cover.country_codes) == 1:
            eff_cc = hints.cover.country_codes[0]
        if enforce_heading_ccs and eff_cc and eff_cc not in enforce_heading_ccs:
            continue
        if enforce_cover_ccs and eff_cc and eff_cc not in enforce_cover_ccs:
            continue
        if enforce_emp_ccs and eff_cc and eff_cc not in enforce_emp_ccs:
            continue
        clean_mods.append(
            Modernization(span=m.span, modern=m.modern, country=eff_cc, kind=m.kind)
        )
    if not clean_mods:
        geo.remarks.append("historical-recovery modernizations filtered by heading/institution guard")
        return False

    # Also include the primary modernized name of every OTHER modernized span as retrieval
    # context so e.g. modernized 'Shaanxi' ranks the 'Taibai Shan' inside Shaanxi #1!
    all_mod_primary = [
        (m.modern[0], _match_target_span(m.span, targets) if targets else m.span)
        for m in clean_mods if m.modern
    ]
    allowed_ccs = frozenset(
        {c.cc for _, c in resolved_pairs if c.cc}
        | (set(hints.strong().keys()) if hints else set())
        | set(enforce_heading_ccs)
    )
    mod_cands: dict[str, list[Candidate]] = {}
    mod_meta: dict[str, tuple[Modernization, dict[int, str]]] = {}

    def _spatially_consistent(c: Candidate) -> bool:
        if locked_adm1 and any(contains(u, c) is False for u in locked_adm1):
            return False
        if cover_a1:
            a1, _, _ = candidate_admin(c)
            if c.cc and a1 and (c.cc, a1) not in cover_a1:
                return False
        if geo.heading_anchors and any(
            gap_km(c, h) > route.HEADING_SPLIT_KM for h in geo.heading_anchors
        ):
            return False
        return True

    for m in clean_mods:
        span_key = _match_target_span(m.span, targets) if targets else m.span
        peer_ctx = context_places + [(mn, sk) for mn, sk in all_mod_primary if sk != span_key]
        cs, qmap = _retrieve_modernized(m, peer_ctx, hints, allowed_ccs=allowed_ccs)
        cs = [c for c in cs if _spatially_consistent(c)]
        if cs:
            mod_cands[span_key] = cs
            mod_meta[span_key] = (m, qmap)

    if not mod_cands:
        geo.remarks.append(
            "historical-recovery path found no gazetteer matches for proposed modernizations"
        )
        return False

    # Rebuild full candidate lists per place so Block 3 `choose()` + `geometry.locate()`
    # score the whole label jointly (preserving original spatial relations!).
    work_places: list[Place] = list(parse.places)
    existing_texts = {p.text for p in work_places}
    for span_key in mod_cands:
        if span_key not in existing_texts:
            work_places.append(Place(span_key, span_key, "as_written", False))
            existing_texts.add(span_key)
    work_parse = replace(parse, places=work_places)

    resolved_map = dict(resolved_pairs)
    merged_cands: list[list[Candidate]] = []
    merged_by_text: dict[str, list[Candidate]] = {}
    for p in work_parse.places:
        if p.text in mod_cands:
            cs = mod_cands[p.text]
        elif p.text in resolved_map:
            cs = [resolved_map[p.text]]
        elif p.text in geo.heading_places and cands_by_text.get(p.text):
            cs = list(cands_by_text[p.text][:4])
        else:
            cs = list(cands_by_text.get(p.text, []))
        merged_cands.append(cs)
        merged_by_text[p.text] = cs

    lo, hi = geo.elevation
    mid = geometry.scoring_elevation(lo, hi)
    spans = geometry.span_pairs([p.text for p in work_parse.places], work_parse.relations)
    ch = choose(merged_cands, mid, span_pairs=spans)
    if ch.best is None or all(c is None for c in ch.best.chosen):
        geo.remarks.append("historical-recovery path found no coherent combination")
        return False

    chosen_pairs = [
        (p.text, c) for p, c in zip(work_parse.places, ch.best.chosen, strict=True)
        if c is not None or p.text not in geo.heading_places
    ]
    unmatched = [t for t, c in chosen_pairs if c is None]
    pt = geometry.locate(
        dict(chosen_pairs), work_parse.relations, unmatched,
        cands=merged_by_text, label=work_parse.label,
    )
    if pt is None:
        return False
    if pt.replacements:
        chosen_pairs = [(t, pt.replacements.get(t, c)) for t, c in chosen_pairs]
    # Never commit a historical recovery whose resolved point contradicts a locked ADM1
    # province explicitly named on the label.
    if locked_adm1 and any(
        contains(u, s) is False for u in locked_adm1 for s in pt.on if s is not u
    ):
        geo.remarks.append("historical-recovery contradicted resolved ADM1 province; declined")
        return False

    # Verify at least one modernized candidate was actually chosen in the final solution.
    used_mods: dict[str, tuple[str, str]] = {}
    for t, c in chosen_pairs:
        if c is not None and t in mod_meta:
            m, qmap = mod_meta[t]
            used_query = qmap.get(c.geonameid, m.modern[0])
            used_mods[t] = (used_query, m.kind)
    if not used_mods:
        geo.remarks.append("historical-recovery modernizations were not selected by joint scorer")
        return False

    if not _improved(geo, chosen_pairs, pt, set(used_mods)):
        return False

    # Commit the grounded historical recovery!
    geo.path = "historical_recovery"
    geo.modernizations = used_mods
    geo.places = chosen_pairs
    geo.point = pt
    geo.lat, geo.lon = pt.lat, pt.lon
    geo.radius_m = int(round(pt.radius_km * 1000, -1))
    geo.margin = ch.margin
    geo.reasons = []
    geo.discarded_conflicts = []

    mod_desc = ", ".join(
        f"'{orig}' -> '{modern}' ({kind})" for orig, (modern, kind) in used_mods.items()
    )
    geo.remarks.append(
        f"historical-recovery path ({signals.summary()}): {mod_desc}"
        + (f" — {reason}" if reason else "")
    )

    route.decide(
        geo, work_parse, ch, ch.best, merged_by_text,
        focus=hints.focus if hints is not None else route.DEFAULT_FOCUS,
    )
    if geo.status == "abstained" or geo.point is None:
        geo.pathway.append("historical_recovery:abstained")
        return False

    # Mandatory review gate: modernized coordinates are NEVER auto-accepted.
    tag = f"modernized Latin/historical toponym ({mod_desc})"
    if tag not in geo.reasons:
        geo.reasons.insert(0, tag)
    geo.status = "review"

    # Priority & confidence:
    # - Exact modernized site corroborated locally by another exact non-modernized place
    #   and no other high-risk flags -> quick_confirm / medium.
    # - Exact modernized site with no conflicts/coarse fallback -> high / medium.
    # - Coarse/weak/conflicted -> high / low.
    site = pt.on[0]
    other_exact = [
        c for t, c in chosen_pairs
        if c is not None and c is not site and t not in used_mods
        and c.method == "exact" and not is_unit(c)
    ]
    locally_corroborated = route.corroborated(site, other_exact, exact_only=True)
    coarse_or_country = (
        site.fcode in COUNTRY_CODES
        or (is_unit(site) and bool(unmatched))
        or (pt.radius_km > 50.0 and bool(unmatched))
    )
    if (locally_corroborated and site.method == "exact"
            and geo.review_priority != "high" and not coarse_or_country):
        geo.review_priority = "quick_confirm"
    else:
        geo.review_priority = "high"

    if coarse_or_country or geo.confidence == "very_low":
        geo.confidence = "very_low"
    elif geo.confidence == "low":
        geo.confidence = "low"
    else:
        geo.confidence = "medium"
    geo.confidence_reason = (
        f"{tag}; {geo.confidence_reason}"
        if geo.confidence_reason and tag not in geo.confidence_reason
        else tag
    )
    return True
