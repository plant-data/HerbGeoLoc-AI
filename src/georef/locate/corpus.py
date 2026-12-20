"""Stage 3: Dataset-level self-consistency & empirical regional prior (`path = 'corpus_recovery'`).

Completely dataset-agnostic: learns purely from Stage 2's high-confidence resolved records
of the current dataset (zero hardcoded place names, zero dataset-specific rules).

Two grounded mechanisms run AFTER Stage 2 (`standard`) and BEFORE Stages 4–5
(`damaged_recovery`, `historical_recovery`):

  Pass 3A — High-Confidence Dataset Toponym Lexicon:
    Indexes real grounded gazetteer `Candidate` rows (and their clean verbatim spans) that
    already resolved cleanly with high confidence in the same dataset. Scans unmatched,
    `parse.unresolved`, weak/out-of-prior, or unparsed salient tokens on non-high records
    against this compact dataset lexicon via exact/core/spaceless and tight OCR-weighted
    fuzzy matching.

  Pass 3B — Self-Calibrating Empirical Regional Prior:
    Computes the empirical `(cc, admin1)` distribution of Stage 2 high-confidence records
    (globally for the dataset, and per collector / non-institutional series heading).
    Activates ONLY when geographically concentrated (automatically silent on globally
    dispersed collections) and NEVER overrides an explicit country, region, province,
    series heading, curator folder, or corroborated exact pair outside the prior region.

Invariants preserved:
  - Clean `accepted / high` records (without `parse.unresolved`) are NEVER modified.
  - Every coordinate still comes strictly from real GeoNames / OSM / Overture / Wikidata rows.
  - Every corpus-recovered or prior-moved coordinate routes to `status = 'review'` with
    explicit provenance in `georeferenceRemarks`, `reviewReasons`, and `georeferencePathway`.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache

import duckdb

from georef.candidates import features, index, search
from georef.candidates.hints import Hints
from georef.candidates.judge import _admin1_names, candidate_admin
from georef.candidates.retrieve import COUNTRY_CODES, Candidate, _expand_abbrevs
from georef.locate import geometry, route
from georef.locate.choose import CLOSE_MARGIN, choose
from georef.locate.extent import contains, gap_km, is_unit, km_between
from georef.parsing.ground import fold
from georef.parsing.schema import Parse, Place

#: Minimum high-confidence localities required to activate a dataset-wide regional prior.
MIN_CORPUS_RECORDS = 20
#: Minimum high-confidence localities for a collector/series-heading regional sub-prior.
MIN_GROUP_RECORDS = 8
#: Dominant single-region share required to activate a dataset-wide regional prior.
TOP1_CONCENTRATION = 0.50
#: Combined top-2 region share required when two adjacent regions dominate (e.g. Marche + Umbria).
TOP2_CONCENTRATION = 0.75
#: Minimum share for a region to be included in an active dataset-wide prior.
MIN_ACTIVE_REGION_SHARE = 0.10
#: Group-level concentration threshold (collector or series heading).
GROUP_CONCENTRATION = 0.75
#: Maximum distance (km) treated as same-day cross-border proximity for collector-date itineraries.
ITINERARY_COHERENCE_KM = 80.0
#: Generic placeholder collector names excluded from collector and collector-date priors.
_UNKNOWN_COLLECTORS = frozenset({
    "unknown", "collector unknown", "anon", "anonymous", "anonimo", "ignoto",
    "s n", "s c", "sn", "sc", "sine collectore", "leg ign", "n a", "nd", "none", "null",
})
#: Exact calendar date (YYYY-MM-DD); year-only, month-only, and ranges are excluded.
_EXACT_DATE_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")


@lru_cache(maxsize=4096)
def _exact_country_count(name: str) -> int:
    """Number of distinct countries holding an exact GeoNames place named `name`."""
    if not name or not index.DATABASE.exists():
        return 0
    k = index.query_keys([name.replace("*", "")])[0][0]
    if not k:
        return 0
    row = index.shared().execute(
        "select count(distinct p.cc) from keys k "
        "join names n using (key_id) join places p using (geonameid) "
        "where k.key = ? and p.cc is not null",
        [k],
    ).fetchone()
    return int(row[0]) if row and row[0] else 0


def _norm_collector(collector: str) -> str:
    """Order-invariant folded collector key ('Pignatti S.' == 'S. Pignatti'); '' if unknown."""
    k = fold(collector or "")
    if not k or k in _UNKNOWN_COLLECTORS or sum(ch.isalpha() for ch in k) < 3:
        return ""
    toks = [t for t in k.split() if t]
    if not toks:
        return ""
    joined = " ".join(toks)
    if joined in _UNKNOWN_COLLECTORS:
        return ""
    return " ".join(sorted(toks))


def _exact_iso_date(date: str) -> str:
    """Return canonical YYYY-MM-DD when `date` names one exact calendar day, else ''."""
    s = (date or "").strip()
    return s if _EXACT_DATE_RE.match(s) else ""

#: Broad administrative / regional feature codes excluded as fuzzy targets for fine misspellings.
_SKIP_LEXICON_FCODES = frozenset(COUNTRY_CODES) | frozenset({
    "ADM1", "ADM1H", "ADM2", "ADM2H", "RGN", "RGNH", "AREA",
})
#: Institutional ownership headers (never indicate a geographic collecting series).
_INSTITUTION_HEADING_RE = re.compile(
    r"\b(?:herbarium|herbario|ex\s+herb\.?|herb\.\s*(?:hort|univ)\.?|istituto\s+botanico|"
    r"museo\s+botanico|orto\s+botanico)\b",
    re.I,
)
#: Leading generic prepositions/qualifiers stripped from `unresolved` or leftover fragments
#: before matching against the high-confidence lexicon.
_LEADING_PREP_RE = re.compile(
    r"^(?:ai\s+piedi\s+(?:di|del|della|dello|dei|degli|delle|d['’])|"
    r"pi[eèé]\s+(?:di|del|della|dello|dei|degli|delle|d['’])|pi[eèé]|"
    r"pied\s+(?:de|du|de\s+la|des)|foot\s+of(?:\s+the)?|"
    r"piano\s+basale(?:\s+(?:di|del|della|dello))?|"
    r"(?:vetta|sommit[aà]|pendici|versante|croce)\s+(?:di|del|della|dello|dei|degli|delle|d['’])|"
    r"presso|sopra|sotto|verso|lungo|intorno\s+a|vicino\s+a|nei\s+pressi\s+di|"
    r"in\s+loc\.?|loc\.?|localita|reg\.?|regione|fra|tra|prope|supra|infra|circa|"
    r"juxta|iuxta|near|above|below|pres\s+de|au\s+dessus\s+de|"
    r"a|al|alla|allo|ai|agli|alle|da|dal|dalla|di|del|della|dello|dei|degli|delle|"
    r"in|nel|nella|nello|nei|negli|nelle|su|sul|sulla|sullo|sui|sugli|sulle|"
    r"il|lo|la|i|gli|le|l['’])\s+",
    re.I,
)
#: 2–3 letter uppercase province/state codes (ambiguous across countries/historic abbreviations).
_SHORT_CODE_RE = re.compile(r"^[A-Z]{2,3}$")

#: Standalone compass / directional / relative geographic adjectives (never valid bare cores
#: or standalone lexicon targets when stripped from compound names like 'Appennino Settentrionale').
_DIRECTION_WORDS = frozenset({
    "settentrionale", "meridionale", "orientale", "occidentale",
    "superiore", "inferiore", "centrale", "boreale", "australe",
    "septentrionalis", "meridionalis", "orientalis", "occidentalis",
    "superior", "inferior", "centralis", "borealis", "australis",
    "northern", "southern", "eastern", "western", "central", "upper", "lower",
    "septentrional", "meridional", "oriental", "occidental", "superieur", "inferieur",
    "nord", "sud", "est", "ovest", "north", "south", "east", "west",
    "ost", "mitte", "ober", "unter", "alto", "basso", "alta", "bassa",
})
#: Fine urban/local/structure feature codes whose head-stripped `core` must not register as a
#: bare place name (prevents e.g. 'Porta Aosta' LCTY or 'Malabar Hill' HLL hijacking bare nouns).
_NO_CORE_STRIP_FCODES = frozenset({
    "LCTY", "PPLX", "HLL", "HLLS", "FRM", "HTL", "ST", "GATE", "MTRO", "BCH",
    "PRK", "CH", "MN", "RSTN", "SCH", "HOSP", "BDG", "CMP", "EST", "GDN",
    "MKT", "MUS", "SQR", "TOWR", "VLLA",
})

_ADMIN_UNIT_CACHE: frozenset[str] | None = None
_MACRO_GEO_CACHE: frozenset[str] | None = None
_COUNTRY_KEY_CACHE: dict[str, frozenset[str]] | None = None


def _admin_unit_names() -> frozenset[str]:
    """Folded set of ADM1 region names from GeoNames.

    Prevents head-stripped non-unit features (e.g. 'Punta Sardegna' -> core 'sardegna')
    from registering or matching bare administrative region names.
    """
    global _ADMIN_UNIT_CACHE
    if _ADMIN_UNIT_CACHE is None:
        names: set[str] = set()
        for nm in _admin1_names().values():
            k = fold(nm)
            if k:
                names.add(k)
        _ADMIN_UNIT_CACHE = frozenset(names)
    return _ADMIN_UNIT_CACHE


def _macro_geo_names() -> frozenset[str]:
    """Gazetteer-backed folded names of countries, continents, macro-regions, trans-border
    mountain ranges, and ADM1 units.

    Prevents fine local lexicon entries (e.g. a village or neighborhood sharing a country or
    macro-region name) from hijacking country/region tokens in Pass 3A.
    """
    global _MACRO_GEO_CACHE
    if _MACRO_GEO_CACHE is None:
        names: set[str] = set(_admin_unit_names())
        if index.DATABASE.exists():
            con = index.connect()
            rows = con.execute(
                """
                SELECT DISTINCT n.key
                FROM names n
                JOIN places p ON n.geonameid = p.geonameid
                WHERE (
                    p.fcode IN ('PCLI','PCL','PCLD','PCLF','PCLS','PCLH','TERR','CONT','RGN','RGNH')
                    OR (p.fcode = 'MTS' AND p.cc = 'ZZ')
                )
                  AND NOT COALESCE(n.short, FALSE)
                  AND length(n.key) >= 4
                """
            ).fetchall()
            names.update(r[0] for r in rows if r[0])
        _MACRO_GEO_CACHE = frozenset(names)
    return _MACRO_GEO_CACHE


def _country_keys() -> dict[str, frozenset[str]]:
    """Map folded non-short country names/exonyms from GeoNames to their ISO country code(s)."""
    global _COUNTRY_KEY_CACHE
    if _COUNTRY_KEY_CACHE is None:
        mapping: dict[str, set[str]] = defaultdict(set)
        if index.DATABASE.exists():
            con = index.connect()
            rows = con.execute(
                """
                SELECT DISTINCT n.key, p.cc
                FROM names n
                JOIN places p ON n.geonameid = p.geonameid
                WHERE p.fcode IN ('PCLI','PCL','PCLD','PCLF','PCLS','PCLH','TERR')
                  AND p.cc IS NOT NULL AND p.cc != ''
                  AND NOT COALESCE(n.short, FALSE)
                  AND length(n.key) >= 4
                """
            ).fetchall()
            for k, cc in rows:
                if k and cc:
                    mapping[k].add(cc)
        _COUNTRY_KEY_CACHE = {k: frozenset(v) for k, v in mapping.items()}
    return _COUNTRY_KEY_CACHE


def _split_heads(key: str, vocab) -> tuple[tuple[str, ...], str]:
    """Split leading `vocab.first` geographic head word(s) from the proper non-head core."""
    toks = key.split()
    core = vocab.core(toks)
    if not core or core == toks:
        return (), key
    proper = " ".join(core)
    prefix_len = len(toks) - len(core)
    if prefix_len > 0 and toks[prefix_len:] == core:
        heads = tuple(t for t in toks[:prefix_len] if t in vocab.first)
        return heads, proper
    return (), proper


def _heads_compatible(q_heads: tuple[str, ...], e_heads: tuple[str, ...], vocab) -> bool:
    """True when two explicit leading geographic head words do not conflict in feature class
    (e.g. 'monte'/'monti' share 'T', whereas 'spiaggia' ('T') vs 'rio' ('H') conflict)."""
    if not q_heads or not e_heads:
        return True
    if set(q_heads) & set(e_heads):
        return True
    q_cls = {c for h in q_heads for c in vocab.first.get(h, ())}
    e_cls = {c for h in e_heads for c in vocab.first.get(h, ())}
    return bool(q_cls & e_cls)


@dataclass(frozen=True)
class EmpiricalPrior:
    regions: tuple[tuple[str, str], ...]
    label: str
    scope: str                       # "dataset" | "heading" | "collector" | "collector_date"


@dataclass
class LexiconEntry:
    candidate: Candidate
    n_localities: int = 0
    n_specimens: int = 0
    spans: Counter[str] = field(default_factory=Counter)
    collectors: Counter[str] = field(default_factory=Counter)


@dataclass
class LexiconHit:
    entry: LexiconEntry
    matched_key: str
    key_kind: str                                 # "exact" | "name" | "span" | "core" | "spaceless"
    ocr_cost: float
    ratio: float
    exact: bool


def _clean_fragment(raw: str) -> str:
    """Strip punctuation, doubt marks, and leading locative prepositions from a raw fragment."""
    s = re.sub(r"[*!?]+", "", raw or "").strip(" ,.;:()[]{}\"'«»“”–—-")
    for _ in range(3):
        nxt = _LEADING_PREP_RE.sub("", s).strip(" ,.;:()[]{}\"'«»“”–—-")
        if nxt == s:
            break
        s = nxt
    return s


def _normalize_candidate(c: Candidate) -> Candidate:
    """Ensure `candidate` carries inferred `(admin1, admin2)` when OSM/Overture left them None."""
    if c.cc and (c.admin1 is None or c.admin2 is None):
        a1, a2, _ = candidate_admin(c)
        if a1 != c.admin1 or a2 != c.admin2:
            return replace(c, admin1=a1, admin2=a2)
    return c


def _format_prior_label(
    regions: tuple[tuple[str, str], ...],
    counts: Counter[tuple[str, str]],
    total: int,
    scope: str,
) -> str:
    reg_names = _admin1_names()
    parts: list[str] = []
    for cc, a1 in regions:
        name = reg_names.get((cc, a1), f"{cc}/{a1}")
        share = counts[(cc, a1)] / max(1, total)
        parts.append(f"{name} ({share:.0%})")
    scope_txt = {
        "dataset": "dataset",
        "heading": "series heading",
        "collector": "collector",
        "collector_date": "collector-date",
    }[scope]
    return f"{', '.join(parts)} across {total} high-confidence {scope_txt} localities"


#: 2-char OCR ligature substrings from `search._OCR_LIGATURES` (each can cost 0.40 for 2
#: Damerau-Levenshtein edits, used for an exact lossless upper bound in DuckDB pre-filtering).
_OCR_LIG2 = tuple(a2 for a2, _ in search._OCR_LIGATURES)
_DUCK_PREFILTER_SQL = """
WITH params AS (SELECT ? AS q, ? AS qlen, ? AS qlig, ? AS lo_len, ? AS hi_len,
                       ? AS max_ocr_ns, ? AS max_r),
scored AS (
    SELECT k, ln, lig, sing,
           LEAST(CASE WHEN sing THEN 1.0 ELSE max_ocr_ns END,
                 CASE WHEN sing THEN 0.16 ELSE max_r END * LEAST(qlen, ln)) AS cap
    FROM lk, params
    WHERE ln BETWEEN lo_len AND hi_len
)
SELECT k
FROM scored, params
WHERE damerau_levenshtein(k, q) <= (
    LEAST(qlig + lig, CAST(FLOOR((cap + 1e-9) / 0.40) AS INT)) * 2
    + CAST(FLOOR((
        cap - 0.40 * LEAST(qlig + lig, CAST(FLOOR((cap + 1e-9) / 0.40) AS INT)) + 1e-9
    ) / 0.35) AS INT)
)
"""


def _lig_count(s: str) -> int:
    return sum(s.count(lg) for lg in _OCR_LIG2)


class CorpusIndex:
    """Self-learned empirical regional distribution + high-confidence toponym lexicon."""

    def __init__(self) -> None:
        self.total_high: int = 0
        self.region_counts: Counter[tuple[str, str]] = Counter()
        self.country_counts: Counter[str] = Counter()
        self.collector_regions: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        self.heading_regions: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        self.collector_date_regions: dict[tuple[str, str], Counter[tuple[str, str]]] = (
            defaultdict(Counter)
        )
        self.collector_date_points: dict[tuple[str, str], list[tuple[float, float]]] = (
            defaultdict(list)
        )
        self.entries: dict[int, LexiconEntry] = {}
        self._exact_map: dict[str, list[tuple[LexiconEntry, str, tuple[str, ...]]]] = {}
        self._fuzzy_index: list[tuple[str, int, str, tuple[str, ...], str]] = []
        self._fuzzy_by_len: dict[int, list[tuple[str, int, str, tuple[str, ...], str, bool]]] = {}
        self._fuzzy_by_cc_len: dict[
            tuple[str, int], list[tuple[str, int, str, tuple[str, ...], str, bool]]
        ] = {}
        self._fuzzy_by_reg_len: dict[
            tuple[str, str, int], list[tuple[str, int, str, tuple[str, ...], str, bool]]
        ] = {}
        self._fuzzy_by_key: dict[
            str, list[tuple[str, int, str, tuple[str, ...], str, bool]]
        ] = {}
        self._duck_con: duckdb.DuckDBPyConnection | None = None
        self._duck_tl = threading.local()
        self._duck_cache: OrderedDict[tuple[str, int, int, float, float], tuple[str, ...]] = (
            OrderedDict()
        )
        self._duck_cache_lock = threading.Lock()
        self._keys_built: bool = False

    def __getstate__(self) -> dict:
        st = self.__dict__.copy()
        st["_duck_con"] = None
        st["_duck_tl"] = None
        st["_duck_cache"] = None
        st["_duck_cache_lock"] = None
        st["_keys_built"] = False
        st["_exact_map"] = {}
        st["_fuzzy_index"] = []
        st["_fuzzy_by_len"] = {}
        st["_fuzzy_by_cc_len"] = {}
        st["_fuzzy_by_reg_len"] = {}
        st["_fuzzy_by_key"] = {}
        return st

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._duck_con = None
        self._duck_tl = threading.local()
        self._duck_cache = OrderedDict()
        self._duck_cache_lock = threading.Lock()
        self._keys_built = False

    def add_record(
        self,
        geo,
        parse: Parse,
        collector: str = "",
        specimen_count: int = 1,
        date: str = "",
    ) -> None:
        """Ingest one Stage 2 record into the regional/itinerary distributions and lexicon."""
        if not parse.ok or geo.point is None or not geo.point.on:
            return
        site = _normalize_candidate(geo.point.on[0])
        col_norm = _norm_collector(collector)
        dt_iso = _exact_iso_date(date)
        if col_norm and dt_iso and site.cc and site.admin1:
            non_country_others = [
                c for _, c in geo.places
                if c is not None and c is not geo.point.on[0] and c.fcode not in COUNTRY_CODES
            ]
            locally_anchored = (
                route.corroborated(site, non_country_others)
                or any(
                    not is_unit(c) and gap_km(site, c) <= route.CORROBORATE_KM
                    for c in non_country_others
                )
                or any(
                    gap_km(site, h) <= route.HEADING_SPLIT_KM
                    for h in (geo.heading_anchors or ())
                )
            )
            unambig_solo = (
                geo.status == "accepted"
                and geo.confidence == "high"
                and (geo.margin is None or geo.margin >= 0.15)
            )
            is_itinerary_anchor = (
                (
                    geo.status == "accepted"
                    and geo.confidence in ("high", "medium")
                    and (locally_anchored or unambig_solo)
                )
                or (
                    geo.status == "review"
                    and geo.confidence in ("high", "medium")
                    and site.method in ("exact", "core")
                    and not site.alias
                    and not (geo.judged is not None and geo.judged.asked)
                    and locally_anchored
                )
            )
            if is_itinerary_anchor:
                cd_key = (col_norm, dt_iso)
                self.collector_date_regions[cd_key][(site.cc, site.admin1)] += 1
                self.collector_date_points[cd_key].append((site.lat, site.lon))

        if geo.status != "accepted":
            return
        self._keys_built = False
        is_high = geo.confidence == "high"
        if is_high and site.cc and site.admin1:
            reg = (site.cc, site.admin1)
            self.total_high += 1
            self.region_counts[reg] += 1
            self.country_counts[site.cc] += 1
            if col_norm:
                self.collector_regions[col_norm][reg] += 1
            for h in parse.heading:
                if h and not _INSTITUTION_HEADING_RE.search(h):
                    hk = fold(h)
                    if len(hk) >= 5:
                        self.heading_regions[hk][reg] += 1

        place_by_text = {p.text: p for p in parse.places}
        for text, c in geo.places:
            if c is None or text in geo.heading_places:
                continue
            if is_unit(c) or c.fcode in _SKIP_LEXICON_FCODES:
                continue
            # High-confidence accepted records contribute exact/core matches; medium accepted
            # records contribute only clean exact non-alias matches (e.g. 'Badde Salighes' on
            # a label whose '(SA)' code went unmatched).
            if is_high:
                if c.method not in ("exact", "core"):
                    continue
            else:
                if c.method != "exact" or c.alias:
                    continue
            norm_c = _normalize_candidate(c)
            entry = self.entries.get(norm_c.geonameid)
            if entry is None:
                entry = LexiconEntry(candidate=norm_c)
                self.entries[norm_c.geonameid] = entry
            entry.n_localities += 1
            entry.n_specimens += max(1, int(specimen_count or 1))
            if col_norm:
                entry.collectors[col_norm] += 1
            p_obj = place_by_text.get(text)
            clean_span = (
                p_obj is not None
                and not p_obj.doubtful
                and "*" not in text and "!" not in text
                and c.method == "exact"
            )
            if clean_span:
                fk = fold(_clean_fragment(text))
                if len(fk) >= 5:
                    entry.spans[fk] += 1

    @classmethod
    def from_states(
        cls,
        states: list[tuple],
        collectors: list[str] | None = None,
        specimen_counts: list[int] | None = None,
        dates: list[str] | None = None,
    ) -> CorpusIndex:
        idx = cls()
        for i, st in enumerate(states):
            if st is None:
                continue
            geo, parse = st[0], st[1]
            col = collectors[i] if collectors else ""
            cnt = specimen_counts[i] if specimen_counts else 1
            dt = dates[i] if dates else ""
            idx.add_record(geo, parse, collector=col, specimen_count=cnt, date=dt)
        idx.build_keys()
        return idx

    def merge(self, other: CorpusIndex) -> None:
        """Merge another `CorpusIndex` into this one (for cross-batch aggregation)."""
        self._keys_built = False
        self.total_high += other.total_high
        self.region_counts.update(other.region_counts)
        self.country_counts.update(other.country_counts)
        for k, ctr in other.collector_regions.items():
            self.collector_regions[k].update(ctr)
        for k, ctr in other.heading_regions.items():
            self.heading_regions[k].update(ctr)
        for cd_k, ctr in other.collector_date_regions.items():
            self.collector_date_regions[cd_k].update(ctr)
        for cd_k, pts in other.collector_date_points.items():
            self.collector_date_points[cd_k].extend(pts)
        for gid, ent in other.entries.items():
            cur = self.entries.get(gid)
            if cur is None:
                self.entries[gid] = LexiconEntry(
                    candidate=ent.candidate,
                    n_localities=ent.n_localities,
                    n_specimens=ent.n_specimens,
                    spans=Counter(ent.spans),
                    collectors=Counter(ent.collectors),
                )
            else:
                cur.n_localities += ent.n_localities
                cur.n_specimens += ent.n_specimens
                cur.spans.update(ent.spans)
                cur.collectors.update(ent.collectors)

    def build_keys(self) -> None:
        """Precompute exact and OCR-fuzzy lookup tables over all indexed high-confidence places."""
        if self._keys_built:
            return
        vocab = features.vocabulary()
        admin_names = _admin_unit_names()
        macro_names = _macro_geo_names()
        exact_map: dict[str, list[tuple[LexiconEntry, str, tuple[str, ...]]]] = defaultdict(list)
        exact_seen: dict[str, set[tuple[int, tuple[str, ...]]]] = defaultdict(set)
        fuzzy_seen: set[tuple[str, int, tuple[str, ...]]] = set()
        fuzzy_index: list[tuple[str, int, str, tuple[str, ...], str]] = []

        def _reg(
            key: str,
            entry: LexiconEntry,
            kind: str,
            orig_heads: tuple[str, ...] = (),
            proper_override: str | None = None,
            allow_fuzzy: bool = True,
        ) -> None:
            k = key.strip()
            if len(k) < 4:
                return
            ktoks = k.split()
            if len(ktoks) == 1 and (ktoks[0] in vocab.first or ktoks[0] in _DIRECTION_WORDS):
                return
            if k in macro_names:
                return
            if kind == "core":
                if not orig_heads or k in admin_names:
                    return
                ec = entry.candidate
                if ec.fclass == "S" or ec.fcode in _NO_CORE_STRIP_FCODES:
                    return
            gid = entry.candidate.geonameid
            if (gid, orig_heads) not in exact_seen[k]:
                exact_seen[k].add((gid, orig_heads))
                exact_map[k].append((entry, kind, orig_heads))
            if allow_fuzzy and len(k) >= 5 and (k, gid, orig_heads) not in fuzzy_seen:
                fuzzy_seen.add((k, gid, orig_heads))
                if proper_override is not None:
                    proper_k = proper_override
                else:
                    _, proper_k = _split_heads(k, vocab)
                fuzzy_index.append((k, gid, kind, orig_heads, proper_k))

        for entry in self.entries.values():
            c = entry.candidate
            name_k = index.query_keys([c.name])[0][0]
            if name_k:
                name_heads, name_proper = _split_heads(name_k, vocab)
                _reg(name_k, entry, "name", name_heads, name_proper)
                if name_proper != name_k and len(name_proper) >= 6:
                    _reg(name_proper, entry, "core", name_heads, name_proper)
                name_toks = name_k.split()
                if len(name_toks) >= 2 and all(len(t) >= 2 for t in name_toks):
                    sp_k = name_k.replace(" ", "")
                    if len(sp_k) >= 7:
                        _reg(sp_k, entry, "spaceless", name_heads, name_proper)
            for sp_raw, cnt in entry.spans.items():
                sp_k = index.query_keys([sp_raw])[0][0]
                if not sp_k or len(sp_k) < 5:
                    continue
                sp_exps = _expand_abbrevs(sp_k)
                sp_norm = sp_exps[0] if sp_exps else sp_k
                sp_heads, sp_proper = _split_heads(sp_norm, vocab)
                _reg(sp_k, entry, "span", sp_heads, sp_proper,
                     allow_fuzzy=(cnt >= 2 or entry.n_localities >= 2))
                if sp_norm != sp_k:
                    _reg(sp_norm, entry, "span", sp_heads, sp_proper,
                         allow_fuzzy=(cnt >= 2 or entry.n_localities >= 2))
                if sp_proper != sp_norm and len(sp_proper) >= 6:
                    _reg(sp_proper, entry, "core", sp_heads, sp_proper, allow_fuzzy=(cnt >= 2))
                sp_toks = sp_norm.split()
                if len(sp_toks) >= 2 and all(len(t) >= 2 for t in sp_toks):
                    sp_nosp = sp_norm.replace(" ", "")
                    if len(sp_nosp) >= 7:
                        _reg(sp_nosp, entry, "spaceless", sp_heads, sp_proper,
                             allow_fuzzy=(cnt >= 2))

        for k in exact_map:
            exact_map[k].sort(
                key=lambda item: (-item[0].n_localities, -item[0].n_specimens,
                                  item[0].candidate.geonameid)
            )
        self._exact_map = dict(exact_map)
        self._fuzzy_index = fuzzy_index
        by_len: dict[
            int, list[tuple[str, int, str, tuple[str, ...], str, bool]]
        ] = defaultdict(list)
        by_cc_len: dict[
            tuple[str, int], list[tuple[str, int, str, tuple[str, ...], str, bool]]
        ] = defaultdict(list)
        by_reg_len: dict[
            tuple[str, str, int], list[tuple[str, int, str, tuple[str, ...], str, bool]]
        ] = defaultdict(list)
        by_key: dict[
            str, list[tuple[str, int, str, tuple[str, ...], str, bool]]
        ] = defaultdict(list)
        for lk, gid, kind, e_heads, lk_proper in fuzzy_index:
            ent = self.entries[gid]
            c = ent.candidate
            is_sing = ent.n_localities < 2 and ent.n_specimens < 2
            item = (lk, gid, kind, e_heads, lk_proper, is_sing)
            ln = len(lk)
            by_len[ln].append(item)
            by_key[lk].append(item)
            if c.cc:
                by_cc_len[(c.cc, ln)].append(item)
                if c.admin1:
                    by_reg_len[(c.cc, c.admin1, ln)].append(item)
        self._fuzzy_by_len = dict(by_len)
        self._fuzzy_by_cc_len = dict(by_cc_len)
        self._fuzzy_by_reg_len = dict(by_reg_len)
        self._fuzzy_by_key = dict(by_key)
        self._duck_cache.clear()
        if len(by_key) >= 200:
            con = duckdb.connect(":memory:")
            con.execute("SET threads = 1")
            con.execute("CREATE TABLE lk (k VARCHAR, ln INT, lig INT, sing BOOL)")
            con.executemany(
                "INSERT INTO lk VALUES (?, ?, ?, ?)",
                [
                    (k, len(k), _lig_count(k), all(it[5] for it in items))
                    for k, items in by_key.items()
                ],
            )
            self._duck_con = con
            self._duck_tl = threading.local()
        else:
            self._duck_con = None
        self._keys_built = True

    def _duck_prefilter(
        self, fq: str, lo_len: int, hi_len: int, max_ocr_ns: float, base_max_ratio: float,
    ) -> tuple[str, ...]:
        """Thread-safe exact DuckDB C++ Damerau-Levenshtein pre-filter over unique lexicon keys."""
        ckey = (fq, lo_len, hi_len, max_ocr_ns, base_max_ratio)
        with self._duck_cache_lock:
            cached = self._duck_cache.get(ckey)
            if cached is not None:
                self._duck_cache.move_to_end(ckey)
                return cached
        cur = getattr(self._duck_tl, "cur", None)
        if cur is None:
            assert self._duck_con is not None
            cur = self._duck_con.cursor()
            self._duck_tl.cur = cur
        rows = cur.execute(
            _DUCK_PREFILTER_SQL,
            [fq, len(fq), _lig_count(fq), lo_len, hi_len, max_ocr_ns, base_max_ratio],
        ).fetchall()
        res = tuple(r[0] for r in rows)
        with self._duck_cache_lock:
            self._duck_cache[ckey] = res
            if len(self._duck_cache) > 8192:
                self._duck_cache.popitem(last=False)
        return res

    def collector_date_prior(
        self, collector: str = "", date: str = "",
    ) -> tuple[EmpiricalPrior, tuple[float, float]] | None:
        """Return `(EmpiricalPrior, (centroid_lat, centroid_lon))` when the same collector has
        a geographically coherent exact-day itinerary (`YYYY-MM-DD`)."""
        col_k = _norm_collector(collector)
        dt_k = _exact_iso_date(date)
        if not col_k or not dt_k:
            return None
        ctr = self.collector_date_regions.get((col_k, dt_k))
        pts = self.collector_date_points.get((col_k, dt_k))
        if not ctr or not pts:
            return None
        tot = sum(ctr.values())
        reg, cnt = ctr.most_common(1)[0]
        if len(ctr) > 1 and cnt / tot < 0.80:
            return None
        clat = sum(p[0] for p in pts) / len(pts)
        clon = sum(p[1] for p in pts) / len(pts)
        reg_name = _admin1_names().get(reg, f"{reg[0]}/{reg[1]}")
        label = (
            f"{reg_name} ({cnt / tot:.0%}) on {dt_k} across {tot} "
            f"corroborated collector-date {'locality' if tot == 1 else 'localities'}"
        )
        return EmpiricalPrior(regions=(reg,), label=label, scope="collector_date"), (clat, clon)

    def active_prior(
        self,
        collector: str = "",
        headings: list[str] | tuple[str, ...] = (),
        date: str = "",
    ) -> EmpiricalPrior | None:
        """Return an active empirical regional prior iff the dataset (or collector-date /
        series / collector group) is genuinely geographically concentrated. Returns None on
        dispersed/global datasets."""
        # 0. Exact-day collector itinerary prior (most specific when available).
        cd = self.collector_date_prior(collector=collector, date=date)
        if cd is not None:
            return cd[0]
        # 1. Dataset-wide concentration check.
        if self.total_high >= MIN_CORPUS_RECORDS and self.region_counts:
            top = self.region_counts.most_common(3)
            top1_share = top[0][1] / self.total_high
            top2_share = sum(c for _, c in top[:2]) / self.total_high
            if top1_share >= TOP1_CONCENTRATION:
                active = tuple(
                    r for r, cnt in top[:2]
                    if cnt / self.total_high >= MIN_ACTIVE_REGION_SHARE
                    and (r == top[0][0] or top1_share < 0.75)
                )
                return EmpiricalPrior(
                    regions=active,
                    label=_format_prior_label(active, self.region_counts, self.total_high, "dataset"),
                    scope="dataset",
                )
            if (len(top) >= 2 and top2_share >= TOP2_CONCENTRATION
                    and top[1][1] / self.total_high >= 0.15):
                active = (top[0][0], top[1][0])
                return EmpiricalPrior(
                    regions=active,
                    label=_format_prior_label(active, self.region_counts, self.total_high, "dataset"),
                    scope="dataset",
                )
        # 2. Non-institutional series heading sub-prior (for multi-region / global collections).
        for h in headings:
            if not h or _INSTITUTION_HEADING_RE.search(h):
                continue
            ctr = self.heading_regions.get(fold(h))
            if ctr:
                tot = sum(ctr.values())
                if tot >= MIN_GROUP_RECORDS:
                    reg, cnt = ctr.most_common(1)[0]
                    if cnt / tot >= GROUP_CONCENTRATION:
                        return EmpiricalPrior(
                            regions=(reg,),
                            label=_format_prior_label((reg,), ctr, tot, "heading"),
                            scope="heading",
                        )
        # 3. Collector sub-prior (for multi-region / global collections).
        col_k = _norm_collector(collector)
        if col_k:
            ctr = self.collector_regions.get(col_k)
            if ctr:
                tot = sum(ctr.values())
                if tot >= max(MIN_GROUP_RECORDS, 10):
                    reg, cnt = ctr.most_common(1)[0]
                    if cnt / tot >= GROUP_CONCENTRATION:
                        return EmpiricalPrior(
                            regions=(reg,),
                            label=_format_prior_label((reg,), ctr, tot, "collector"),
                            scope="collector",
                        )
        return None

    def summary(self) -> str:
        prior = self.active_prior()
        p_txt = prior.label if prior else "dispersed (regional prior inactive)"
        return (
            f"CorpusIndex(high={self.total_high}, lexicon={len(self.entries)}, prior={p_txt})"
        )

    def lookup(
        self,
        raw_span: str,
        *,
        allowed_regions: set[tuple[str, str]] | None = None,
        allowed_ccs: set[str] | None = None,
        blocked_regions: set[tuple[str, str]] | None = None,
        heading_anchors: list[Candidate] | None = None,
        anchor_peers: list[Candidate] | None = None,
        collector: str = "",
    ) -> list[LexiconHit]:
        """Match `raw_span` against the high-confidence dataset lexicon (exact first, then tight
        OCR-weighted fuzzy), returning spatially-clustered representatives sorted best-first."""
        self.build_keys()
        cleaned = _clean_fragment(raw_span)
        if not cleaned:
            return []
        q_key = index.query_keys([cleaned])[0][0]
        if not q_key or sum(ch.isalpha() for ch in q_key) < 4:
            return []

        vocab = features.vocabulary()
        admin_names = _admin_unit_names()
        macro_names = _macro_geo_names()
        # Reject bare single generic feature words ('monte', 'valle', 'capo', 'isola'),
        # standalone directional adjectives ('settentrionale'), and macro-geographic names
        # (countries, continents, macro-regions, ADM1) — those are never fine microsites.
        q_toks = q_key.split()
        if len(q_toks) == 1 and (q_toks[0] in vocab.first or q_toks[0] in _DIRECTION_WORDS):
            return []
        if q_key in macro_names or q_key in admin_names:
            return []

        is_doubtful = ("*" in raw_span) or ("!" in raw_span)

        # Build query variants: literal, abbreviation-expanded, 'I.'/'Rif.', core, spaceless.
        exact_queries: list[str] = [q_key]
        raw_clean = raw_span.replace("*", "").strip()
        for pat, head_w in (
            (r"^\s*I\.\s+(.+)$", "isola"),
            (r"^\s*Rif\.\s+(.+)$", "rifugio"),
        ):
            m_pa = re.match(pat, raw_clean, re.I if head_w == "rifugio" else 0)
            if m_pa:
                rk = index.query_keys([m_pa.group(1)])[0][0]
                if len(rk) >= 3:
                    exp_pa = f"{head_w} {rk}"
                    if exp_pa not in exact_queries:
                        exact_queries.append(exp_pa)
        for exp in _expand_abbrevs(q_key):
            if exp not in exact_queries:
                exact_queries.append(exp)
            for exp2 in _expand_abbrevs(exp):
                if exp2 not in exact_queries:
                    exact_queries.append(exp2)

        # Extract leading geographic head(s) & proper cores across expanded query forms
        # (so 'Isolotto S. Simone' -> 'isolotto san simone' -> core 'san simone' with head 'isolotto').
        q_heads: tuple[str, ...] = ()
        core_queries: list[str] = []
        spaceless_queries: list[str] = []
        for eq in reversed(exact_queries):
            eh, ep = _split_heads(eq, vocab)
            if eh and not q_heads:
                q_heads = eh
            if ep != eq and len(ep) >= 6 and ep not in admin_names and ep not in core_queries:
                core_queries.append(ep)
            etoks = eq.split()
            # Never glue a 1-letter abbreviation ('s andoro' -> 'sandoro') into a spaceless key.
            if len(etoks) >= 2 and all(len(t) >= 2 for t in etoks):
                sp = eq.replace(" ", "")
                if len(sp) >= 7 and sp not in spaceless_queries:
                    spaceless_queries.append(sp)

        def _compatible(c: Candidate) -> bool:
            if allowed_ccs and c.cc not in allowed_ccs:
                return False
            if allowed_regions and (c.cc, c.admin1) not in allowed_regions:
                return False
            if blocked_regions and (c.cc, c.admin1) in blocked_regions:
                return False
            if heading_anchors and any(
                gap_km(c, h) > route.HEADING_SPLIT_KM for h in heading_anchors
            ):
                return False
            if anchor_peers and all(
                gap_km(c, peer) > route.HEADING_SPLIT_KM for peer in anchor_peers
            ):
                return False
            return True

        # 1. Exact lexicon matches (canonical name, clean verbatim span, or >=6-char core).
        exact_hits: list[LexiconHit] = []
        seen_gids: set[int] = set()
        for eq in exact_queries:
            for ent, ekind, e_heads in self._exact_map.get(eq, ()):
                if ent.candidate.geonameid in seen_gids or not _compatible(ent.candidate):
                    continue
                if ekind == "core" and not _heads_compatible(q_heads, e_heads, vocab):
                    continue
                seen_gids.add(ent.candidate.geonameid)
                exact_hits.append(LexiconHit(ent, eq, "exact", 0.0, 0.0, True))
        if not exact_hits:
            for cq in core_queries:
                for ent, _ekind, e_heads in self._exact_map.get(cq, ()):
                    if ent.candidate.geonameid in seen_gids or not _compatible(ent.candidate):
                        continue
                    if not _heads_compatible(q_heads, e_heads, vocab):
                        continue
                    seen_gids.add(ent.candidate.geonameid)
                    exact_hits.append(LexiconHit(ent, cq, "core", 0.0, 0.0, True))
        if not exact_hits:
            for sq in spaceless_queries:
                for ent, _ekind, e_heads in self._exact_map.get(sq, ()):
                    if ent.candidate.geonameid in seen_gids or not _compatible(ent.candidate):
                        continue
                    if not _heads_compatible(q_heads, e_heads, vocab):
                        continue
                    seen_gids.add(ent.candidate.geonameid)
                    exact_hits.append(LexiconHit(ent, sq, "spaceless", 0.0, 0.0, True))
        if exact_hits:
            return _dedup_clusters(exact_hits, anchor_peers, collector)

        # 2. Tight OCR-weighted fuzzy match against the compact high-confidence lexicon.
        # Each tuple: `(query_str, q_kind, proper_query_str)`.
        fuzzy_queries: list[tuple[str, str, str]] = []
        seen_fq: set[str] = set()
        for eq in exact_queries:
            if len(eq) >= 5 and eq not in seen_fq:
                _, ep = _split_heads(eq, vocab)
                seen_fq.add(eq)
                fuzzy_queries.append((eq, "exact", ep))
        for cq in core_queries:
            if len(cq) >= 6 and cq not in seen_fq:
                seen_fq.add(cq)
                fuzzy_queries.append((cq, "core", cq))
        for sq in spaceless_queries:
            if len(sq) >= 7 and sq not in seen_fq:
                seen_fq.add(sq)
                # Preserve proper core if the query has a leading head word (prevents
                # 'punta malesa' -> 'puntamalesa' bypassing shared-head checks against 'puntatalesi').
                q_prop_sq = core_queries[0] if (q_heads and core_queries) else sq
                fuzzy_queries.append((sq, "spaceless", q_prop_sq))
        if not fuzzy_queries:
            return []

        # Wildcard regex check when `!` marks illegible letter(s) inside the raw span.
        bang_re = None
        if "!" in raw_span:
            parts = [fold(p) for p in re.split(r"!+", raw_span.replace("*", "").strip())]
            if sum(len(p) for p in parts) >= 3:
                bang_re = re.compile(".*".join(re.escape(p) for p in parts))

        raw_hits: dict[int, LexiconHit] = {}
        for fq, q_kind, q_proper in fuzzy_queries:
            is_derived = q_kind != "exact"
            qlen = len(fq)
            max_len_diff = max(2, min(4, qlen // 3))
            # Tighter length-calibrated ratio budget; doubtful (* / !) long spans get a small margin.
            base_max_ratio = 0.20 if qlen < 7 else (0.25 if is_doubtful else 0.22)
            lo_len = max(5, qlen - max_len_diff)
            hi_len = qlen + max_len_diff
            buckets: list[list[tuple[str, int, str, tuple[str, ...], str, bool]]] = []
            if allowed_regions:
                for cc_r, a1_r in allowed_regions:
                    for ln in range(lo_len, hi_len + 1):
                        b = self._fuzzy_by_reg_len.get((cc_r, a1_r, ln))
                        if b:
                            buckets.append(b)
            elif allowed_ccs:
                for cc_c in allowed_ccs:
                    for ln in range(lo_len, hi_len + 1):
                        b = self._fuzzy_by_cc_len.get((cc_c, ln))
                        if b:
                            buckets.append(b)
            else:
                for ln in range(lo_len, hi_len + 1):
                    b = self._fuzzy_by_len.get(ln)
                    if b:
                        buckets.append(b)
            total_items = sum(len(b) for b in buckets)
            if self._duck_con is not None and total_items >= 150:
                max_ocr_ns = 2.2 if is_doubtful else 2.0
                cand_keys = self._duck_prefilter(fq, lo_len, hi_len, max_ocr_ns, base_max_ratio)
                buckets = [self._fuzzy_by_key[k] for k in cand_keys]
            for bucket in buckets:
                for lk, gid, kind, e_heads, lk_proper, is_singleton in bucket:
                    if is_derived and kind in ("core", "spaceless") and len(lk) < 6:
                        continue
                    # Never match two derived spaceless forms against each other (their normal
                    # spaced forms are already compared with full shared-prefix checking).
                    if q_kind == "spaceless" and kind == "spaceless":
                        continue
                    if not _heads_compatible(q_heads, e_heads, vocab):
                        continue
                    ent = self.entries[gid]
                    if not _compatible(ent.candidate):
                        continue
                    if bang_re is not None and not bang_re.search(lk):
                        # Allow up to 1 extra OCR edit outside the `!` gap only for long names.
                        if qlen < 8:
                            continue
                    min_full = max(1, min(qlen, len(lk)))
                    max_ocr = 1.0 if is_singleton else (
                        2.2 if (is_doubtful and min_full >= 9) else 2.0
                    )
                    max_ratio = 0.16 if is_singleton else base_max_ratio
                    cost_cap = min(max_ocr, max_ratio * min_full)
                    ocr = search.ocr_distance(fq, lk, max_cost=cost_cap + 0.01)
                    if ocr > max_ocr:
                        continue
                    ratio = ocr / min_full
                    if ratio > max_ratio:
                        continue
                    # Prevent shared-head dilution ('monte ortu' vs 'monte oddeu' or Latin/foreign
                    # shared leading words like 'insula linosa' vs 'insula pianosa'): check
                    # distinguishing proper cores / suffix tokens too.
                    fq_toks = fq.split()
                    lk_toks = lk.split()
                    shared_pref = 0
                    if len(fq_toks) >= 2 and len(lk_toks) >= 2:
                        while (
                            shared_pref < min(len(fq_toks), len(lk_toks)) - 1
                            and fq_toks[shared_pref] == lk_toks[shared_pref]
                        ):
                            shared_pref += 1
                    check_proper = (
                        (q_proper != fq or lk_proper != lk or shared_pref > 0)
                        and (kind != "spaceless" or bool(q_heads and e_heads))
                    )
                    if check_proper:
                        if shared_pref > 0 and q_proper == fq and lk_proper == lk:
                            qp_cmp = " ".join(fq_toks[shared_pref:])
                            lp_cmp = " ".join(lk_toks[shared_pref:])
                        else:
                            qp_cmp, lp_cmp = q_proper, lk_proper
                        min_prop = max(1, min(len(qp_cmp), len(lp_cmp)))
                        prop_ocr = search.ocr_distance(qp_cmp, lp_cmp, max_cost=max_ocr + 0.01)
                        prop_ratio = prop_ocr / min_prop
                        if min_prop <= 5:
                            if prop_ocr > (1.0 if is_doubtful else 0.60) or prop_ratio > 0.20:
                                continue
                        else:
                            prop_max_r = (
                                0.16 if is_singleton else (0.25 if is_doubtful else 0.22)
                            )
                            if prop_ocr > max_ocr or prop_ratio > prop_max_r:
                                continue
                        # Record the stricter proper ratio for ranking when heads were shared.
                        ratio = max(ratio, prop_ratio)
                    elif min_full <= 5 and ocr > (1.0 if is_doubtful else 0.60):
                        continue
                    prev = raw_hits.get(gid)
                    if prev is None or (ratio, ocr) < (prev.ratio, prev.ocr_cost):
                        raw_hits[gid] = LexiconHit(ent, lk, kind, ocr, ratio, False)

        if not raw_hits:
            return []
        return _dedup_clusters(list(raw_hits.values()), anchor_peers, collector)


def _hit_sort_key(
    h: LexiconHit,
    anchor_peers: list[Candidate] | None,
    collector: str,
) -> tuple:
    col_k = _norm_collector(collector)
    same_col = 0 if (col_k and h.entry.collectors.get(col_k, 0) > 0) else 1
    near_peer = (
        0 if (anchor_peers and any(gap_km(h.entry.candidate, p) <= route.CORROBORATE_KM for p in anchor_peers))
        else 1
    )
    # Frequency-aware effective ratio: a 50x more frequent recurring locality in the dataset
    # breaks narrow string-distance ties cleanly (e.g. 'Monti del Gennargentu' freq=208 vs a
    # 4-record namesake peak 100 km away).
    freq_bonus = 0.015 * min(4.0, math.log10(max(1, h.entry.n_localities) + 1))
    eff_ratio = round(h.ratio - freq_bonus, 4)
    return (not h.exact, near_peer, eff_ratio, same_col, -h.entry.n_localities, h.ocr_cost,
            h.entry.candidate.geonameid)


def _dedup_clusters(
    hits: list[LexiconHit],
    anchor_peers: list[Candidate] | None,
    collector: str,
) -> list[LexiconHit]:
    ordered = sorted(hits, key=lambda h: _hit_sort_key(h, anchor_peers, collector))
    out: list[LexiconHit] = []
    for h in ordered:
        c = h.entry.candidate
        if any(km_between(c.lat, c.lon, o.entry.candidate.lat, o.entry.candidate.lon) <= 15.0
               for o in out):
            continue
        out.append(h)
    return out


def _has_explicit_outside_anchor(
    parse: Parse,
    geo,
    hints: Hints | None,
    prior_regions: set[tuple[str, str]],
) -> bool:
    """True when the label explicitly names a geographic scope outside `prior_regions`
    (curator cover, non-institutional series heading, exact ADM1/ADM2/PCLI unit, or >= 2
    mutually corroborated exact non-alias places). Never overridden by an empirical prior."""
    if not prior_regions:
        return False
    prior_ccs = {cc for cc, _ in prior_regions}

    # 1. Curator-verified cover folder outside prior.
    if hints and hints.cover and hints.cover.active():
        cov_a1 = hints.cover_admin1()
        if cov_a1 and not (cov_a1 & prior_regions):
            return True
        cov_ccs = hints.cover_countries_allowed()
        if cov_ccs and not (cov_ccs & prior_ccs):
            return True

    # 2. Non-institutional series heading anchor outside prior.
    for h_anc in geo.heading_anchors:
        a1, _, _ = candidate_admin(h_anc)
        if h_anc.cc and h_anc.cc not in prior_ccs:
            return True
        if h_anc.cc and a1 and (h_anc.cc, a1) not in prior_regions:
            return True

    # 3. Explicit exact non-alias Country / ADM1 / ADM2 unit (excluding ambiguous 2–3 letter
    #    codes like '(SA)' which may be historic regional abbreviations).
    place_by_text = {p.text: p for p in parse.places}
    for text, c in geo.places:
        if c is None or text in geo.heading_places:
            continue
        if _SHORT_CODE_RE.match(text.strip("()*. ")):
            continue
        if c.method == "exact" and not c.alias and (is_unit(c) or c.fcode in COUNTRY_CODES):
            a1, _, _ = candidate_admin(c)
            if c.fcode in COUNTRY_CODES and c.cc and c.cc not in prior_ccs:
                return True
            if c.cc and a1 and (c.cc, a1) not in prior_regions:
                return True

    # 4. Two or more mutually corroborated exact non-alias non-unit places outside prior
    #    (e.g. 'Monte Morello' + 'Cercina', 'Portoferraio' + 'Porto Azzurro').
    outside_exact: list[Candidate] = []
    for text, c in geo.places:
        if c is None or text in geo.heading_places or is_unit(c) or c.fcode in COUNTRY_CODES:
            continue
        p_obj = place_by_text.get(text)
        if p_obj is not None and (p_obj.doubtful or "*" in text or "!" in text):
            continue
        if c.method == "exact" and not c.alias:
            a1, _, _ = candidate_admin(c)
            if c.cc and ((c.cc not in prior_ccs) or (a1 and (c.cc, a1) not in prior_regions)):
                outside_exact.append(c)
    for i, a in enumerate(outside_exact):
        for b in outside_exact[i + 1:]:
            if a.cc == b.cc and gap_km(a, b) <= route.CORROBORATE_KM:
                return True
    return False


def _extract_unparsed_fragments(parse: Parse) -> list[str]:
    """Extract salient unparsed text chunks (outside habitat, elevations, heading, and already
    parsed places) when a garbled label left a recurring dataset toponym completely unparsed."""
    rem = parse.label
    for chunk in (
        *(parse.heading or ()),
        *(parse.habitat or ()),
        *(e.text for e in (parse.elevations or ())),
        *(p.text for p in (parse.places or ())),
        *(parse.unresolved or ()),
    ):
        if chunk:
            rem = rem.replace(chunk, " , ")
    out: list[str] = []
    # Split on clause punctuation while keeping geographic abbreviations ('V. Ambro',
    # 'M. Vettore', 'S. Pietro', 'I. Ruja') attached to the following word.
    for piece in re.split(r"[,;:()\[\]/–—]+|(?<!\b[A-Za-z])\.", rem):
        cleaned = _clean_fragment(piece)
        if len(fold(cleaned)) >= 5 and cleaned not in out:
            out.append(cleaned)
    return out


def _site_in_regions(geo, regions: set[tuple[str, str]]) -> bool:
    if geo.point is None or not geo.point.on or not regions:
        return False
    site = geo.point.on[0]
    a1, _, _ = candidate_admin(site)
    return bool(site.cc and a1 and (site.cc, a1) in regions)


def should_rerun(
    parse: Parse,
    geo,
    corpus: CorpusIndex | None = None,
    hints: Hints | None = None,
    collector: str = "",
    date: str = "",
) -> bool:
    """True when a Stage 2 record is eligible for Stage 3 corpus self-consistency."""
    if not parse.ok:
        return False
    if geo.status == "accepted" and geo.confidence == "high" and not parse.unresolved:
        has_garb_heading = any(
            h and ("!" in h or "*" in h) and not _INSTITUTION_HEADING_RE.search(h)
            for h in (parse.heading or ())
        )
        if has_garb_heading and not geo.heading_anchors:
            return True
        if corpus is not None and geo.point is not None and geo.point.on:
            site = geo.point.on[0]
            non_unit_found = [
                c for t, c in geo.places
                if c is not None and not is_unit(c) and t not in geo.heading_places
            ]
            # Exact-day collector itinerary: an unanchored single-place homonym (even a
            # municipality) landing >80 km from the collector's exact-day anchor region is
            # eligible for review-routed itinerary disambiguation.
            cd = corpus.collector_date_prior(collector=collector, date=date)
            if cd is not None:
                cd_prior, (clat, clon) = cd
                cd_regions = set(cd_prior.regions)
                if (len(non_unit_found) <= 1
                        and not _site_in_regions(geo, cd_regions)
                        and not _has_explicit_outside_anchor(parse, geo, hints, cd_regions)
                        and km_between(site.lat, site.lon, clat, clon) > ITINERARY_COHERENCE_KM):
                    return True
            prior = corpus.active_prior(headings=parse.heading)
            if prior is not None:
                prior_regions = set(prior.regions)
                if (not _site_in_regions(geo, prior_regions)
                        and not _has_explicit_outside_anchor(parse, geo, hints, prior_regions)):
                    _muni = ("PPLC", "PPLA", "PPLA2", "PPLA3", "ADM3")
                    if geo.foreign or (len(non_unit_found) <= 1 and site.fcode not in _muni):
                        return True
        return False
    return True


def _recover_via_lexicon(
    locator,
    parse: Parse,
    geo,
    hints: Hints | None,
    cands_by_text: dict[str, list[Candidate]],
    corpus: CorpusIndex,
    prior: EmpiricalPrior | None,
    outside_anchor: bool,
    collection: str | None,
    collector: str,
    date: str,
) -> bool:
    """Pass 3A: match unmatched, `unresolved`, weak/out-of-prior, or unparsed spans against
    the dataset's high-confidence toponym lexicon."""
    if not corpus.entries:
        return False

    prior_regions = set(prior.regions) if prior else set()
    place_by_text = {p.text: p for p in parse.places}

    # Determine locked spatial context from explicit exact units/countries on the label
    # (excluding short 2–3 letter codes when no other exact place corroborates them).
    allowed_regions: set[tuple[str, str]] = set()
    allowed_ccs: set[str] = set()
    locked_units: list[Candidate] = []
    for text, c in geo.places:
        if c is None or text in geo.heading_places:
            continue
        if _SHORT_CODE_RE.match(text.strip("()*. ")):
            continue
        is_exact_country = c.method == "exact" and c.fcode in COUNTRY_CODES
        is_exact_unit = c.method == "exact" and not c.alias and is_unit(c)
        if is_exact_country or is_exact_unit:
            locked_units.append(c)
            a1, _, _ = candidate_admin(c)
            if c.cc:
                allowed_ccs.add(c.cc)
            if c.cc and a1 and c.fcode not in COUNTRY_CODES:
                allowed_regions.add((c.cc, a1))

    # Also lock `allowed_ccs` from any explicit unambiguous country name/exonym on the label
    # (e.g. 'China', 'Libia', 'Ceylon') even if Stage 2 dropped it or matched a non-country.
    ckeys = _country_keys()
    for p in parse.places:
        if p.text in geo.heading_places or p.doubtful or "*" in p.text or "!" in p.text:
            continue
        if _SHORT_CODE_RE.match(p.text.strip("()*. ")):
            continue
        pk = index.query_keys([_clean_fragment(p.text)])[0][0]
        ccs = ckeys.get(pk)
        if ccs and len(ccs) == 1:
            allowed_ccs.update(ccs)

    # Respect curator cover country scope when the label itself did not lock a country.
    if not allowed_ccs and hints is not None and hints.cover and hints.cover.active():
        cov_ccs = hints.cover_countries_allowed()
        if cov_ccs:
            allowed_ccs.update(cov_ccs)

    # If the label has an explicit outside anchor, restrict lexicon lookup to its region/country.
    if outside_anchor and not allowed_regions and geo.point is not None and geo.point.on:
        sa1, _, _ = candidate_admin(geo.point.on[0])
        if geo.point.on[0].cc and sa1:
            allowed_regions.add((geo.point.on[0].cc, sa1))
        elif geo.point.on[0].cc:
            allowed_ccs.add(geo.point.on[0].cc)

    # Identify clean already-resolved non-unit exact anchors on the label (that are NOT
    # contradicted / outside-prior-unanchored).
    anchor_peers: list[Candidate] = []
    for text, c in geo.places:
        if c is None or text in geo.heading_places or is_unit(c) or c.fcode in COUNTRY_CODES:
            continue
        p_obj = place_by_text.get(text)
        if p_obj is not None and (p_obj.doubtful or "*" in text or "!" in text):
            continue
        if c.method == "exact":
            a1, _, _ = candidate_admin(c)
            if prior_regions and not outside_anchor and (c.cc, a1) not in prior_regions:
                continue
            if not geo.discarded_conflicts:
                anchor_peers.append(c)

    # Collect target spans to probe against `corpus.entries`.
    # Each target is `(span_key, raw_span, is_existing_place)`.
    targets: list[tuple[str, str, bool]] = []
    seen_t: set[str] = set()

    for text, c in geo.places:
        if text in geo.heading_places:
            continue
        if _SHORT_CODE_RE.match(text.strip("()*. ")):
            continue
        p_obj = place_by_text.get(text)
        doubtful = p_obj is not None and (p_obj.doubtful or "*" in text or "!" in text)
        needs_probe = False
        if c is None:
            needs_probe = True
        elif c.method in geometry.WEAK or doubtful:
            needs_probe = True
        elif prior_regions and not outside_anchor:
            a1, _, _ = candidate_admin(c)
            if (c.cc, a1) not in prior_regions:
                needs_probe = True
        elif geo.foreign and not route.corroborated(
            c, [o for t2, o in geo.places if o is not None and t2 != text], exact_only=True
        ):
            needs_probe = True
        if needs_probe and text not in seen_t:
            seen_t.add(text)
            targets.append((text, text, True))

    for u in parse.unresolved:
        for piece in re.split(r"[,;()]+", u):
            p_clean = piece.strip()
            if len(fold(_clean_fragment(p_clean))) >= 5 and p_clean not in seen_t:
                seen_t.add(p_clean)
                targets.append((p_clean, p_clean, False))

    unanchored_outside = (
        bool(prior_regions) and not outside_anchor and not _site_in_regions(geo, prior_regions)
    )
    if (geo.status == "abstained" or geo.confidence in ("low", "very_low") or not parse.places
            or (unanchored_outside and len(parse.places) <= 1)):
        for frag in _extract_unparsed_fragments(parse):
            if frag not in seen_t:
                seen_t.add(frag)
                targets.append((frag, frag, False))

    if not targets:
        return False

    unanchored_label = not (
        allowed_regions or allowed_ccs or anchor_peers or prior_regions or geo.heading_anchors
    )
    matched_hits: dict[str, list[LexiconHit]] = {}
    for span_key, raw_span, _ in targets:
        hits = corpus.lookup(
            raw_span,
            allowed_regions=allowed_regions or None,
            allowed_ccs=allowed_ccs or None,
            heading_anchors=geo.heading_anchors or None,
            anchor_peers=anchor_peers or None,
            collector=collector,
        )
        if unanchored_label:
            # On completely unanchored labels (no country, region, cover, heading, peer, or prior),
            # require a genuinely recurring dataset locality (n_localities >= 2) and reject exact
            # multi-country homonyms in GeoNames (e.g. 'Baden' in AT/DE/CH).
            raw_cc_n = _exact_country_count(raw_span)
            hits = [
                h for h in hits
                if h.entry.n_localities >= 2
                and raw_cc_n < 2
                and _exact_country_count(h.entry.candidate.name) < 2
            ]
        if not hits:
            continue
        # If multiple distant clusters matched with a narrow tie and no judge, do not guess.
        if len(hits) >= 2 and not hits[0].exact:
            r0, r1 = hits[0].ratio, hits[1].ratio
            f0, f1 = hits[0].entry.n_localities, hits[1].entry.n_localities
            close_ratio = (r1 - r0) < 0.06
            no_freq_dom = f0 < 5 * max(1, f1)
            if close_ratio and no_freq_dom and locator.judge is None:
                continue
        matched_hits[span_key] = hits[:3]

    if not matched_hits:
        return False

    # Filter out trivial no-ops where every matched lexicon hit already equals the existing site.
    existing_map = {t: c for t, c in geo.places if c is not None}
    meaningful = False
    for sk, hs in matched_hits.items():
        cur = existing_map.get(sk)
        if cur is None or cur.geonameid != hs[0].entry.candidate.geonameid:
            meaningful = True
            break
    if not meaningful:
        return False

    # Build grounded candidate pools merging lexicon hits with existing clean places.
    work_places: list[Place] = list(parse.places)
    existing_texts = {p.text for p in work_places}
    for sk in matched_hits:
        if sk not in existing_texts:
            work_places.append(Place(sk, _clean_fragment(sk) or sk, "as_written",
                                     "*" in sk or "!" in sk))
            existing_texts.add(sk)
    work_parse = replace(parse, places=work_places)

    # Drop any ambiguous 2-letter code (e.g. '(SA)' -> Salerno) if a strong lexicon match
    # lands in a different region/province of the same country!
    lex_regions = {
        (h.entry.candidate.cc, h.entry.candidate.admin1)
        for hs in matched_hits.values() for h in hs[:1]
        if h.entry.candidate.cc and h.entry.candidate.admin1
    }

    merged_cands: list[list[Candidate]] = []
    merged_by_text: dict[str, list[Candidate]] = {}
    hit_by_gid: dict[tuple[str, int], LexiconHit] = {}
    for p in work_parse.places:
        if p.text in matched_hits:
            cs: list[Candidate] = []
            for h in matched_hits[p.text]:
                base_c = h.entry.candidate
                # Set honest method/ocr_cost on a copy so scoring & routing see provenance.
                injected = replace(
                    base_c,
                    method="exact" if h.exact else "fuzzy",
                    edits=0 if h.exact else max(1, round(h.ocr_cost)),
                    ocr_cost=0.0 if h.exact else h.ocr_cost,
                    context=1 if (prior_regions and (base_c.cc, base_c.admin1) in prior_regions)
                    else min(base_c.context, 2),
                )
                cs.append(injected)
                hit_by_gid[(p.text, injected.geonameid)] = h
        elif (
            _SHORT_CODE_RE.match(p.text.strip("()*. "))
            and p.text in existing_map
            and lex_regions
            and (existing_map[p.text].cc, existing_map[p.text].admin1) not in lex_regions
        ):
            # Suppress contradicting short code ('SA' = Salerno contradicting 'Badde Salighes' IT/14).
            cs = []
        elif p.text in existing_map and existing_map[p.text].method in ("exact", "core"):
            c_ex = existing_map[p.text]
            a1, _, _ = candidate_admin(c_ex)
            # If the old place was an uncorroborated weak/out-of-prior match (e.g. 'Balloi'
            # or 'Pales') that contradicts the new lexicon hit, let `choose()` drop it.
            if (not is_unit(c_ex) and prior_regions and not outside_anchor
                    and (c_ex.cc, a1) not in prior_regions):
                cs = [c_ex]
            else:
                cs = [c_ex]
        elif p.text in geo.heading_places and cands_by_text.get(p.text):
            cs = list(cands_by_text[p.text][:4])
        else:
            raw_cs = list(cands_by_text.get(p.text, []))
            if prior_regions and not outside_anchor and lex_regions & prior_regions:
                # Never let an uncorroborated weak out-of-prior guess ('Balloi' in Liguria,
                # 'Pales' in Friuli) outscore a recurring high-confidence dataset locality.
                cs = [
                    c for c in raw_cs
                    if not (c.method in geometry.WEAK
                            and (c.cc, candidate_admin(c)[0]) not in prior_regions)
                ]
            else:
                cs = raw_cs
        merged_cands.append(cs)
        merged_by_text[p.text] = cs

    lo, hi = geo.elevation
    mid = geometry.scoring_elevation(lo, hi)
    spans = geometry.span_pairs([p.text for p in work_parse.places], work_parse.relations)
    cov_a1 = hints.cover_admin1() if hints else None
    ch = choose(merged_cands, mid, span_pairs=spans, cover_admin1=cov_a1)
    options = locator._rank_localities(work_parse, ch, merged_by_text, geo.heading_places)
    if not options:
        return False

    best, pt = options[0].payload
    new_margin = (
        options[0].payload[0].score - options[1].payload[0].score
        if len(options) >= 2 else None
    )

    # If two distinct lexicon sites are a close call and judge is available, let judge decide.
    if (len(options) >= 2 and new_margin is not None and new_margin < CLOSE_MARGIN
            and locator.judge is not None):
        verdict = locator.judge.ask_locality(
            parse.label, options, collector=collector, date=date, collection=collection,
            cover_label=hints.cover.label if hints and hints.cover else "",
            empirical_label=prior.label if prior else "",
        )
        if verdict.choice is None:
            return False
        best, pt = verdict.choice.payload
        geo.judged = verdict

    chosen_pairs = [
        (p.text, c) for p, c in zip(work_parse.places, best.chosen, strict=True)
        if c is not None or p.text not in geo.heading_places
    ]
    if pt.replacements:
        chosen_pairs = [(t, pt.replacements.get(t, c)) for t, c in chosen_pairs]

    # Verify at least one lexicon hit was actually selected in the final point or combination.
    used_hits: list[tuple[str, LexiconHit]] = []
    for t, c in chosen_pairs:
        if c is not None and (t, c.geonameid) in hit_by_gid:
            used_hits.append((t, hit_by_gid[(t, c.geonameid)]))
    if not used_hits:
        return False

    # Spatial guard: respect any locked explicit exact ADM1/ADM2 unit on the label.
    if locked_units and any(contains(u, s) is False for u in locked_units for s in pt.on):
        return False
    if geo.heading_anchors and any(
        gap_km(s, h) > route.HEADING_SPLIT_KM for h in geo.heading_anchors for s in pt.on
    ):
        return False

    # Verify genuine improvement over the previous Stage 2 result.
    improved = False
    if geo.status == "abstained" or geo.point is None:
        improved = True
    else:
        old_pt = geo.point
        old_site = old_pt.on[0]
        new_site = pt.on[0]
        # On a dispersed dataset (no active regional prior), never jump an already-located
        # site across countries onto an uncorroborated lexicon hit.
        if not prior_regions and old_site.cc and new_site.cc and old_site.cc != new_site.cc:
            new_others = [
                c for t, c in chosen_pairs
                if c is not None and c is not new_site and t not in geo.heading_places
            ]
            if not route.corroborated(new_site, new_others):
                return False
        old_in_prior = _site_in_regions(geo, prior_regions) if prior_regions else True
        new_a1, _, _ = candidate_admin(new_site)
        new_in_prior = bool(prior_regions and (new_site.cc, new_a1) in prior_regions)
        # 1. Escaped a coarse unit / > 50 km fallback onto a fine lexicon site.
        if (all(is_unit(c) for c in old_pt.on) or old_pt.radius_km > 50.0) and (
            not all(is_unit(c) for c in pt.on) and pt.radius_km < old_pt.radius_km * 0.8
        ):
            improved = True
        # 2. Moved an unanchored weak/out-of-prior/foreign site into the dataset's active prior.
        elif prior_regions and not outside_anchor and not old_in_prior and new_in_prior:
            improved = True
        # 3. Replaced a weak/discarded-conflict site with a recurring high-confidence dataset site.
        elif (old_site.method in geometry.WEAK or geo.discarded_conflicts
              or geo.confidence in ("low", "very_low")) and any(
                  h.entry.candidate.geonameid == new_site.geonameid for _, h in used_hits
              ):
            improved = True
        # 4. Matched an additional fine toponym that tightened the point cleanly.
        elif (new_site.geonameid != old_site.geonameid
              and pt.radius_km < old_pt.radius_km * 0.8
              and any(h.entry.candidate.geonameid == new_site.geonameid for _, h in used_hits)):
            improved = True
    if not improved:
        return False

    # Commit the grounded Stage 3 lexicon recovery!
    geo.path = "corpus_recovery"
    geo.places = chosen_pairs
    geo.point = pt
    geo.lat, geo.lon = pt.lat, pt.lon
    geo.radius_m = int(round(pt.radius_km * 1000, -1))
    geo.margin = new_margin
    geo.reasons = []
    geo.discarded_conflicts = []
    geo.pathway.append("corpus_recovery:lexicon")

    hit_desc = "; ".join(
        f"'{t}' -> {h.entry.candidate.name} (matched in {h.entry.n_localities} high-confidence "
        f"dataset localities, {'exact' if h.exact else f'ocr={h.ocr_cost:.1f}'})"
        for t, h in used_hits
    )
    geo.remarks.append(f"corpus lexicon recovery: {hit_desc}")

    route.decide(
        geo, work_parse, ch, best, merged_by_text, cover_admin1=cov_a1,
        external_anchor=all(h.exact for _, h in used_hits),
        focus=getattr(locator, "focus", route.DEFAULT_FOCUS),
    )

    # Mandatory review gate for every corpus-lexicon recovery (never auto-accepted).
    tag = f"matched recurring dataset locality ({hit_desc})"
    if tag not in geo.reasons:
        geo.reasons.insert(0, tag)
    geo.status = "review"
    all_tight = all(
        (h.exact or (h.ratio <= 0.16 and h.entry.n_localities >= 3)) for _, h in used_hits
    )
    if all_tight and geo.review_priority != "high" and geo.confidence not in ("low", "very_low"):
        geo.review_priority = "quick_confirm"
    else:
        geo.review_priority = "high"
    if geo.confidence == "high":
        geo.confidence = "medium"
    geo.confidence_reason = (
        f"{tag}; {geo.confidence_reason}"
        if geo.confidence_reason and tag not in geo.confidence_reason
        else tag
    )
    return True


def _recover_via_regional_prior(
    locator,
    parse: Parse,
    geo,
    hints: Hints | None,
    corpus: CorpusIndex,
    prior: EmpiricalPrior | None,
    outside_anchor: bool,
    collection: str | None,
    collector: str,
    date: str,
) -> bool:
    """Pass 3B: soft empirical regional prior for unanchored / ambiguous records lacking any
    explicit out-of-region anchor."""
    if prior is None or outside_anchor or not parse.places:
        return False
    # `retrieve()` ignores `empirical_regions` whenever an explicit curator `cover_admin1` is
    # already active, so re-running `_locate_standard()` with `empirical_regions` is a no-op.
    if hints is not None and hints.cover_admin1():
        return False
    prior_regions = set(prior.regions)
    already_in_prior = _site_in_regions(geo, prior_regions)

    # Guard 1B: never pull an already-accepted high-confidence exact match across an
    # administrative border when it is already corroborated by a series heading anchor
    # or an exact local partner on the same label.
    if geo.status == "accepted" and geo.confidence == "high" and geo.point and geo.point.on:
        old_site = geo.point.on[0]
        if old_site.method == "exact":
            others = [
                c for t, c in geo.places
                if c is not None and c is not old_site and t not in geo.heading_places
            ]
            heading_ok = any(
                gap_km(old_site, h) <= route.HEADING_SPLIT_KM
                for h in geo.heading_anchors
            )
            if heading_ok or route.corroborated(old_site, others, exact_only=True):
                return False

    # Trigger only when abstained, currently outside the dominant prior region(s), or in an
    # unresolved narrow-margin / foreign / low-confidence ambiguity.
    need_prior = (
        geo.status == "abstained"
        or geo.point is None
        or not already_in_prior
        or geo.foreign
        or (
            geo.confidence in ("low", "very_low")
            and (geo.margin is None or geo.margin < CLOSE_MARGIN)
        )
    )
    if not need_prior:
        return False

    emp_hints = Hints(
        heading=list(parse.heading),
        label=parse.label,
        collection=collection,
        cover=hints.cover if hints else None,
        empirical_regions=prior.regions,
        empirical_label=prior.label,
        focus=getattr(locator, "focus", route.DEFAULT_FOCUS),
    )
    new_geo, new_parse, _, _ = locator._locate_standard(
        parse, collection=collection, collector=collector, date=date,
        cover=hints.cover if hints else None, hints_override=emp_hints,
        require_regions=prior_regions,
        external_anchor=(prior.scope == "collector_date"),
    )
    if new_geo.status == "abstained" or new_geo.point is None or not new_geo.point.on:
        return False
    if not _site_in_regions(new_geo, prior_regions):
        return False

    # Guard 1A: never let a soft regional prior downgrade an exact fine Stage 2 site into
    # a non-exact / fuzzy spelling match across a border.
    if geo.point is not None and geo.point.on:
        old_site = geo.point.on[0]
        new_site = new_geo.point.on[0]
        if old_site.method == "exact" and not is_unit(old_site):
            new_span = next((t for t, x in new_geo.places if x is new_site), new_site.name)
            new_pl = next((p for p in new_parse.places if p.text == new_span), None)
            if new_site.method != "exact" or route.spelling(
                new_site,
                new_pl.reading if new_pl is not None else None,
                new_span,
                new_pl.query if new_pl is not None else "",
            ):
                return False

    # Require genuine improvement: escaped abstention, brought an unanchored out-of-prior
    # homonym into the dataset's dominant region, or tightened a coarse fallback.
    improved = (
        geo.status == "abstained"
        or geo.point is None
        or not already_in_prior
        or (geo.point.radius_km > 50.0 and new_geo.point.radius_km < geo.point.radius_km * 0.8)
    )
    if not improved:
        return False

    # Commit the grounded empirical-prior disambiguation (always routed to review!).
    geo.path = "corpus_recovery"
    geo.places = new_geo.places
    geo.point = new_geo.point
    geo.lat, geo.lon = new_geo.lat, new_geo.lon
    geo.radius_m = new_geo.radius_m
    geo.country = new_geo.country
    geo.foreign = new_geo.foreign
    geo.margin = new_geo.margin
    geo.judged = new_geo.judged
    geo.refinement_only = new_geo.refinement_only
    geo.discarded_conflicts = list(new_geo.discarded_conflicts)
    geo.elevation = new_geo.elevation
    geo.elevation_unit_missing = new_geo.elevation_unit_missing
    geo.reasons = list(new_geo.reasons)
    geo.remarks.extend(new_geo.remarks)
    geo.pathway.append("corpus_recovery:regional_prior")

    tag = f"disambiguated using dataset empirical regional prior ({prior.label})"
    if tag not in geo.reasons:
        geo.reasons.insert(0, tag)
    geo.remarks.append(tag)
    geo.status = "review"
    # Quick confirm if >= 2 corroborated non-unit places agree inside the prior region and no
    # high-risk flag was raised; otherwise high priority review.
    site = new_geo.point.on[0]
    others = [
        c for t, c in new_geo.places
        if c is not None and c is not site and t not in new_geo.heading_places
    ]
    if (route.corroborated(site, others) and new_geo.review_priority != "high"
            and new_geo.confidence not in ("low", "very_low")):
        geo.review_priority = "quick_confirm"
    else:
        geo.review_priority = "high"
    geo.confidence = (
        new_geo.confidence if new_geo.confidence in ("low", "very_low") else "medium"
    )
    geo.confidence_reason = (
        f"{tag}; {new_geo.confidence_reason}"
        if new_geo.confidence_reason and tag not in new_geo.confidence_reason
        else tag
    )
    return True


def recover(
    locator,
    parse: Parse,
    geo,
    hints: Hints | None,
    cands_by_text: dict[str, list[Candidate]],
    corpus: CorpusIndex,
    collection: str | None = None,
    collector: str = "",
    date: str = "",
) -> bool:
    """Run Stage 3 (Pass 3A lexicon + Pass 3B empirical regional prior) on one record.

    Mutates `geo` in place when improved and returns True; returns False otherwise.
    Also attaches the active empirical regional prior onto `hints` (when no explicit outside
    anchor exists) so downstream Stage 4 (`damaged_recovery`) searches the right region first.
    """
    if not should_rerun(parse, geo, corpus=corpus, hints=hints, collector=collector, date=date):
        return False

    cd = corpus.collector_date_prior(collector=collector, date=date)
    prior: EmpiricalPrior | None = None
    if cd is not None:
        cd_prior, (clat, clon) = cd
        # Do not pull a genuine same-day cross-border specimen already within 80 km of the
        # collector's anchor centroid back across the border.
        if (geo.point is None or not geo.point.on
                or km_between(geo.point.on[0].lat, geo.point.on[0].lon, clat, clon)
                > ITINERARY_COHERENCE_KM):
            prior = cd_prior
    if prior is None:
        prior = corpus.active_prior(collector=collector, headings=parse.heading)
    prior_regions = set(prior.regions) if prior else set()
    outside_anchor = _has_explicit_outside_anchor(parse, geo, hints, prior_regions)

    # Propagate the empirical regional scope onto `hints` for downstream Stage 4 (`damaged.py`)
    # ONLY when the label has no explicit conflicting geographic anchor.
    if prior is not None and not outside_anchor and hints is not None:
        hints.empirical_regions = prior.regions
        hints.empirical_label = prior.label

    changed = _recover_via_lexicon(
        locator, parse, geo, hints, cands_by_text, corpus, prior, outside_anchor,
        collection, collector, date,
    )
    if not changed or (prior_regions and not outside_anchor and not _site_in_regions(geo, prior_regions)):
        changed_p = _recover_via_regional_prior(
            locator, parse, geo, hints, corpus, prior, outside_anchor,
            collection, collector, date,
        )
        changed = changed or changed_p
    return changed
